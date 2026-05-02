#pragma once

#include "common.hpp"
#include "thread_pool.hpp"

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <memory>
#include <utility>
#include <vector>

namespace pllbt {

// Partitioned sorted singly-linked list with in-place segment merge +
// per-segment node arenas.
//
// Layout:
//   * P segments. Each segment is a sorted singly-linked list of keys in
//     [boundary[i-1], boundary[i]).
//   * P-1 boundary keys form a heap-indexed spine for routing.
//   * Each segment has its own NodeArena.
//
// Batched apply_batch:
//   1. Parallel bucketing per thread.
//   2. Parallel merge per segment:
//        a. Gather + stable_sort ops by key.
//        b. Walk segment + ops in tandem, mutating in place. Inserts allocate
//           from the arena, deletes return to the freelist immediately.
//           Unmodified nodes are not touched at all — this is the key win
//           over CoW for linked lists, where you can't share unmodified
//           middle nodes between old and new chains.
//        c. If the segment head changed (insert/delete at front), atomic-
//           store the new head.
//
// Concurrency model:
//   * Within a batch: each segment has exactly one writer (its assigned
//     worker), so in-place mutation is safe.
//   * Between batches: barrier in pool_.run() guarantees all readers from
//     the previous batch have completed before the next batch begins.
//   * Concurrent readers DURING a write would see torn state — for true
//     lock-free reads spanning writes you'd need a Harris-Michael style
//     lock-free list protocol (out of scope; this trades that for raw
//     batched throughput).
class PartitionedList {
public:
    struct Node {
        Key key;
        Value value;
        Node* next;
    };

    explicit PartitionedList(unsigned partitions = default_partition_count())
        : P_(partitions == 0 ? 1u : floor_pow2(partitions)),
          spine_keys_(P_ - 1),
          segment_heads_(P_),
          segments_(P_),
          pool_(P_),
          per_thread_buckets_(P_) {
        for (auto& h : segment_heads_) h.store(nullptr, std::memory_order_relaxed);
        for (auto& row : per_thread_buckets_) row.resize(P_);
    }

    ~PartitionedList() = default;

    PartitionedList(const PartitionedList&) = delete;
    PartitionedList& operator=(const PartitionedList&) = delete;

    unsigned partition_count() const { return P_; }

    void bulk_load(const std::vector<std::pair<Key, Value>>& sorted_kvs) {
        const std::size_t N = sorted_kvs.size();

        std::vector<Key> boundaries(P_ - 1);
        for (unsigned i = 1; i < P_; ++i) {
            std::size_t idx = (static_cast<std::size_t>(i) * N) / P_;
            if (idx >= N) idx = N - 1;
            boundaries[i - 1] = sorted_kvs[idx].first;
        }
        if (P_ > 1) build_spine(0, boundaries, 0, boundaries.size());

        pool_.run([&](unsigned p) {
            std::size_t lo = (static_cast<std::size_t>(p) * N) / P_;
            std::size_t hi = (static_cast<std::size_t>(p + 1) * N) / P_;
            Segment& seg = segments_[p];
            Node* head = nullptr;
            Node** tail = &head;
            for (std::size_t i = lo; i < hi; ++i) {
                *tail = seg.arena.alloc(sorted_kvs[i].first,
                                         sorted_kvs[i].second, nullptr);
                tail = &(*tail)->next;
            }
            segment_heads_[p].store(head, std::memory_order_relaxed);
        });
    }

    bool lookup(Key k, Value& out) const {
        unsigned p = route(k);
        for (Node* n = segment_heads_[p].load(std::memory_order_acquire);
             n && n->key <= k; n = n->next) {
            if (n->key == k) { out = n->value; return true; }
        }
        return false;
    }

    void apply_batch(const std::vector<Op>& ops) {
        const std::size_t total_ops = ops.size();

        // Phase A: parallel bucketing.
        pool_.run([&](unsigned t) {
            auto& my = per_thread_buckets_[t];
            for (auto& b : my) b.clear();
            std::size_t lo = (static_cast<std::size_t>(t) * total_ops) / P_;
            std::size_t hi = (static_cast<std::size_t>(t + 1) * total_ops) / P_;
            for (std::size_t i = lo; i < hi; ++i) {
                my[route(ops[i].key)].push_back(ops[i]);
            }
        });

        // Phase B: parallel merge per segment.
        pool_.run([&](unsigned p) {
            apply_segment(p);
        });
    }

    std::size_t size() const {
        std::size_t total = 0;
        for (const auto& h : segment_heads_) {
            for (Node* n = h.load(std::memory_order_relaxed); n; n = n->next) {
                ++total;
            }
        }
        return total;
    }

    std::vector<std::pair<Key, Value>> snapshot() const {
        std::vector<std::pair<Key, Value>> out;
        for (const auto& h : segment_heads_) {
            for (Node* n = h.load(std::memory_order_relaxed); n; n = n->next) {
                out.emplace_back(n->key, n->value);
            }
        }
        return out;
    }

private:
    // ---- NodeArena ------------------------------------------------------

    class NodeArena {
    public:
        static constexpr std::size_t kChunkSize = 64 * 1024;

        Node* alloc(Key k, Value v, Node* nx) {
            if (free_list_.empty()) grow();
            Node* n = free_list_.back();
            free_list_.pop_back();
            n->key = k; n->value = v; n->next = nx;
            return n;
        }

        void release(Node* n) { free_list_.push_back(n); }

    private:
        void grow() {
            chunks_.emplace_back(std::make_unique<Node[]>(kChunkSize));
            Node* base = chunks_.back().get();
            free_list_.reserve(free_list_.size() + kChunkSize);
            for (std::size_t i = kChunkSize; i-- > 0; ) {
                free_list_.push_back(&base[i]);
            }
        }

        std::vector<std::unique_ptr<Node[]>> chunks_;
        std::vector<Node*> free_list_;
    };

    struct Segment {
        NodeArena arena;
        std::vector<Op> sorted_ops;
    };

    // ---- Spine routing --------------------------------------------------

    void build_spine(std::size_t heap_idx,
                     const std::vector<Key>& boundaries,
                     std::size_t lo, std::size_t hi) {
        if (lo >= hi) return;
        std::size_t mid = lo + (hi - lo) / 2;
        spine_keys_[heap_idx] = boundaries[mid];
        build_spine(2 * heap_idx + 1, boundaries, lo, mid);
        build_spine(2 * heap_idx + 2, boundaries, mid + 1, hi);
    }

    unsigned route(Key k) const {
        if (P_ == 1) return 0;
        const std::size_t spine_size = P_ - 1;
        std::size_t i = 0;
        while (i < spine_size) {
            i = (k < spine_keys_[i]) ? (2 * i + 1) : (2 * i + 2);
        }
        return static_cast<unsigned>(i - spine_size);
    }

    // ---- Per-segment merge ----------------------------------------------

    void apply_segment(unsigned p) {
        Segment& seg = segments_[p];

        // Gather ops from per-thread sub-buckets.
        std::size_t total = 0;
        for (unsigned t = 0; t < P_; ++t) {
            total += per_thread_buckets_[t][p].size();
        }
        if (total == 0) return;

        seg.sorted_ops.clear();
        seg.sorted_ops.reserve(total);
        for (unsigned t = 0; t < P_; ++t) {
            const auto& sub = per_thread_buckets_[t][p];
            seg.sorted_ops.insert(seg.sorted_ops.end(),
                                   sub.begin(), sub.end());
        }
        std::stable_sort(seg.sorted_ops.begin(), seg.sorted_ops.end(),
            [](const Op& a, const Op& b) { return a.key < b.key; });

        merge_in_place(seg, segment_heads_[p],
                        seg.sorted_ops.data(),
                        seg.sorted_ops.data() + seg.sorted_ops.size());
    }

    // In-place merge: walks the segment + sorted ops in tandem, mutating
    // the existing chain. Inserts allocate new nodes; deletes return nodes
    // to the freelist; updates rewrite a node's value; nodes that no op
    // touches are not visited's pointer-rewritten (we just advance past).
    //
    // The head atomic is only touched if the head node itself changes.
    static void merge_in_place(Segment& seg, std::atomic<Node*>& head_atomic,
                                const Op* lo, const Op* hi) {
        // `link` points to the slot that holds the *current* node. Writing
        // through `link` rewires the chain. For the head slot we go through
        // the atomic; for everything else we hold a raw `Node**`.
        Node* head = head_atomic.load(std::memory_order_relaxed);
        Node* cur = head;
        Node** link = &head;        // local; we'll publish at end if changed
        bool head_dirty = false;

        const Op* op = lo;

        while (cur && op != hi) {
            if (op->key < cur->key) {
                const Op* run_end = op;
                while (run_end != hi && run_end->key == op->key) ++run_end;
                const Op& last = *(run_end - 1);
                if (last.kind == OpKind::Update) {
                    Node* n = seg.arena.alloc(last.key, last.value, cur);
                    *link = n;
                    head_dirty = head_dirty || (link == &head);
                    link = &n->next;
                }
                op = run_end;
            } else if (op->key > cur->key) {
                link = &cur->next;
                cur = cur->next;
            } else {
                const Op* run_end = op;
                while (run_end != hi && run_end->key == op->key) ++run_end;
                const Op& last = *(run_end - 1);
                if (last.kind == OpKind::Update) {
                    cur->value = last.value;
                    link = &cur->next;
                    cur = cur->next;
                } else {
                    Node* nxt = cur->next;
                    seg.arena.release(cur);
                    *link = nxt;
                    head_dirty = head_dirty || (link == &head);
                    cur = nxt;
                }
                op = run_end;
            }
        }

        // Trailing ops past list end: append updates.
        while (op != hi) {
            const Op* run_end = op;
            while (run_end != hi && run_end->key == op->key) ++run_end;
            const Op& last = *(run_end - 1);
            if (last.kind == OpKind::Update) {
                Node* n = seg.arena.alloc(last.key, last.value, nullptr);
                *link = n;
                head_dirty = head_dirty || (link == &head);
                link = &n->next;
            }
            op = run_end;
        }

        if (head_dirty) {
            head_atomic.store(head, std::memory_order_release);
        }
    }

    // ---- Members --------------------------------------------------------

    unsigned P_;
    std::vector<Key> spine_keys_;
    std::vector<std::atomic<Node*>> segment_heads_;
    std::vector<Segment> segments_;
    ThreadPool pool_;
    std::vector<std::vector<std::vector<Op>>> per_thread_buckets_;
};

} // namespace pllbt
