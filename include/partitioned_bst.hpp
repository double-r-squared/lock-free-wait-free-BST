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

// Partitioned BST with copy-on-write path cloning + per-partition node arenas.
//
// Layout:
//   * The top log2(P) levels form an immutable "spine" of P-1 splitter keys
//     stored as a heap-indexed array. Each leaf of the spine points to one
//     partition root (P partitions total).
//   * Each partition is a regular BST owned exclusively by one worker for
//     the duration of a batch.
//   * Each partition has its own NodeArena. Allocations and frees never
//     touch libmalloc after the arena warms up, and never cross threads.
//
// Batched apply_batch:
//   1. Bucket each Op by routing its key through the spine.
//   2. Thread pool runs one task per partition. Each task:
//        a. Stable-sort by key + sweep to keep last-writer-wins per key.
//        b. For each remaining op, clone the path from partition root to
//           the target node (CoW), apply the change, retire displaced
//           nodes to the partition's "current" retire list.
//        c. Release-store the new partition root.
//   3. After all workers join, advance the epoch: nodes retired during the
//      *previous* batch are released to the arena's freelist (safe to reuse
//      because any reader from that epoch has had a barrier to drain).
//
// Reader safety: lookups acquire-load the partition root then traverse without
// further synchronization. Old nodes survive at least until the end of the
// next batch. Readers that span batches need per-thread epoch tracking
// (not implemented here — the benchmark separates read and write phases).
class PartitionedBST {
public:
    struct Node {
        Key key;
        Value value;
        Node* left;
        Node* right;
    };

    explicit PartitionedBST(unsigned partitions = default_partition_count())
        : P_(partitions == 0 ? 1u : floor_pow2(partitions)),
          spine_keys_(P_ - 1),
          partition_roots_(P_),
          partitions_(P_),
          pool_(P_),
          per_thread_buckets_(P_) {
        for (auto& r : partition_roots_) {
            r.store(nullptr, std::memory_order_relaxed);
        }
        for (auto& row : per_thread_buckets_) row.resize(P_);
    }

    ~PartitionedBST() = default;  // arenas own all node memory

    PartitionedBST(const PartitionedBST&) = delete;
    PartitionedBST& operator=(const PartitionedBST&) = delete;

    unsigned partition_count() const { return P_; }

    // Build from sorted, unique KVs. Splits into P balanced subtrees.
    void bulk_load(const std::vector<std::pair<Key, Value>>& sorted_kvs) {
        const std::size_t N = sorted_kvs.size();

        // Compute partition boundary keys: the first key of partitions 1..P-1.
        std::vector<Key> boundaries(P_ - 1);
        for (unsigned i = 1; i < P_; ++i) {
            std::size_t idx = (static_cast<std::size_t>(i) * N) / P_;
            if (idx >= N) idx = N - 1;
            boundaries[i - 1] = sorted_kvs[idx].first;
        }
        if (P_ > 1) {
            build_spine(0, boundaries, 0, boundaries.size());
        }

        // Build partitions in parallel — also warms each arena.
        pool_.run([&](unsigned p) {
            std::size_t lo = (static_cast<std::size_t>(p) * N) / P_;
            std::size_t hi = (static_cast<std::size_t>(p + 1) * N) / P_;
            Node* root = build_balanced(partitions_[p].arena,
                                         sorted_kvs, lo, hi);
            partition_roots_[p].store(root, std::memory_order_relaxed);
        });
    }

    bool lookup(Key k, Value& out) const {
        unsigned p = route(k);
        Node* n = partition_roots_[p].load(std::memory_order_acquire);
        while (n) {
            if (k == n->key) { out = n->value; return true; }
            n = (k < n->key) ? n->left : n->right;
        }
        return false;
    }

    void apply_batch(const std::vector<Op>& ops) {
        // Phase A: parallel bucketing. Each thread t handles its own slice
        // of ops, scattering into thread-local sub-buckets. Avoids a single-
        // threaded route() pass over all ops.
        const std::size_t total_ops = ops.size();
        pool_.run([&](unsigned t) {
            auto& my = per_thread_buckets_[t];
            for (auto& b : my) b.clear();
            std::size_t lo = (static_cast<std::size_t>(t) * total_ops) / P_;
            std::size_t hi = (static_cast<std::size_t>(t + 1) * total_ops) / P_;
            for (std::size_t i = lo; i < hi; ++i) {
                my[route(ops[i].key)].push_back(ops[i]);
            }
        });

        // Phase B: parallel apply. Each partition worker:
        //   1. Reclaims nodes retired in the *previous* batch into its
        //      freelist. Safe because the barrier between batches drains
        //      any reader from that batch (single-phase reclamation —
        //      readers must complete before the next apply_batch begins).
        //   2. Walks all P sub-buckets for its partition in input order;
        //      duplicate keys naturally resolve to last-write-wins.
        //   3. Release-stores the new partition root.
        pool_.run([&](unsigned p) {
            apply_partition(p);
        });
    }

    std::size_t size() const {
        std::size_t total = 0;
        for (const auto& root : partition_roots_) {
            total += subtree_size(root.load(std::memory_order_relaxed));
        }
        return total;
    }

private:
    // ---- NodeArena: per-partition pool of Node objects ------------------

    class NodeArena {
    public:
        static constexpr std::size_t kChunkSize = 64 * 1024;

        Node* alloc(Key k, Value v, Node* l, Node* r) {
            if (free_list_.empty()) grow();
            Node* n = free_list_.back();
            free_list_.pop_back();
            n->key = k; n->value = v; n->left = l; n->right = r;
            return n;
        }

        void release(Node* n) { free_list_.push_back(n); }

        void release_all(std::vector<Node*>& nodes) {
            free_list_.reserve(free_list_.size() + nodes.size());
            for (Node* n : nodes) free_list_.push_back(n);
            nodes.clear();
        }

    private:
        void grow() {
            chunks_.emplace_back(std::make_unique<Node[]>(kChunkSize));
            Node* base = chunks_.back().get();
            free_list_.reserve(free_list_.size() + kChunkSize);
            // Push in reverse so the next kChunkSize allocations come back
            // in ascending address order — friendlier to the prefetcher.
            for (std::size_t i = kChunkSize; i-- > 0; ) {
                free_list_.push_back(&base[i]);
            }
        }

        std::vector<std::unique_ptr<Node[]>> chunks_;
        std::vector<Node*> free_list_;
    };

    struct Partition {
        NodeArena arena;
        std::vector<Node*> retire;            // nodes displaced this batch
        std::vector<Node*> path;              // scratch for join's iterative walk
        std::vector<Op> sorted_ops;           // gathered + sorted ops for batch
        std::vector<const Op*> build_winners; // scratch for build_from_ops
    };

    // ---- Spine construction & routing ------------------------------------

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

    // ---- Partition building & helpers ------------------------------------

    static Node* build_balanced(NodeArena& arena,
                                const std::vector<std::pair<Key, Value>>& kvs,
                                std::size_t lo, std::size_t hi) {
        if (lo >= hi) return nullptr;
        std::size_t mid = lo + (hi - lo) / 2;
        Node* left = build_balanced(arena, kvs, lo, mid);
        Node* right = build_balanced(arena, kvs, mid + 1, hi);
        return arena.alloc(kvs[mid].first, kvs[mid].second, left, right);
    }

    static std::size_t subtree_size(Node* n) {
        if (!n) return 0;
        return 1 + subtree_size(n->left) + subtree_size(n->right);
    }

    // ---- Per-partition apply with CoW path cloning -----------------------

    void apply_partition(unsigned p) {
        Partition& part = partitions_[p];

        // Single-phase reclamation: nodes retired during the previous batch
        // are now safe to recycle (barrier between batches drains readers).
        part.arena.release_all(part.retire);

        // Gather ops from per-thread sub-buckets into one flat vector.
        std::size_t total = 0;
        for (unsigned t = 0; t < P_; ++t) {
            total += per_thread_buckets_[t][p].size();
        }
        if (total == 0) return;

        part.sorted_ops.clear();
        part.sorted_ops.reserve(total);
        for (unsigned t = 0; t < P_; ++t) {
            const auto& sub = per_thread_buckets_[t][p];
            part.sorted_ops.insert(part.sorted_ops.end(),
                                    sub.begin(), sub.end());
        }

        // Stable-sort by key. Stable preserves original input order within
        // duplicate keys, which makes the LAST occurrence the winner.
        std::stable_sort(part.sorted_ops.begin(), part.sorted_ops.end(),
            [](const Op& a, const Op& b) { return a.key < b.key; });

        Node* root = partition_roots_[p].load(std::memory_order_relaxed);
        const Op* lo = part.sorted_ops.data();
        const Op* hi = lo + part.sorted_ops.size();
        Node* new_root = merge_subtree(part.arena, root, lo, hi,
                                        part.retire, part.path,
                                        part.build_winners);
        partition_roots_[p].store(new_root, std::memory_order_release);
    }

    // ---- Tree-merge: apply a sorted op range to a subtree in O(touched) --
    //
    // Walks `node` recursively. At each visit, splits ops by node->key into
    // left/equal/right slices and recurses. Each tree node is cloned at most
    // once per batch (vs ~ops_per_batch times under naive path-copy).

    static Node* merge_subtree(NodeArena& arena, Node* node,
                                const Op* lo, const Op* hi,
                                std::vector<Node*>& retire,
                                std::vector<Node*>& path,
                                std::vector<const Op*>& winners) {
        if (lo == hi) return node;
        if (!node) return build_from_ops(arena, lo, hi, winners);

        Key k = node->key;
        const Op* mid_lo = std::lower_bound(lo, hi, k,
            [](const Op& op, Key key) { return op.key < key; });
        const Op* mid_hi = std::upper_bound(mid_lo, hi, k,
            [](Key key, const Op& op) { return key < op.key; });

        Node* new_left  = merge_subtree(arena, node->left,  lo,     mid_lo,
                                         retire, path, winners);
        Node* new_right = merge_subtree(arena, node->right, mid_hi, hi,
                                         retire, path, winners);

        if (mid_lo == mid_hi) {
            // No op targets this key.
            if (new_left == node->left && new_right == node->right) {
                return node;  // entire subtree unchanged — no clone
            }
            Node* n = arena.alloc(node->key, node->value, new_left, new_right);
            retire.push_back(node);
            return n;
        }

        // One or more ops at this key — last one wins.
        const Op& winner = *(mid_hi - 1);
        retire.push_back(node);
        if (winner.kind == OpKind::Update) {
            return arena.alloc(node->key, winner.value, new_left, new_right);
        }
        // Delete: join the two child subtrees.
        return join(arena, new_left, new_right, retire, path);
    }

    // Build a fresh balanced subtree from updates in [lo, hi). Deletes are
    // discarded (no key to delete here). Duplicate keys collapse to the last
    // update (input-order, preserved by the upstream stable_sort).
    static Node* build_from_ops(NodeArena& arena,
                                 const Op* lo, const Op* hi,
                                 std::vector<const Op*>& winners) {
        // For each run of same-key ops, take the LAST one (last-write-wins).
        // If that last op is a Delete, the key contributes nothing (no
        // existing node here to remove).
        winners.clear();
        for (const Op* p = lo; p != hi; ) {
            Key k = p->key;
            const Op* run_end = p;
            while (run_end != hi && run_end->key == k) ++run_end;
            const Op* last = run_end - 1;
            if (last->kind == OpKind::Update) winners.push_back(last);
            p = run_end;
        }
        if (winners.empty()) return nullptr;
        return build_balanced_from_winners(arena,
            winners.data(), winners.data() + winners.size());
    }

    static Node* build_balanced_from_winners(NodeArena& arena,
                                              const Op* const* lo,
                                              const Op* const* hi) {
        if (lo >= hi) return nullptr;
        const Op* const* mid = lo + (hi - lo) / 2;
        Node* left  = build_balanced_from_winners(arena, lo, mid);
        Node* right = build_balanced_from_winners(arena, mid + 1, hi);
        return arena.alloc((*mid)->key, (*mid)->value, left, right);
    }

    // Join two BSTs where every key in L < every key in R. Pulls the leftmost
    // node out of R and uses it as the new root. Cost: O(depth(R)).
    static Node* join(NodeArena& arena, Node* L, Node* R,
                       std::vector<Node*>& retire,
                       std::vector<Node*>& path) {
        if (!L) return R;
        if (!R) return L;

        path.clear();
        Node* cur = R;
        while (cur->left) {
            path.push_back(cur);
            cur = cur->left;
        }
        Key sk = cur->key;
        Value sv = cur->value;
        Node* sub = cur->right;
        retire.push_back(cur);

        for (std::size_t i = path.size(); i-- > 0; ) {
            Node* p = path[i];
            sub = arena.alloc(p->key, p->value, sub, p->right);
            retire.push_back(p);
        }
        return arena.alloc(sk, sv, L, sub);
    }

    // ---- Members ---------------------------------------------------------

    unsigned P_;
    std::vector<Key> spine_keys_;
    std::vector<std::atomic<Node*>> partition_roots_;
    std::vector<Partition> partitions_;
    ThreadPool pool_;
    // per_thread_buckets_[t][p] = ops bucketed by thread t into partition p.
    // Reused across batches.
    std::vector<std::vector<std::vector<Op>>> per_thread_buckets_;
};

} // namespace pllbt
