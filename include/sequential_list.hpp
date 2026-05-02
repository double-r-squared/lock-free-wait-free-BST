#pragma once

#include "common.hpp"

#include <algorithm>
#include <cstddef>
#include <utility>
#include <vector>

namespace pllbt {

// Idiomatic baseline: sorted singly-linked list with merge-based batch apply.
// Sorting ops once + a single linear pass beats naive per-op O(N) scans by a
// huge margin, so this is the realistic comparator (not a strawman).
class SequentialList {
public:
    struct Node {
        Key key;
        Value value;
        Node* next;
    };

    SequentialList() = default;

    SequentialList(const SequentialList&) = delete;
    SequentialList& operator=(const SequentialList&) = delete;

    ~SequentialList() {
        Node* n = head_;
        while (n) {
            Node* nx = n->next;
            delete n;
            n = nx;
        }
    }

    void bulk_load(const std::vector<std::pair<Key, Value>>& sorted_kvs) {
        // Sorted input → build by appending.
        Node** tail = &head_;
        for (const auto& [k, v] : sorted_kvs) {
            *tail = new Node{k, v, nullptr};
            tail = &(*tail)->next;
            ++size_;
        }
    }

    bool lookup(Key k, Value& out) const {
        for (Node* n = head_; n && n->key <= k; n = n->next) {
            if (n->key == k) { out = n->value; return true; }
        }
        return false;
    }

    void apply_batch(const std::vector<Op>& ops) {
        if (ops.empty()) return;

        // Stable-sort by key (last-write-wins on duplicates falls out
        // naturally because runs of equal keys retain input order).
        std::vector<Op> sorted = ops;
        std::stable_sort(sorted.begin(), sorted.end(),
            [](const Op& a, const Op& b) { return a.key < b.key; });

        Node** link = &head_;        // pointer to the slot that holds the
                                     // next node (so we can rewrite it
                                     // without tracking a "prev")
        std::size_t i = 0;
        const std::size_t M = sorted.size();

        while (*link && i < M) {
            Node* cur = *link;
            const Op& op = sorted[i];

            if (op.key < cur->key) {
                // Collapse run of equal-key ops; only insert if last is Update.
                std::size_t run_end = i;
                while (run_end < M && sorted[run_end].key == op.key) ++run_end;
                const Op& last = sorted[run_end - 1];
                if (last.kind == OpKind::Update) {
                    Node* n = new Node{last.key, last.value, cur};
                    *link = n;
                    link = &n->next;
                    ++size_;
                }
                i = run_end;
            } else if (op.key > cur->key) {
                link = &cur->next;
            } else {
                // Equal: collapse the run; act on the last op.
                std::size_t run_end = i;
                while (run_end < M && sorted[run_end].key == op.key) ++run_end;
                const Op& last = sorted[run_end - 1];
                if (last.kind == OpKind::Update) {
                    cur->value = last.value;
                    link = &cur->next;
                } else {
                    *link = cur->next;
                    delete cur;
                    --size_;
                    // link unchanged — points at the new "next slot"
                }
                i = run_end;
            }
        }

        // Trailing ops past the list end: only Updates create new nodes.
        while (i < M) {
            const Op& op = sorted[i];
            std::size_t run_end = i;
            while (run_end < M && sorted[run_end].key == op.key) ++run_end;
            const Op& last = sorted[run_end - 1];
            if (last.kind == OpKind::Update) {
                Node* n = new Node{last.key, last.value, nullptr};
                *link = n;
                link = &n->next;
                ++size_;
            }
            i = run_end;
        }
    }

    std::size_t size() const { return size_; }

    std::vector<std::pair<Key, Value>> snapshot() const {
        std::vector<std::pair<Key, Value>> out;
        out.reserve(size_);
        for (Node* n = head_; n; n = n->next) {
            out.emplace_back(n->key, n->value);
        }
        return out;
    }

private:
    Node* head_ = nullptr;
    std::size_t size_ = 0;
};

} // namespace pllbt
