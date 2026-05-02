#pragma once

#include "common.hpp"
#include <map>
#include <vector>

namespace pllbt {

// Idiomatic baseline: std::map (red-black tree) applied sequentially.
class SequentialBST {
public:
    void bulk_load(const std::vector<std::pair<Key, Value>>& sorted_kvs) {
        // hint-insert at end is O(1) amortized for sorted input.
        auto hint = data_.end();
        for (const auto& [k, v] : sorted_kvs) {
            hint = data_.emplace_hint(hint, k, v);
        }
    }

    bool lookup(Key k, Value& out) const {
        auto it = data_.find(k);
        if (it == data_.end()) return false;
        out = it->second;
        return true;
    }

    void apply_batch(const std::vector<Op>& ops) {
        for (const auto& op : ops) {
            if (op.kind == OpKind::Update) {
                data_[op.key] = op.value;
            } else {
                data_.erase(op.key);
            }
        }
    }

    std::size_t size() const { return data_.size(); }

private:
    std::map<Key, Value> data_;
};

} // namespace pllbt
