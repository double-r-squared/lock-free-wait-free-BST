// Benchmark + correctness check for SequentialBST (std::map baseline)
// vs PartitionedBST.
//
// Usage:  bench_bst [N tree_size] [M ops] [batches] [seed]
//
//   N       initial tree size (default 1'000'000)
//   M       ops per batch     (default 100'000, mix of update/delete)
//   batches number of batches to run (default 5)
//   seed    PRNG seed         (default 42)
//
// On every batch we apply the same ops to both data structures and verify
// that lookups agree on a sample of keys. Then we print per-batch timings.

#include "common.hpp"
#include "partitioned_bst.hpp"
#include "sequential_bst.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <string>
#include <unordered_set>
#include <vector>

using namespace pllbt;
using clk = std::chrono::steady_clock;

static double ms(clk::duration d) {
    return std::chrono::duration<double, std::milli>(d).count();
}

static std::vector<std::pair<Key, Value>>
make_sorted_kvs(std::size_t N, std::mt19937_64& rng) {
    // Generate N unique keys then sort.
    std::unordered_set<Key> seen;
    seen.reserve(N * 2);
    std::vector<std::pair<Key, Value>> kvs;
    kvs.reserve(N);
    std::uniform_int_distribution<Key> kd(0, static_cast<Key>(N) * 8);
    while (kvs.size() < N) {
        Key k = kd(rng);
        if (seen.insert(k).second) {
            kvs.emplace_back(k, static_cast<Value>(k * 3 + 1));
        }
    }
    std::sort(kvs.begin(), kvs.end(),
              [](auto& a, auto& b) { return a.first < b.first; });
    return kvs;
}

static std::vector<Op>
make_ops(std::size_t M,
         const std::vector<std::pair<Key, Value>>& tree_kvs,
         std::mt19937_64& rng,
         double delete_fraction = 0.30,
         double new_key_fraction = 0.20) {
    // Mix: most updates target existing keys; some target brand-new keys
    // drawn uniformly from the full key range (not appended past max — that
    // creates pathological right-leaning trees).
    std::vector<Op> ops;
    ops.reserve(M);
    std::uniform_real_distribution<double> coin(0.0, 1.0);
    std::uniform_int_distribution<std::size_t> pick(0, tree_kvs.size() - 1);
    Key min_existing = tree_kvs.front().first;
    Key max_existing = tree_kvs.back().first;
    std::uniform_int_distribution<Key> new_key_dist(min_existing, max_existing);
    for (std::size_t i = 0; i < M; ++i) {
        double r = coin(rng);
        if (r < delete_fraction) {
            Key k = tree_kvs[pick(rng)].first;
            ops.push_back({k, 0, OpKind::Delete});
        } else if (r < delete_fraction + new_key_fraction) {
            Key k = new_key_dist(rng);
            ops.push_back({k, k * 7 + 11, OpKind::Update});
        } else {
            Key k = tree_kvs[pick(rng)].first;
            ops.push_back({k, k * 11 + 5, OpKind::Update});
        }
    }
    return ops;
}

// Spot-check: sample S keys; verify both structures agree.
static bool verify_sample(const SequentialBST& a,
                          const PartitionedBST& b,
                          const std::vector<std::pair<Key, Value>>& tree_kvs,
                          const std::vector<Op>& last_ops,
                          std::mt19937_64& rng,
                          std::size_t S = 5000) {
    auto check = [&](Key k) -> bool {
        Value va = 0, vb = 0;
        bool ha = a.lookup(k, va);
        bool hb = b.lookup(k, vb);
        if (ha != hb) {
            std::fprintf(stderr,
                "MISMATCH key=%lld: seq=%s par=%s\n",
                static_cast<long long>(k),
                ha ? "present" : "absent",
                hb ? "present" : "absent");
            return false;
        }
        if (ha && va != vb) {
            std::fprintf(stderr,
                "MISMATCH key=%lld value: seq=%lld par=%lld\n",
                static_cast<long long>(k),
                static_cast<long long>(va),
                static_cast<long long>(vb));
            return false;
        }
        return true;
    };

    // Always check every key from the most recent batch (the most likely
    // to expose a bug), then sample from the original tree.
    for (const auto& op : last_ops) {
        if (!check(op.key)) return false;
    }
    std::uniform_int_distribution<std::size_t> pick(0, tree_kvs.size() - 1);
    for (std::size_t i = 0; i < S; ++i) {
        if (!check(tree_kvs[pick(rng)].first)) return false;
    }
    return true;
}

int main(int argc, char** argv) {
    std::size_t N = (argc > 1) ? std::stoull(argv[1]) : 1'000'000;
    std::size_t M = (argc > 2) ? std::stoull(argv[2]) : 100'000;
    int batches  = (argc > 3) ? std::atoi(argv[3])    : 5;
    std::uint64_t seed = (argc > 4) ? std::stoull(argv[4]) : 42;

    std::mt19937_64 rng(seed);

    std::printf("Hardware cores: %u\n", hardware_cores());
    std::printf("Partitions:     %u\n", default_partition_count());
    std::printf("Tree size N:    %zu\n", N);
    std::printf("Ops per batch:  %zu\n", M);
    std::printf("Batches:        %d\n", batches);
    std::printf("\n");

    std::printf("[setup] generating %zu sorted KVs...\n", N);
    auto t0 = clk::now();
    auto kvs = make_sorted_kvs(N, rng);
    auto t1 = clk::now();
    std::printf("[setup] generated in %.1f ms\n", ms(t1 - t0));

    SequentialBST seq;
    PartitionedBST par;

    std::printf("[setup] bulk_load SequentialBST...\n");
    t0 = clk::now();
    seq.bulk_load(kvs);
    t1 = clk::now();
    double seq_load = ms(t1 - t0);

    std::printf("[setup] bulk_load PartitionedBST...\n");
    t0 = clk::now();
    par.bulk_load(kvs);
    t1 = clk::now();
    double par_load = ms(t1 - t0);

    std::printf("\nbulk_load:  seq=%.1f ms   par=%.1f ms\n\n",
                seq_load, par_load);

    std::printf("%-7s %14s %14s %10s\n",
                "batch", "seq_ms", "par_ms", "speedup");
    std::printf("%-7s %14s %14s %10s\n",
                "-----", "------", "------", "-------");

    double total_seq = 0, total_par = 0;
    for (int i = 0; i < batches; ++i) {
        auto ops = make_ops(M, kvs, rng);

        t0 = clk::now();
        seq.apply_batch(ops);
        t1 = clk::now();
        double tseq = ms(t1 - t0);

        t0 = clk::now();
        par.apply_batch(ops);
        t1 = clk::now();
        double tpar = ms(t1 - t0);

        total_seq += tseq;
        total_par += tpar;

        std::printf("%-7d %14.2f %14.2f %10.2fx\n",
                    i, tseq, tpar, tseq / tpar);

        if (!verify_sample(seq, par, kvs, ops, rng)) {
            std::fprintf(stderr, "\nFAILED: state diverged after batch %d\n", i);
            return 1;
        }
    }

    std::printf("%-7s %14.2f %14.2f %10.2fx\n",
                "total", total_seq, total_par, total_seq / total_par);

    std::printf("\nfinal sizes: seq=%zu  par=%zu  %s\n",
                seq.size(), par.size(),
                seq.size() == par.size() ? "OK" : "MISMATCH");

    return 0;
}
