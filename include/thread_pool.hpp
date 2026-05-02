#pragma once

#include <atomic>
#include <barrier>
#include <functional>
#include <thread>
#include <vector>

namespace pllbt {

// Persistent fork-join pool: N worker threads idle on a barrier between batches.
// run(fn) calls fn(i) for i in [0, N) in parallel and blocks until all return.
//
// We use std::barrier (C++20) for both phases:
//   bar_in_  — releases workers to start fn
//   bar_out_ — waits for all workers to finish before run() returns
//
// The dispatch barriers themselves are not "lock-free" but they only run once
// per batch (twice, really) — the data-structure work in between is.
class ThreadPool {
public:
    explicit ThreadPool(unsigned n)
        : n_(n),
          bar_in_(static_cast<std::ptrdiff_t>(n) + 1),
          bar_out_(static_cast<std::ptrdiff_t>(n) + 1) {
        threads_.reserve(n);
        for (unsigned i = 0; i < n; ++i) {
            threads_.emplace_back([this, i] { worker(i); });
        }
    }

    ~ThreadPool() {
        stop_.store(true, std::memory_order_release);
        bar_in_.arrive_and_wait();   // release workers; they'll see stop_ and exit
        for (auto& t : threads_) t.join();
    }

    ThreadPool(const ThreadPool&) = delete;
    ThreadPool& operator=(const ThreadPool&) = delete;

    unsigned size() const { return n_; }

    template <class F>
    void run(F&& fn) {
        fn_ = std::forward<F>(fn);
        bar_in_.arrive_and_wait();   // workers go
        bar_out_.arrive_and_wait();  // workers done
    }

private:
    void worker(unsigned i) {
        for (;;) {
            bar_in_.arrive_and_wait();
            if (stop_.load(std::memory_order_acquire)) return;
            fn_(i);
            bar_out_.arrive_and_wait();
        }
    }

    unsigned n_;
    std::vector<std::thread> threads_;
    std::function<void(unsigned)> fn_;
    std::barrier<> bar_in_;
    std::barrier<> bar_out_;
    std::atomic<bool> stop_{false};
};

} // namespace pllbt
