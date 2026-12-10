// SPDX-License-Identifier: Apache-2.0
// Persistent lock-free NUMA-pinned hybrid spin/futex thread pool for dual-socket EPYC.
//
// Active decode (layers arriving < idle_spin_us apart): pure _mm_pause() spin (~1 us dispatch/join,
// zero syscalls).
// Idle / long prefill (> idle_spin_us since last job): workers block on FUTEX_WAIT_PRIVATE on the
// 32-bit epoch word, dropping idle CPU usage to ~0% so Flare host threads (graph launch, NCCL/B12X,
// Selene, tokenizer) have zero contention. launch() invokes FUTEX_WAKE_PRIVATE only when at least
// one worker is parked.
#pragma once

#include <atomic>
#include <chrono>
#include <climits>
#include <cstdint>
#include <linux/futex.h>
#include <pthread.h>
#include <sched.h>
#include <sys/syscall.h>
#include <thread>
#include <unistd.h>
#include <vector>

#if defined(__x86_64__)
#include <immintrin.h>
#define ERGO_CPU_PAUSE() _mm_pause()
#else
#define ERGO_CPU_PAUSE() do {} while (0)
#endif

namespace ergo_cpu {

static inline uint64_t steady_now_ns() {
    struct timespec ts{};
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return static_cast<uint64_t>(ts.tv_sec) * 1000000000ull + static_cast<uint64_t>(ts.tv_nsec);
}

struct NumaPool {
    int numa_node = 0;
    std::vector<int> cpus;
    std::vector<std::thread> workers;

    alignas(64) std::atomic<uint32_t> epoch{0};
    alignas(64) std::atomic<uint32_t> sleeping_workers{0};
    alignas(64) std::atomic<uint32_t> done_count{0};
    alignas(64) std::atomic<bool> stop{false};

    // Function pointer + opaque ctx updated strictly before epoch.fetch_add(Release)
    void (*fn)(uint32_t tid, uint32_t nthreads, void* ctx) = nullptr;
    void* ctx = nullptr;

    // Spin threshold in microseconds before parking workers on FUTEX_WAIT_PRIVATE.
    // Default 20000 us (20 ms, R2-P2-1) bridges decode inter-step gaps (sampling/MTP/scheduling)
    // with ~1 us wake while still parking workers to ~0% CPU during prefills and idle (H2).
    uint64_t idle_spin_us = 20000;

    void start(int node, const std::vector<int>& cpu_list, uint64_t spin_us = 20000) {
        numa_node = node;
        cpus = cpu_list;
        idle_spin_us = spin_us;
        stop.store(false, std::memory_order_relaxed);
        epoch.store(0, std::memory_order_relaxed);
        sleeping_workers.store(0, std::memory_order_relaxed);
        const uint32_t n = static_cast<uint32_t>(cpus.size());
        workers.reserve(n);
        for (uint32_t i = 0; i < n; ++i) {
            workers.emplace_back([this, i, n]() { worker_loop(i, n); });
        }
    }

    ~NumaPool() { shutdown(); }

    void shutdown() {
        if (workers.empty()) return;
        stop.store(true, std::memory_order_release);
        epoch.fetch_add(1u, std::memory_order_seq_cst);
        futex_wake_all();
        for (auto& t : workers) {
            if (t.joinable()) t.join();
        }
        workers.clear();
    }

    // Non-blocking launch: call launch() on NUMA 0 and NUMA 1 back-to-back, then wait() both!
    void launch(void (*work_fn)(uint32_t, uint32_t, void*), void* work_ctx) {
        if (workers.empty()) return;
        fn = work_fn;
        ctx = work_ctx;
        done_count.store(0u, std::memory_order_relaxed);
        // SeqCst pairs with sleeping_workers increment in worker_loop to guarantee zero lost wakes.
        epoch.fetch_add(1u, std::memory_order_seq_cst);
        if (sleeping_workers.load(std::memory_order_seq_cst) > 0u) {
            futex_wake_all();
        }
    }

    void wait() {
        const uint32_t n = static_cast<uint32_t>(workers.size());
        if (n == 0) return;
        while (done_count.load(std::memory_order_acquire) < n) {
            ERGO_CPU_PAUSE();
        }
    }

    static void pin_current_thread(int cpu_id) {
        if (cpu_id < 0) return;
        cpu_set_t set;
        CPU_ZERO(&set);
        CPU_SET(cpu_id, &set);
        (void)pthread_setaffinity_np(pthread_self(), sizeof(set), &set);
    }

    static void set_current_thread_cpus(const std::vector<int>& cpu_list) {
        if (cpu_list.empty()) return;
        cpu_set_t set;
        CPU_ZERO(&set);
        for (int c : cpu_list) {
            if (c >= 0 && c < CPU_SETSIZE) CPU_SET(c, &set);
        }
        (void)pthread_setaffinity_np(pthread_self(), sizeof(set), &set);
    }

private:
    void futex_wake_all() {
        (void)syscall(SYS_futex, reinterpret_cast<uint32_t*>(&epoch), FUTEX_WAKE_PRIVATE, INT_MAX, nullptr, nullptr, 0);
    }

    void futex_wait_if_eq(uint32_t expected) {
        (void)syscall(SYS_futex, reinterpret_cast<uint32_t*>(&epoch), FUTEX_WAIT_PRIVATE, expected, nullptr, nullptr, 0);
    }

    void worker_loop(uint32_t tid, uint32_t nthreads) {
        pin_current_thread(cpus[tid]);
        uint32_t seen = 0;
        const uint64_t spin_ns = idle_spin_us * 1000ull;
        for (;;) {
            uint32_t cur = epoch.load(std::memory_order_acquire);
            if (cur == seen) {
                const uint64_t t_idle0 = steady_now_ns();
                while ((cur = epoch.load(std::memory_order_acquire)) == seen) {
                    if (spin_ns > 0 && (steady_now_ns() - t_idle0) < spin_ns) {
                        for (int k = 0; k < 64; ++k) {
                            ERGO_CPU_PAUSE();
                            cur = epoch.load(std::memory_order_acquire);
                            if (cur != seen) break;
                        }
                    } else {
                        // Announce sleeping BEFORE re-checking epoch (SeqCst pair with launch()).
                        sleeping_workers.fetch_add(1u, std::memory_order_seq_cst);
                        cur = epoch.load(std::memory_order_seq_cst);
                        if (cur == seen && !stop.load(std::memory_order_acquire)) {
                            futex_wait_if_eq(seen);
                        }
                        sleeping_workers.fetch_sub(1u, std::memory_order_release);
                    }
                }
            }
            seen = cur;
            if (stop.load(std::memory_order_acquire)) return;
            if (fn) fn(tid, nthreads, ctx);
            done_count.fetch_add(1u, std::memory_order_release);
        }
    }
};

} // namespace ergo_cpu
