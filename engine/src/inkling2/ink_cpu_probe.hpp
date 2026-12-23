// engine/src/inkling2/ink_cpu_probe.hpp
// Runtime CPU capability probe for --gpu-probe, the hardware plan and the CPU-prefill decision.
#pragma once

#include "strata/core/ink_cpu_plan.hpp"
#include "strata/quant/isa.hpp"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <vector>
#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#elif defined(__APPLE__)
#include <sys/sysctl.h>
#include <unistd.h>
#endif

namespace ink2 {

inline double ink_cpu_measure_bandwidth_gbps() {
    // Streaming read of a buffer larger than a typical L3, spread over up to 16 threads. One warm-up pass, then the best of three timed passes.
    const size_t kBytes = 64ull << 20;
    const int hw = std::max(1, (int)std::thread::hardware_concurrency());
    const int nthreads = std::max(1, std::min(16, hw));
    std::vector<uint64_t> buf(kBytes / sizeof(uint64_t));
    for (size_t i = 0; i < buf.size(); ++i) buf[i] = (uint64_t)i * 2654435761ull;
    double best = 0.0;
    for (int rep = 0; rep < 4; ++rep) {
        std::vector<uint64_t> sums((size_t)nthreads, 0);
        const auto t0 = std::chrono::steady_clock::now();
        std::vector<std::thread> th;
        th.reserve((size_t)nthreads);
        const size_t words = buf.size();
        for (int t = 0; t < nthreads; ++t) {
            th.emplace_back([&, t]() {
                const size_t beg = words * (size_t)t / (size_t)nthreads;
                const size_t end = words * (size_t)(t + 1) / (size_t)nthreads;
                uint64_t s = 0;
                const uint64_t* p = buf.data();
                for (size_t i = beg; i < end; ++i) s += p[i];
                sums[(size_t)t] = s;
            });
        }
        for (auto& x : th) x.join();
        const double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        uint64_t sink = 0;
        for (uint64_t s : sums) sink += s;
        (void)sink;
        if (dt > 0.0 && rep > 0) best = std::max(best, (double)kBytes / dt / 1e9);
    }
    return best;
}

/// (total, available) host RAM in bytes, cgroup-aware on Linux; (0, 0) where it cannot be read.
inline void ink_host_ram_bytes(uint64_t& mt, uint64_t& ma) {
    mt = 0;
    ma = 0;
#if defined(__linux__)
    if (FILE* f = std::fopen("/proc/meminfo", "r")) {
        char line[256];
        unsigned long long kb = 0;
        while (std::fgets(line, sizeof(line), f)) {
            if (std::sscanf(line, "MemTotal: %llu kB", &kb) == 1) mt = kb * 1024ull;
            else if (std::sscanf(line, "MemAvailable: %llu kB", &kb) == 1) ma = kb * 1024ull;
        }
        std::fclose(f);
    }
    if (FILE* fm = std::fopen("/sys/fs/cgroup/memory.max", "r")) {
        char buf[64] = {};
        if (std::fgets(buf, sizeof(buf), fm) && buf[0] >= '0' && buf[0] <= '9') {
            const uint64_t lim = std::strtoull(buf, nullptr, 10);
            uint64_t cur = 0;
            if (FILE* fc = std::fopen("/sys/fs/cgroup/memory.current", "r")) {
                unsigned long long cur_u = 0;
                if (std::fscanf(fc, "%llu", &cur_u) == 1) cur = (uint64_t)cur_u;
                std::fclose(fc);
            }
            if (lim > 0) {
                const uint64_t avail = lim > cur ? (lim - cur) : 0;
                if (ma == 0 || avail < ma) ma = avail;
                if (mt == 0 || lim < mt) mt = lim;
            }
        }
        std::fclose(fm);
    }
#elif defined(_WIN32)
    MEMORYSTATUSEX ms{};
    ms.dwLength = sizeof(ms);
    if (GlobalMemoryStatusEx(&ms)) {
        mt = (uint64_t)ms.ullTotalPhys;
        ma = (uint64_t)ms.ullAvailPhys;
    }
#elif defined(__APPLE__)
    {
        int64_t mem = 0;
        size_t ml = sizeof(mem);
        if (sysctlbyname("hw.memsize", &mem, &ml, nullptr, 0) == 0 && mem > 0) mt = (uint64_t)mem;
        const long page = sysconf(_SC_PAGESIZE);
        const uint64_t pg = page > 0 ? (uint64_t)page : 4096ull;
        int32_t free_pages = 0, inactive_pages = 0;
        size_t l1 = sizeof(free_pages), l2 = sizeof(inactive_pages);
        if (sysctlbyname("vm.page_free_count", &free_pages, &l1, nullptr, 0) != 0) free_pages = 0;
        if (sysctlbyname("vm.page_inactive_count", &inactive_pages, &l2, nullptr, 0) != 0) inactive_pages = 0;
        if (free_pages > 0) ma = (uint64_t)free_pages * pg;
        if (inactive_pages > 0) ma += (uint64_t)inactive_pages * pg;
        if (ma > mt && mt > 0) ma = mt;
    }
#endif
}

inline strata::core::InkCpuHw ink_probe_cpu_hw() {
    strata::core::InkCpuHw h;
    const auto& caps = strata::quant::caps();
    h.avx2 = caps.avx2;
    h.avx512 = caps.avx512;
    h.fma = caps.avx2;   // the quant caps gate avx2 on FMA+F16C
    h.f16c = caps.avx2;
    h.logical_cores = std::max(1, (int)std::thread::hardware_concurrency());
    h.physical_cores = h.logical_cores;
    h.model = "unknown";
    uint64_t mt = 0, ma = 0;
    ink_host_ram_bytes(mt, ma);
#if defined(__linux__)
    if (FILE* f = std::fopen("/proc/cpuinfo", "r")) {
        char line[512];
        int seen = 0;
        std::vector<std::pair<int, int>> cores;
        while (std::fgets(line, sizeof(line), f)) {
            if (std::strncmp(line, "model name", 10) == 0) {
                const char* p = std::strchr(line, ':');
                if (p && h.model == "unknown") {
                    std::string s(p + 1);
                    while (!s.empty() && (s.back() == '\n' || s.back() == '\r' || s.back() == ' ')) s.pop_back();
                    size_t a = s.find_first_not_of(" \t");
                    if (a != std::string::npos) s.erase(0, a);
                    if (!s.empty()) h.model = s;
                }
            } else if (std::strncmp(line, "physical id", 11) == 0 || std::strncmp(line, "core id", 7) == 0) {
                const char* p = std::strchr(line, ':');
                if (p) {
                    if (std::strncmp(line, "physical id", 11) == 0) seen = std::atoi(p + 1);
                    else cores.emplace_back(seen, std::atoi(p + 1));
                }
            }
        }
        std::fclose(f);
        std::sort(cores.begin(), cores.end());
        cores.erase(std::unique(cores.begin(), cores.end()), cores.end());
        if (!cores.empty()) h.physical_cores = (int)cores.size();
    }
#endif
    h.ram_total_bytes = mt;
    h.ram_available_bytes = ma;
    h.bandwidth_gbps = ink_cpu_measure_bandwidth_gbps();
    return h;
}

}  // namespace ink2
