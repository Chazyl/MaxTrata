// engine/include/strata/core/ink_cpu_plan.hpp
// Residency- and CPU-capability-aware decision for CPU-assisted prefill of Inkling-2 host experts.
// Pure (no GPU, no OS probes) so the engine, the Python planner and unit tests share the same rules.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <string>

namespace strata::core {

// Hardware thresholds for the CPU lane.  These are capability-based, never device names.
inline constexpr int kInkCpuPrefillMinCores = 4;
inline constexpr double kInkCpuPrefillMinBandwidthGbps = 4.0;
inline constexpr uint64_t kInkCpuPrefillMinRamBytes = 1ull << 30;          // headroom for pinned x/y staging
inline constexpr uint64_t kInkCpuPrefillMinHostExpertBytes = 64ull << 20;  // below this the gain cannot pay for the copies
inline constexpr double kInkCpuPrefillMinHostExpertShare = 0.01;           // >= 1% of the expert bytes must be off the GPUs
inline constexpr double kInkCpuPrefillMinExpectedGainPct = 2.5;
// Hardware-agnostic GPU work/balance constants for the expected-gain model. Calibrated on the Z440 rig
// (M5000 + 2x M2000 + P4000, AVX2 Xeon): single M5000/M2000 and 2xM2000 host spill enable;
// 3-GPU and mixed M5000+M2000 host spill stay off (the CPU share saturates), and a single fast P4000
// (higher gpu_capacity) stays off too: measured prefill 162 ppts on vs 183 off at 1024, decode neutral.
// gpu_capacity is sqrt(compute_gflops * bandwidth_gbps / 100) summed over the lanes that process host experts.
inline constexpr double kInkCpuPrefillRefGpuCapacity = 2.12;   // single 2k-core ~1 GHz ~200 GB/s class lane
inline constexpr double kInkCpuPrefillDefaultGpuCapacity = 4.0; // unknown GPU: conservative (Z440 3-GPU class)
inline constexpr double kInkCpuPrefillRefCpuRate = 3.0;
inline constexpr double kInkCpuPrefillLoadBudget = 0.45;
inline constexpr double kInkCpuPrefillGainScale = 4.0;

struct InkCpuHw {
    std::string model;
    int logical_cores = 0;
    int physical_cores = 0;
    bool avx2 = false;
    bool avx512 = false;
    bool fma = false;
    bool f16c = false;
    double bandwidth_gbps = 0.0;       // measured streaming read bandwidth (GB/s)
    uint64_t ram_total_bytes = 0;
    uint64_t ram_available_bytes = 0;

    bool has_simd() const noexcept { return avx2 || avx512; }
    const char* isa_name() const noexcept { return avx512 ? "avx512" : (avx2 ? "avx2" : "scalar"); }
};

struct InkResidency {
    uint64_t model_bytes = 0;              // trunk + routed experts on disk (compressed)
    uint64_t total_expert_bytes = 0;
    uint64_t host_expert_bytes = 0;        // experts whose home is host RAM (not a VRAM slot)
    int host_experts = 0;
    int total_experts = 0;
    uint64_t host_kv_bytes = 0;            // mapped pinned-host global K/V currently allocated
    uint64_t vram_total_bytes = 0;
    uint64_t vram_free_bytes = 0;
    int kv_offload_mode = 0;               // -1 off, 0 auto, 1 on
    int max_ctx = 0;

    bool has_host_experts() const noexcept { return host_experts > 0 || host_expert_bytes > 0; }
    bool has_host_kv() const noexcept { return host_kv_bytes > 0; }
    bool nonresident() const noexcept { return has_host_experts() || has_host_kv(); }
};

struct InkGpuPrefillInfo {
    int gpu_count = 0;
    bool layer_split = false;              // host experts run on stage 0 only, so only its GPU counts
    double compute_gflops = 0.0;           // sum over the GPUs that process host experts: cuda_cores * clock_mhz / 1e6
    double bandwidth_gbps = 0.0;           // sum over the same GPUs (theoretical memory bandwidth)

    double capacity() const noexcept {
        if (compute_gflops <= 0.0 || bandwidth_gbps <= 0.0) return kInkCpuPrefillDefaultGpuCapacity;
        return std::sqrt(compute_gflops * (bandwidth_gbps / 100.0));
    }
};

struct InkCpuPrefillPlan {
    bool eligible = false;
    bool enabled = false;
    std::string reason;
    const char* mode = "off";              // off | host_kv | host_experts
    double host_expert_share = 0.0;        // recommended CPU share of the off-GPU host experts
    double expected_gain_pct = 0.0;
    double gpu_capacity = 0.0;             // effective GPU work capacity (see InkGpuPrefillInfo::capacity)
    double cpu_load_ratio = 0.0;           // share * host_share * gpu_capacity, normalised by CPU rate and load budget
    // capability snapshot (for logs and JSON)
    InkCpuHw cpu;
    InkResidency residency;
    InkGpuPrefillInfo gpu;
    bool residency_ok = false;
    bool cpu_ok = false;
    bool ram_ok = false;
    bool gain_ok = false;
    int min_cores = kInkCpuPrefillMinCores;
    double min_bandwidth_gbps = kInkCpuPrefillMinBandwidthGbps;
    uint64_t min_ram_bytes = kInkCpuPrefillMinRamBytes;
};

inline InkCpuPrefillPlan ink_plan_cpu_prefill(const InkCpuHw& cpu, const InkResidency& res,
                                             const InkGpuPrefillInfo& gpu = {}) {
    InkCpuPrefillPlan p;
    p.cpu = cpu;
    p.residency = res;
    p.gpu = gpu;
    p.gpu_capacity = gpu.capacity();
    p.residency_ok = res.nonresident();
    p.cpu_ok = cpu.has_simd() && cpu.logical_cores >= kInkCpuPrefillMinCores &&
               cpu.bandwidth_gbps >= kInkCpuPrefillMinBandwidthGbps;
    p.ram_ok = cpu.ram_available_bytes >= kInkCpuPrefillMinRamBytes;

    if (!p.residency_ok) {
        p.reason = "all model and KV state resident in VRAM";
        return p;
    }
    if (!p.cpu_ok) {
        p.reason = std::string("CPU does not meet the prefill thresholds (") + cpu.isa_name() +
                   " / " + std::to_string(cpu.logical_cores) + " cores / " +
                   std::to_string(cpu.bandwidth_gbps) + " GB/s; need AVX2 or AVX-512, " +
                   std::to_string(kInkCpuPrefillMinCores) + "+ cores, " +
                   std::to_string(kInkCpuPrefillMinBandwidthGbps) + "+ GB/s)";
        return p;
    }
    if (!p.ram_ok) {
        p.reason = "low available host RAM for CPU prefill staging buffers";
        return p;
    }

    if (res.has_host_experts()) {
        const uint64_t total_e = res.total_expert_bytes > 0 ? res.total_expert_bytes : res.host_expert_bytes;
        const double host_share = (double)res.host_expert_bytes / (double)std::max<uint64_t>(1, total_e);
        // CPU capability score and recommended share of host experts.
        const double rate = (cpu.bandwidth_gbps / 8.0) * std::sqrt((double)std::max(1, cpu.logical_cores) / 16.0);
        p.host_expert_share = std::min(0.30, std::max(0.02, 0.08 * rate));
        // GPU-aware expected gain: weak GPUs (single M2000/M5000, 2xM2000) benefit from CPU help, while fast
        // multi-GPU EP moves enough host experts that a fixed CPU share saturates the CPU lane and slows the
        // prefill. The balance term drops to zero when the CPU share is too large for the available GPU work.
        const double weakness = std::min(4.0, kInkCpuPrefillRefGpuCapacity / std::max(0.25, p.gpu_capacity));
        const double cpu_load = p.host_expert_share * host_share * p.gpu_capacity *
                                kInkCpuPrefillRefCpuRate / std::max(0.1, rate);
        p.cpu_load_ratio = cpu_load / kInkCpuPrefillLoadBudget;
        const double saturation = std::max(0.0, 1.0 - p.cpu_load_ratio);
        p.expected_gain_pct = std::min(8.0, std::max(0.0, kInkCpuPrefillGainScale * host_share * rate * weakness * saturation));
        p.mode = "host_experts";
        p.gain_ok = res.host_expert_bytes >= kInkCpuPrefillMinHostExpertBytes &&
                    host_share >= kInkCpuPrefillMinHostExpertShare &&
                    p.expected_gain_pct >= kInkCpuPrefillMinExpectedGainPct;
        if (!p.gain_ok) {
            p.reason = "host expert work is below the expected-gain gate";
            return p;
        }
        p.eligible = true;
        p.enabled = true;
        p.reason = "host-resident experts + capable CPU";
        return p;
    }

    // Host-resident KV alone has no CPU prefill work: the engine's CPU lane handles host-resident experts only.
    p.eligible = false;
    p.enabled = false;
    p.gain_ok = false;
    p.host_expert_share = 0.0;
    p.expected_gain_pct = 0.0;
    p.mode = "host_kv";
    p.reason = "host-resident KV only; CPU expert prefill does not apply";
    return p;
}

}  // namespace strata::core
