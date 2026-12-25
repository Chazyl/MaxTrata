// engine/include/strata/core/ink_gpu_plan.hpp
// Hardware descriptor and expert-parallel lane planner shared by the CUDA backend and unit tests.
// MIT License - Copyright (c) 2026 Strata contributors
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numeric>
#include <vector>

namespace strata::core {

constexpr int kInkGpuPlanMax = 4;

struct InkGpuHw {
    int index = -1;
    int cc = 0;                 // major * 10 + minor
    int sm_count = 0;
    int clock_khz = 0;
    int cores_per_sm = 0;
    int cuda_cores = 0;
    double bandwidth_gbps = 0.0;
    uint64_t total_vram = 0;
    uint64_t free_vram = 0;
    bool p2p[kInkGpuPlanMax][kInkGpuPlanMax] = {};
    bool p2p_measured[kInkGpuPlanMax][kInkGpuPlanMax] = {};

    double compute_score() const {
        const double cores = (cuda_cores > 0) ? (double)cuda_cores : (double)sm_count * (double)cores_per_sm;
        if (cores <= 0.0 || clock_khz <= 0) return 0.0;
        return cores * (double)clock_khz / 1.0e6;
    }
};

// Cores per SM by compute capability. Extend this table when a new architecture is ported.
inline int ink_gpu_cores_per_sm(int cc) {
    switch (cc) {
        case 50: case 52: return 128;   // Maxwell GM107/204
        case 60: return 64;             // Pascal GP100
        case 61: case 62: return 128;   // Pascal GP10x (sm_61 plugs in here later)
        case 70: return 64;             // Volta GV100
        case 72: return 64;             // Volta GV11x
        case 75: return 64;             // Turing TU10x
        case 80: return 64;             // Ampere GA100
        case 86: case 87: case 89: return 128;  // Ampere GA10x / Ada AD10x
        case 90: return 128;            // Hopper GH100
        case 120: case 121: return 128; // Blackwell GB20x
        default: return 128;
    }
}

// Architectures whose EP kernels are compiled and validated in this build.
// Both sm_52 and sm_61 share the dual-arch Maxwell/Pascal kernels: one kernel source is compiled for
// both arches and selects DP4A vs vmad per device, so mixed sm_52 + sm_61 can run one EP plan.
inline bool ink_gpu_ep_arch_supported(int cc) {
    return cc == 52 || cc == 61;
}

// Per-lane cost weight: expected time per expert byte relative to lane 0.
// A lane is limited by compute (CUDA cores x clock) and memory bandwidth; the slower relative
// resource sets its cost. Faster lanes get a weight below 1. Rounded to 0.1 so clock jitter
// does not churn placements.
inline void ink_gpu_lane_weights(const InkGpuHw* hw, int n, double* out) {
    if (n <= 0) return;
    const double c0 = hw[0].compute_score();
    const double b0 = hw[0].bandwidth_gbps;
    for (int i = 0; i < n; ++i) {
        const double c = hw[i].compute_score();
        const double b = hw[i].bandwidth_gbps;
        double w = 0.0;
        if (c0 > 0.0 && c > 0.0) w = std::max(w, c0 / c);
        if (b0 > 0.0 && b > 0.0) w = std::max(w, b0 / b);
        if (w <= 0.0) w = 1.0;
        w = std::round(w * 10.0) / 10.0;
        w = std::max(0.1, std::min(10.0, w));
        out[i] = w;
    }
    out[0] = 1.0;
}

enum class InkGpuMode { Single, ExpertParallel, LayerSplit };

struct InkGpuPlan {
    InkGpuMode mode = InkGpuMode::Single;
    int n_gpus = 1;
    int n_peers = 0;
    double weights[kInkGpuPlanMax] = {1.0, 1.0, 1.0, 1.0};
    bool same_cc = true;
    bool p2p_any = false;
    bool fits_vram = true;
    bool host_fallback = false;
    const char* reason = "";
};

inline InkGpuPlan ink_choose_gpu_plan(const InkGpuHw* hw, int n, bool fits_vram,
                                      bool allow_ep, bool force_ep, bool force_ls) {
    InkGpuPlan p;
    p.n_gpus = std::max(1, std::min(n, kInkGpuPlanMax));
    if (p.n_gpus <= 1) {
        p.mode = InkGpuMode::Single;
        p.reason = "single GPU";
        return p;
    }
    ink_gpu_lane_weights(hw, p.n_gpus, p.weights);
    bool same_cc = true;
    bool ep_arch_ok = true;
    for (int i = 0; i < p.n_gpus; ++i) {
        if (hw[i].cc != hw[0].cc) same_cc = false;
        if (!ink_gpu_ep_arch_supported(hw[i].cc)) ep_arch_ok = false;
    }
    p.same_cc = same_cc;
    p.p2p_any = false;
    for (int i = 0; i < p.n_gpus; ++i)
        for (int j = 0; j < p.n_gpus; ++j)
            if (i != j) p.p2p_any = p.p2p_any || hw[i].p2p[i][j] || hw[j].p2p[j][i];
    p.fits_vram = fits_vram;
    if (force_ls) {
        p.mode = InkGpuMode::LayerSplit;
        p.reason = "forced layer split";
        return p;
    }
    // Every selected GPU must be an EP-capable architecture; sm_52 and sm_61 share one kernel
    // source, so mixed compute capabilities inside that family are valid for EP.
    const bool ep_ok = allow_ep && ep_arch_ok;
    if (force_ep && ep_ok) {
        p.mode = InkGpuMode::ExpertParallel;
        p.n_peers = p.n_gpus - 1;
        p.host_fallback = !fits_vram;
        p.reason = fits_vram ? "forced expert parallel" : "forced expert parallel with host fallback";
        return p;
    }
    if (ep_ok && fits_vram) {
        p.mode = InkGpuMode::ExpertParallel;
        p.n_peers = p.n_gpus - 1;
        p.reason = same_cc ? "experts, dense and KV fit combined VRAM"
                           : "mixed EP-capable architectures; experts, dense and KV fit combined VRAM";
        return p;
    }
    p.mode = InkGpuMode::LayerSplit;
    p.reason = (!ep_arch_ok && !same_cc) ? "mixed compute capability" : (!ep_arch_ok ? "expert parallel not compiled for this architecture" :
                                                       (!fits_vram ? "experts do not fit combined VRAM" : "expert parallel disabled"));
    return p;
}

struct InkLanePlacement {
    std::vector<int> lane;          // index into eff_bytes: 0 main, 1..n_lanes-1 peer lane, -1 host
    std::vector<uint64_t> used;
    std::vector<int> count;
    uint64_t host_bytes = 0;
    int host_count = 0;
    bool all_fit = false;
};

inline uint64_t ink_align64(uint64_t b) { return (b + 63ull) & ~63ull; }

// Assign each expert to a lane (or host) using lane byte capacities and per-lane time weights.
// Per-layer balancing: the main lane fills a proportional byte budget in each layer, then remaining
// experts of that layer go to the peer lane with the smallest projected lane time that still fits.
inline InkLanePlacement ink_place_expert_lanes(
    const std::vector<uint64_t>& eff_bytes,
    int n_layers, int n_experts,
    const std::vector<uint16_t>& order,
    int n_lanes,
    const uint64_t* caps_in,
    const double* weights_in) {
    InkLanePlacement out;
    const int n_total = (int)eff_bytes.size();
    out.lane.assign((size_t)n_total, -1);
    out.used.assign((size_t)std::max(0, n_lanes), 0);
    out.count.assign((size_t)std::max(0, n_lanes), 0);
    if (n_total <= 0 || n_lanes <= 0) return out;

    const double kInfCap = 1.0e18;
    double caps[kInkGpuPlanMax] = {};
    double w[kInkGpuPlanMax] = {};
    for (int l = 0; l < n_lanes; ++l) {
        const uint64_t c = caps_in[l];
        caps[l] = (c > (uint64_t)std::numeric_limits<int64_t>::max()) ? kInfCap : (double)c;
        w[l] = (weights_in[l] > 0.0 && std::isfinite(weights_in[l])) ? weights_in[l] : 1.0;
    }

    uint64_t total = 0;
    double total_d = 0.0;
    for (uint64_t b : eff_bytes) { total += b; total_d += (double)b; }
    double cap_sum = 0.0;
    for (int l = 0; l < n_lanes; ++l) cap_sum += caps[l];
    const bool all_fit_sum = total_d <= cap_sum + 1e-6;

    auto greedy = [&]() {
        out.lane.assign((size_t)n_total, -1);
        std::fill(out.used.begin(), out.used.end(), 0);
        std::fill(out.count.begin(), out.count.end(), 0);
        out.host_bytes = 0;
        out.host_count = 0;
        std::vector<int> seq;
        seq.reserve((size_t)n_total);
        if ((int)order.size() == n_total) {
            for (uint16_t d : order) if ((int)d < n_total) seq.push_back((int)d);
        }
        if ((int)seq.size() != n_total) {
            seq.clear();
            for (int di = 0; di < n_total; ++di) seq.push_back(di);
        }
        for (int di : seq) {
            const uint64_t eb = eff_bytes[(size_t)di];
            int best = -1;
            double best_t = 0.0;
            for (int l = 0; l < n_lanes; ++l) {
                if ((double)out.used[(size_t)l] + (double)eb > caps[l] + 1e-6) continue;
                const double nt = ((double)out.used[(size_t)l] + (double)eb) * w[l];
                if (best < 0 || nt < best_t - 1e-9) { best = l; best_t = nt; }
            }
            if (best >= 0) {
                out.lane[(size_t)di] = best;
                out.used[(size_t)best] += eb;
                ++out.count[(size_t)best];
            } else {
                out.host_bytes += ink_align64(eb);
                ++out.host_count;
            }
        }
        out.all_fit = (out.host_count == 0);
    };

    if (!all_fit_sum) { greedy(); return out; }

    double target[kInkGpuPlanMax] = {};
    bool fixed[kInkGpuPlanMax] = {};
    double fixed_b = 0.0;
    for (int iter = 0; iter < n_lanes; ++iter) {
        double inv_free = 0.0;
        for (int l = 0; l < n_lanes; ++l) if (!fixed[l]) inv_free += 1.0 / w[l];
        if (inv_free <= 0.0) break;
        double srem = total_d - fixed_b;
        if (srem < 0.0) srem = 0.0;
        const double T = srem / inv_free;
        bool any = false;
        for (int l = 0; l < n_lanes; ++l) if (!fixed[l]) {
            const double ub = T / w[l];
            if (ub > caps[l]) { target[l] = caps[l]; fixed_b += caps[l]; fixed[l] = true; any = true; }
        }
        if (!any) {
            for (int l = 0; l < n_lanes; ++l) if (!fixed[l]) target[l] = T / w[l];
            break;
        }
    }

    std::vector<int> ld, left;
    ld.reserve((size_t)std::max(0, n_experts));
    left.reserve((size_t)std::max(0, n_experts));
    double remaining_target[kInkGpuPlanMax] = {};
    for (int l = 0; l < n_lanes; ++l) remaining_target[l] = target[l];
    double remaining_total = total_d;
    const int layers = std::max(0, n_layers);
    const int E = std::max(1, n_experts);
    for (int il = 0; il < layers; ++il) {
        const int base = il * E;
        if (base >= n_total) break;
        const int end = std::min(n_total, base + E);
        double layer_eb = 0.0;
        for (int di = base; di < end; ++di) layer_eb += (double)eff_bytes[(size_t)di];
        if (layer_eb <= 0.0) continue;
        double lb[kInkGpuPlanMax] = {};
        for (int l = 0; l < n_lanes; ++l) {
            lb[l] = (il == layers - 1 || remaining_total <= 0.0)
                ? remaining_target[l]
                : remaining_target[l] * layer_eb / remaining_total;
        }
        double layer_used[kInkGpuPlanMax] = {};
        ld.clear();
        for (int di = base; di < end; ++di) ld.push_back(di);
        std::sort(ld.begin(), ld.end(), [&](int a, int b) {
            if (eff_bytes[(size_t)a] != eff_bytes[(size_t)b]) return eff_bytes[(size_t)a] < eff_bytes[(size_t)b];
            return a < b;
        });
        left.clear();
        for (int di : ld) {
            const uint64_t eb = eff_bytes[(size_t)di];
            if ((double)out.used[0] + (double)eb <= caps[0] + 1e-6 &&
                layer_used[0] + (double)eb <= lb[0] + 0.5) {
                out.lane[(size_t)di] = 0;
                out.used[0] += eb; ++out.count[0];
                layer_used[0] += (double)eb;
            } else {
                left.push_back(di);
            }
        }
        std::sort(left.begin(), left.end(), [&](int a, int b) {
            if (eff_bytes[(size_t)a] != eff_bytes[(size_t)b]) return eff_bytes[(size_t)a] > eff_bytes[(size_t)b];
            return a < b;
        });
        for (int di : left) {
            const uint64_t eb = eff_bytes[(size_t)di];
            int pick = -1;
            double best_t = 0.0;
            for (int l = 1; l < n_lanes; ++l) {
                if ((double)out.used[(size_t)l] + (double)eb > caps[l] + 1e-6) continue;
                const double nt = ((double)out.used[(size_t)l] + (double)eb) * w[l];
                if (pick < 0 || nt < best_t - 1e-9) { pick = l; best_t = nt; }
            }
            if (pick < 0) {
                if ((double)out.used[0] + (double)eb <= caps[0] + 1e-6) pick = 0;
            }
            if (pick >= 0) {
                out.lane[(size_t)di] = pick;
                out.used[(size_t)pick] += eb;
                ++out.count[(size_t)pick];
                layer_used[pick] += (double)eb;
            } else {
                out.host_bytes += ink_align64(eb);
                ++out.host_count;
            }
        }
        for (int l = 0; l < n_lanes; ++l) {
            remaining_target[l] -= layer_used[l];
            if (remaining_target[l] < 0.0) remaining_target[l] = 0.0;
        }
        remaining_total -= layer_eb;
        if (remaining_total < 0.0) remaining_total = 0.0;
    }
    out.all_fit = (out.host_count == 0);
    if (out.host_count > 0) { greedy(); }
    return out;
}

}  // namespace strata::core
