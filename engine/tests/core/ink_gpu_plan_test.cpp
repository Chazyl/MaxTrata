// engine/tests/core/ink_gpu_plan_test.cpp
// Local unit tests for hardware descriptors, mode selection and lane placement.
#include "strata/core/ink_gpu_plan.hpp"

#include <cassert>
#include <cstdio>
#include <vector>

using namespace strata::core;

static InkGpuHw gpu(int idx, int cc, int sm, int mhz, int bw, double vram_gb) {
    InkGpuHw g;
    g.index = idx;
    g.cc = cc;
    g.sm_count = sm;
    g.cores_per_sm = ink_gpu_cores_per_sm(cc);
    g.cuda_cores = sm * g.cores_per_sm;
    g.clock_khz = mhz * 1000;
    g.bandwidth_gbps = bw;
    g.total_vram = (uint64_t)(vram_gb * (1ull << 30));
    g.free_vram = g.total_vram;
    return g;
}

static InkGpuHw m5000(int idx = 0) {
    // GM204: 16 SMs x 128 cores, ~1126 MHz, 256-bit GDDR5 (~211 GB/s), 8 GiB
    return gpu(idx, 52, 16, 1126, 211.0, 8.0);
}

static InkGpuHw m2000(int idx = 0) {
    // GM206: 6 SMs x 128 cores, ~1228 MHz, 128-bit GDDR5 (~106 GB/s), 4 GiB
    return gpu(idx, 52, 6, 1228, 106.0, 4.0);
}

static void set_p2p(InkGpuHw* h, int n, bool on) {
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < n; ++j) h[i].p2p[i][j] = on && i != j;
}

static std::vector<uint64_t> bodies(int layers, int experts, uint64_t bytes) {
    return std::vector<uint64_t>((size_t)layers * experts, bytes);
}

int main() {
    // 1x M5000 -> single
    {
        InkGpuHw h[1] = {m5000()};
        auto p = ink_choose_gpu_plan(h, 1, true, true, false, false);
        assert(p.mode == InkGpuMode::Single);
        assert(p.n_gpus == 1 && p.n_peers == 0);
    }
    // 2x M5000 -> EP, symmetric weights
    {
        InkGpuHw h[2] = {m5000(0), m5000(1)};
        set_p2p(h, 2, true);
        auto p = ink_choose_gpu_plan(h, 2, true, true, false, false);
        assert(p.mode == InkGpuMode::ExpertParallel);
        assert(p.n_peers == 1);
        assert(p.weights[0] == 1.0 && p.weights[1] == 1.0);
    }
    // 2x M2000 -> EP, weights 1,1
    {
        InkGpuHw h[2] = {m2000(0), m2000(1)};
        set_p2p(h, 2, false);
        auto p = ink_choose_gpu_plan(h, 2, true, true, false, false);
        assert(p.mode == InkGpuMode::ExpertParallel);
        assert(p.weights[0] == 1.0 && p.weights[1] == 1.0);
        assert(!p.p2p_any);   // pinned-host EP transport is still selected
    }
    // M5000 main + M2000 peer -> derived cost weight ~2.4 (rank-based, no device names)
    {
        InkGpuHw h[2] = {m5000(0), m2000(1)};
        set_p2p(h, 2, false);
        auto p = ink_choose_gpu_plan(h, 2, true, true, false, false);
        assert(p.mode == InkGpuMode::ExpertParallel);
        assert(p.weights[0] == 1.0);
        assert(p.weights[1] == 2.4);
    }
    // 3 mixed M5000 + 2x M2000 -> EP, placement fills all VRAM and balances per layer
    {
        InkGpuHw h[3] = {m5000(0), m2000(1), m2000(2)};
        set_p2p(h, 3, false);
        auto p = ink_choose_gpu_plan(h, 3, true, true, false, false);
        assert(p.mode == InkGpuMode::ExpertParallel);
        assert(p.n_peers == 2);
        assert(p.weights[0] == 1.0 && p.weights[1] == 2.4 && p.weights[2] == 2.4);
        const int L = 24, E = 128;
        std::vector<uint64_t> eb = bodies(L, E, 2000000);
        uint64_t caps[3] = {5000ull << 20, (2700ull << 20), (2700ull << 20)};
        double w[3] = {p.weights[0], p.weights[1], p.weights[2]};
        std::vector<uint16_t> order;
        auto r = ink_place_expert_lanes(eb, L, E, order, 3, caps, w);
        assert(r.all_fit && r.host_count == 0);
        assert(r.count[0] + r.count[1] + r.count[2] == L * E);
        assert(r.used[0] + r.used[1] + r.used[2] == (uint64_t)L * E * 2000000);
        assert(r.count[0] > r.count[1]);   // faster M5000 takes more experts per unit time
        for (int il = 0; il < L; ++il) {
            int c[3] = {0, 0, 0};
            for (int r_e = 0; r_e < E; ++r_e) {
                const int l = r.lane[(size_t)(il * E + r_e)];
                assert(l >= 0 && l < 3);
                ++c[l];
            }
            assert(c[0] + c[1] + c[2] == E);
            assert(c[0] > 0 && c[1] > 0 && c[2] > 0);   // per-layer balancing
            assert(c[1] + 1 >= c[2] && c[2] + 1 >= c[1]);  // equal peers stay balanced each layer
        }
    }
    // 4x M5000 -> EP with 3 peers, weights all 1
    {
        InkGpuHw h[4] = {m5000(0), m5000(1), m5000(2), m5000(3)};
        set_p2p(h, 4, true);
        auto p = ink_choose_gpu_plan(h, 4, true, true, false, false);
        assert(p.mode == InkGpuMode::ExpertParallel);
        assert(p.n_gpus == 4 && p.n_peers == 3);
        for (int i = 0; i < 4; ++i) assert(p.weights[i] == 1.0);
        const int L = 24, E = 128;
        std::vector<uint64_t> eb = bodies(L, E, 2000000);
        uint64_t caps[4] = {5000ull << 20, (2600ull << 20), (2600ull << 20), (2600ull << 20)};
        double w[4] = {1, 1, 1, 1};
        std::vector<uint16_t> order;
        auto r = ink_place_expert_lanes(eb, L, E, order, 4, caps, w);
        assert(r.all_fit && r.host_count == 0);
        int sum = 0; uint64_t used = 0;
        for (int l = 0; l < 4; ++l) { sum += r.count[l]; used += r.used[l]; assert(r.used[l] <= caps[l]); }
        assert(sum == L * E);
        assert(used == (uint64_t)L * E * 2000000);
    }
    // Unequal VRAM with equal compute: small card cap limits its share
    {
        InkGpuHw h[2] = {m5000(0), m5000(1)};
        h[1].total_vram = 2ull << 30;
        h[1].free_vram = h[1].total_vram;
        auto p = ink_choose_gpu_plan(h, 2, true, true, false, false);
        assert(p.mode == InkGpuMode::ExpertParallel && p.weights[1] == 1.0);
        const int L = 24, E = 128;
        std::vector<uint64_t> eb = bodies(L, E, 2000000);
        uint64_t caps[2] = {6000ull << 20, 1000ull << 20};
        double w[2] = {1, 1};
        std::vector<uint16_t> order;
        auto r = ink_place_expert_lanes(eb, L, E, order, 2, caps, w);
        assert(r.all_fit);
        assert(r.used[1] <= caps[1]);
        assert(r.used[0] > r.used[1]);
        assert(r.count[0] + r.count[1] == L * E);
    }
    // 2x P4000 (sm_61) -> EP; mixed P4000 (sm_61) + M5000 (sm_52) -> EP from one dual-arch source
    {
        InkGpuHw h[2] = {gpu(0, 61, 14, 1480, 243.33, 8.0), gpu(1, 61, 14, 1480, 243.33, 8.0)};
        set_p2p(h, 2, false);
        auto p = ink_choose_gpu_plan(h, 2, true, true, false, false);
        assert(p.mode == InkGpuMode::ExpertParallel && p.same_cc);
        assert(p.weights[0] == 1.0 && p.weights[1] == 1.0);
        InkGpuHw mixed[2] = {h[0], m5000(1)};
        set_p2p(mixed, 2, false);
        auto mm = ink_choose_gpu_plan(mixed, 2, true, true, false, false);
        assert(mm.mode == InkGpuMode::ExpertParallel && !mm.same_cc);
        assert(mm.n_peers == 1 && !mm.p2p_any);   // pinned-host per pair when P2P=0
        assert(mm.weights[0] == 1.0 && mm.weights[1] == 1.2);
        // The mixed plan still falls back to layer-split when VRAM does not fit or the user forces it.
        auto nofit = ink_choose_gpu_plan(mixed, 2, false, true, false, false);
        assert(nofit.mode == InkGpuMode::LayerSplit);
        auto forced_ls = ink_choose_gpu_plan(mixed, 2, true, true, false, true);
        assert(forced_ls.mode == InkGpuMode::LayerSplit);
        // A 3-card mixed set (sm_61 + 2x sm_52) also uses EP with per-lane weights.
        InkGpuHw h3[3] = {h[0], m5000(1), m2000(2)};
        set_p2p(h3, 3, false);
        auto m3 = ink_choose_gpu_plan(h3, 3, true, true, false, false);
        assert(m3.mode == InkGpuMode::ExpertParallel && !m3.same_cc && m3.n_peers == 2);
        assert(m3.weights[0] == 1.0 && m3.weights[1] == 1.2 && m3.weights[2] == 2.8);
    }
    // sm_50 is Maxwell but not the validated sm_52 kernel build: Python and C++ both fall back to layer split.
    {
        InkGpuHw h[2] = {gpu(0, 50, 12, 1000, 180.0, 8.0), gpu(1, 50, 12, 1000, 180.0, 8.0)};
        auto old = ink_choose_gpu_plan(h, 2, true, true, false, false);
        assert(old.mode == InkGpuMode::LayerSplit);
    }
    // Not enough total VRAM -> layer split; forced EP keeps host fallback; mixed CC -> layer split
    {
        InkGpuHw h[2] = {m5000(0), m2000(1)};
        auto nofit = ink_choose_gpu_plan(h, 2, false, true, false, false);
        assert(nofit.mode == InkGpuMode::LayerSplit);
        auto forced = ink_choose_gpu_plan(h, 2, false, true, true, false);
        assert(forced.mode == InkGpuMode::ExpertParallel && forced.host_fallback);
        auto forced_ls = ink_choose_gpu_plan(h, 2, true, true, false, true);
        assert(forced_ls.mode == InkGpuMode::LayerSplit);
        InkGpuHw mixed[2] = {m5000(0), gpu(1, 86, 24, 1500, 300.0, 8.0)};
        auto mm = ink_choose_gpu_plan(mixed, 2, true, true, false, false);
        assert(mm.mode == InkGpuMode::LayerSplit && !mm.same_cc);
        // Placement with half the bytes fitting in host overflow
        const int L = 24, E = 128;
        std::vector<uint64_t> eb = bodies(L, E, 2000000);
        uint64_t caps[2] = {1000ull << 20, 1000ull << 20};
        double w[2] = {1, 2.4};
        std::vector<uint16_t> order;
        auto r = ink_place_expert_lanes(eb, L, E, order, 2, caps, w);
        assert(r.host_count > 0 && r.used[0] <= caps[0] && r.used[1] <= caps[1]);
        assert(r.count[0] + r.count[1] + r.host_count == L * E);
    }
    std::printf("[ink_gpu_plan_test] PASS\n");
    return 0;
}
