// engine/tests/core/ink_cpu_plan_test.cpp
// Local unit tests for the pure residency/CPU-capability prefill planner.
#include "strata/core/ink_cpu_plan.hpp"

#include <cassert>
#include <cmath>
#include <cstdio>

using namespace strata::core;

static InkCpuHw z440() {
    InkCpuHw h;
    h.model = "Xeon E5-2673 v4";
    h.logical_cores = 40;
    h.physical_cores = 20;
    h.avx2 = true;
    h.fma = true;
    h.f16c = true;
    h.bandwidth_gbps = 15.5;
    h.ram_total_bytes = 22ull << 30;
    h.ram_available_bytes = 14ull << 30;
    return h;
}

static InkResidency host_experts() {
    InkResidency r;
    r.total_experts = 3072;
    r.host_experts = 1407;
    r.host_expert_bytes = (uint64_t)(3.51 * (double)(1ull << 30));
    r.total_expert_bytes = (uint64_t)(8.01 * (double)(1ull << 30));
    return r;
}

int main() {
    {
        InkResidency r = host_experts();
        InkCpuPrefillPlan p = ink_plan_cpu_prefill(z440(), r);
        assert(p.residency_ok && p.cpu_ok && p.ram_ok);
        assert(!p.gain_ok && !p.enabled);
        assert(std::string(p.mode) == "host_experts");
        assert(p.expected_gain_pct < kInkCpuPrefillMinExpectedGainPct);
        assert(std::fabs(p.host_expert_share - 0.245) < 0.002);
    }
    {
        InkCpuHw c = z440();
        c.logical_cores = 64;
        c.physical_cores = 64;
        c.avx512 = true;
        c.bandwidth_gbps = 60.0;
        c.ram_available_bytes = 64ull << 30;
        InkCpuPrefillPlan p = ink_plan_cpu_prefill(c, host_experts());
        assert(p.eligible && p.enabled && p.gain_ok);
        assert(std::string(p.mode) == "host_experts");
        assert(p.expected_gain_pct >= kInkCpuPrefillMinExpectedGainPct);
        assert(std::fabs(p.host_expert_share - 0.30) < 1e-9);
    }
    {
        InkResidency r;
        r.total_experts = 3072;
        r.total_expert_bytes = 8ull << 30;
        InkCpuPrefillPlan p = ink_plan_cpu_prefill(z440(), r);
        assert(!p.residency_ok && !p.eligible && !p.enabled);
        assert(std::string(p.mode) == "off");
    }
    {
        InkCpuHw c = z440();
        c.avx2 = false;
        c.logical_cores = 2;
        c.bandwidth_gbps = 2.0;
        InkCpuPrefillPlan p = ink_plan_cpu_prefill(c, host_experts());
        assert(!p.cpu_ok && !p.enabled);
    }
    {
        InkCpuHw c = z440();
        c.ram_available_bytes = 256ull << 20;
        InkCpuPrefillPlan p = ink_plan_cpu_prefill(c, host_experts());
        assert(!p.ram_ok && !p.enabled);
    }
    {
        InkResidency r;
        r.host_kv_bytes = 512ull << 20;
        InkCpuPrefillPlan p = ink_plan_cpu_prefill(z440(), r);
        assert(!p.eligible && !p.enabled);
        assert(std::string(p.mode) == "host_kv");
        assert(p.reason.find("CPU expert prefill does not apply") != std::string::npos);
    }
    {
        // GPU-aware gain: 3-GPU host experts stay off, single M5000/M2000 and 2xM2000 host spill enable.
        InkGpuPrefillInfo g3;
        g3.gpu_count = 3;
        g3.compute_gflops = 2.125824 + 2.0 * 0.8928;
        g3.bandwidth_gbps = 211.52 + 2.0 * 105.7;
        InkCpuPrefillPlan p3 = ink_plan_cpu_prefill(z440(), host_experts(), g3);
        assert(p3.residency_ok && p3.cpu_ok && p3.ram_ok && !p3.gain_ok && !p3.enabled);
        assert(p3.gpu_capacity > 4.0 && p3.expected_gain_pct < kInkCpuPrefillMinExpectedGainPct);

        InkGpuPrefillInfo g5;
        g5.gpu_count = 1;
        g5.compute_gflops = 2.125824;
        g5.bandwidth_gbps = 211.52;
        InkCpuPrefillPlan p5 = ink_plan_cpu_prefill(z440(), host_experts(), g5);
        assert(p5.eligible && p5.enabled && p5.gain_ok);
        assert(p5.expected_gain_pct >= kInkCpuPrefillMinExpectedGainPct);

        InkGpuPrefillInfo g2;
        g2.gpu_count = 1;
        g2.compute_gflops = 0.8928;
        g2.bandwidth_gbps = 105.7;
        InkCpuPrefillPlan p2 = ink_plan_cpu_prefill(z440(), host_experts(), g2);
        assert(p2.eligible && p2.enabled);

        InkGpuPrefillInfo gls = g2;
        gls.layer_split = true;
        InkCpuPrefillPlan pls = ink_plan_cpu_prefill(z440(), host_experts(), gls);
        assert(pls.eligible && pls.enabled);

        // Single fast P4000 (14 SMs, 1480 MHz, 243 GB/s): the expected gain stays below the gate
        // (measured prefill 162 ppts on vs 183 off at 1024, decode neutral).
        InkGpuPrefillInfo gp4;
        gp4.gpu_count = 1;
        gp4.compute_gflops = 1.792 * 1.480;
        gp4.bandwidth_gbps = 243.33;
        InkCpuPrefillPlan pp4 = ink_plan_cpu_prefill(z440(), host_experts(), gp4);
        assert(pp4.residency_ok && pp4.cpu_ok && pp4.ram_ok && !pp4.gain_ok && !pp4.enabled);
        assert(pp4.expected_gain_pct < kInkCpuPrefillMinExpectedGainPct);
        InkGpuPrefillInfo gep;
        gep.gpu_count = 2;
        gep.compute_gflops = 2.0 * 0.8928;
        gep.bandwidth_gbps = 2.0 * 105.7;
        InkCpuPrefillPlan pep = ink_plan_cpu_prefill(z440(), host_experts(), gep);
        assert(pep.eligible && pep.enabled);

        // Same single M5000 with most experts in host RAM: CPU share saturates, so auto stays off.
        InkResidency heavy = host_experts();
        heavy.host_expert_bytes = (uint64_t)(6.51 * (double)(1ull << 30));
        InkCpuPrefillPlan pheavy = ink_plan_cpu_prefill(z440(), heavy, g5);
        assert(!pheavy.enabled && pheavy.expected_gain_pct < kInkCpuPrefillMinExpectedGainPct);
    }
    std::printf("[ink_cpu_plan_test] PASS\n");
    return 0;
}
