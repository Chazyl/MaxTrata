"""Hardware descriptor and multi-GPU planner tests (simulated GPU sets, no GPU needed)."""

from __future__ import annotations

import unittest

from strata_control import gpu_plan


def card(name="M5000", cc=52, vram=8.0, sms=16, mhz=1038.0, bw=211.5, index=0, p2p=None):
    g = {
        "index": index, "name": name, "vendor": "nvidia", "compute_cap": cc,
        "total_vram_bytes": int(vram * (1 << 30)), "free_vram_bytes": int(vram * (1 << 30)),
        "sm_count": sms, "clock_mhz": mhz, "bandwidth_gbps": bw,
    }
    if p2p is not None:
        g["p2p"] = p2p
    return g


def m5000(index=0, vram=8.0):
    return card("M5000", 52, vram, 16, 1038.0, 211.5, index)


def m2000(index=0, vram=4.0):
    return card("M2000", 52, vram, 6, 1162.5, 105.7, index)


class DescriptorTests(unittest.TestCase):
    def test_descriptor_and_weights(self):
        a = gpu_plan.descriptor(m5000(0), 0)
        b = gpu_plan.descriptor(m2000(1), 1)
        self.assertEqual(a["cc"], 52)
        self.assertEqual(a["cuda_cores"], 16 * 128)
        self.assertAlmostEqual(a["bandwidth_gbps"], 211.5, places=1)
        self.assertEqual(b["cuda_cores"], 6 * 128)
        w = gpu_plan.lane_weights([a, b])
        self.assertEqual(w, [1.0, 2.4])
        self.assertEqual(gpu_plan.lane_weights([a, gpu_plan.descriptor(m5000(1), 1)]), [1.0, 1.0])
        # arch parsing variants used by the product/tune wiring
        self.assertEqual(gpu_plan.arch_number({"arch": "sm_52"}), 52)
        self.assertEqual(gpu_plan.arch_number({"compute_cap": "6.1"}), 61)
        self.assertIsNone(gpu_plan.arch_number({}))


class PlanModeTests(unittest.TestCase):
    def test_single_gpu(self):
        p = gpu_plan.plan_gpus([m5000()])
        self.assertEqual(p["mode"], "single")
        self.assertEqual(p["flags"], [])
        self.assertEqual(p["n_gpus"], 1)
        self.assertEqual(p["prefill_gpu"]["gpu_count"], 1)
        self.assertAlmostEqual(p["prefill_gpu"]["capacity"], 2.12, places=2)
        forced_single = gpu_plan.plan_gpus([m5000(0), m2000(1), m2000(2)], force="single")
        self.assertEqual(forced_single["prefill_gpu"]["gpu_count"], 1)
        self.assertAlmostEqual(forced_single["prefill_gpu"]["capacity"], 2.12, places=2)

    def test_two_m5000_symmetric_ep(self):
        cards = [m5000(0), m5000(1)]
        p = gpu_plan.plan_gpus(cards, model_gb=6.0, dense_gb=1.8, kv_gb=0.2)
        self.assertEqual(p["mode"], "ep")
        self.assertEqual(p["n_gpus"], 2)
        self.assertEqual(p["n_peers"], 1)
        self.assertEqual(p["weights"], [1.0, 1.0])
        self.assertEqual(p["flags"], ["--gpus", "2"])
        self.assertEqual([x["transport"] for x in p["placements"]], ["main", "pinned-host"])

    def test_two_m2000_ep_when_fits_and_layer_split_fallback(self):
        cards = [m2000(0), m2000(1)]
        fits = gpu_plan.plan_gpus(cards, model_gb=5.0, dense_gb=1.0, kv_gb=0.2)
        self.assertEqual(fits["mode"], "ep")
        self.assertEqual(fits["weights"], [1.0, 1.0])
        nofit = gpu_plan.plan_gpus(cards, model_gb=8.0, dense_gb=1.8, kv_gb=0.2)
        self.assertEqual(nofit["mode"], "layer_split")
        self.assertEqual(nofit["flags"], ["--gpus", "2", "--layer-split", "auto"])
        self.assertEqual(nofit["reason"], "experts do not fit combined VRAM")
        forced = gpu_plan.plan_gpus(cards, model_gb=8.0, dense_gb=1.8, kv_gb=0.2, force="ep")
        self.assertEqual(forced["mode"], "ep")
        self.assertEqual(forced["fallback"], "host")
        explicit = gpu_plan.plan_gpus(cards, model_gb=8.0, dense_gb=1.8, kv_gb=0.2, explicit_ep_split=0.28)
        self.assertEqual(explicit["mode"], "ep")
        self.assertEqual(explicit["fallback"], "host")
        self.assertEqual(explicit["flags"], ["--gpus", "2", "--ep-split", "0.28"])

    def test_mixed_m5000_m2000_uses_derived_cost(self):
        cards = [m5000(0), m2000(1)]
        p = gpu_plan.plan_gpus(cards, model_gb=6.0, dense_gb=1.8, kv_gb=0.2)
        self.assertEqual(p["mode"], "ep")
        self.assertEqual(p["weights"], [1.0, 2.4])
        # faster card gets more bytes for the same time budget, per layer
        place = gpu_plan.place_experts(24, 128, 0.002, [6.0, 3.0], p["weights"])
        self.assertTrue(place["all_fit"])
        self.assertGreater(place["used_gb"][0], place["used_gb"][1])
        self.assertEqual(place["count"][0] + place["count"][1], 24 * 128)
        self.assertAlmostEqual(sum(place["used_gb"]), 24 * 128 * 0.002)

    def test_reverse_role_m5000_peer_gets_lower_weight(self):
        cards = [m2000(0), m5000(1)]
        p = gpu_plan.plan_gpus(cards, model_gb=5.0, dense_gb=1.8, kv_gb=0.1)
        self.assertEqual(p["mode"], "ep")
        self.assertEqual(p["weights"], [1.0, 0.5])
        place = gpu_plan.place_experts(24, 128, 0.002, [8.0, 8.0], p["weights"])
        self.assertTrue(place["all_fit"])
        self.assertGreater(place["used_gb"][1], place["used_gb"][0])

    def test_three_mixed_per_layer_balance_and_sums(self):
        cards = [m5000(0), m2000(1), m2000(2)]
        p = gpu_plan.plan_gpus(cards, model_gb=7.0, dense_gb=1.8, kv_gb=0.2)
        self.assertEqual(p["mode"], "ep")
        self.assertEqual(p["n_peers"], 2)
        self.assertEqual(p["weights"], [1.0, 2.4, 2.4])
        place = gpu_plan.place_experts(24, 128, 0.002, [5.0, 2.7, 2.7], p["weights"])
        self.assertTrue(place["all_fit"])
        self.assertEqual(sum(place["count"]), 24 * 128)
        self.assertAlmostEqual(sum(place["used_gb"]), 24 * 128 * 0.002)
        for il in range(24):
            row = place["lanes"][il * 128:(il + 1) * 128]
            c = [row.count(0), row.count(1), row.count(2)]
            self.assertEqual(sum(c), 128)
            self.assertGreater(c[0], 0)
            self.assertGreater(c[1], 0)
            self.assertGreater(c[2], 0)
            self.assertLessEqual(abs(c[1] - c[2]), 1)

    def test_four_m5000_ep(self):
        cards = [m5000(i) for i in range(4)]
        p = gpu_plan.plan_gpus(cards, model_gb=10.0, dense_gb=1.8, kv_gb=0.2)
        self.assertEqual(p["mode"], "ep")
        self.assertEqual(p["n_gpus"], 4)
        self.assertEqual(p["n_peers"], 3)
        self.assertEqual(p["weights"], [1.0, 1.0, 1.0, 1.0])
        place = gpu_plan.place_experts(24, 128, 0.002, [5.0, 2.6, 2.6, 2.6], [1.0] * 4)
        self.assertTrue(place["all_fit"])
        self.assertEqual(len(place["used_gb"]), 4)
        self.assertEqual(sum(place["count"]), 24 * 128)

    def test_unequal_vram_respects_capacity(self):
        cards = [m5000(0, 8.0), m5000(1, 2.0)]
        p = gpu_plan.plan_gpus(cards, model_gb=6.0, dense_gb=1.0, kv_gb=0.1)
        self.assertEqual(p["mode"], "ep")
        place = gpu_plan.place_experts(24, 128, 0.002, [6.0, 1.0], p["weights"])
        self.assertTrue(place["all_fit"])
        self.assertLessEqual(place["used_gb"][1], 1.0001)
        self.assertGreater(place["used_gb"][0], place["used_gb"][1])

    def test_p2p_matrix_selects_transport(self):
        cards = [m5000(0), m5000(1)]
        no = gpu_plan.plan_gpus(cards, p2p=[[1, 0], [0, 1]])
        yes = gpu_plan.plan_gpus(cards, p2p=[[1, 1], [1, 1]])
        self.assertEqual(no["mode"], "ep")
        self.assertEqual(no["placements"][1]["transport"], "pinned-host")
        self.assertEqual(yes["placements"][1]["transport"], "p2p")

    def test_mixed_cc_and_unsupported_cc_fallback_layer_split(self):
        mixed = gpu_plan.plan_gpus([m5000(0), card("RTX", 86, 8.0, 24, 1500.0, 300.0, 1)])
        self.assertEqual(mixed["mode"], "layer_split")
        self.assertEqual(mixed["reason"], "mixed compute capability")
        old = gpu_plan.plan_gpus([card("P100", 60, 16.0, 56, 1300.0, 700.0, 0)] * 2)
        self.assertEqual(old["mode"], "layer_split")
        self.assertEqual(old["flags"], ["--gpus", "2", "--layer-split", "auto"])

    def test_sm61_ep_and_mixed_sm52_sm61_ep(self):
        p4000 = lambda i: card("Quadro P4000", 61, 8.0, 14, 1480.0, 243.33, i)
        two = gpu_plan.plan_gpus([p4000(0), p4000(1)], model_gb=6.0, dense_gb=1.0, kv_gb=0.2)
        self.assertEqual(two["mode"], "ep")
        self.assertEqual(two["placements"][1]["transport"], "pinned-host")
        mixed = gpu_plan.plan_gpus([p4000(0), m5000(1)], model_gb=6.0, dense_gb=1.0, kv_gb=0.2)
        self.assertEqual(mixed["mode"], "ep")
        self.assertEqual(mixed["n_peers"], 1)
        self.assertIn("mixed EP-capable", mixed["reason"])
        self.assertEqual(mixed["weights"], [1.0, 1.2])
        self.assertEqual([x["gpu"] for x in mixed["placements"]], [0, 1])
        self.assertEqual([x["transport"] for x in mixed["placements"]], ["main", "pinned-host"])
        # Missing VRAM, explicit layer-split and unsupported EP pairs keep the layer-split fallback.
        nofit = gpu_plan.plan_gpus([p4000(0), m5000(1)], model_gb=20.0, dense_gb=1.0, kv_gb=0.2)
        self.assertEqual(nofit["mode"], "layer_split")
        self.assertEqual(nofit["reason"], "experts do not fit combined VRAM")
        ls = gpu_plan.plan_gpus([p4000(0), m5000(1)], model_gb=6.0, dense_gb=1.0, kv_gb=0.2,
                                explicit_layer_split="auto")
        self.assertEqual(ls["mode"], "layer_split")
        self.assertEqual(ls["flags"], ["--gpus", "2", "--layer-split", "auto"])
        # Reversed device order uses the same dual-arch plan with weights relative to the new primary.
        rev = gpu_plan.plan_gpus([m5000(0), p4000(1)], model_gb=6.0, dense_gb=1.0, kv_gb=0.2)
        self.assertEqual(rev["mode"], "ep")
        self.assertEqual(rev["weights"], [1.0, 0.9])
        self.assertEqual([x["gpu"] for x in rev["placements"]], [0, 1])
        # 3-card mixed set: per-GPU weights.
        m2000 = lambda i: card("M2000", 52, 4.0, 6, 1162.5, 105.7, i)
        mixed3 = gpu_plan.plan_gpus([p4000(0), m5000(1), m2000(2)], model_gb=6.0, dense_gb=1.0, kv_gb=0.2)
        self.assertEqual(mixed3["mode"], "ep")
        self.assertEqual(mixed3["n_peers"], 2)
        self.assertEqual(mixed3["weights"], [1.0, 1.2, 3.0])

    def test_explicit_flags_win(self):
        cards = [m5000(0), m5000(1)]
        ls = gpu_plan.plan_gpus(cards, model_gb=5.0, dense_gb=1.0, kv_gb=0.1,
                                explicit_layer_split="18")
        self.assertEqual(ls["mode"], "layer_split")
        self.assertEqual(ls["flags"], ["--gpus", "2", "--layer-split", "18"])
        self.assertIn("--layer-split 18", ls["preserved_flags"])
        ep = gpu_plan.plan_gpus(cards, model_gb=5.0, dense_gb=1.0, kv_gb=0.1,
                                explicit_ep_split=0.5)
        self.assertEqual(ep["mode"], "ep")
        self.assertEqual(ep["flags"], ["--gpus", "2", "--ep-split", "0.5"])
        self.assertEqual(ep["split"], 0.5)
        g3 = gpu_plan.plan_gpus(cards, explicit_gpus="1,0")
        self.assertEqual(g3["flags"][1], "1,0")
        self.assertIn("--gpus 1,0", g3["preserved_flags"])
        self.assertEqual([x["gpu"] for x in g3["placements"]], [1, 0])
        # explicit_gpus longer than the descriptor list must not raise; missing cards are synthesized
        g_long = gpu_plan.plan_gpus(cards, explicit_gpus="0,1,2")
        self.assertEqual(g_long["n_gpus"], 3)
        self.assertEqual([x["gpu"] for x in g_long["placements"]], [0, 1, 2])
        # reordered explicit_gpus computes weights/p2p relative to its own first card
        rev = [m2000(0), m5000(1)]
        gr = gpu_plan.plan_gpus(rev, explicit_gpus="1,0", p2p=[[1, 1], [1, 1]])
        self.assertEqual(gr["weights"], [1.0, 2.4])
        self.assertEqual([x["gpu"] for x in gr["placements"]], [1, 0])
        # explicit ep-split on mixed CC cannot run EP: layer-split fallback, explicit value preserved
        mm = gpu_plan.plan_gpus([m5000(0), card("RTX", 86, 8.0, 24, 1500.0, 300.0, 1)],
                                explicit_ep_split=0.3)
        self.assertEqual(mm["mode"], "layer_split")
        self.assertIn("--ep-split 0.3", mm["preserved_flags"])

    def test_explain_is_plain_text(self):
        p = gpu_plan.plan_gpus([m5000(0), m2000(1)], p2p=[[1, 1], [1, 1]])
        text = gpu_plan.explain(p)
        self.assertIn("expert-parallel on 2 GPU", text)
        self.assertIn("p2p", text)


class CpuPrefillPlanTests(unittest.TestCase):
    def z440_cpu(self, **kw):
        cpu = {"model": "Xeon E5-2673 v4", "logical_cores": 40, "physical_cores": 20,
               "avx2": True, "avx512": False, "bandwidth_gbps": 15.5,
               "ram_available_bytes": int(14.0 * (1 << 30))}
        cpu.update(kw)
        return cpu

    def host_residency(self, **kw):
        res = {"host_experts": 1407, "host_expert_bytes": int(3.51 * (1 << 30)),
               "total_expert_bytes": int(8.01 * (1 << 30)), "host_kv_bytes": 0}
        res.update(kw)
        return res

    def test_all_vram_is_off(self):
        p = gpu_plan.cpu_prefill_plan(self.z440_cpu(), {"host_experts": 0, "host_expert_bytes": 0, "host_kv_bytes": 0})
        self.assertFalse(p["eligible"])
        self.assertFalse(p["enabled"])
        self.assertEqual(p["mode"], "off")
        self.assertEqual(p["reason"], "all model and KV state resident in VRAM")

    def test_z440_host_experts_do_not_pass_measured_gain_gate(self):
        p = gpu_plan.cpu_prefill_plan(self.z440_cpu(), self.host_residency())
        self.assertTrue(p["residency_ok"])
        self.assertTrue(p["cpu_ok"])
        self.assertTrue(p["ram_ok"])
        self.assertFalse(p["gain_ok"])
        self.assertFalse(p["enabled"])
        self.assertEqual(p["mode"], "host_experts")
        self.assertLess(p["expected_gain_pct"], gpu_plan.CPU_PREFILL_MIN_EXPECTED_GAIN_PCT)
        self.assertEqual(p["reason"], "host expert work is below the expected-gain gate")
        self.assertAlmostEqual(p["host_expert_share"], 0.245, places=3)

    def test_strong_cpu_enables_host_experts(self):
        cpu = self.z440_cpu(logical_cores=64, physical_cores=64, avx512=True, isa="avx512",
                            bandwidth_gbps=60.0, ram_available_bytes=int(64 * (1 << 30)))
        p = gpu_plan.cpu_prefill_plan(cpu, self.host_residency())
        self.assertTrue(p["eligible"])
        self.assertTrue(p["enabled"])
        self.assertEqual(p["mode"], "host_experts")
        self.assertGreaterEqual(p["expected_gain_pct"], gpu_plan.CPU_PREFILL_MIN_EXPECTED_GAIN_PCT)
        self.assertEqual(p["host_expert_share"], 0.30)

    def test_weak_cpu_low_ram_and_off_reasons(self):
        weak = gpu_plan.cpu_prefill_plan(self.z440_cpu(logical_cores=2, avx2=False, bandwidth_gbps=2.0), self.host_residency())
        self.assertFalse(weak["cpu_ok"])
        self.assertFalse(weak["enabled"])
        self.assertIn("CPU does not meet the prefill thresholds", weak["reason"])
        low = gpu_plan.cpu_prefill_plan(self.z440_cpu(ram_available_bytes=256 << 20), self.host_residency())
        self.assertFalse(low["ram_ok"])
        self.assertEqual(low["reason"], "low available host RAM for CPU prefill staging buffers")
        off = gpu_plan.cpu_prefill_plan(self.z440_cpu(), self.host_residency(), mode="off")
        self.assertFalse(off["enabled"])
        self.assertEqual(off["reason"], "disabled by --cpu-prefill off")

    def test_host_kv_only_is_reported_off(self):
        p = gpu_plan.cpu_prefill_plan(self.z440_cpu(), {"host_experts": 0, "host_expert_bytes": 0,
                                                        "host_kv_bytes": 512 << 20})
        self.assertFalse(p["eligible"])
        self.assertFalse(p["enabled"])
        self.assertEqual(p["mode"], "host_kv")
        self.assertIn("CPU expert prefill does not apply", p["reason"])
        self.assertIn("cpu-prefill off", gpu_plan.explain_cpu_prefill(p))

    def test_forced_on_matches_engine_thresholds(self):
        # Engine forced-on needs SIMD, >=4 logical cores and only 256 MiB RAM; no bandwidth floor.
        low = self.z440_cpu(logical_cores=4, physical_cores=4, bandwidth_gbps=1.0,
                            ram_available_bytes=512 << 20)
        auto = gpu_plan.cpu_prefill_plan(low, self.host_residency(), mode="auto")
        forced = gpu_plan.cpu_prefill_plan(low, self.host_residency(), mode="on")
        self.assertFalse(auto["enabled"])
        self.assertTrue(forced["enabled"])
        self.assertEqual(forced["mode"], "host_experts")
        self.assertEqual(forced["reason"], "forced by --cpu-prefill on")
        self.assertEqual(forced["host_expert_share"], 0.25)
        no_host = gpu_plan.cpu_prefill_plan(low, {"host_experts": 0, "host_expert_bytes": 0, "host_kv_bytes": 128 << 20}, mode="on")
        self.assertFalse(no_host["enabled"])
        self.assertEqual(no_host["reason"], "no host-resident experts")
        no_ram = gpu_plan.cpu_prefill_plan(self.z440_cpu(ram_available_bytes=128 << 20), self.host_residency(), mode="on")
        self.assertFalse(no_ram["enabled"])
        self.assertEqual(no_ram["reason"], "CPU cannot run the host-expert lane")

    def test_gpu_aware_gain_gate(self):
        m5 = {"cc": 52, "sm_count": 16, "clock_mhz": 1038.0, "cuda_cores": 2048, "bandwidth_gbps": 211.52}
        m2 = {"cc": 52, "sm_count": 6, "clock_mhz": 1162.5, "cuda_cores": 768, "bandwidth_gbps": 105.7}
        p3 = gpu_plan.cpu_prefill_plan(self.z440_cpu(), self.host_residency(), gpu=[m5, m2, m2])
        self.assertFalse(p3["enabled"])
        self.assertGreater(p3["gpu_capacity"], 4.0)
        self.assertLess(p3["expected_gain_pct"], gpu_plan.CPU_PREFILL_MIN_EXPECTED_GAIN_PCT)
        p5 = gpu_plan.cpu_prefill_plan(self.z440_cpu(), self.host_residency(), gpu=[m5])
        self.assertTrue(p5["enabled"])
        self.assertGreaterEqual(p5["expected_gain_pct"], gpu_plan.CPU_PREFILL_MIN_EXPECTED_GAIN_PCT)
        p4 = {"cc": 61, "sm_count": 14, "clock_mhz": 1480.0, "cuda_cores": 1792, "bandwidth_gbps": 243.33}
        p40 = gpu_plan.cpu_prefill_plan(self.z440_cpu(), self.host_residency(), gpu=[p4])
        self.assertFalse(p40["enabled"])
        self.assertLess(p40["expected_gain_pct"], gpu_plan.CPU_PREFILL_MIN_EXPECTED_GAIN_PCT)
        p2 = gpu_plan.cpu_prefill_plan(self.z440_cpu(), self.host_residency(), gpu=[m2])
        self.assertTrue(p2["enabled"])
        pls = gpu_plan.cpu_prefill_plan(self.z440_cpu(), self.host_residency(), gpu={"layer_split": True,
                                           "compute_gflops": 0.8928, "bandwidth_gbps": 105.7, "capacity": 0.9714})
        self.assertTrue(pls["enabled"])
        heavy = self.host_residency(host_expert_bytes=int(6.51 * (1 << 30)))
        ph = gpu_plan.cpu_prefill_plan(self.z440_cpu(), heavy, gpu=[m5])
        self.assertFalse(ph["enabled"])
        self.assertLess(ph["expected_gain_pct"], gpu_plan.CPU_PREFILL_MIN_EXPECTED_GAIN_PCT)
        plan = gpu_plan.plan_gpus([m5, m2, m2])
        self.assertIn("capacity", plan["prefill_gpu"])
        self.assertGreater(plan["prefill_gpu"]["capacity"], 4.0)

    def test_product_planner_topology_and_single_prefill_gpu(self):
        from unittest import mock
        from serve import inkling_kind
        cards = [dict(m5000(0), vendor="nvidia"), dict(m2000(1), vendor="nvidia")]
        with mock.patch.object(inkling_kind, "_gpu_descriptors", return_value=cards), \
                mock.patch.object(inkling_kind, "_gpu_compute_caps", return_value={}):
            ls = inkling_kind._gpu_plan_for_cfg({"backend": "cuda", "gpu": "0,1",
                                                  "args": ["--layer-split", "auto"]})
            self.assertEqual(ls["mode"], "layer_split")
            self.assertTrue(ls["prefill_gpu"]["layer_split"])
            self.assertEqual(ls["prefill_gpu"]["gpu_count"], 1)
            self.assertAlmostEqual(ls["prefill_gpu"]["capacity"], 2.12, places=2)
            ep = inkling_kind._gpu_plan_for_cfg({"backend": "cuda", "gpu": "0,1",
                                                  "args": ["--ep-split", "0.5"]})
            self.assertEqual(ep["mode"], "ep")
            self.assertFalse(ep["prefill_gpu"]["layer_split"])
            self.assertEqual(ep["prefill_gpu"]["gpu_count"], 2)
            self.assertGreater(ep["prefill_gpu"]["capacity"], 3.0)
            single = inkling_kind._gpu_plan_for_cfg({"backend": "cuda", "gpu": "0"}, residency=self.host_residency())
            self.assertEqual(single["mode"], "single")
            self.assertEqual(single["prefill_gpu"]["gpu_count"], 1)
            p = inkling_kind.cpu_prefill_plan_for_cfg(
                {"backend": "cuda", "gpu": "0"}, self.host_residency(), cpu=self.z440_cpu())
            self.assertTrue(p["enabled"])
            self.assertAlmostEqual(p["gpu_capacity"], 2.12, places=2)
        m2cards = [dict(m2000(0), vendor="nvidia"), dict(m2000(1), vendor="nvidia")]
        with mock.patch.object(inkling_kind, "_gpu_descriptors", return_value=m2cards), \
                mock.patch.object(inkling_kind, "_gpu_compute_caps", return_value={}):
            nofit = inkling_kind._gpu_plan_for_cfg({"backend": "cuda", "gpu": "0,1"},
                                                    residency=self.host_residency())
            self.assertEqual(nofit["mode"], "layer_split")
            self.assertTrue(nofit["prefill_gpu"]["layer_split"])
            self.assertEqual(nofit["prefill_gpu"]["gpu_count"], 1)
            self.assertAlmostEqual(nofit["prefill_gpu"]["capacity"], 0.97, places=2)
            forced_ep = inkling_kind._gpu_plan_for_cfg(
                {"backend": "cuda", "gpu": "0,1", "args": ["--layer-split", "off"]},
                residency=self.host_residency())
            self.assertEqual(forced_ep["mode"], "ep")
            self.assertFalse(forced_ep["prefill_gpu"]["layer_split"])
            self.assertEqual(forced_ep["prefill_gpu"]["gpu_count"], 2)

    def test_inkling_fit_wrapper(self):
        from strata_control import inkling_fit
        p = inkling_fit.plan_cpu_prefill(self.z440_cpu(), self.host_residency())
        self.assertFalse(p["enabled"])
        self.assertEqual(p["mode"], "host_experts")

    def test_tune_machine_cpu_hardware_and_product_eligibility(self):
        from unittest import mock
        from strata_control import tune_machine
        with mock.patch.object(tune_machine, "cpu", return_value={"model": "Xeon", "logical": 40, "physical": 20, "hybrid": False}), \
                mock.patch.object(tune_machine, "memory", return_value={"total_mib": 22528, "available_mib": 14336}), \
                mock.patch.object(tune_machine, "_cpu_isa", return_value=(True, False)), \
                mock.patch.object(tune_machine, "_cpu_bandwidth_gbps", return_value=15.5):
            hw = tune_machine.cpu_hardware()
        self.assertEqual(hw["isa"], "avx2")
        self.assertEqual(hw["physical"], 20)
        self.assertAlmostEqual(hw["ram_available_gib"], 14.0)
        from serve import inkling_kind
        with mock.patch("strata_control.tune_machine.cpu_hardware", return_value=hw):
            p = inkling_kind.cpu_prefill_plan_for_cfg({"backend": "cuda"}, self.host_residency())
            forced = inkling_kind.cpu_prefill_plan_for_cfg({"backend": "cuda", "cpu_prefill": True}, self.host_residency())
        self.assertFalse(p["enabled"])
        self.assertEqual(p["mode"], "host_experts")
        self.assertTrue(forced["enabled"])


if __name__ == "__main__":
    unittest.main()
