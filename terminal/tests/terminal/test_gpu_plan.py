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


if __name__ == "__main__":
    unittest.main()
