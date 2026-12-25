"""Maxwell (sm_52) support in the tuner: compute capability, Inkling family/context, arms and answer classes."""

from __future__ import annotations

import argparse
import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

from strata_cli import tune_commands as TC
from strata_control import autotune, tune_knobs, tune_machine
from tests.tuning.stub_session import FakeClock, StubSession, flag
from tests.tuning.test_autotune import speed_with

INK_BASE = ["--native", "/models/Inkling-2-Mini-SQ-10.strata", "--gpus", "3", "--layer-split", "auto",
            "--max-context", "16384"]


def card(index, cc=52, vram=8192, vendor="nvidia"):
    out = {"vendor": vendor, "index": index, "name": "Quadro M5000" if vendor == "nvidia" else "Radeon",
           "vram_total_mib": vram, "vram_used_mib": 100, "driver": "565.57"}
    if vendor == "nvidia":
        out["compute_cap"] = cc
    return out


def system(cards, mem_mib=64 * 1024):
    return {"memory": {"total_mib": mem_mib}, "cpu": {"logical": 12, "hybrid": False}, "gpus": cards}


def inkling_ctx(*, maxwell=True, gpu_count=3, context=16384, base_args=None, allow_placement=False, caps=()):
    return tune_knobs.Context(backend="cuda", family="inkling-2-mini", gpu_count=gpu_count, vram_mib=8192,
                              maxwell=maxwell, compute_caps=tuple(caps), context_tokens=context,
                              base_args=list(INK_BASE if base_args is None else base_args),
                              allow_placement=allow_placement, facts={"workers": 6, "slots": 3000})


class GpuProbe(unittest.TestCase):
    def test_gpus_parses_compute_capability(self):
        out = ("0, Quadro M5000, 8192, 400, 565.57, 5.2\n"
               "1, Quadro M2000, 4096, 100, 565.57, 5.2\n")
        calls = []

        def run(argv, **kw):
            calls.append(argv)
            return mock.Mock(stdout=out)
        with mock.patch.object(tune_machine.shutil, "which", return_value="/fake/nvidia-smi"), \
                mock.patch.object(tune_machine.subprocess, "run", side_effect=run):
            cards = tune_machine.gpus()
        self.assertEqual(len(calls), 1)
        self.assertIn("--query-gpu=index,name,memory.total,memory.used,driver_version,compute_cap", calls[0])
        self.assertEqual([c["compute_cap"] for c in cards], [52, 52])
        self.assertEqual(cards[0], {"vendor": "nvidia", "index": 0, "name": "Quadro M5000", "vram_total_mib": 8192,
                                    "vram_used_mib": 400, "driver": "565.57", "compute_cap": 52})

    def test_gpus_falls_back_to_the_old_query_when_compute_cap_is_unsupported(self):
        calls = []

        def run(argv, **kw):
            calls.append(argv)
            return mock.Mock(stdout="" if len(calls) == 1 else "0, GeForce RTX 4090, 24576, 500, 550.0\n")
        with mock.patch.object(tune_machine.shutil, "which", return_value="/fake/nvidia-smi"), \
                mock.patch.object(tune_machine.subprocess, "run", side_effect=run):
            cards = tune_machine.gpus()
        self.assertEqual(len(calls), 2)
        self.assertIn("--query-gpu=index,name,memory.total,memory.used,driver_version", calls[1])
        self.assertEqual(cards[0]["name"], "GeForce RTX 4090")
        self.assertIsNone(cards[0]["compute_cap"])

    def test_compute_cap_parser(self):
        self.assertEqual(tune_machine._compute_cap("5.2"), 52)
        self.assertEqual(tune_machine._compute_cap("12.0"), 120)
        self.assertEqual(tune_machine._compute_cap("86"), 86)
        self.assertIsNone(tune_machine._compute_cap("N/A"))
        self.assertIsNone(tune_machine._compute_cap(""))


    def test_gpu_hardware_parses_driver_probe_and_falls_back(self):
        sample = ('[{"index":0,"name":"Quadro M5000","vendor":"nvidia","compute_cap":52,"sm_count":16,'
                  '"clock_mhz":1038.0,"memory_clock_mhz":3305.0,"bus_width_bits":256,'
                  '"total_vram_bytes":8508538880,"p2p":[[1,0],[0,1]]}]')
        with mock.patch.object(tune_machine.subprocess, "run", return_value=mock.Mock(stdout=sample, returncode=0)):
            got = tune_machine.gpu_hardware()
        self.assertEqual(got[0]["sm_count"], 16)
        self.assertEqual(got[0]["compute_cap"], 52)
        with mock.patch.object(tune_machine.subprocess, "run", side_effect=OSError("no libcuda")), \
                mock.patch.object(tune_machine, "gpus", return_value=[card(0, 52)]):
            fallback = tune_machine.gpu_hardware()
        self.assertEqual(fallback[0]["name"], "Quadro M5000")
        # non-zero probe exit falls back rather than parsing garbage output
        with mock.patch.object(tune_machine.subprocess, "run", return_value=mock.Mock(stdout="garbage", returncode=1)), \
                mock.patch.object(tune_machine, "gpus", return_value=[card(0, 52)]):
            fallback2 = tune_machine.gpu_hardware()
        self.assertEqual(fallback2[0]["name"], "Quadro M5000")
        # nvidia-smi free/used enrichment by index
        with mock.patch.object(tune_machine.subprocess, "run", return_value=mock.Mock(stdout=sample, returncode=0)), \
                mock.patch.object(tune_machine, "gpus", return_value=[card(0, 52)]):
            enriched = tune_machine.gpu_hardware()
        self.assertEqual(enriched[0]["free_vram_mib"], 8192 - 100)


class ContextAndFamily(unittest.TestCase):
    def opts(self, **kw):
        return autotune.Options(**kw)

    def ctx_for(self, cfg, cards, **kw):
        return autotune.context_from_config(cfg, engine_backend="cuda", opts=self.opts(**kw),
                                            system=system(cards))

    def test_detect_family(self):
        self.assertEqual(autotune.detect_family([], {"arch": "Inkling2_Loop"}), "inkling-2-mini")
        self.assertEqual(autotune.detect_family([], {"exe": "/x/strata-inkling"}), "inkling-2-mini")
        self.assertEqual(autotune.detect_family([], {"model_name": "Inkling-2-Mini-SQ-10"}), "inkling-2-mini")
        for name in ("Inkling-2-Mini-SQ-10.strata", "Inkling-2-Mini-SQ-15.strata", "Inkling-2-Mini-SQ-20.strata"):
            self.assertEqual(autotune.detect_family(["--native", f"/m/{name}"]), "inkling-2-mini", name)
        self.assertEqual(autotune.detect_family(["--native", "/m/sq-10.strata"]), "inkling-2-mini")
        self.assertEqual(autotune.detect_family(["--mtp", "2"]), "qwen36")
        self.assertEqual(autotune.detect_family(["--pack", "x"]), "flash-next")
        self.assertEqual(autotune.detect_family(["--native", "/m/m.gguf"]), "flash-next")

    def test_context_from_config_reads_inkling_ctx_alias_and_maxwell_cards(self):
        cfg = {"arch": "inkling2_loop", "args": list(INK_BASE)}
        cards = [card(0, 52, 8192), card(1, 52, 4096), card(2, 52, 8192)]
        ctx = self.ctx_for(cfg, cards)
        self.assertEqual(ctx.family, "inkling-2-mini")
        self.assertTrue(ctx.maxwell)
        self.assertEqual(ctx.compute_caps, (52, 52, 52))
        self.assertEqual(ctx.gpu_count, 3)
        self.assertEqual(ctx.vram_mib, 4096)
        self.assertEqual(ctx.context_tokens, 16384)
        self.assertEqual(ctx.base_args, list(INK_BASE))

    def test_context_from_config_false_for_non_maxwell_or_unknown_and_uses_gpu_selection(self):
        cfg = {"arch": "inkling2_loop", "args": ["--native", "/m/Inkling-2-Mini-SQ-10.strata",
                                                 "--max-context", "32768"]}
        ctx = self.ctx_for(cfg, [card(0, 120), card(1, 120)], )
        self.assertFalse(ctx.maxwell)
        self.assertEqual(ctx.context_tokens, 32768)
        ctx_unknown = self.ctx_for(cfg, [card(0, None), card(1, 52)])
        self.assertFalse(ctx_unknown.maxwell)
        self.assertEqual(ctx_unknown.compute_caps, (52,))
        mixed = dict(cfg, gpu=0)
        ctx1 = self.ctx_for(mixed, [card(0, 52), card(1, 120)])
        self.assertTrue(ctx1.maxwell)
        self.assertEqual(ctx1.gpu_count, 1)
        self.assertEqual(ctx1.compute_caps, (52,))
        cfg_all = dict(cfg, gpu=[0, 1])
        ctx2 = self.ctx_for(cfg_all, [card(0, 52), card(1, 120)])
        self.assertFalse(ctx2.maxwell)
        self.assertEqual(ctx2.compute_caps, (52, 120))


class ConditionsAndArms(unittest.TestCase):
    def test_conditions(self):
        ctx = inkling_ctx()
        self.assertTrue(tune_knobs.condition_holds("maxwell", ctx))
        self.assertTrue(tune_knobs.condition_holds("multi_gpu", ctx))
        self.assertTrue(tune_knobs.condition_holds("three_gpu", ctx))
        self.assertTrue(tune_knobs.condition_holds("ctx_ge_16k", ctx))
        self.assertFalse(tune_knobs.condition_holds("maxwell_ep", ctx))
        self.assertFalse(tune_knobs.condition_holds("maxwell_ep3", ctx))
        for val in ("off", "none", "ep2"):
            ctx.base_args = ["--gpus", "3", "--layer-split", val]
            self.assertTrue(tune_knobs.condition_holds("maxwell_ep", ctx), val)
            self.assertTrue(tune_knobs.condition_holds("maxwell_ep3", ctx), val)
        ctx.base_args = ["--gpus", "3"]
        self.assertTrue(tune_knobs.condition_holds("maxwell_ep3", ctx))
        ctx.base_args = ["--gpus", "2", "--layer-split", "off"]
        ctx.gpu_count = 2
        self.assertTrue(tune_knobs.condition_holds("maxwell_ep", ctx))
        self.assertFalse(tune_knobs.condition_holds("maxwell_ep3", ctx))
        small = inkling_ctx(context=8192)
        self.assertFalse(tune_knobs.condition_holds("ctx_ge_16k", small))
        self.assertEqual(tune_knobs.machine_classes(inkling_ctx()), ["M"])
        self.assertEqual(tune_knobs.machine_classes(inkling_ctx(maxwell=False)), ["N"])
        caps_only = inkling_ctx(maxwell=False, caps=(52, 52))
        self.assertTrue(tune_knobs.condition_holds("maxwell", caps_only))
        self.assertEqual(tune_knobs.machine_classes(caps_only), ["M"])
        mixed_caps = inkling_ctx(maxwell=False, caps=(52, 61))
        self.assertTrue(tune_knobs.condition_holds("maxwell", mixed_caps))
        self.assertEqual(tune_knobs.machine_classes(mixed_caps), ["M"])

    def test_maxwell_three_gpu_plan(self):
        ctx = inkling_ctx(allow_placement=True)
        arms, skipped = tune_knobs.plan_arms(ctx, mode="thorough")
        ids = [p.arm.id for p in arms]
        self.assertIn("ink_q8row_f32", ids)
        self.assertIn("ink_head_screen", ids)
        self.assertIn("ink_ep_parallel", ids)
        self.assertNotIn("ink_hotswap", ids)
        skipped_ids = {s["id"]: s["reason"] for s in skipped}
        self.assertIn("ink_hotswap", skipped_ids)
        self.assertIn("does not match", skipped_ids["ink_hotswap"])
        # hotswap becomes available once the base already uses expert-parallel placement
        ctx.base_args = [a if a != "auto" else "off" for a in ctx.base_args]
        ids = [p.arm.id for p in tune_knobs.plan_arms(ctx, mode="thorough")[0]]
        self.assertIn("ink_hotswap", ids)

    def test_exact_arms_run_without_tick_and_placement_arms_need_it(self):
        ctx = inkling_ctx(allow_placement=False)
        arms, skipped = tune_knobs.plan_arms(ctx, mode="thorough")
        ids = [p.arm.id for p in arms]
        self.assertIn("ink_q8row_f32", ids)
        self.assertIn("ink_head_screen", ids)
        self.assertNotIn("ink_ep_parallel", ids)
        self.assertNotIn("ink_hotswap", ids)
        reasons = {s["id"]: s["reason"] for s in skipped}
        self.assertIn("change answers slightly", reasons["ink_ep_parallel"])
        self.assertIn("change answers slightly", reasons["ink_hotswap"])
        ctx.allow_placement = True
        base_auto = inkling_ctx(allow_placement=True, base_args=["--native", "/m/Inkling-2-Mini-SQ-10.strata",
                                                                 "--gpus", "3", "--ctx", "16384"])
        ids = [p.arm.id for p in tune_knobs.plan_arms(base_auto, mode="thorough")[0]]
        self.assertIn("ink_ep_parallel", ids)
        self.assertIn("ink_hotswap", ids)
        # when ep placement is already forced, the arm is "already the current setting"
        base_off = inkling_ctx(allow_placement=True, base_args=["--native", "/m/Inkling-2-Mini-SQ-10.strata",
                                                               "--gpus", "3", "--layer-split", "off", "--ctx", "16384"])
        arms_off, skipped_off = tune_knobs.plan_arms(base_off, mode="thorough")
        self.assertNotIn("ink_ep_parallel", [p.arm.id for p in arms_off])
        self.assertIn("already the current setting", {s["id"]: s["reason"] for s in skipped_off}["ink_ep_parallel"])
        self.assertIn("ink_hotswap", [p.arm.id for p in arms_off])

    def test_non_maxwell_inkling_has_no_arms_and_no_error(self):
        for ctx in (inkling_ctx(maxwell=False), inkling_ctx(maxwell=False, caps=(120, 120))):
            self.assertEqual(tune_knobs.machine_classes(ctx), ["N"])
            arms, skipped = tune_knobs.plan_arms(ctx, mode="thorough")
            self.assertEqual(arms, [])
            self.assertFalse({p for p in ("ink_q8row_f32", "ink_head_screen", "ink_ep_parallel", "ink_hotswap")}
                             & {s["id"] for s in skipped})

    def test_apply_ep_arm_replaces_layer_split_and_lets_engine_plan(self):
        out = tune_knobs.apply_to_argv(INK_BASE, {"--layer-split": "off"})
        self.assertEqual(flag(out, "--layer-split"), "off")
        self.assertIsNone(flag(out, "--ep-split"))
        self.assertNotIn("auto", out)
        arm = next(a for a in tune_knobs.ARMS if a.id == "ink_ep_parallel")
        self.assertEqual(arm.set_args, {"--layer-split": "off"})

    def test_hotswap_arm_asks_for_auto(self):
        arm = next(a for a in tune_knobs.ARMS if a.id == "ink_hotswap")
        self.assertEqual(arm.env, {"STRATA_INK_HOTSWAP": "auto"})

    def test_answer_classes_bounds_and_never_list(self):
        self.assertEqual(tune_knobs.answer_class({"--layer-split": "off"}, {}, {}), ("placement", ["--layer-split"]))
        self.assertEqual(tune_knobs.answer_class({"--ep-split": "0.28"}, {}, {}), ("placement", ["--ep-split"]))
        self.assertEqual(tune_knobs.answer_class({}, {"STRATA_INK_HOTSWAP": "1"}, {}),
                         ("placement", ["STRATA_INK_HOTSWAP"]))
        self.assertEqual(tune_knobs.answer_class({}, {"STRATA_INK_Q8ROW_F32": "1", "STRATA_INK_HEAD_SCREEN": "1"}, {}),
                         ("exact", []))
        self.assertEqual(tune_knobs.answer_class({}, {"STRATA_PIN_BY_NEED": "1"}, {}), ("exact", []))
        ctx = inkling_ctx()
        self.assertEqual(tune_knobs.check_setting({"--ep-split": 0.28}, {}, ctx), [])
        self.assertFalse(tune_knobs.check_setting({"--ep-split": 0.05}, {}, ctx) == [])
        self.assertFalse(tune_knobs.check_setting({"--ep-split": 0.95}, {}, ctx) == [])
        problems = tune_knobs.check_setting({}, {"STRATA_INK_EP_HARD": "1"}, ctx)
        self.assertEqual(len(problems), 1)
        self.assertIn("slower", problems[0])
        self.assertEqual(tune_knobs.check_setting({}, {"STRATA_INK_Q8ROW_F32": "1", "STRATA_INK_HEAD_SCREEN": "1"}, ctx), [])


class TunerAndCli(unittest.TestCase):
    def test_env_arm_wins_on_maxwell_inkling(self):
        ctx = inkling_ctx(maxwell=True, gpu_count=2, allow_placement=False,
                          base_args=["--native", "/models/Inkling-2-Mini-SQ-10.strata", "--gpus", "2",
                                     "--layer-split", "auto", "--max-context", "16384"])
        clock = FakeClock()
        sess = StubSession(model=speed_with({("STRATA_INK_Q8ROW_F32", "1"): 1.15}), clock=clock, noise=0.001)
        t = autotune.Tuner(sess, ctx.base_args, {}, ctx, autotune.Options(budget_s=3600), clock=clock,
                           sleep=clock.sleep, system=sess.system, total_ram_mib=64000, total_vram_mib=16000,
                           quiet=lambda: None)
        r = t.run()
        self.assertEqual(r.outcome, "improved", r.notes)
        self.assertEqual(r.settings["args"], {})
        self.assertEqual(r.settings["env"], {"STRATA_INK_Q8ROW_F32": "1"})
        self.assertEqual(r.answers["class"], "exact")

    def test_tune_auto_plan_accepts_an_inkling_config(self):
        with tempfile.TemporaryDirectory() as d:
            t = Path(d)
            (t / "engine.exe").write_bytes(b"x")
            (t / "model.strata").write_bytes(b"STRATA\x00\x01")
            (t / "tok").mkdir()
            cfg = t / "strata-inkling-2-mini-sq-10.json"
            cfg.write_text(json.dumps({"exe": str(t / "engine.exe"), "arch": "inkling2_loop",
                                       "model_name": "Inkling-2-Mini-SQ-10", "tokenizer": str(t / "tok"),
                                       "args": ["--native", str(t / "model.strata"), "--gpus", "3",
                                                "--layer-split", "auto", "--max-context", "16384"]}))
            ap = argparse.ArgumentParser()
            TC.add_tune_auto(ap.add_subparsers(dest="c"))
            a = ap.parse_args(["auto", str(cfg), "--plan", "--mode", "thorough",
                               "--allow-small-differences", "--output", "json"])
            cards = [card(0, 52, 8192), card(1, 52, 4096), card(2, 52, 8192)]
            out = io.StringIO()
            with mock.patch.object(tune_machine, "gpus", return_value=cards), \
                    mock.patch.object(tune_machine, "memory", return_value={"total_mib": 64 * 1024, "available_mib": 48 * 1024}), \
                    mock.patch.object(tune_machine, "cpu", return_value={"model": "x", "logical": 12, "physical": 6, "hybrid": False}), \
                    mock.patch("strata_control.tuning.engine_flag_inventory", return_value=None), \
                    mock.patch("strata_control.engine_component.detect_backend", return_value=("cuda", "nvidia-smi")), \
                    redirect_stdout(out):
                code = TC.auto(a)
            self.assertEqual(code, 0, out.getvalue())
            doc = json.loads(out.getvalue())
            self.assertTrue(doc["ok"])
            plan = doc["plan"]
            ids = [row["id"] for row in plan["try"]]
            self.assertIn("ink_q8row_f32", ids)
            self.assertIn("ink_head_screen", ids)
            self.assertIn("ink_ep_parallel", ids)
            self.assertIn("ink_hotswap", {s["id"] for s in plan["left_out"]})


if __name__ == "__main__":
    unittest.main()
