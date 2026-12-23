#!/usr/bin/env python3
"""Async prompt-checkpoint parity: STRATA_INK_ASYNC_PROMPT_CKPT=1 vs the default prompt_len-1 split.

The single-pass mode captures the pre-last ShortConv state during the final prompt chunk and copies
the SWA ring after the prompt has been read one token further, so its checkpoint must hold exactly
what the split mode saves: the state at prompt_len-1. This checks that on a real backend, draft off:
the exact-repeat reuse (prompt_len-1), the warm PP steps and the greedy tokens generated from the
restored checkpoint are the same in both modes, over several lengths and repetitions, that the cold
read takes one PP step fewer in the single-pass mode (equal when the checkpoint position is a chunk
boundary), and that a second cold read of a prompt in the same engine gives the same tokens
(determinism control).

Cross-mode token equality is reported as PARITY / PARITY-DIFF (--strict-parity makes it a failure):
the single-pass prefill has a different batch shape, and the checkpoint content is measurably
shape-dependent even in the default path (--chunk 64 and 512 differ), so a near-tie can flip a
greedy token without the checkpoint being logically wrong. Reuse, PP counts, determinism, warm
stability and multi-slot isolation are checked strictly.

  python3 test_async_prompt_ckpt.py --engine-cmd \
    './strata-inkling --serve --native model.strata --gpus 0,1,2 --ep-split 0.28 --ctx 16384 --kv fp16 --parallel 2 --draft off'
"""
import argparse
import os
import shlex
import subprocess
import sys
import time

INVALIDATE = [7] * 16


class Engine:
    def __init__(self, cmd, env_extra):
        env = dict(os.environ)
        env.update(env_extra)
        self.p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, env=env)
        self.info = {}
        while True:
            line = self.p.stdout.readline()
            if not line:
                raise AssertionError("engine exited before READY")
            if line.startswith("INFO "):
                self.info = dict(part.split("=", 1) for part in line.split()[1:] if "=" in part)
            if line.startswith("READY "):
                break

    def request(self, ids, slot=None, pin=None, ckpt=None, gen=3):
        self.pp = []
        cmd = f"GEN {gen}" if slot is None else f"BGEN {slot} {gen}"
        if pin is not None:
            cmd += f" pin={pin}"
        if ckpt is not None:
            cmd += f" ckpt={ckpt}"
        self.p.stdin.write(cmd + " " + ",".join(map(str, ids)) + "\n")
        self.p.stdin.flush()
        tokens, reuse = [], 0
        while True:
            line = self.p.stdout.readline()
            if not line:
                raise AssertionError("engine exited during request")
            if line.startswith("PP "):
                self.pp.append(int(line.split()[1]))
            if line.startswith("ERR "):
                return line.strip()
            if line.startswith("T "):
                tokens.append(int(line.split()[1]))
            if line.startswith("BT "):
                tokens.append(int(line.split()[2]))
            if line.startswith("DONE "):
                reuse = int(line.split()[-1])
                if slot is None:
                    return tokens, reuse
            if line.startswith("BDONE "):
                return tokens, reuse

    def close(self):
        try:
            self.p.stdin.write("QUIT\n")
            self.p.stdin.flush()
            self.p.stdin.close()
        except BrokenPipeError:
            pass
        self.p.wait(timeout=60)
        self.p.stdout.close()
        if self.p.returncode:
            raise AssertionError(f"engine exit {self.p.returncode}")


def req(e, ids, **kw):
    r = e.request(ids, **kw)
    if isinstance(r, str):
        raise AssertionError(f"engine error: {r}")
    return r


def run_mode(cmd, env_extra, lengths, reps, multi_slot):
    e = Engine(cmd, env_extra)
    out = {}
    try:
        for li, L in enumerate(lengths):
            ids = list(range(1000 + 2000 * li, 1000 + 2000 * li + L))
            cold, r0 = req(e, ids, gen=3)
            pp_cold = list(e.pp)
            warms = []
            for _ in range(reps):
                t, r = req(e, ids, gen=3)
                warms.append((t, r, list(e.pp)))
            req(e, INVALIDATE, gen=0)
            cold2, r2 = req(e, ids, gen=3)
            out[L] = {"cold": cold, "reuse0": r0, "pp_cold": pp_cold, "warms": warms, "cold2": cold2, "reuse2": r2}
        if multi_slot and int(e.info.get("batch_slots", "1")) >= 2:
            L = lengths[min(1, len(lengths) - 1)]
            ids_a, ids_b = list(range(80000, 80000 + L)), list(range(90000, 90000 + L))
            req(e, ids_a, slot=0, gen=3); req(e, ids_b, slot=1, gen=3)
            ta, ra = req(e, ids_a, slot=0, gen=3)
            tb, rb = req(e, ids_b, slot=1, gen=3)
            out["iso"] = {"a": (ta, ra), "b": (tb, rb)}
    finally:
        e.close()
    return e.info, out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine-cmd", default=os.environ.get("STRATA_INK_REAL_TEST_CMD", ""))
    ap.add_argument("--lengths", default="65,256,512,513,1024,1025,1540")
    ap.add_argument("--reps", type=int, default=2)
    ap.add_argument("--no-multi-slot", action="store_true")
    ap.add_argument("--env", default="", help="extra K=V,K=V environment for both modes")
    ap.add_argument("--strict-parity", action="store_true", help="fail when the restored checkpoint's greedy tokens differ from the split mode's")
    ap.add_argument("--allow-unsupported", action="store_true")
    args = ap.parse_args()
    if not args.engine_cmd:
        ap.error("--engine-cmd or STRATA_INK_REAL_TEST_CMD is required")
    cmd = shlex.split(args.engine_cmd)
    lengths = [int(x) for x in args.lengths.split(",") if x]
    failures, parity = [], []

    def check(name, cond, detail=""):
        print(("PASS " if cond else "FAIL ") + name + ((" " + str(detail)) if detail != "" else ""), flush=True)
        if not cond:
            failures.append((name, detail))

    def check_parity(name, cond, detail=""):
        print(("PARITY " if cond else "PARITY-DIFF ") + name + ((" " + str(detail)) if detail != "" else ""), flush=True)
        if not cond:
            parity.append((name, detail))
            if args.strict_parity:
                failures.append((name, detail))

    t0 = time.time()
    extra = dict(kv.split("=", 1) for kv in args.env.split(",") if kv)
    info_s, run_s = run_mode(cmd, dict(extra), lengths, args.reps, not args.no_multi_slot)
    info_a, run_a = run_mode(cmd, dict(extra, STRATA_INK_ASYNC_PROMPT_CKPT="1"), lengths, args.reps, not args.no_multi_slot)
    check("INFO shared_prefix=1", info_s.get("shared_prefix") == "1", info_s.get("shared_prefix"))
    check("INFO drafting=off", info_s.get("drafting") == "off", info_s.get("drafting"))
    if info_s.get("shared_prefix") != "1" and not args.allow_unsupported:
        return 1
    for L in lengths:
        s, a = run_s[L], run_a[L]
        check(f"L={L} split reuse=0 cold", s["reuse0"] == 0, s["reuse0"])
        check(f"L={L} async cold reuse=0", a["reuse0"] == 0, a["reuse0"])
        check(f"L={L} split determinism (cold==cold2)", s["cold"] == s["cold2"], (s["cold"], s["cold2"]))
        check(f"L={L} async determinism (cold==cold2)", a["cold"] == a["cold2"], (a["cold"], a["cold2"]))
        # the single-pass mode reads the prompt in one pass: one PP step fewer for the cold read, except when
        # prompt_len-1 is a chunk boundary (the split then pauses exactly at the end of a chunk and adds no step)
        chunk = int(info_s.get("chunk", "512"))
        expect_steps = len(s["pp_cold"]) - (0 if L % chunk == 1 else 1)
        check(f"L={L} async cold PP steps", len(a["pp_cold"]) == expect_steps, (s["pp_cold"], a["pp_cold"]))
        check(f"L={L} async cold PP ends at L", a["pp_cold"][-1] == L, a["pp_cold"])
        check(f"L={L} cold2 reuse=0", s["reuse2"] == 0 and a["reuse2"] == 0, (s["reuse2"], a["reuse2"]))
        for i, (ts, rs, ps) in enumerate(s["warms"]):
            ta, ra, pa = a["warms"][i]
            check(f"L={L} rep{i} prompt-end reuse (split)", rs == L - 1, rs)
            check(f"L={L} rep{i} prompt-end reuse (async)", ra == L - 1, ra)
            check(f"L={L} rep{i} warm PP parity", ps == pa, (ps, pa))
            check_parity(f"L={L} rep{i} warm tokens parity", ts == ta, (ts, ta))
        for i in range(1, len(s["warms"])):
            check(f"L={L} rep{i} warm tokens stable (async)", a["warms"][i][0] == a["warms"][0][0], (a["warms"][0][0], a["warms"][i][0]))
    if "iso" in run_s:
        for m, run in (("split", run_s), ("async", run_a)):
            for k in ("a", "b"):
                check(f"multi-slot {m} slot {k} own-checkpoint reuse", run["iso"][k][1] == lengths[min(1, len(lengths) - 1)] - 1, run["iso"][k])
        for k in ("a", "b"):
            check_parity(f"multi-slot async token parity {k}", run_a["iso"][k][0] == run_s["iso"][k][0], (run_a["iso"][k][0], run_s["iso"][k][0]))
    print(f"RESULT {'PASS' if not failures else 'FAIL'} ({len(failures)} failures, {len(parity)} parity differences, {time.time() - t0:.1f}s)", flush=True)
    for name, detail in failures:
        print(f"  FAILED {name}: {detail}", flush=True)
    return 0 if not failures else 1


if __name__ == "__main__":
    sys.exit(main())
