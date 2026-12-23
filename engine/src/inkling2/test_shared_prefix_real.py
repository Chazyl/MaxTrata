#!/usr/bin/env python3
"""Real-engine prefix/checkpoint reuse regression for strata-inkling --serve.

Runs the native line protocol against a real backend (CUDA/HIP/CPU) and checks
prompt-end checkpoints, shared-prefix pins, continuations, ckpt=0, multi-slot
isolation, invalidation, BCO reset, cold-vs-warm token equality and prefill
token savings.  Unlike test_shared_prefix.py this needs a model and hardware:

  python3 test_shared_prefix_real.py --engine-cmd \
    './strata-inkling --serve --native model.strata --gpus 0,1,2 --ep-split 0.28 --ctx 16384 --kv fp16 --parallel 2'

The command is split with shlex; the script appends no arguments.  The INFO
line must advertise shared_prefix=1 (or use --allow-unsupported for a fallback
run that only checks the protocol still works with reuse=0).
"""
import argparse
import os
import shlex
import subprocess
import sys
import time

PREFIX = list(range(1, 21))
A = PREFIX + [21, 22, 23, 24]
B = PREFIX + [31, 32, 33, 34]


class Engine:
    def __init__(self, cmd):
        self.p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
        self.info = {}
        self.prefill_progress = []
        while True:
            line = self.p.stdout.readline()
            if not line:
                raise AssertionError("engine exited before READY")
            if line.startswith("INFO "):
                self.info = dict(part.split("=", 1) for part in line.split()[1:] if "=" in part)
            if line.startswith("READY "):
                break

    def request(self, ids, pin=20, slot=None, ckpt=None, gen=None):
        self.prefill_progress = []
        cmd = f"GEN {3 if gen is None else gen}" if slot is None else f"BGEN {slot} {0 if gen is None else gen}"
        if pin is not None:
            cmd += f" pin={pin}"
        if ckpt is not None:
            cmd += f" ckpt={ckpt}"
        self.p.stdin.write(cmd + " " + ",".join(map(str, ids)) + "\n")
        self.p.stdin.flush()
        tokens, reuse, done = [], 0, False
        while True:
            line = self.p.stdout.readline()
            if not line:
                raise AssertionError("engine exited during request")
            if line.startswith("PP "):
                self.prefill_progress.append(int(line.split()[1]))
            if line.startswith("ERR "):
                return line.strip()
            if line.startswith("T "):
                tokens.append(int(line.split()[1]))
            if line.startswith("DONE "):
                parts = line.split()
                reuse = int(parts[-1])
                if slot is None:
                    return tokens, reuse
                done = True
            if line.startswith("BADM ") and slot is not None:
                return tokens, reuse
            if line.startswith("BDONE ") and slot is not None:
                return tokens, reuse
        return tokens, reuse

    def raw(self, line):
        self.p.stdin.write(line + "\n")
        self.p.stdin.flush()
        return self.p.stdout.readline()

    def rss_kib(self):
        try:
            with open(f"/proc/{self.p.pid}/status", encoding="utf-8") as f:
                for line in f:
                    if line.startswith("VmRSS:"):
                        return int(line.split()[1])
        except OSError:
            pass
        return 0

    def close(self):
        try:
            self.p.stdin.write("QUIT\n")
            self.p.stdin.flush()
            self.p.stdin.close()
        except BrokenPipeError:
            pass
        self.p.wait(timeout=30)
        self.p.stdout.close()
        if self.p.returncode:
            raise AssertionError(f"engine exit {self.p.returncode}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine-cmd", default=os.environ.get("STRATA_INK_REAL_TEST_CMD", ""))
    ap.add_argument("--allow-unsupported", action="store_true")
    ap.add_argument("--no-cold", action="store_true", help="skip cold-reference engine starts")
    ap.add_argument("--skip-base", action="store_true", help="only run the shared-prefix pool checks (with --prefix-cache-mib)")
    args = ap.parse_args()
    if not args.engine_cmd:
        ap.error("--engine-cmd or STRATA_INK_REAL_TEST_CMD is required")
    cmd = shlex.split(args.engine_cmd)
    failures = []
    cold_pending = []
    t_all = time.time()

    def check(name, cond, detail=""):
        print(("PASS " if cond else "FAIL ") + name + ((" " + str(detail)) if detail != "" else ""), flush=True)
        if not cond:
            failures.append((name, detail))

    def expect_cold(name, warm_tokens, ids, gen=None):
        if not args.no_cold:
            cold_pending.append((name, list(warm_tokens), list(ids), gen))

    e = Engine(cmd)
    try:
        check("INFO shared_prefix=1", e.info.get("shared_prefix") == "1", e.info.get("shared_prefix"))
        check("INFO ckpt_key=1", e.info.get("ckpt_key") == "1", e.info.get("ckpt_key"))
        if e.info.get("shared_prefix") != "1" and not args.allow_unsupported:
            return 1

        rss0 = e.rss_kib()
        # With the cross-slot pool on, a block serves requests the base checks expect to read cold (a branch that
        # overwrote a slot's checkpoint, a BCO reset): they are the pool working, not a regression. The pool's own
        # section below runs instead; without --prefix-cache-mib the base section runs as before.
        pool_on = int(e.info.get("prefix_cache_mib", "0")) > 0
        if pool_on and not args.skip_base:
            print("SKIP base section: --prefix-cache-mib is on (the pool serves requests these checks expect to read cold; the pool checks below still run)", flush=True)
        if not args.skip_base and not pool_on:
            # 1. First conversation, shared-prefix branch, repeated branches and cold equality.
            tA, rA = e.request(A)
            check("A first reuse=0", rA == 0, rA)
            tB, rB = e.request(B)
            check("B shared reuse=20", rB == 20, rB)
            tA2, rA2 = e.request(A)
            check("A again shared reuse=20", rA2 == 20, rA2)
            check("A tokens stable", tA == tA2, (tA, tA2))
            tB2, rB2 = e.request(B)
            check("B again shared reuse=20", rB2 == 20, rB2)
            check("B tokens stable", tB == tB2, (tB, tB2))
            expect_cold("B matches cold", tB, B)

            # 2. Prompt-end checkpoint exact repeat + continuation.
            tA, rA = e.request(A, pin=None)
            check("A pin=None reuse=0", rA == 0, rA)
            tA_again, rA_again = e.request(A, pin=None)
            check("A prompt-end reuse=23", rA_again == len(A) - 1, rA_again)
            check("A prompt-end tokens stable", tA == tA_again, (tA, tA_again))
            follow = A + tA + [41, 42]
            tF, rF = e.request(follow)
            check("continuation reuse>20", rF > 20, rF)
            check("continuation reuse>23", rF > len(A) - 1, rF)
            expect_cold("continuation matches cold", tF, follow)

            # 3. ckpt=0 keeps the first pass's prompt-end checkpoint; default replaces it.
            first, _ = e.request(A, pin=None)
            cont = A + first + [41, 42, 43, 44, 45, 46, 47, 48]
            _, r = e.request(cont, pin=None, ckpt=0)
            check("ckpt=0 continuation reuse", r == len(A) + len(first) - 1, (r, len(A), len(first)))
            nxt = A + [51, 52, 53, 54, 55]
            tN, rN = e.request(nxt, pin=None)
            check("ckpt=0 keeps prompt checkpoint", rN == len(A) - 1, rN)
            expect_cold("ckpt=0 next matches cold", tN, nxt)
            e.request(A, pin=None)
            e.request(cont, pin=None)
            _, rN2 = e.request(nxt, pin=None)
            check("without ckpt=0 checkpoint replaced", rN2 == 0, rN2)

            # 4. Multi-slot isolation.
            if int(e.info.get("batch_slots", "1")) >= 2:
                check("slot0 A reuse0", e.request(A, slot=0)[1] == 0)
                check("slot1 B reuse0", e.request(B, slot=1)[1] == 0)
                check("slot0 B reuse20", e.request(B, slot=0)[1] == 20)
                check("slot1 A reuse20", e.request(A, slot=1)[1] == 20)

            # 5. Invalidations: shorter rewind, unpinned branch, BCO reset.
            e.request(A)
            shorter = PREFIX[:10] + [45, 46]
            check("shorter rewind reuse=0", e.request(shorter, pin=10)[1] == 0)
            check("shorter rewind invalidates rest", e.request(B)[1] == 0)
            e.request(A)
            unpinned = PREFIX[:10] + [44] * 15
            check("unpinned branch reuse=0", e.request(unpinned, pin=None)[1] == 0)
            check("unpinned branch invalidates shared", e.request(B)[1] == 0)
            e.request(A, slot=0)
            bco = e.raw("BCO 0 1,2,3")
            check("BCO reset ok", bco.startswith("BCOK 0 "), bco.strip())
            check("BCO reset invalidates shared", e.request(B)[1] == 0)

            # 6. Pinned long-prefix branch: actual prefill token savings.
            pin = 256
            head = list(range(1000, 1000 + pin))
            longA = head + [11, 12, 13, 14]
            longB = head + [21, 22, 23, 24]
            _, r = e.request(longA, pin=pin)
            check("long prompt reuse=0", r == 0, r)
            t_long_b, r_b = e.request(longB, pin=pin)
            check("long branch reuse=pin", r_b == pin, r_b)
            progress = e.prefill_progress
            check("long branch PP starts at pin", bool(progress) and min(progress) >= pin and progress[-1] == len(longB), progress[:4])
            expect_cold("long branch matches cold", t_long_b, longB)

            # 6b. SWA ring wrap: checkpoints past 1024 + chunk wrap their saved windows.
            chunk = int(e.info.get("chunk", "512"))
            wrap = 1024 + chunk
            if wrap + 80 < 16384:
                wpin = wrap + 32
                w_head = list(range(1000, 1000 + wpin))
                wA = w_head + [11, 12]
                wB = w_head + [21, 22]
                wC = w_head + [41, 42]
                _, wr = e.request(wA, pin=wpin)
                check("wrap prompt reuse=0", wr == 0, wr)
                t_wb, r_wb = e.request(wB, pin=wpin)
                check("wrap shared reuse=pin", r_wb == wpin, r_wb)
                check("wrap shared PP starts at pin", bool(e.prefill_progress) and min(e.prefill_progress) >= wpin and e.prefill_progress[-1] == len(wB), e.prefill_progress[:4])
                t_wc, r_wc = e.request(wC, pin=wpin)
                check("wrap shared branch reuse=pin", r_wc == wpin, r_wc)
                t_wb2, r_wb2 = e.request(wB, pin=wpin)
                check("wrap shared repeat reuse=pin", r_wb2 == wpin, r_wb2)
                check("wrap shared tokens stable", t_wb == t_wb2, (t_wb, t_wb2))
                t_wa0, r_wa0 = e.request(wA, pin=None)
                check("wrap prompt cold reuse=0", r_wa0 == 0, r_wa0)
                t_wa, r_wa = e.request(wA, pin=None)
                check("wrap prompt-end reuse", r_wa == len(wA) - 1, (r_wa, len(wA) - 1))
                check("wrap prompt-end tokens stable", t_wa == t_wa0, (t_wa, t_wa0))
                if e.info.get("drafting") == "off":
                    expect_cold("wrap shared matches cold", t_wb, wB)
                    expect_cold("wrap prompt matches cold", t_wa, wA)


        # 6c. Cross-slot shared prefix block pool (when launched with --prefix-cache-mib N > 0).
        if int(e.info.get("prefix_cache_mib", "0")) > 0 and int(e.info.get("batch_slots", "1")) >= 2:
            p_pin = 256
            p_head = list(range(1000, 1000 + p_pin))
            p_long_a = p_head + [11, 12, 13, 14]
            p_long_b = p_head + [41, 42, 43, 44]
            _, r = e.request(p_long_a, pin=p_pin, slot=0, gen=0)
            check("pool seed slot0 reuse=0", r == 0, r)
            t_pool, r_pool = e.request(p_long_b, pin=p_pin, slot=1, gen=1)
            check("pool cross-slot reuse=pin", r_pool == p_pin, r_pool)
            check("pool cross-slot PP starts at pin", bool(e.prefill_progress) and min(e.prefill_progress) >= p_pin and e.prefill_progress[-1] == len(p_long_b), e.prefill_progress[:4])
            expect_cold("pool cross-slot matches cold", t_pool, p_long_b, gen=1)
            t_a, r_a = e.request(p_long_a, pin=None, gen=1)
            check("pool seed keeps prompt-end checkpoint", r_a == len(p_long_a) - 1, (r_a, len(p_long_a) - 1))
            expect_cold("pool seed prompt-end matches cold", t_a, p_long_a, gen=1)

        # 7. Pin validation.
        for pin_bad in (0, -1, "garbage", "20x", 2147483648, len(A)):
            r = e.request(A, pin=pin_bad)
            check(f"pin validation {pin_bad!r}", isinstance(r, str) and r.startswith("ERR "), r)
        check("engine healthy after bad pins", isinstance(e.request(A), tuple))

        rss1 = e.rss_kib()
        print(f"INFO host_rss_kib before={rss0} after={rss1} delta={(rss1 - rss0)}", flush=True)
    finally:
        e.close()

    # Cold references run after the warm engine has released the card (one
    # engine at a time, as a second model copy does not fit on the card).
    for name, warm_tokens, ids, gen in cold_pending:
        ce = Engine(cmd)
        try:
            r = ce.request(ids, pin=None, gen=gen)
            if isinstance(r, str):
                check(name, False, r)
            else:
                check(name, r[0] == warm_tokens, (warm_tokens, r[0]))
        finally:
            ce.close()

    print(f"RESULT {'PASS' if not failures else 'FAIL'} ({len(failures)} failures, {time.time() - t_all:.1f}s)", flush=True)
    for name, detail in failures:
        print(f"  FAILED {name}: {detail}", flush=True)
    return 0 if not failures else 1


if __name__ == "__main__":
    sys.exit(main())
