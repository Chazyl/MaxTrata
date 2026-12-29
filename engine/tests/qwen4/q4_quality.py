#!/usr/bin/env python3
"""q4_quality.py - repeatable greedy quality baseline for the Qwen4 q4_lite engine.

Runs fixed prompts with deterministic single-token decode (--deterministic, --spec 2,
--suffix-draft 0, thinking-off prompts), records output token ids and the
STRATA_LOGITS_DUMP digest/top-k rows, and checks a stored baseline.  The default
engine path is the exact scalar Q4S activation path; --fast sets STRATA_Q4S_Q8=1
to exercise the opt-in lossy path for comparison.

    python3 -I -B q4_quality.py run --exe BIN --pack DIR --native Compact.gguf \
        --ple-gguf PLE.gguf --profile profile.bin --gpu 0 --out OUT --label p4000-sm61-exact \
        [--record data/q4_quality_baseline.json] [--check data/q4_quality_baseline.json] \
        [--engine-arg ARG ...] [--speculative]
    python3 -I -B q4_quality.py selftest

Needs numpy (like q4_exact.py).  STRATA_LOGITS_DUMP writes one record per verify
window; a plain run fixes T=1 windows so row position is the generated position.
--speculative accepts wider verify windows (for example --engine-arg "--draft"
--engine-arg dflash2 ...): it keeps the last (accepted) logits row for every
emitted position and hashes those rows as the canonical T=1 stream, so the exact
baseline hashes still apply to speculative decoding.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import queue
import re
import struct
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PROMPTS = HERE / "data" / "quality_prompts.json"
MAGIC = 0x53474F4C
HDR = struct.Struct("<iiiiq")
OUT_RE = re.compile(r"^output\s*:\s*(.*)$", re.M)
DECODE_RE = re.compile(r"decode\s+(\d+) tokens in ([\d.]+) ms\s+->\s+([\d.]+) tok/s")
PREFILL_RE = re.compile(r"prefill\s+(\d+) tokens in ([\d.]+) ms\s+->\s+([\d.]+) tok/s")


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def parse_tokens(stdout: str) -> list[int]:
    m = OUT_RE.search(stdout)
    if not m:
        raise ValueError("engine output line 'output  : ...' not found")
    text = m.group(1).strip()
    return [int(x) for x in text.split()] if text else []


def read_records(path: Path):
    raw = path.read_bytes()
    pos = 0
    out = []
    while pos < len(raw):
        if pos + HDR.size > len(raw):
            raise ValueError(f"{path}: truncated record header at {pos}")
        magic, t, nv, rec, base_pos = HDR.unpack_from(raw, pos)
        if magic != MAGIC:
            raise ValueError(f"{path}: byte {pos} magic {magic:#x}, expected {MAGIC:#x} (LOGS)")
        if t <= 0 or nv <= 0 or t > 4096:
            raise ValueError(f"{path}: record {rec}: implausible T={t} n_vocab={nv}")
        nbytes = t * nv * 4
        if pos + HDR.size + nbytes > len(raw):
            raise ValueError(f"{path}: record {rec} truncated")
        a = np.frombuffer(raw, dtype="<f4", count=t * nv, offset=pos + HDR.size).reshape(t, nv)
        for k in range(t):
            out.append((base_pos + k, np.array(a[k], dtype=np.float32, copy=True)))
        pos += HDR.size + nbytes
    return out, sha256_bytes(raw)


def summarize_logits(records):
    positions = [p for p, _ in records]
    rows = np.stack([r for _, r in records], axis=0) if records else np.zeros((0, 0), np.float32)
    top1 = []
    top5 = []
    for i in range(rows.shape[0]):
        row = rows[i]
        if not np.isfinite(row).all():
            raise ValueError(f"non-finite logits in row {i}")
        order = np.argpartition(-row, 4)[:5]
        order = order[np.argsort(-row[order], kind="stable")]
        top1.append(int(order[0]))
        top5.append([[int(j), float(row[j])] for j in order])
    return positions, rows.shape[0], top1, top5


def tokens_digest(tokens) -> str:
    return sha256_bytes((",".join(str(x) for x in tokens)).encode("ascii"))


def speculative_rows(records, pos0, max_new):
    """Last logits row per emitted position (speculative windows also dump rejected rows)."""
    last = {}
    for pos, row in records:
        if pos0 <= pos < pos0 + max_new:
            last[pos] = row
    missing = [p for p in range(pos0, pos0 + max_new) if p not in last]
    if missing:
        raise ValueError(f"speculative dump is missing {len(missing)} emitted position(s), first {missing[0]}")
    return [last[pos0 + i] for i in range(max_new)]


def canonical_records_bytes(rows, pos0):
    """The T=1 dump byte stream (headers and rows) for a canonical position sequence."""
    parts = []
    for i, row in enumerate(rows):
        a = np.asarray(row, dtype="<f4")
        parts.append(HDR.pack(MAGIC, 1, int(a.shape[0]), i, pos0 + i))
        parts.append(a.tobytes())
    return b"".join(parts)


def compare_result(entry, base):
    reasons = []
    if entry["output_tokens"] != base["output_tokens"]:
        a, b = entry["output_tokens"], base["output_tokens"]
        idx = next((i for i in range(min(len(a), len(b))) if a[i] != b[i]), min(len(a), len(b)))
        reasons.append(f"tokens differ at {idx} (got {a[idx:idx + 4]} baseline {b[idx:idx + 4]})")
    if entry["output_sha256"] != base.get("output_sha256"):
        reasons.append("output token digest differs")
    if entry["logits_rows"] != base.get("logits_rows"):
        reasons.append(f"logits rows {entry['logits_rows']} != {base.get('logits_rows')}")
    if entry["logits_sha256"] != base.get("logits_sha256"):
        reasons.append("logits dump digest differs")
    if entry.get("top1_ids") != base.get("top1_ids"):
        a, b = entry.get("top1_ids", []), base.get("top1_ids", [])
        idx = next((i for i in range(min(len(a), len(b))) if a[i] != b[i]), min(len(a), len(b)))
        reasons.append(f"top1 differs at row {idx} (got {a[idx:idx + 4]} baseline {b[idx:idx + 4]})")
    return reasons


def load_prompts(path: Path):
    data = json.loads(path.read_text(encoding="utf-8"))
    return {p["id"]: p for p in data}


def run_prompt(args, prompt, env_extra):
    outdir = Path(args.out)
    outdir.mkdir(parents=True, exist_ok=True)
    pid = prompt["id"]
    ids = [int(x) for x in prompt["prompt_ids"]]
    max_new = args.max_new if args.max_new is not None else int(prompt.get("max_new", 128))
    tokens_file = outdir / f"{pid}.ids.txt"
    tokens_file.write_text(",".join(str(x) for x in ids), encoding="ascii")
    dump = outdir / f"{pid}.logits.bin"
    if dump.exists():
        dump.unlink()
    log = outdir / f"{pid}.stderr.log"
    out = outdir / f"{pid}.stdout.log"

    env = dict(os.environ)
    if args.fast:
        env.pop("STRATA_Q4S_EXACT", None)
        env["STRATA_Q4S_Q8"] = "1"
    else:
        env.pop("STRATA_Q4S_Q8", None)
        env.pop("STRATA_Q4S_EXACT", None)
    env["STRATA_LOGITS_DUMP"] = str(dump)
    for item in args.env or []:
        k, sep, v = item.partition("=")
        if not sep or not k:
            raise SystemExit(f"--env wants KEY=VALUE, got {item!r}")
        env[k] = v

    base_cmd = [
        str(args.exe), "--pack", str(args.pack),
        "--native", str(args.native),
        "--native-dense-gguf", str(args.native_dense_gguf or args.native),
        "--ple-gguf", str(args.ple_gguf),
        "--expert-profile", str(args.profile),
        "--gpu", str(args.gpu),
        "--ple-io", "direct",
        "--expert-cache", "auto",
        "--kv-grow",
        "--prefill", "512",
        "--kv", "int8",
        "--max-context", str(args.max_context),
        "--spec", "2",
        "--suffix-draft", "0",
        "--deterministic",
    ]
    t0 = time.time()
    decode_tps = prefill_tps = None
    if args.serve:
        cmd = base_cmd + ["--serve", "--eos-ids", "999999999", *args.engine_arg]
        with open(out, "w", encoding="utf-8") as fo, open(log, "wb") as fe:
            proc = subprocess.Popen(cmd, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=fe,
                                    text=True, bufsize=1)
            lines = queue.Queue()

            def pump():
                for line in proc.stdout:
                    lines.put(line.rstrip("\n"))
                lines.put(None)

            threading.Thread(target=pump, daemon=True).start()
            deadline = time.time() + args.timeout
            ready = False
            tokens = []
            done = None
            while time.time() < deadline:
                try:
                    line = lines.get(timeout=min(0.5, max(0.05, deadline - time.time())))
                except queue.Empty:
                    if proc.poll() is not None:
                        break
                    continue
                if line is None:
                    break
                fo.write(line + "\n")
                fo.flush()
                if line.startswith("READY"):
                    ready = True
                    break
                if line.startswith("ERR"):
                    raise SystemExit(f"{pid}: engine: {line}")
            if ready:
                proc.stdin.write(f"GEN {max_new} {','.join(str(x) for x in ids)}\n")
                proc.stdin.flush()
                while time.time() < deadline:
                    try:
                        line = lines.get(timeout=min(0.5, max(0.05, deadline - time.time())))
                    except queue.Empty:
                        if proc.poll() is not None:
                            break
                        continue
                    if line is None:
                        break
                    fo.write(line + "\n")
                    fo.flush()
                    if line.startswith("T "):
                        tokens.append(int(line.split()[1]))
                    elif line.startswith("ERR"):
                        raise SystemExit(f"{pid}: engine: {line}")
                    elif line.startswith("DONE"):
                        done = line.split()
                        break
            try:
                proc.stdin.close()
            except OSError:
                pass
            try:
                rc = proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
                rc = proc.wait()
        elapsed = time.time() - t0
        tail = log.read_text(encoding="utf-8", errors="replace").splitlines()[-20:]
        if rc != 0:
            raise SystemExit(f"{pid}: engine exited {rc}\n" + "\n".join(tail))
        if not ready:
            raise SystemExit(f"{pid}: engine did not become READY\n" + "\n".join(tail))
        if done is None or len(done) < 5:
            raise SystemExit(f"{pid}: serve request did not finish\n" + "\n".join(tail))
        produced, prompt_tokens, prompt_ms, decode_ms = int(done[1]), int(done[2]), float(done[3]), float(done[4])
        if produced != len(tokens) or len(tokens) != max_new:
            raise SystemExit(f"{pid}: expected {max_new} output tokens, got {len(tokens)} (DONE {produced})")
        decode_tps = 1000.0 * len(tokens) / decode_ms if decode_ms > 0 else None
        prefill_tps = 1000.0 * prompt_tokens / prompt_ms if prompt_ms > 0 else None
        stdout = out.read_text(encoding="utf-8", errors="replace")
    else:
        cmd = base_cmd + ["--tokens-file", str(tokens_file), "--max-new", str(max_new), *args.engine_arg]
        with open(out, "wb") as fo, open(log, "wb") as fe:
            proc = subprocess.run(cmd, env=env, stdout=fo, stderr=fe, timeout=args.timeout)
        elapsed = time.time() - t0
        stdout = out.read_text(encoding="utf-8", errors="replace")
        if proc.returncode != 0:
            tail = log.read_text(encoding="utf-8", errors="replace").splitlines()[-20:]
            raise SystemExit(f"{pid}: engine exited {proc.returncode}\n" + "\n".join(tail))
        tokens = parse_tokens(stdout)
    if not dump.is_file() or dump.stat().st_size == 0:
        raise SystemExit(f"{pid}: STRATA_LOGITS_DUMP is missing or empty ({dump})")
    records, logits_sha = read_records(dump)
    if args.speculative:
        pos0 = len(ids) - 1
        try:
            chosen = speculative_rows(records, pos0, max_new)
        except ValueError as exc:
            raise SystemExit(f"{pid}: {exc}")
        records = [(pos0 + i, row) for i, row in enumerate(chosen)]
        logits_sha = sha256_bytes(canonical_records_bytes(chosen, pos0))
    positions, rows, top1, top5 = summarize_logits(records)
    if rows != max_new:
        raise SystemExit(f"{pid}: expected {max_new} decode logits rows, got {rows}")
    if positions and positions[0] != len(ids) - 1:
        raise SystemExit(f"{pid}: first logits position {positions[0]} != last prompt position {len(ids) - 1}")
    if len(tokens) != max_new:
        raise SystemExit(f"{pid}: expected {max_new} output tokens, got {len(tokens)}")
    stderr_txt = log.read_text(encoding="utf-8", errors="replace")
    if not args.serve:
        summary_txt = stdout + "\n" + stderr_txt
        dm = DECODE_RE.search(summary_txt)
        pm = PREFILL_RE.search(summary_txt)
        decode_tps = float(dm.group(3)) if dm else None
        prefill_tps = float(pm.group(3)) if pm else None
    result = {
        "id": pid,
        "prompt_tokens": len(ids),
        "prompt_sha256": tokens_digest(ids),
        "max_new": max_new,
        "output_tokens": tokens,
        "output_sha256": tokens_digest(tokens),
        "logits_rows": rows,
        "logits_positions": [int(positions[0]), int(positions[-1])] if positions else [],
        "logits_sha256": logits_sha,
        "top1_ids": top1,
        "final_top5": top5[-1] if top5 else [],
        "decode_tok_s": decode_tps,
        "prefill_tok_s": prefill_tps,
        "elapsed_s": round(elapsed, 2),
        "fast": bool(args.fast),
    }
    if args.keep_logits:
        result["logits_file"] = str(dump)
    else:
        dump.unlink(missing_ok=True)
        result["logits_file"] = None
    (outdir / f"{pid}.json").write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    return result


def load_baseline(path: Path):
    if not path.is_file():
        return {"format": "q4_quality_baseline_v1", "baselines": {}}
    doc = json.loads(path.read_text(encoding="utf-8"))
    if doc.get("format") != "q4_quality_baseline_v1":
        raise SystemExit(f"{path}: unexpected baseline format {doc.get('format')!r}")
    return doc


def record_baseline(path: Path, label: str, results, args):
    doc = load_baseline(path)
    bl = doc["baselines"].setdefault(label, {"prompts": {}})
    bl["conditions"] = {
        "flags": "--deterministic --spec 2 --suffix-draft 0 --kv int8 --max-context %d --prefill 512 --expert-cache auto --kv-grow --ple-io direct" % args.max_context,
        "fast_env": bool(args.fast),
        "engine": str(args.exe),
        "prompts_file": str(args.prompts),
    }
    if args.engine_arg or args.speculative or args.serve:
        bl["conditions"]["engine_args"] = list(args.engine_arg)
        bl["conditions"]["speculative"] = bool(args.speculative)
    if args.serve:
        bl["conditions"]["serve"] = True
        bl["conditions"]["gpu"] = str(args.gpu)
    for r in results:
        keep = {k: r[k] for k in ("prompt_tokens", "prompt_sha256", "max_new", "output_tokens", "output_sha256",
                                  "logits_rows", "logits_sha256", "top1_ids", "final_top5")}
        bl["prompts"][r["id"]] = keep
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(doc, indent=1, sort_keys=True) + "\n", encoding="utf-8")


def cmd_run(a):
    prompts = load_prompts(Path(a.prompts))
    selected = a.select.split(",") if a.select else list(prompts)
    for pid in selected:
        if pid not in prompts:
            raise SystemExit(f"unknown prompt id {pid!r}; have {', '.join(prompts)}")
    results = [run_prompt(a, prompts[pid], a.env) for pid in selected]
    for r in results:
        print(f"{r['id']:<16} tokens={len(r['output_tokens'])} rows={r['logits_rows']} "
              f"decode={r['decode_tok_s']} tok/s logits={r['logits_sha256'][:16]} tokens_sha={r['output_sha256'][:16]}")
    if a.record:
        record_baseline(Path(a.record), a.label, results, a)
        print(f"recorded {len(results)} prompt(s) under {a.label} in {a.record}")
    rc = 0
    if a.check:
        doc = load_baseline(Path(a.check))
        bl = doc["baselines"].get(a.label)
        if bl is None:
            raise SystemExit(f"{a.check}: no baseline label {a.label!r}")
        for r in results:
            base = bl["prompts"].get(r["id"])
            if base is None:
                print(f"CHECK {r['id']}: FAIL (not in baseline)")
                rc = 1
                continue
            reasons = compare_result(r, base)
            if reasons:
                rc = 1
                print(f"CHECK {r['id']}: FAIL: " + "; ".join(reasons))
            else:
                print(f"CHECK {r['id']}: pass")
    return rc


def write_records(path: Path, rows):
    arr = np.asarray(rows, dtype="<f4")
    with open(path, "wb") as f:
        for rec, row in enumerate(arr):
            f.write(HDR.pack(MAGIC, 1, row.shape[0], rec, rec + 7))
            f.write(row.tobytes())


def cmd_selftest(_a):
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "x.bin"
        r0 = np.array([0.1, 2.0, -1.0, 0.5, 3.0], dtype="<f4")
        r1 = np.array([1.0, 0.2, 0.3, 0.4, 0.5], dtype="<f4")
        write_records(p, [r0, r1])
        recs, h = read_records(p)
        pos, rows, top1, top5 = summarize_logits(recs)
        assert pos == [7, 8] and rows == 2
        assert top1 == [4, 0], top1
        assert top5[0][0][0] == 4 and top5[1][0][0] == 0
        e = {"output_tokens": [4, 0], "output_sha256": tokens_digest([4, 0]), "logits_rows": 2,
             "logits_sha256": h, "top1_ids": [4, 0]}
        assert not compare_result(e, e)
        bad = dict(e, output_tokens=[4, 1])
        assert compare_result(bad, e) and "tokens differ at 1" in compare_result(bad, e)[0]
        assert len(h) == 64
        r2 = np.array([0.0, 0.1, 0.2, 0.3, 0.4], dtype="<f4")
        recs2 = [(7, r0), (8, r1), (8, r2), (9, r0)]
        chosen = speculative_rows(recs2, 7, 3)
        assert len(chosen) == 3 and np.array_equal(chosen[1], r2)
        canon = canonical_records_bytes(chosen, 7)
        p2 = Path(td) / "y.bin"
        write_records(p2, chosen)
        assert canon == p2.read_bytes() and sha256_bytes(canon) == sha256_bytes(p2.read_bytes())
        try:
            speculative_rows(recs2, 7, 4)
            raise AssertionError("missing position was not rejected")
        except ValueError:
            pass
    print("selftest: pass")
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sp = ap.add_subparsers(dest="cmd", required=True)
    r = sp.add_parser("run")
    r.add_argument("--exe", required=True)
    r.add_argument("--pack", required=True)
    r.add_argument("--native", required=True)
    r.add_argument("--native-dense-gguf", default=None)
    r.add_argument("--ple-gguf", required=True)
    r.add_argument("--profile", required=True)
    r.add_argument("--gpu", default="0")
    r.add_argument("--prompts", default=str(PROMPTS))
    r.add_argument("--select", default=None, help="comma-separated prompt ids (default: all)")
    r.add_argument("--max-new", type=int, default=None)
    r.add_argument("--max-context", type=int, default=4096)
    r.add_argument("--out", required=True)
    r.add_argument("--label", default=None)
    r.add_argument("--fast", action="store_true", help="set STRATA_Q4S_Q8=1 (opt-in lossy Q8 activation path)")
    r.add_argument("--env", action="append", default=[], help="extra KEY=VALUE environment")
    r.add_argument("--engine-arg", action="append", default=[], help="extra engine argument (repeatable; e.g. --draft dflash2 flags)")
    r.add_argument("--speculative", action="store_true", help="keep the last row per emitted position when windows are wider than T=1")
    r.add_argument("--serve", action="store_true", help="drive the engine with --serve/GEN (needed for --layer-split)")
    r.add_argument("--keep-logits", action="store_true", help="keep the raw STRATA_LOGITS_DUMP files")
    r.add_argument("--record", default=None)
    r.add_argument("--check", default=None)
    r.add_argument("--timeout", type=float, default=900.0)
    s = sp.add_parser("selftest")
    a = ap.parse_args(argv)
    if a.cmd == "selftest":
        return cmd_selftest(a)
    if a.label is None:
        a.label = "fast" if a.fast else "exact"
    return cmd_run(a)


if __name__ == "__main__":
    sys.exit(main())
