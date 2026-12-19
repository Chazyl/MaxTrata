"""Hardware descriptors and multi-GPU planning for CUDA shapes (Inkling-2-Mini).

Pure stdlib and hardware-agnostic: the engine probes the same properties
(compute capability, SMs, cores, clock, VRAM, bandwidth, P2P) and runs the same
cost model.  The planner chooses single-GPU, expert-parallel across all
selected cards, or pipeline layer-split (2..4 cards).  Extend EP_ARCHS when a
new compute capability gains EP kernels (sm_61 is the next candidate).
"""

from __future__ import annotations

import math
from typing import Any, Iterable

MAX_GPUS = 4
MAX_PEERS = MAX_GPUS - 1
EP_ARCHS = (52,)       # sm_61 plugs in here when its EP path is ported


def arch_number(gpu: dict | None) -> int | None:
    """Compute capability x 10 from arch/compute_cap/cc: sm_52, 52, 5.2 -> 52."""
    if not isinstance(gpu, dict):
        return None
    for key in ("arch", "compute_cap", "cc"):
        raw = gpu.get(key)
        if raw is None or isinstance(raw, bool):
            continue
        text = str(raw).strip().lower()
        if text.startswith("sm_"):
            text = text[3:]
        elif text.startswith("sm"):
            text = text[2:]
        if "." in text:
            major, _, minor = text.partition(".")
            if major.isdigit() and minor.isdigit():
                return int(major) * 10 + int(minor)
            continue
        if text.isdigit():
            return int(text) * 10 if len(text) == 1 else int(text)
    return None


def cores_per_sm(cc: int | None) -> int:
    return {
        50: 128, 52: 128, 60: 64, 61: 128, 62: 128, 70: 64, 72: 64, 75: 64,
        80: 64, 86: 128, 87: 128, 89: 128, 90: 128, 120: 128, 121: 128,
    }.get(int(cc or 0), 128)


def _num(gpu: dict, *keys: str) -> float | None:
    for key in keys:
        v = gpu.get(key)
        if v is None or isinstance(v, bool):
            continue
        try:
            f = float(v)
        except (TypeError, ValueError):
            continue
        if math.isfinite(f) and f >= 0:
            return f
    return None


def descriptor(gpu: dict, index: int | None = None) -> dict[str, Any]:
    """Normalized hardware descriptor from a GPU dict (engine JSON or nvidia-smi form)."""
    g = gpu if isinstance(gpu, dict) else {}
    cc = arch_number(g)
    vram_gb = _num(g, "vram_gb", "total_vram_gb")
    if vram_gb is None:
        mib = _num(g, "vram_total_mib", "vram_mib", "total_vram_mib")
        if mib is not None:
            vram_gb = mib / 1024.0
        else:
            b = _num(g, "total_vram_bytes", "total_vram")
            vram_gb = (b / float(1 << 30)) if b is not None else 0.0
    free_gb = _num(g, "free_vram_gb", "vram_free_gb")
    if free_gb is None:
        free_mib = _num(g, "free_vram_mib", "vram_free_mib")
        if free_mib is not None:
            free_gb = free_mib / 1024.0
        else:
            fb = _num(g, "free_vram_bytes", "free_vram")
            free_gb = (fb / float(1 << 30)) if fb is not None else vram_gb
    sms = _num(g, "sm_count", "sms", "multi_processor_count", "multiProcessorCount")
    clock_mhz = _num(g, "clock_mhz", "max_clock_mhz", "clock", "clocks_max_sm")
    if clock_mhz is None:
        khz = _num(g, "clock_khz", "clockRate")
        clock_mhz = (khz / 1000.0) if khz is not None else None
    cores = _num(g, "cuda_cores", "cores")
    if cores is None and sms is not None:
        cps = _num(g, "cores_per_sm")
        cores = sms * (cps if cps is not None else cores_per_sm(cc))
    bw = _num(g, "bandwidth_gbps", "memory_bandwidth_gbps", "bandwidth")
    if bw is None:
        mem_mhz = _num(g, "memory_clock_mhz", "clocks_max_mem")
        if mem_mhz is None:
            mkhz = _num(g, "memory_clock_khz", "memoryClockRate")
            mem_mhz = (mkhz / 1000.0) if mkhz is not None else None
        bus = _num(g, "bus_width_bits", "memory_bus_width", "memoryBusWidth")
        if mem_mhz is not None and bus is not None:
            bw = 2.0 * mem_mhz * (bus / 8.0) / 1000.0
    compute_score = (cores * clock_mhz) if (cores and clock_mhz) else 0.0
    idx = index
    if idx is None:
        try:
            idx = int(g.get("index", 0))
        except (TypeError, ValueError):
            idx = 0
    return {
        "index": idx,
        "name": str(g.get("name") or f"GPU {idx}"),
        "cc": cc,
        "vram_gb": float(vram_gb or 0.0),
        "free_gb": float(free_gb or 0.0),
        "sm_count": int(sms) if sms is not None else None,
        "clock_mhz": float(clock_mhz) if clock_mhz is not None else None,
        "cuda_cores": int(cores) if cores is not None else None,
        "bandwidth_gbps": float(bw) if bw is not None else None,
        "compute_score": float(compute_score),
    }


def lane_weights(descs: list[dict]) -> list[float]:
    """Per-lane cost weight relative to lane 0 (compute cores x clock and memory bandwidth)."""
    if not descs:
        return []
    c0 = float(descs[0].get("compute_score") or 0.0)
    b0 = float(descs[0].get("bandwidth_gbps") or 0.0)
    out: list[float] = []
    for i, d in enumerate(descs):
        c = float(d.get("compute_score") or 0.0)
        b = float(d.get("bandwidth_gbps") or 0.0)
        w = 0.0
        if c0 > 0 and c > 0:
            w = max(w, c0 / c)
        if b0 > 0 and b > 0:
            w = max(w, b0 / b)
        if w <= 0:
            w = 1.0
        w = round(w, 1)
        out.append(max(0.1, min(10.0, w)))
    out[0] = 1.0
    return out


def _p2p_matrix(descs: list[dict], p2p: Any = None) -> list[list[bool]]:
    n = len(descs)
    mat = [[i == j for j in range(n)] for i in range(n)]
    if isinstance(p2p, (list, tuple)):
        for i in range(min(n, len(p2p))):
            row = p2p[i]
            if isinstance(row, (list, tuple)):
                for j in range(min(n, len(row))):
                    mat[i][j] = bool(row[j])
            elif i != 0:
                mat[0][i] = mat[i][0] = bool(row)
        return mat
    # Per-GPU descriptor may carry its own matrix under "p2p".
    for d in descs:
        raw = d.get("p2p") if isinstance(d, dict) else None
        if isinstance(raw, (list, tuple)) and len(raw) == n:
            for i in range(n):
                if isinstance(raw[i], (list, tuple)):
                    for j in range(min(n, len(raw[i]))):
                        mat[i][j] = bool(raw[i][j])
    return mat


def _waterfill(total: float, caps: list[float], weights: list[float]) -> list[float]:
    n = len(caps)
    target = [0.0] * n
    fixed = [False] * n
    fixed_b = 0.0
    for _ in range(n):
        inv_free = sum(1.0 / weights[l] for l in range(n) if not fixed[l])
        if inv_free <= 0:
            break
        srem = max(0.0, total - fixed_b)
        t = srem / inv_free
        any_fixed = False
        for l in range(n):
            if fixed[l]:
                continue
            if t / weights[l] > caps[l]:
                target[l] = caps[l]
                fixed_b += caps[l]
                fixed[l] = True
                any_fixed = True
        if not any_fixed:
            for l in range(n):
                if not fixed[l]:
                    target[l] = t / weights[l]
            break
    return target


def place_experts(n_layers: int, n_experts: int, expert_bytes: float, caps_gb: Iterable[float],
                  weights: Iterable[float], *, order: list[int] | None = None,
                  host_align: float = 0.0) -> dict[str, Any]:
    """Simulate the engine's lane placement (same water-fill + per-layer balance rules).

    Returns lane assignment per expert (0=main, 1..=peer lane, -1=host), byte/count
    totals per lane, host totals and all_fit."""
    caps = [max(0.0, float(c)) for c in caps_gb]
    w = [max(1e-6, float(x)) for x in weights]
    nl = len(caps)
    total_experts = n_layers * n_experts
    eff = [float(expert_bytes)] * total_experts
    lanes = [-1] * total_experts
    used = [0.0] * nl
    count = [0] * nl
    host_bytes = 0.0
    host_count = 0
    total = sum(eff)

    def greedy() -> None:
        nonlocal host_bytes, host_count
        lanes[:] = [-1] * total_experts
        for l in range(nl):
            used[l] = 0.0
            count[l] = 0
        host_bytes = 0.0
        host_count = 0
        seq = list(range(total_experts)) if not order else list(order)
        for di in seq:
            eb = eff[di]
            pick, best = -1, 0.0
            for l in range(nl):
                if used[l] + eb > caps[l] + 1e-9:
                    continue
                nt = (used[l] + eb) * w[l]
                if pick < 0 or nt < best - 1e-9:
                    pick, best = l, nt
            if pick >= 0:
                lanes[di] = pick
                used[pick] += eb
                count[pick] += 1
            else:
                host_bytes += host_align + eb
                host_count += 1

    if total > sum(caps) + 1e-9:
        greedy()
    else:
        target = _waterfill(total, caps, w)
        rem_target = list(target)
        rem_total = total
        for il in range(n_layers):
            base = il * n_experts
            layer_eb = sum(eff[base:base + n_experts])
            if layer_eb <= 0:
                continue
            lb = [rem_target[l] if (il == n_layers - 1 or rem_total <= 0) else rem_target[l] * layer_eb / rem_total
                  for l in range(nl)]
            lused = [0.0] * nl
            indices = list(range(base, base + n_experts))
            left: list[int] = []
            for di in sorted(indices, key=lambda d: (eff[d], d)):
                eb = eff[di]
                if used[0] + eb <= caps[0] + 1e-9 and lused[0] + eb <= lb[0] + 1e-9:
                    lanes[di] = 0
                    used[0] += eb
                    count[0] += 1
                    lused[0] += eb
                else:
                    left.append(di)
            for di in sorted(left, key=lambda d: (-eff[d], d)):
                eb = eff[di]
                pick, best = -1, 0.0
                for l in range(1, nl):
                    if used[l] + eb > caps[l] + 1e-9:
                        continue
                    nt = (used[l] + eb) * w[l]
                    if pick < 0 or nt < best - 1e-9:
                        pick, best = l, nt
                if pick < 0 and used[0] + eb <= caps[0] + 1e-9:
                    pick = 0
                if pick >= 0:
                    lanes[di] = pick
                    used[pick] += eb
                    count[pick] += 1
                    lused[pick] += eb
                else:
                    host_bytes += host_align + eb
                    host_count += 1
            for l in range(nl):
                rem_target[l] = max(0.0, rem_target[l] - lused[l])
            rem_total = max(0.0, rem_total - layer_eb)
        if host_count > 0:
            greedy()
    return {
        "lanes": lanes,
        "used_gb": used,
        "count": count,
        "total_bytes_gb": sum(used) + host_bytes,
        "host_bytes_gb": host_bytes,
        "host_count": host_count,
        "all_fit": host_count == 0,
    }


def plan_gpus(gpus: list[dict] | None, *, model_gb: float | None = None, dense_gb: float = 0.0,
              kv_gb: float = 0.0, reserve_gb: float = 0.0, windows: bool = False,
              p2p: Any = None, force: str | None = None,
              explicit_gpus: str | None = None, explicit_ep_split: str | float | None = None,
              explicit_layer_split: str | None = None, ep_archs: tuple[int, ...] = EP_ARCHS,
              max_gpus: int = MAX_GPUS) -> dict[str, Any]:
    """Choose single-GPU / expert-parallel / layer-split and explain the plan."""
    cards = list(gpus or [])
    all_descs = [descriptor(g, i) for i, g in enumerate(cards)]
    if explicit_gpus:
        wanted: list[int] = []
        for tok in str(explicit_gpus).split(","):
            tok = tok.strip()
            if tok.lstrip("-").isdigit():
                wanted.append(int(tok))
        by_index = {d["index"]: d for d in all_descs}
        descs = []
        for idx in wanted[:max_gpus]:
            if idx in by_index:
                descs.append(by_index[idx])
            else:
                descs.append(descriptor({"index": idx}, idx))
    else:
        descs = all_descs[:max_gpus]
    n = len(descs)
    weights = lane_weights(descs)
    pmat = _p2p_matrix(descs, p2p)
    if n <= 1:
        return {"mode": "single", "n_gpus": max(1, n), "weights": weights[:max(1, n)],
                "flags": [], "p2p": pmat[:1] if pmat else [], "fallback": None,
                "placements": [], "reason": "one GPU", "preserved_flags": ([f"--gpus {explicit_gpus}"] if explicit_gpus else [])}

    same_cc = all(d["cc"] == descs[0]["cc"] for d in descs)
    ep_ok = same_cc and descs[0]["cc"] in ep_archs
    if model_gb is None:
        fits: bool | None = None
        budget = None
    else:
        budget = sum(d["vram_gb"] for d in descs) - reserve_gb * n - dense_gb - kv_gb
        fits = model_gb <= budget + 1e-9
    host_fallback = None
    split: float | None = None
    gpu_spec = str(explicit_gpus) if explicit_gpus else str(n)
    preserved = []
    if explicit_gpus:
        preserved.append(f"--gpus {explicit_gpus}")
    if explicit_ep_split is not None:
        preserved.append(f"--ep-split {explicit_ep_split}")
    if explicit_layer_split:
        preserved.append(f"--layer-split {explicit_layer_split}")

    forced = (force or "").strip().lower()
    if explicit_layer_split:
        mode = "layer_split"
        flags = ["--gpus", gpu_spec, "--layer-split", str(explicit_layer_split)]
        reason = "explicit layer split"
    elif explicit_ep_split is not None:
        if ep_ok:
            mode = "ep"
            try:
                split = float(explicit_ep_split)
            except (TypeError, ValueError):
                split = None
            if fits is False:
                host_fallback = "host"
            flags = ["--gpus", gpu_spec, "--ep-split", str(explicit_ep_split)]
            reason = "explicit expert parallel"
        else:
            mode = "layer_split"
            flags = ["--gpus", gpu_spec, "--layer-split", "auto"]
            reason = "explicit expert parallel needs same EP-capable CC; layer-split fallback"
    elif forced in ("layer_split", "layer-split", "ls"):
        mode = "layer_split"
        flags = ["--gpus", gpu_spec, "--layer-split", "auto"]
        reason = "explicit layer split"
    elif forced in ("ep", "expert-parallel", "expert_parallel"):
        if ep_ok:
            mode = "ep"
            if fits is False:
                host_fallback = "host"
            flags = ["--gpus", gpu_spec]
            reason = "explicit expert parallel"
        else:
            mode = "layer_split"
            flags = ["--gpus", gpu_spec, "--layer-split", "auto"]
            reason = "expert parallel unavailable; layer-split fallback"
    elif forced == "single":
        mode = "single"; n = 1; flags = []; reason = "explicit single GPU"
    elif ep_ok and fits is not False:
        mode = "ep"
        flags = ["--gpus", gpu_spec]
        reason = "same compute capability; experts fit combined VRAM" if fits else "same compute capability (VRAM fit not evaluated)"
    else:
        mode = "layer_split" if n >= 2 else "single"
        flags = ["--gpus", gpu_spec, "--layer-split", "auto"] if mode == "layer_split" else []
        if not same_cc:
            reason = "mixed compute capability"
        elif not ep_ok:
            reason = "expert parallel is not compiled for this architecture"
        elif fits is False:
            reason = "experts do not fit combined VRAM"
        else:
            reason = "layer split"

    if mode == "ep":
        lanes = [{"lane": i, "gpu": descs[i]["index"], "name": descs[i]["name"],
                  "vram_gb": descs[i]["vram_gb"], "weight": weights[i],
                  "transport": "main" if i == 0 else ("p2p" if pmat[0][i] else "pinned-host")}
                 for i in range(n)]
        if fits is False:
            host_fallback = host_fallback or "host/ssd"
        placements = lanes
    elif mode == "layer_split":
        placements = [{"lane": i, "gpu": descs[i]["index"], "name": descs[i]["name"],
                       "vram_gb": descs[i]["vram_gb"], "weight": weights[i],
                       "transport": "stage"} for i in range(n)]
    else:
        placements = []
    return {
        "mode": mode,
        "n_gpus": n,
        "n_peers": max(0, n - 1) if mode == "ep" else 0,
        "weights": weights[:n],
        "flags": flags,
        "p2p": pmat,
        "fits_vram": fits,
        "vram_budget_gb": budget,
        "fallback": host_fallback,
        "split": split,
        "placements": placements,
        "preserved_flags": preserved,
        "reason": reason,
        "windows": bool(windows),
    }


def explain(plan: dict) -> str:
    mode = {"ep": "expert-parallel", "layer_split": "layer-split", "single": "single GPU"}.get(plan.get("mode"), "?")
    parts = [f"{mode} on {plan.get('n_gpus', 1)} GPU(s)"]
    for p in plan.get("placements") or []:
        parts.append(f"GPU{p.get('gpu')}:{p.get('name')} {p.get('vram_gb', 0):.1f}G w={p.get('weight', 1):.1f}"
                     + (f" [{p.get('transport')}]" if p.get("transport") else ""))
    if plan.get("fallback"):
        parts.append(f"fallback={plan['fallback']}")
    if plan.get("preserved_flags"):
        parts.append("explicit " + ",".join(plan["preserved_flags"]))
    parts.append(plan.get("reason", ""))
    return "; ".join(x for x in parts if x)
