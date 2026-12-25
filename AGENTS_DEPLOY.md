# Agent deployment and sm_52 / sm_61 tuning guide

This is the fast path for an agent deploying MaxTrata on NVIDIA Maxwell
2nd-gen (`sm_52`) and Pascal (`sm_61`) GPUs. **Supported model today:** Inkling 2
Mini (`SQ-10` `.strata` pack validated) only. **Upcoming:** Qwen4-35B-A3B is
planned for both `sm_52` and `sm_61` (not supported or validated yet). MaxTrata
ports Strata's `strata-inkling` Inkling 2 Mini kernel families to a dual-arch
`sm_52 + sm_61` fatbin; `sm_52` remains the regression gate and `sm_61` adds
native `__dp4a` (SASS `IDP.4A.S8.S8`). It complements the project
[README](README.md); use the release asset for deployment and build from source
only when needed.

## 1. Check the machine first

Requirements:

- Linux or Windows x86-64, NVIDIA compute capability **5.2** (`sm_52`, Maxwell
  GM204/GM206) or **6.1** (`sm_61`, Pascal GP104/P4000); not `sm_50`/`sm_53` or
  `sm_60`
- CUDA 12.8 or 12.9 runtime/cuBLAS (CUDA 13 cannot compile or target Maxwell)
- NVIDIA driver tested here: `580.196.07`; newer R580-series drivers are expected
- Inkling 2 Mini SQ-10 `.strata` pack (~10.47 GB) — not bundled
- Enough combined VRAM and system RAM; the tested Z440 had P4000 8 GB + M5000
  8 GB + M2000 4 GB and 22.5 GiB RAM

Check the selected cards and their CUDA indices **first**:

```sh
./MaxTrata-<version>-linux-x86_64-sm52-sm61/bin/strata-inkling --gpu-probe
```

On Windows use `MaxTrata-<version>-windows-x86_64-sm52-sm61\bin\strata-inkling.exe --gpu-probe`.
Set environment variables in PowerShell with `$env:STRATA_INK_Q8ROW_F32 = "1"`
instead of `export`.

The JSON prints each CUDA device's name, `cc`, SMs, CUDA cores, clock,
VRAM, bandwidth and P2P matrix. Use those CUDA indices with `--gpus`. Do not
assume `nvidia-smi` indices match CUDA order. On the dual-arch Z440 rig
(`--gpu-probe`, driver 580.196.07):

| CUDA ordinal | Card | cc | SMs | Cores | Clock | VRAM | Bandwidth |
|---:|---|---:|---:|---:|---:|---:|---:|
| 0 | Quadro P4000 | 6.1 | 14 | 1792 | 1480 MHz | 7.9 GiB | 243.3 GB/s |
| 1 | Quadro M5000 | 5.2 | 16 | 2048 | 1038 MHz | 7.9 GiB | 211.5 GB/s |
| 2 | Quadro M2000 | 5.2 | 6 | 768 | 1162 MHz | 3.9 GiB | 105.7 GB/s |

`cudaDeviceCanAccessPeer` is 0 for every pair (all PHB), so EP transports fall
back to pinned host; layer-split handoffs also go through host memory. Note the
CLI distinction: `--gpu N` selects ordinal `N` for a single GPU, while a bare
`--gpus 1` means "one GPU" (ordinal 0); use `--gpus 0,1` or `--gpus 1,0` for
explicit ordinal lists.

Typical cards: Quadro P4000 (8 GB, `sm_61`), M5000 (8 GB, 2048 cores, 211 GB/s)
and M2000 (4 GB, 768 cores, 105 GB/s) were physically tested. Any other 5.2 or
6.1 card uses the same dual-arch build and planner, subject to VRAM/RAM.

## 2. Deploy from a release (recommended)

A `v*` tag publishes the Linux and Windows dual-arch `sm_52` + `sm_61` archives
with SHA-256 checksums on the GitHub release page:

```sh
VERSION=0.2.4
BASE="https://github.com/Chazyl/MaxTrata/releases/download/v${VERSION}"
curl -fLO "${BASE}/MaxTrata-${VERSION}-linux-x86_64-sm52-sm61.tar.gz"
curl -fLO "${BASE}/MaxTrata-${VERSION}-linux-x86_64-sm52-sm61.tar.gz.sha256"
sha256sum -c "MaxTrata-${VERSION}-linux-x86_64-sm52-sm61.tar.gz.sha256"
tar -xzf "MaxTrata-${VERSION}-linux-x86_64-sm52-sm61.tar.gz"
ENGINE="./MaxTrata-${VERSION}-linux-x86_64-sm52-sm61/bin/strata-inkling"
```

Windows (`PowerShell`):

```powershell
$VERSION = "0.2.4"
$BASE = "https://github.com/Chazyl/MaxTrata/releases/download/v$VERSION"
Invoke-WebRequest "$BASE/MaxTrata-$VERSION-windows-x86_64-sm52-sm61.zip" -OutFile "MaxTrata-$VERSION-windows-x86_64-sm52-sm61.zip"
Invoke-WebRequest "$BASE/MaxTrata-$VERSION-windows-x86_64-sm52-sm61.zip.sha256" -OutFile "MaxTrata-$VERSION-windows-x86_64-sm52-sm61.zip.sha256"
# Compare the printed SHA-256 with the first field of the .sha256 file, then:
Expand-Archive "MaxTrata-$VERSION-windows-x86_64-sm52-sm61.zip"
```

The Linux binary dynamically uses CUDA 12 runtime/cuBLAS libraries; install the
CUDA 12 runtime (or run inside an `nvidia/cuda:12.8.1-*-ubuntu24.04` container)
and a suitable driver on the host. The Windows archive includes the CUDA 12
runtime/cuBLAS DLLs when present in the build toolkit. The Windows package is
CI-built and has not yet been validated on physical Maxwell hardware.

If the release does not exist yet, download the matching artifact
(`MaxTrata-<version>-linux-x86_64-sm52-sm61` or
`MaxTrata-<version>-windows-x86_64-sm52-sm61`) from the **Maxwell release** GitHub
Actions run, or build from source.

## 3. Build from source (fallback)

```sh
cmake -S engine -B build -G Ninja \
  -DCMAKE_CUDA_COMPILER=/usr/local/cuda-12.8/bin/nvcc \
  -DSTRATA_ENABLE_CUDA=ON \
  -DSTRATA_INK_MAXWELL=ON \
  -DCMAKE_CUDA_ARCHITECTURES="52-real;61-real" \
  -DSTRATA_INK_CUDA_ARCHS="52-real;61-real" \
  -DSTRATA_BUILD_TESTS=OFF \
  -DCMAKE_BUILD_TYPE=Release
cmake --build build --target strata-inkling -j"$(nproc)"
./build/src/inkling2/strata-inkling --version
```

Omitting both architecture flags with `STRATA_INK_MAXWELL=ON` also defaults to
`52-real;61-real`. To build the strict sm_52-only regression gate, set both to
`52-real` (only real-only `sm_52` and `sm_61` with `sm_52` present are accepted;
no PTX). `cuobjdump -lelf` then lists `sm_52` + `sm_61` cubins; `IDP.4A` appears
only in the `sm_61` SASS (`dp4a_i8` selects `__dp4a` at `__CUDA_ARCH__ >= 610`
and 4x `vmad` on `sm_52`).

On Windows, run the same CMake flags from an x64 Native Tools / Visual Studio
developer PowerShell with Ninja, setting
`-DCMAKE_CUDA_COMPILER="$env:CUDA_PATH\bin\nvcc.exe"` and
`-DCUDAToolkit_ROOT="$env:CUDA_PATH"`. The release workflow builds Linux in
`nvidia/cuda:12.8.1-devel-ubuntu24.04` and Windows on `windows-2022` with CUDA
12.8.1 with `-DCMAKE_CUDA_ARCHITECTURES="52-real;61-real"` and
`-DSTRATA_INK_CUDA_ARCHS="52-real;61-real"`, so the release archives carry only
real `sm_52` + `sm_61` SASS (no PTX) and mixed-arch EP works from a release
binary. `STRATA_INK_MAXWELL=ON` forces the f32-safe Maxwell/Pascal path; do
not add CUDA 13 or newer architectures.

## 4. Launch with maximum sm_52 throughput

Set the two opt-in Maxwell flags and use the GPU layout that matches the cards:

```sh
export MODEL=/path/to/Inkling-2-Mini-SQ-10.strata
export STRATA_INK_Q8ROW_F32=1       # fast Q8ROW dense decode (+~15%)
export STRATA_INK_HEAD_SCREEN=1     # screened head path

# 3 mixed cards (best measured on the Z440 rig: P4000 + M5000 + M2000)
./MaxTrata-0.2.4-linux-x86_64-sm52-sm61/bin/strata-inkling --serve \
  --native "$MODEL" --gpus 0,1,2 \
  --ctx 4096 --kv fp16 --draft on
```

| Selected GPUs (dual-arch Z440 ordinals) | Recommended launch |
|---|---|
| 1 (P4000 8 GB) | `--gpu 0 --draft off` — SQ-10 spills experts to host; single-GPU draft-on hits the pre-existing CUDA 901 graph-capture error |
| 1 (M5000 8 GB) | `--gpu 1 --draft off` — same single-GPU host spill / draft-on caveat |
| 2 same-CC sm_52 (M5000 + M2000) | `--gpus 1,2 --ep-split 0.28` (or omit `--ep-split`); EP, draft-on works and is faster |
| 2 mixed (P4000 + M5000) | `--gpus 0,1` or `--gpus 1,0` — planner picks all-VRAM-expert **mixed EP** across pinned-host transport; 37.6 / 36.5 tok/s fresh. At 4K all global K/V is in VRAM; at 16K the first 5,120 positions stay in VRAM and the tail maps to host |
| 3 mixed (P4000 + M5000 + M2000) | `--gpus 0,1,2` — mixed EP, all-VRAM experts and KV; 38.7 tok/s fresh, 287.3 ppts / 38.1 tok/s at 2630 |
| 3+ | Omit `--ep-split` and let the hardware planner choose; it picks cost-weighted EP for any supported sm_52/sm_61 mix that fits, and falls back to layer split when it does not. Explicit `--ep-split 0.28` keeps the legacy placement and old digests |

- Explicit `--layer-split` / `--layer-split auto` forces layer split (useful
  for A/B against mixed EP; `0,1` fresh LS is ~31.9 tok/s, ~35% slower prefill
  at 1024/2630, 189.8 ppts at 7848). Explicit `--ep-split` forces EP when the
  cards fit; an explicit split on 2-3 cards preserves the measured legacy
  placement. Check the `hardware plan:` line at startup for mode, weights and
  transport.
- `--ep-split 0.28` preserves the measured legacy 3-GPU placement; omitting it
  uses the newer hardware probe/cost-weighted planner. Keep an explicit split
  when reproducing README benchmark numbers and token digests.
- `--draft on` enables greedy DSpark verification plus prompt-lookup drafting.
  Use it on 2+ GPUs; `--draft off` gives plain decode and avoids all draft work.
- Use `--ctx` equal to the workload's needed context. A larger `--ctx` reserves
  more K/V memory and can move global K/V off the main card.
- `--kv fp16` is the default and safest quality. `--kv fp8` (or
  `STRATA_INK_KV_FP8=1` for auto) is **opt-in, lossy**, and mainly helps long
  context/memory pressure.

### Settings that matter

| Setting | Default | Use it for |
|---|---:|---|
| `STRATA_INK_Q8ROW_F32=1` | off (opt-in) | Always enable on sm_52; fast dense decode |
| `STRATA_INK_HEAD_SCREEN=1` | off (opt-in) | Always enable; screened top-k head |
| `STRATA_INK_DSPARK_MAXDRAFT` | 1 below 2048, 2 from 2048 | Keep 1 at short context; 2 wins at long context (p7848 +4-7%, p2630 neutral-to-+1.5%); long-context tokens can differ from 1 |
| `STRATA_INK_DSPARK_ROWS=4` | 4 on Maxwell | Keep 4; 8 is slower |
| `STRATA_INK_PROMPT_LOOKUP` | on | Leave on for repeated/suffix prompts; set `0` to disable |
| `STRATA_INK_LOOKUP_MAXDRAFT` | 15 | Leave default for lookup matches |
| `STRATA_INK_HOTSWAP=1` or `auto` | off (opt-in) | Long 3-GPU prefill; +prefill, small decode effect. `auto` = only on the 3-GPU all-VRAM plan at 16K+ context or with 4+ serve slots |
| `STRATA_INK_EP_PLACE=1` | off (opt-in) | Expected-work expert placement; faster prefill but changes cross-lane summation/token stream |
| `--prefix-cache-mib N|auto` | 0 in the engine (the Terminal passes `auto`) | Cross-slot shared-prefix pool in host RAM (CUDA, no layer split); 256-token block ~52-54 MiB. `auto` sizes it from free RAM (at most 1024 MiB, off without headroom) |
| `STRATA_INK_ASYNC_PROMPT_CKPT=1` | off (opt-in) | Single-pass prompt checkpoint capture; removes the `prompt_len-1` split |
| `STRATA_INK_ASYNC_CKPT_SAVE=0` | on (CUDA) | Restore synchronous checkpoint copies for testing/debugging |
| `STRATA_INK_PROF=1`, `STRATA_INK_HEAD_PROF=1`, `STRATA_INK_DSPARK_PROF=1` | off | Phase diagnostics; do not leave enabled for production throughput |
| `STRATA_INK_BENCH_CAND=1` | off | Only with `--bench`, never in serving |

Do **not** enable `STRATA_INK_EP_HARD=1` (strict peer cap): it measured slower.
Do not spend time on cache-policy hints (`.cg`/`.cs`/`__ldg`), forced CUDA
graphs on ep3, or nvdriver tweaks; they were neutral/worse or out of scope on
this hardware.

## 5. Operationally useful tricks

- **Use 3 GPUs when available** and let the planner place experts in VRAM; keep
  enough combined VRAM for the model and K/V. The M5000 is roughly 2.4× faster
  per byte than an M2000 on this rig, so the planner weights placement.
- **Mixed pairs now run EP by default.** P2P is still 0 on the tested rig, so
  mixed EP uses pinned-host pair transport. Two-card `0,1` reserves the unembed
  screen and a 4K-token global K/V window on the primary card when the peer can
  still hold every expert: at 4K all global K/V is in VRAM, and at 16K the
  first 5,120 positions stay in VRAM (the 11,264-position tail, 352 MiB, maps
  to host), so 1024/2630/4096 prompts decode from VRAM. Cooled `--ctx 16384`,
  draft off measured `0,1` 1024 270.0 ppts / 37.85 tok/s, 2630 263.1 ppts /
  38.15 tok/s, 4096 prompt 267.3 ppts / 37.5 tok/s and 7848 prefill 258.3 ppts
  (digest `9b15fed64ef16980`). `--kv-offload off` no longer clamps `0,1` to 256
  tokens (a 16K startup auto-sizes to about 12.5K). `--gpu-probe` shows the P2P
  matrix.
- **Long prompts or multi-slot serve:** on 3 Maxwell GPUs with a long context or 4+ serve slots, try
  `STRATA_INK_HOTSWAP=auto` (or `=1`; opt-in, 3-GPU all-VRAM path). If token output changes
  compared with a strict baseline, that is expected from placement/summation
  order; do not use opt-in placement when bit-identical cross-run output is
  required.
- **Repeated prompts:** keep prompt lookup enabled; for single-slot greedy
  generation it drafts repeated suffix tokens and is much faster than plain
  decode. It does not apply to batched/multi-slot requests.
- **Thermals:** sustained 16K prefill heats the M2000s and throttles clocks.
  Cool between A/B runs and compare like-for-like temperatures; do not judge a
  configuration from a hot run.
- **Quality / parity:** `--spec-check 32` prints the pre-existing `DIFFERS`
  result from M=2..8 rounding; speculative-vs-plain was identical on sm_52 EP
  (`1,2`), mixed LS (`0,1`) and mixed EP (`0,1,2`), but one mixed EP `0,1` run
  flipped at token 28 (pre-existing mixed-config near-tie). FP8 K/V is lossy.
  Mixed EP changes cross-lane reduction order, so do not require tokens to
  match single-GPU or other placements. See the README limits and release notes.

## 6. Minimal smoke checks for an agent

```sh
ENGINE=./MaxTrata-0.2.4-linux-x86_64-sm52-sm61/bin/strata-inkling
"$ENGINE" --version
"$ENGINE" --gpu-probe
# Start the server, wait for READY on stdout, then stop after a request:
STRATA_INK_Q8ROW_F32=1 STRATA_INK_HEAD_SCREEN=1 \
  "$ENGINE" --serve --native "$MODEL" --gpus 0,1,2 --ep-split 0.28 \
  --ctx 4096 --kv fp16 --draft on
```

For quick benchmark sanity (no serving client needed):

```sh
STRATA_INK_Q8ROW_F32=1 STRATA_INK_HEAD_SCREEN=1 STRATA_INK_BENCH_CAND=1 \
  "$ENGINE" --bench --native "$MODEL" --gpus 0,1,2 --ep-split 0.28 \
  --ctx 256 --prompt-len 96 --gen 150 --kv fp16 --draft off
```

Expected measured range on the Z440 rig (fresh 36-token prompt, `ctx 4096`,
FP16 K/V, greedy, draft off): **~37 tok/s mixed EP with 2 GPUs**, **~39 tok/s
mixed EP with 3 GPUs**, **~30-35 tok/s mixed layer split**, M5000 only ~24
tok/s, P4000 only ~26 tok/s. Lookup `GEN 32` measured 54.8 tok/s on sm_52 EP
`1,2` and 72.8-84.9 tok/s on mixed EP. Exact numbers vary a few percent with
clock/thermal state.

## 7. Dual-arch P4000 validation (measured on the Z440 rig)

Dual-arch fatbin `52-real;61-real` built with CUDA 12.8.93, driver 580.196.07,
`STRATA_INK_Q8ROW_F32=1 STRATA_INK_HEAD_SCREEN=1`, `--kv fp16`, `--ctx 4096`
(16384 for long prompts), greedy, 1 rep per cell. CUDA ordinals are in
section 1; P4000 ran up to 71 C at 1695-1708 MHz and M5000 up to 70 C at
1126 MHz in these runs (no throttle observed).

| Configuration | Workload | Result |
|---|---|---|
| P4000 only (`--gpus 0`, sm_61) | fresh 36 tok, GEN32 / GEN64, draft off | 26.2 / 26.0 tok/s |
| P4000 only | 1024 / 2630 tok, GEN32, draft off | 186.5 / 174.7 ppts; decode 24.1 / 24.8 tok/s |
| P4000 only | 7848 tok (`long8k`), GEN1, ctx 16K | 49.77 s (157.7 ppts); 71 C at 1695-1708 MHz |
| M5000 only (`--gpu 1`, sm_52) | fresh 36 tok, GEN32, draft off | 23.9 tok/s |
| M5000 + M2000 (`--gpus 1,2`, sm_52 EP) | fresh 36 tok, GEN32, draft off | 29.1 tok/s; 1024/2630 128.3 / 126.8 ppts |
| M5000 + M2000 | lookup prompt, GEN32, draft on | 54.8 tok/s, `[Lookup] steps=6 matched=3 drafted=22 acc=22` |
| P4000 + M5000 (`--gpus 0,1`, mixed EP) | fresh GEN32 / 1024 / 2630, draft off | 37.6 tok/s; 273.0 / 259.4 ppts; decode 31.8 / 25.3 tok/s |
| P4000 + M5000 (`--gpus 0,1`, mixed EP) | 7848 tok, GEN1, ctx 16K | 32.11 s (244.4 ppts) |
| P4000 + M5000 (`--gpus 0,1`, mixed EP, two-card K/V reserve) | 1024 / 2630 / 4096 prompt, GEN32; 7848 GEN1, ctx 16K | 270.0 / 263.1 / 267.3 ppts; decode 37.85 / 38.15 / 37.5 tok/s; 7848 258.3 ppts (digest `9b15fed64ef16980`) |
| P4000 + M5000 (`--gpus 0,1`, mixed EP) | lookup prompt, GEN32, draft on | 80.4 tok/s, `acc=22/22`; `--gpus 1,0`: 72.8 tok/s |
| P4000 + M5000 (`--gpus 1,0`, mixed EP) | fresh 36 tok, GEN32, draft off | 36.5 tok/s |
| P4000 + M5000 + M2000 (`--gpus 0,1,2`, mixed EP) | fresh / 2630 / lookup | 38.7 tok/s; 287.3 ppts / 38.1 tok/s; 84.9 tok/s (`acc=22/22`) |
| P4000 + M5000 (`--gpus 0,1`, explicit LS) | fresh / 1024 / 2630 / 7848 | 31.9 tok/s; 202.6 ppts; 193.8 ppts/31.8 tok/s; 189.8 ppts |
| mixed LS `--gpus 1,0` / `0,1,2` (explicit) | fresh 36 tok, GEN32, draft off | 34.6 / 29.9 tok/s (old baseline 34.5 / 30.4) |

Mixed EP `0,1` and `0,1,2` had 0 host experts and 0 raw p2p; plan weights were
`1.0/1.2` and `1.0/1.2/3.0`. The two-card K/V reserve keeps all global K/V in
VRAM at 4K and the first 5,120 positions at 16K (352 MiB host tail for the
rest); `--kv-offload off` auto-sizes a 16K startup to about 12.5K tokens.
Three-card mixed EP keeps K/V in VRAM. Lookup output hash (FNV-1a-64) was
`20a8dce43041063e` across sm_52 EP and all three mixed EP orders.

`--spec-check 32` was identical (speculative vs plain) on sm_52 EP (`1,2`),
mixed LS (`0,1`) and mixed EP (`0,1,2`); mixed EP `0,1` flipped at token 28 in
one run (plain 168294, speculative 183417), the pre-existing mixed-config
near-tie. Plain B=1 twice had identical tokens; `DIFFERS` still comes from
M=2..8 window rounding. Single-GPU `--draft on` and `--spec-check 32` hit the
pre-existing CUDA 901 graph-capture error on both sm_52 and sm_61, so prompt
lookup and spec-check are validated on 2+ GPUs.

**Numeric parity:** `__dp4a` (sm_61) and 4x `vmad` (sm_52) are bit-exact for
the <=64 int8*int8 dot sums used here. With `STRATA_INK_EXACT=1`,
`--cpu-prefill off` and `STRATA_INK_TIER=0` (removing hybrid/CPU-lane
nondeterminism), P4000 `--gpus 0` and M5000 `--gpu 1` produced **identical**
32-token streams (`bd3ca5eaf348b37d`). EP placement changes the FP32 MoE
reduction grouping, so cross-placement streams differ (`0,1` = `1909816275dab114`;
`1,0` and `0,1,2` = `5434405d28a4a9ed`; explicit LS `0,1` = `feb0246185f7c56a`).
Treat mixed EP like `EP_PLACE`/hotswap: same quality within FP rounding, not
bit-identical tokens. The 7848-token GEN1 token matched across P4000, mixed EP
and mixed LS (`44bc98d473cbfdd0`).

**`__dp4a` effectiveness:** SASS audit of the dual-arch fatbin shows 591
kernels per arch; sm_61 has 780,978 instructions with 45,218 `IDP.4A` and 0
`VMAD`, vs sm_52 916,104 instructions with 177,552 `VMAD` and 0 `IDP` (-14.7%
static instructions, exact 4:1 dot replacement; `k_ink_moe_gu_sk<16,false>`
30,450 -> 18,504 instructions). `--bench --prompt-len 96 --gen 150`
(STRATA_INK_BENCH_CAND=1): P4000 98.9 ppts / 25.3 tok/s vs M5000 89.3 ppts /
23.0 tok/s. `STRATA_INK_PROF=1` decode step 36.78 ms on P4000 vs 41.11 ms on
M5000, with the dot-heavy parts shrinking most: MoE gu 5.30 vs 6.35 ms,
MoE dn 2.56 vs 3.65 ms, head pass1 2.20 vs 2.56 ms. Part of this is P4000's
faster memory (243 vs 212 GB/s) and clocks (14x1480 vs 16x1038 MHz), but the
int8 kernels benefit directly from `__dp4a`; **no dedicated sm_61 kernel is
warranted yet**. Hardware performance counters were unavailable
(`ncu` ERR_NVGPUCTRPERM, `nvprof` internal error 4211), so throughput is
derived from SASS and wall phases. Remaining bottlenecks are the host CPU
lane for cold experts and head pass1, not int8 dot ALU.
