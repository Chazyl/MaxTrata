# Agent deployment and sm_52 / sm_61 tuning guide

This is the fast path for an agent deploying MaxTrata on NVIDIA Maxwell
2nd-gen (`sm_52`) and Pascal (`sm_61`) GPUs. **Supported models today:**
Inkling 2 Mini (`SQ-10` `.strata` pack validated) and Qwen4-35B-A3B
(Compact `.strata` + PLE-Q4 first smoke validated on the main `strata` engine;
see section 8). Inkling 2 Mini runs on the `strata-inkling` engine; Qwen4 runs
on the main `strata` engine built with `-DSTRATA_GEOMETRY=q4_lite`. MaxTrata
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
VERSION=0.3.3
BASE="https://github.com/Chazyl/MaxTrata/releases/download/v${VERSION}"
curl -fLO "${BASE}/MaxTrata-${VERSION}-linux-x86_64-sm52-sm61.tar.gz"
curl -fLO "${BASE}/MaxTrata-${VERSION}-linux-x86_64-sm52-sm61.tar.gz.sha256"
sha256sum -c "MaxTrata-${VERSION}-linux-x86_64-sm52-sm61.tar.gz.sha256"
tar -xzf "MaxTrata-${VERSION}-linux-x86_64-sm52-sm61.tar.gz"
ENGINE="./MaxTrata-${VERSION}-linux-x86_64-sm52-sm61/bin/strata-inkling"
```

Windows (`PowerShell`):

```powershell
$VERSION = "0.3.3"
$BASE = "https://github.com/Chazyl/MaxTrata/releases/download/v$VERSION"
Invoke-WebRequest "$BASE/MaxTrata-$VERSION-windows-x86_64-sm52-sm61.zip" -OutFile "MaxTrata-$VERSION-windows-x86_64-sm52-sm61.zip"
Invoke-WebRequest "$BASE/MaxTrata-$VERSION-windows-x86_64-sm52-sm61.zip.sha256" -OutFile "MaxTrata-$VERSION-windows-x86_64-sm52-sm61.zip.sha256"
# Compare the printed SHA-256 with the first field of the .sha256 file, then:
Expand-Archive "MaxTrata-$VERSION-windows-x86_64-sm52-sm61.zip"
```

The release archive contains both `bin/strata-inkling` (Inkling 2 Mini) and
`bin/strata` (Qwen4-35B-A3B `q4_lite`); use `bin/strata` for section 8.
The binaries dynamically use CUDA 12 runtime/cuBLAS libraries; install the
CUDA 12 runtime (or run inside an `nvidia/cuda:12.8.1-*-ubuntu24.04` container)
and a suitable driver on the host. The Windows archive includes the CUDA 12
runtime/cuBLAS DLLs when present in the build toolkit. The Windows package is
CI-built and has not yet been validated on physical Maxwell/Pascal hardware.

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
./MaxTrata-0.3.3-linux-x86_64-sm52-sm61/bin/strata-inkling --serve \
  --native "$MODEL" --gpus 0,1,2 \
  --ctx 4096 --kv fp16 --draft on
```

| Selected GPUs (dual-arch Z440 ordinals) | Recommended launch |
|---|---|
| 1 (P4000 8 GB) | `--gpu 0 --draft off` — SQ-10 spills experts to host; single-GPU draft-on hits the pre-existing CUDA 901 graph-capture error |
| 1 (M5000 8 GB) | `--gpu 1 --draft off` — same single-GPU host spill / draft-on caveat |
| 2 same-CC sm_52 (M5000 + M2000) | `--gpus 1,2` (omit `--ep-split`) — EP; at ≤8K the old placement stays, at 16K the two-card KV-window fallback reserves an 8,192-token VRAM window with a small host-expert tail; draft-on works and is faster |
| 2 mixed (P4000 + M5000) | `--gpus 0,1` or `--gpus 1,0` — planner picks all-VRAM-expert **mixed EP** across pinned-host transport; 37.6 / 36.5 tok/s fresh. The 16K-token global K/V window keeps all global K/V in VRAM up to 16K tokens at 16K context and through 16K positions at 32K context |
| 2 mixed (P4000 + M2000) | `--gpus 0,2` — at 16K the same two-card EP window fallback now beats layer split (1024 183.0 ppts / 29.08 tok/s, 2630 173.7 / 29.59, 7848 171.8 ppts); below 16K the planner keeps EP when it fits |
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
  screen and the largest global K/V window up to `min(max_ctx, 16384)` that
  still leaves every expert resident on the main and peer cards plus a 64 MiB
  margin. At 16K/32K context that is the full 16K window (about 146 experts
  move from the P4000 to the M5000, 1,355 + 1,717): at 16K context all global
  K/V is in VRAM; at 32K context it grows on demand through 16K tokens and
  only maps the remaining tail to host if growth beyond the window does not fit. Cooled interleaved
  same-build, draft off: `--ctx 16384` `0,1` 1024 GEN32 299.7 ppts / 38.87
  tok/s, 2630 GEN32 288.7 ppts / 38.62 tok/s (300.2 / 38.79 before the window
  change), 4096 GEN1 prefill 296.1 ppts (306.2 before), 7848 GEN1 prefill
  284.9 ppts (291.5 before, digest `9b15fed64ef16980`) and 7848 GEN16 decode
  38.74 tok/s (25.95 before). `--ctx 32768` 16380 GEN16 measured 270.7 ppts /
  36.23 tok/s against 260.3 / 12.19 before (digest `ca9b90d9c5b783b1`). The
  expert shift costs ~2-4% prefill on short/medium prompts; a full 32K window
  was slower (259.5 ppts / 35.98 tok/s at 16380) so 16K caps it. `--kv-offload
  off` no longer clamps `0,1` to 256 tokens (a 16K startup auto-sizes to about
  12.5K). `--gpu-probe` shows the P2P matrix.
- **Tight two-card pairs now fit EP with a bounded K/V window and a small host tail.**
  At `--ctx 16384` the full-context planner budget for `1,2`/`0,2` is 7.78/7.77 GiB
  against 8.01 GiB of experts (about 242 MiB short after the 441 MiB unembed screen
  and the 1,428 MiB main reserve). When full context does not fit, the planner keeps
  EP if an 8,192-token global K/V window (288 MiB) plus at most 10% of expert bytes
  on host fits; placement reserves the window on the primary card, keeps ~279/286
  cold experts (outer loop layers 0-6 and 18-23; ~723/738 MiB) in pinned host RAM,
  and disables the adaptive tier swaps. `1,2` leaves 701 MiB free after the runner
  and `0,2` 447 MiB (draft off). Measured cooled `--ctx 16384`, draft off, env
  `STRATA_INK_Q8ROW_F32=1 STRATA_INK_HEAD_SCREEN=1`: `1,2` 1024 GEN32 165.8 ppts /
  26.24 tok/s, 2630 GEN32 157.9 ppts / 26.47 tok/s, 7848 GEN1 prefill 154.4 ppts
  (layer split 131.5-134.7 / 22.2 tok/s, 128.3-129.2 / 18.9-19.0 tok/s, 125.2-125.3
  ppts); `0,2` 1024 183.0 / 29.08 tok/s, 2630 173.7 / 29.59 tok/s, 7848 171.8 ppts
  (layer split 182.8 / 24.41 tok/s, 168.3 / 20.51 tok/s, 162.1 ppts). At ≤8K and on
  three cards the planner output is unchanged (0,1,2 2630 285.2 ppts / 38.07 tok/s).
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
ENGINE=./MaxTrata-0.3.3-linux-x86_64-sm52-sm61/bin/strata-inkling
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
| P4000 + M5000 (`--gpus 0,1`, mixed EP, adaptive 16K K/V window) | 1024 / 2630 GEN32, 4096/7848 GEN1, ctx 16K; 16380 GEN16, ctx 32K | 299.7 / 288.7 ppts; 4096 296.1 ppts; 7848 prefill 284.9 ppts (digest `9b15fed64ef16980`), decode 38.74 tok/s; 16380 @32K 270.7 ppts / 36.23 tok/s (digest `ca9b90d9c5b783b1`) |
| P4000 + M5000 (`--gpus 0,1`, mixed EP) | lookup prompt, GEN32, draft on | 80.4 tok/s, `acc=22/22`; `--gpus 1,0`: 72.8 tok/s |
| P4000 + M5000 (`--gpus 1,0`, mixed EP) | fresh 36 tok, GEN32, draft off | 36.5 tok/s |
| P4000 + M5000 + M2000 (`--gpus 0,1,2`, mixed EP) | fresh / 2630 / lookup | 38.7 tok/s; 287.3 ppts / 38.1 tok/s; 84.9 tok/s (`acc=22/22`) |
| M5000 + M2000 (`--gpus 1,2`, two-card K/V window fallback, 279 host experts) | 1024 / 2630 GEN32, 7848 GEN1, ctx 16K | 165.8 / 157.9 ppts; decode 26.24 / 26.47 tok/s; 7848 prefill 154.4 ppts (LS baseline 131.5-134.7 / 128.3-129.2 ppts, 22.17 / 18.92 tok/s, 125.2-125.3) |
| P4000 + M2000 (`--gpus 0,2`, two-card K/V window fallback, 286 host experts) | 1024 / 2630 GEN32, 7848 GEN1, ctx 16K | 183.0 / 173.7 ppts; decode 29.08 / 29.59 tok/s; 7848 prefill 171.8 ppts (LS baseline 182.8 / 168.3 ppts, 24.41 / 20.51 tok/s, 162.1) |
| P4000 + M5000 (`--gpus 0,1`, explicit LS) | fresh / 1024 / 2630 / 7848 | 31.9 tok/s; 202.6 ppts; 193.8 ppts/31.8 tok/s; 189.8 ppts |
| mixed LS `--gpus 1,0` / `0,1,2` (explicit) | fresh 36 tok, GEN32, draft off | 34.6 / 29.9 tok/s (old baseline 34.5 / 30.4) |

Mixed EP `0,1` and `0,1,2` had 0 host experts and 0 raw p2p; plan weights were
`1.0/1.2` and `1.0/1.2/3.0`. The adaptive two-card K/V window keeps all global
K/V in VRAM up to 16K tokens (at 16K context host K/V is 0; at 32K context it grows on demand through the
16K-token window and only maps the tail to host if growth beyond it does not fit);
`--kv-offload off` auto-sizes a 16K startup to about 12.5K tokens. The ~146
experts moved to the peer cost ~2-4% prefill on 1024-7848 prompts while long
decode gains ~197% at 16380 @32K.
Three-card mixed EP keeps K/V in VRAM. Lookup output hash (FNV-1a-64) was
`20a8dce43041063e` across sm_52 EP and all three mixed EP orders.

`--spec-check 32` was identical (speculative vs plain) on the old all-VRAM sm_52 EP (`1,2`),
mixed LS (`0,1`) and mixed EP (`0,1,2`); mixed EP `0,1` flipped at token 28 in
one run (plain 168294, speculative 183417), the pre-existing mixed-config
near-tie. The new 16K `1,2` two-card window fallback has host experts: plain B=1
twice stayed deterministic (identical tokens and logits hashes) but speculative
vs plain differed at token 30 (plain 155425, speculative 167124), the
hybrid/CPU-lane rounding caveat; no crash or OOM. `DIFFERS` still comes from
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


## 8. Qwen4-35B-A3B on the main `strata` engine

Qwen4-35B-A3B is the `qwen4exp` shape at `q4_lite`. Build the main `strata`
target with the q4_lite geometry, the Maxwell/Pascal gates and both arches:

```sh
cmake -S engine -B build-q4lite -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_COMPILER=/usr/local/cuda-12.8/bin/nvcc \
  -DSTRATA_ENABLE_CUDA=ON -DSTRATA_NATIVE_EXPERTS=ON -DSTRATA_BUILD_TESTS=OFF \
  -DSTRATA_EXPERIMENTAL_SM60=ON -DSTRATA_INK_MAXWELL=ON \
  -DCMAKE_CUDA_ARCHITECTURES="52-real;61-real" \
  -DSTRATA_INK_CUDA_ARCHS="52-real;61-real" \
  -DSTRATA_GEOMETRY=q4_lite
cmake --build build-q4lite --target strata -j"$(nproc)"
./build-q4lite/strata --version
```

`STRATA_EXPERIMENTAL_SM60=ON` selects the Pascal/Maxwell fallback kernels
(including the FP32 dense GEMM path); `STRATA_INK_MAXWELL=ON` adds the real-only
Maxwell/Pascal arch checks and admits sm_52 in the main engine. The resulting
fatbin has `sm_52` and `sm_61` cubins only, no PTX, and passes
`tools/check_maxwell_binary.py --binary build-q4lite/strata`.

Prepare the Compact pack for the main route (one time; needs Python 3 with
numpy, zstandard, regex, pyyaml):

```sh
D=/work/models/Qwen4-35B-A3B-Strata/main/compact
M=/work/models/Qwen4-35B-A3B-Strata
mkdir -p $D/hf/tokenizer-compat $D/pack
cp $M/tokenizer/{tokenizer.json,tokenizer_config.json,chat_template.jinja} $D/hf/tokenizer-compat/
cp $M/tokenizer/generation_config.json $D/hf/
cd terminal/tools
Q4S_ROT=0 python3 qwen4_strata_to_gguf.py --strata $M/Qwen4-35B-A3B-Compact.strata \
  --hf-dir $D/hf --ple-gguf $M/Qwen4-35B-A3B-PLE-Q4.gguf --out $D/Compact.gguf
python3 iq_pack.py --gguf $D/Compact.gguf --out $D/pack --compat-bf16
python3 qwen4_strata_pack_fix.py $D/pack --q4s --strata $M/Qwen4-35B-A3B-Compact.strata
cp ../data/qwen4_strp_ranks.bin $D/profile.bin
```

Run one request (`--gpu` is a comma list in PCI order; the Z440 PCI order is
0 P4000, 1 M2000, 2 M5000):

```sh
./build-q4lite/strata --pack $D/pack --native $D/Compact.gguf \
  --native-dense-gguf $D/Compact.gguf --ple-gguf $M/Qwen4-35B-A3B-PLE-Q4.gguf \
  --expert-profile $D/profile.bin --gpu 0 --ple-io direct --expert-cache auto \
  --kv-grow --prefill 512 --kv int8 --max-context 4096 --spec 2 \
  --tokens-file /tmp/ids.txt --max-new 24
```

For all three cards use `--gpu 0,1,2 --layer-split auto --serve` and send
`GEN <max_new> <ids>` on stdin. `--layer-split` requires `--serve` and an
`--expert-profile`.

For the opt-in two-card P4000+M5000 all-resident split use
`--gpu 2,0 --layer-split 18 --serve` (M5000 first, P4000 last) with the
DFlash2 flags below; K=18 keeps all experts resident.  It measured
~47.5/49.1/51.9 tok/s (128-token serve decode, short/math/long) vs
~41.7/41.8/45.7 on P4000 alone.  Its quality baseline is the separate serve
entry `p4000-m5000-ls18-exact` in `data/q4_quality_baseline.json`; serve output
is not byte-identical to the single-card generate baselines (`long_492`
diverges at token 55 from P4000), so check it with `q4_quality.py --serve`
rather than the single-card labels.

Smoke results (Qwen4-35B-A3B Compact `.strata` + PLE-Q4, 2026-12-26, Z440,
CUDA 12.8, engine 0.1.87; revalidated on engine 0.1.96 after the v0.2.44
merge, `--kv int8`, `--expert-cache auto`, greedy):

| Config | Plan | Expert cache | 492-token prompt | 16-token decode |
|---|---|---|---:|---:|
| P4000 only (`--gpu 0`) | 4960 slots auto -> 4145 used | 4.59 GiB free at start | 156.6 tok/s | 23.3 tok/s |
| M5000 only (`--gpu 2`) | 5690 slots auto -> 4959 used | 5.16 GiB free at start | 124.3 tok/s | 19.2 tok/s |
| 3-GPU layer split (`--gpu 0,1,2`) | layers 0-18 / 19-22 / 23-39, 100% experts resident | 4864 + 1024 + 4352 slots | 126.1 tok/s | 19.0 tok/s |

Answers were coherent on all three (`thinking` then a short reply); the short
24-token prompt gave `Hello! How can I help you today?` on both single cards.
**Quality parity:** the default Q4S decode/verify path is the exact scalar
float-activation kernel.  `STRATA_Q4S_Q8=1` opts into the faster (lossy) Q8_1
activation + dp4a path; `STRATA_Q4S_EXACT=1` forces it off even if Q8 is set.
On the 492-token prompt (`--deterministic --spec 2 --suffix-draft 0`), P4000
decode is 27.84 tok/s exact before the T=1 exact single-entry kernel (two rows
per warp share the activation loads, same per-row fmaf order) and 32.16 tok/s
with it vs 32.50-32.60 tok/s opt-in fast; the fast path's first logits differ by
up to 0.385 and its greedy stream first flips at token 31 (0-based 30) while
the exact path matches pre-Q8 `adf286320` logits byte for byte.  M5000 exact
long_492 is 27.19 tok/s (was 23.04) and the 3-GPU layer split measured
30.2 tok/s decode 64 (was 19.0 on the earlier 16-token smoke; P4000+M5000
`--gpu 0,2` 33.6 tok/s).  All three fixed prompts pass `q4_quality.py --check`
on P4000 and M5000 with the stored logits digests.  Re-run
`engine/tests/qwen4/q4_quality.py` (fixed prompts + logits digest baseline in
`data/q4_quality_baseline.json`) before any expert-kernel speed change; see
docs/QWEN4_35B.md section 18.
Caveats: Compact only (Balanced/Ultra untested), no vision, no long-context
grid; the 3-GPU split is not faster on this tiny prompt
because the stage hand-offs use host memory (P2P is 0). On this rig the M2000
is CUDA 1 and the M5000 is CUDA 2 in PCI order (check names with
`nvidia-smi --query-gpu=index,name --format=csv` before choosing `--gpu`).
The P4000/M5000-only runs use the host page cache for the 8.00 GiB `.strata`
expert bodies and the CPU pool for misses; that is expected on cards with 8 GB.

**DFlash2 (opt-in) on Maxwell/Pascal.** The main q4_lite `strata` binary
already has the Qwen4 DFlash2 route compiled; sm_52/sm_61 use the existing
FP32 attention, FP32 KV ring and `STRATA_DP4A` GEMM fallbacks (no sm_75 gate on
this route), and `check_maxwell_binary.py` still passes.  The pack is
`/work/models/Qwen4-35B-A3B-Strata/dflash2/qwen4-35b-a3b-dflash2.q4_0-selq4.pack`
(222,655,488 B, SHA-256 `5998c27230a728413d0011a3f9522ea9f856b1ccd8d7f078c4a3335b62ff008b`)
with the shipped English subset `terminal/data/draft_vocab_en.bin` (162,100 B,
SHA-256 `369151522226a5edaa5f12cfd1e2ae7db8f4fbdbd222f3dcf327dced9597fb25`);
add `--draft dflash2
--draft-model PACK --draft-fallback none --draft-tap block-input
--mtp-draft-vocab FILE --spec 6 --draft-conf 0.5 --vram-reserve-mib 256` to the
single-card command above.  Tokens and logits at emitted positions pass the
exact `q4_quality.py --check` baselines on P4000 and M5000 with
`--speculative`; an exact multi-entry Q4S verify kernel (two rows per warp,
up to 4 entries sharing each decoded weight block, same per-row fmaf order)
improved 128-token DFlash2 decode on P4000 (`--gpu 0`) to 45.0 / 46.6 / 36.5
tok/s on `long_492` / `math_odd_sum` / `short_greeting` and on M5000
(`--gpu 2`) to 37.0 / 38.3 / 30.8 tok/s, with no-draft unchanged (34.3 / 32.7 /
34.7 and 29.4 / 28.5 / 29.5 tok/s); acceptance and draft time are unchanged.  A 3-GPU layer split changes the
automatic split placement (20,25 vs 19,23; force the same split for identical
tokens) and measured 32.8 vs 33.6 tok/s because the wider windows cross the
host hand-offs.  The remaining gap to 70 tok/s is the exact verify round cost
(dense/attention/head plus the CPU pool misses and remaining Q4S GEMV) on the
8 GB cards; details, hashes and blockers are in
[QWEN4_35B.md section 18](docs/QWEN4_35B.md#18-maxwell--pascal-sm_52--sm_61-main-engine-smoke).
The exact Q4S kernels also dispatch per layer through a code mask (masks
`0x92`/`0x9A` on Compact, all-code fallback) and the Q4S CPU pool uses the
read-only next-layer L3 prefetch while keeping the DEP schedule.  Quality
stays byte-identical on both cards.  On the post-v0.2.44 engine (0.1.96), the
exact multi-token HC Q8 down read uses one row per warp on `sm_52`/`sm_61`
(`gr_down_q8_kernel<T,1>`; T=1 unchanged), adding ~1% on DFlash2; current
128-token DFlash2 decode is 43.2 / 44.5 / 35.6 tok/s on P4000
(`long_492` / `math_odd_sum` / `short_greeting`) and 36.2 / 37.6 / 30.3 on
M5000, with exact checks passing for DFlash2 and MTP and a fixed
`--layer-split 19,23` 3-GPU smoke passing.  See `docs/QWEN4_35B.md` section 18
for the A/B table and earlier pre-merge measurements.

**Model-card MTP sidecar on Maxwell/Pascal (exact, opt-in/fallback).** The
model card's optional `Qwen4-35B-A3B-MTP.strata` (375,226,368 B, SHA-256
`a88c15d27b271bb379ff03755c49bea761d5c17ec55ddb0b3ef36e1a3eebcbc2`, co-trained
1-layer drafter, 256 experts) is supported by the main engine through the
existing converter (no engine change, Q4S experts in the `.strata`):

```sh
M=/work/models/Qwen4-35B-A3B-Strata
D=$M/main/compact
python3 terminal/tools/qwen4_mtp_strata_rt.py \
  --strata $M/Qwen4-35B-A3B-MTP.strata --out $D/mtp/rt
# add to the single-card command:
--mtp $D/mtp/rt --spec 2 \
  --mtp-draft-vocab terminal/data/draft_vocab_en.bin --vram-reserve-mib 256
```

`strata --mtp` takes the converted `mtp/rt` directory, not the `.strata` path
directly (`dense.bin` 69,106,688 B, `dense.txt`, `experts.txt` `format q4s`
pointing at the sidecar).  MTP is exact on both cards: `q4_quality.py --check
--speculative` passes all three prompts for `--spec 2/3/4/6` (tokens and logits
byte-identical to the exact baseline).  MTP `--spec 2` (1 draft/round) is the
only useful window; `--spec 4/6` regress because the sequential draft chain
costs ~1.7 ms (P4000) / ~2.0 ms (M5000) per extra draft while acceptance falls.  Comparison with DFlash2
and no draft (same deterministic 128-token runs, English subset, reserve 256):

| Card | Prompt | No draft | MTP spec 2 | DFlash2 spec 6 |
|---|---|---:|---:|---:|
| P4000 sm_61 | `long_492` | 33.45 | 40.23 | 43.19 |
| P4000 sm_61 | `math_odd_sum` | 32.07 | 37.33 | 44.96 |
| P4000 sm_61 | `short_greeting` | 33.70 | 36.73 | 35.52 |
| M5000 sm_52 | `long_492` | 28.72 | 33.44 | 35.82 |
| M5000 sm_52 | `math_odd_sum` | 27.95 | 34.95 | 36.91 |
| M5000 sm_52 | `short_greeting` | 28.82 | 31.90 | 30.02 |

MTP spec 2 acceptance `57/70` / `56/72` / `49/78` (P4000) and `55/73` / `59/68` /
`49/78` (M5000) on `long_492` / `math_odd_sum` / `short_greeting`; tokens/round
`1.80`/`1.77`/`1.62` and `1.74`/`1.86`/`1.62`; draft ms/round `2.18`/`2.20`/`2.16`
and `2.42`/`2.47`/`2.46`.  MTP uses 461 MiB VRAM (376 layer + 84.1 head) vs
DFlash2 405 MiB, leaving 3810/4608 cache slots vs 3915/4743 at reserve 256.
**Keep DFlash2 as the recommended opt-in on Maxwell/Pascal** (6-20% faster on
math/long); the MTP sidecar is an exact fallback and slightly faster only on
`short_greeting` (+3-6%).  Full tables and spec-scaling are in
[QWEN4_35B.md section 18](docs/QWEN4_35B.md#18-maxwell--pascal-sm_52--sm_61-main-engine-smoke).

**v0.2.44 merge validation (engine 0.1.96, 2026-12-27).** Both `strata` and
`strata-inkling` rebuilt for `52-real;61-real` and passed
`tools/check_maxwell_binary.py`; the `strata` audit shows 0 forbidden SASS.
The upstream Q4S page-locked host tier is off by default on sm_52/sm_61
(`STRATA_Q4S_PCIE_TIER=1` opts in) because its free-RAM-sized tier changed the
CPU/GPU miss split and broke exact repeatability.  With the default tier off,
the P4000 (`--gpu 0`) and M5000 (`--gpu 2`) exact baselines pass all three
prompts for no-draft, DFlash2 (`--spec 6`) and MTP (`--spec 2`) via
`q4_quality.py --check [--speculative]`; details are in
[QWEN4_35B.md section 18](docs/QWEN4_35B.md#v0244-merge-validation-engine-0196-2026-12-27).
Inkling smoke on the merged tree (`strata-inkling 0.1.83`): `--gpu-probe`
enumerates P4000/M5000/M2000; bench P4000+M5000 (`--gpus 0,2 --ep-split 0.28
--ctx 256 --kv fp16`, `Q8ROW_F32=1 HEAD_SCREEN=1 BENCH_CAND=1`) gave 34.4 tok/s
draft off (116.1 ppts prefill) and 34.8 tok/s draft on (136.7 ppts; DSpark
skipped at 129 MiB free).
