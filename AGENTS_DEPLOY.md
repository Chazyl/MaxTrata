# Agent deployment and sm_52 tuning guide

This is the fast path for an agent deploying MaxTrata on NVIDIA Maxwell
2nd-gen (`sm_52`) GPUs. **Supported model today:** Inkling 2 Mini (`SQ-10`
`.strata` pack validated) only. **Upcoming:** Qwen4-35B-A3B is planned for both
`sm_52` and `sm_61` (not supported or validated yet). MaxTrata ports Strata's
`strata-inkling` Inkling 2 Mini kernel families to `sm_52` only; Pascal `sm_61`
is planned and not enabled yet. It complements the project [README](README.md);
use the release asset for deployment and build from source only when needed.

## 1. Check the machine first

Requirements:

- Linux or Windows x86-64, NVIDIA Maxwell 2nd-gen compute capability **5.2**
  (`sm_52`; not `sm_50`/`sm_53`, and not Pascal `sm_61` yet)
- CUDA 12.8 or 12.9 runtime/cuBLAS (CUDA 13 cannot compile or target Maxwell)
- NVIDIA driver tested here: `580.178.04`; newer R580-series drivers are expected
- Inkling 2 Mini SQ-10 `.strata` pack (~10.47 GB) — not bundled
- Enough combined VRAM and system RAM; the tested Z440 had 8 GB M5000 + 2×4 GB
  M2000 and 22.5 GiB RAM

Check the selected cards and their CUDA indices **first**:

```sh
./MaxTrata-<version>-linux-x86_64-sm52/bin/strata-inkling --gpu-probe
```

On Windows use `MaxTrata-<version>-windows-x86_64-sm52\bin\strata-inkling.exe --gpu-probe`.
Set environment variables in PowerShell with `$env:STRATA_INK_Q8ROW_F32 = "1"`
instead of `export`.

The JSON prints each CUDA device's name, `cc`, SMs, CUDA cores, clock,
VRAM, bandwidth and P2P matrix. Use those CUDA indices with `--gpus`. Do not
assume `nvidia-smi` indices match CUDA order: on the tested Z440 the CUDA order
was `0 = M5000`, `1/2 = M2000`.

Typical cards: Quadro M5000 (8 GB, 2048 cores, 211 GB/s) and M2000 (4 GB, 768
cores, 105 GB/s) were physically tested. Any other 5.2 card (see the README
list) uses the same build and planner, subject to VRAM/RAM.

## 2. Deploy from a release (recommended)

A `v*` tag publishes the Linux and Windows sm_52 archives with SHA-256
checksums on the GitHub release page:

```sh
VERSION=0.2.2
BASE="https://github.com/Chazyl/MaxTrata/releases/download/v${VERSION}"
curl -fLO "${BASE}/MaxTrata-${VERSION}-linux-x86_64-sm52.tar.gz"
curl -fLO "${BASE}/MaxTrata-${VERSION}-linux-x86_64-sm52.tar.gz.sha256"
sha256sum -c "MaxTrata-${VERSION}-linux-x86_64-sm52.tar.gz.sha256"
tar -xzf "MaxTrata-${VERSION}-linux-x86_64-sm52.tar.gz"
ENGINE="./MaxTrata-${VERSION}-linux-x86_64-sm52/bin/strata-inkling"
```

Windows (`PowerShell`):

```powershell
$VERSION = "0.2.2"
$BASE = "https://github.com/Chazyl/MaxTrata/releases/download/v$VERSION"
Invoke-WebRequest "$BASE/MaxTrata-$VERSION-windows-x86_64-sm52.zip" -OutFile "MaxTrata-$VERSION-windows-x86_64-sm52.zip"
Invoke-WebRequest "$BASE/MaxTrata-$VERSION-windows-x86_64-sm52.zip.sha256" -OutFile "MaxTrata-$VERSION-windows-x86_64-sm52.zip.sha256"
# Compare the printed SHA-256 with the first field of the .sha256 file, then:
Expand-Archive "MaxTrata-$VERSION-windows-x86_64-sm52.zip"
```

The Linux binary dynamically uses CUDA 12 runtime/cuBLAS libraries; install the
CUDA 12 runtime (or run inside an `nvidia/cuda:12.8.1-*-ubuntu24.04` container)
and a suitable driver on the host. The Windows archive includes the CUDA 12
runtime/cuBLAS DLLs when present in the build toolkit. The Windows package is
CI-built and has not yet been validated on physical Maxwell hardware.

If the release does not exist yet, download the matching artifact
(`MaxTrata-<version>-linux-x86_64-sm52` or
`MaxTrata-<version>-windows-x86_64-sm52`) from the **Maxwell release** GitHub
Actions run, or build from source.

## 3. Build from source (fallback)

```sh
cmake -S engine -B build -G Ninja \
  -DCMAKE_CUDA_COMPILER=/usr/local/cuda-12.8/bin/nvcc \
  -DSTRATA_ENABLE_CUDA=ON \
  -DSTRATA_INK_MAXWELL=ON \
  -DCMAKE_CUDA_ARCHITECTURES=52-real \
  -DSTRATA_INK_CUDA_ARCHS=52-real \
  -DSTRATA_BUILD_TESTS=OFF \
  -DCMAKE_BUILD_TYPE=Release
cmake --build build --target strata-inkling -j"$(nproc)"
./build/src/inkling2/strata-inkling --version
```

On Windows, run the same CMake flags from an x64 Native Tools / Visual Studio
developer PowerShell with Ninja, setting
`-DCMAKE_CUDA_COMPILER="$env:CUDA_PATH\bin\nvcc.exe"` and
`-DCUDAToolkit_ROOT="$env:CUDA_PATH"`. The release workflow builds Linux in
`nvidia/cuda:12.8.1-devel-ubuntu24.04` and Windows on `windows-2022` with CUDA
12.8.1. `STRATA_INK_MAXWELL=ON` forces the sm_52 path; do not add CUDA 13 or
other architectures to the single-GPU Maxwell build.

## 4. Launch with maximum sm_52 throughput

Set the two opt-in Maxwell flags and use the GPU layout that matches the cards:

```sh
export MODEL=/path/to/Inkling-2-Mini-SQ-10.strata
export STRATA_INK_Q8ROW_F32=1       # fast Q8ROW dense decode (+~15%)
export STRATA_INK_HEAD_SCREEN=1     # screened head path

# 3 GPUs (best measured: 1x M5000 + 2x M2000)
./MaxTrata-0.2.2-linux-x86_64-sm52/bin/strata-inkling --serve \
  --native "$MODEL" --gpus 0,1,2 --ep-split 0.28 \
  --ctx 4096 --kv fp16 --draft on
```

| Selected GPUs | Recommended launch |
|---|---|
| 1 (M5000 8 GB) | `--gpus 0 --draft off` — SQ-10 spills experts to host; single-GPU draft-on hits the pre-existing CUDA 901 graph-capture error |
| 2 (M5000 + M2000) | `--gpus 0,1 --ep-split 0.28`; draft-on works and is faster |
| 3 (M5000 + 2× M2000) | `--gpus 0,1,2 --ep-split 0.28`; best configuration measured |
| 4+ / mixed | Omit `--ep-split` and let the hardware planner choose; or force `--layer-split auto` if EP does not fit |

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
- **Avoid slow mixed pairs for latency** unless capacity requires them. P2P is
  used when the pair passes the probe; M5000↔M2000 on the tested rig falls back
  to pinned-host transport. `--gpu-probe` shows the matrix.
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
  result from hybrid nondeterminism; speculative-vs-plain tokens matched in the
  checked runs. FP8 K/V is lossy. See the README limits and the release notes.

## 6. Minimal smoke checks for an agent

```sh
ENGINE=./MaxTrata-0.2.2-linux-x86_64-sm52/bin/strata-inkling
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
FP16 K/V, `GEN 128`, greedy): **~30 tok/s draft-off** and **~34–36 tok/s
draft-on** with 2–3 GPUs; 1 GPU M5000 draft-off ~23 tok/s. Exact numbers vary
a few percent with clock/thermal state.
