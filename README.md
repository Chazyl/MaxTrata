<h1 align="center">MaxTrata</h1>

<p align="center"><b>Run Inkling 2 Mini and Qwen4-35B-A3B locally on NVIDIA Maxwell (sm_52) and Pascal (sm_61) GPUs.</b><br>
For Quadro M5000, M6000, M2000, P4000, P5000, P6000, Tesla M40, P40, P4, GeForce GTX 980 Ti, GTX 1080 Ti and other supported cards.<br>
Tuned for cards with no Tensor Cores and no hardware FP16 math; sm_52 uses bit-trick DP4A emulation and sm_61 uses native DP4A.</p>

<p align="center">
  <a href="#supported-models-and-gpu-targets">Models &amp; GPUs</a> ·
  <a href="#find-your-gpu">Find your GPU</a> ·
  <a href="#what-maxtrata-does">What it does</a> ·
  <a href="#how-it-differs">How it differs</a> ·
  <a href="#benchmarks">Benchmarks</a> ·
  <a href="#quick-start">Quick start</a> ·
  <a href="#hardware-and-multi-gpu">Hardware</a> ·
  <a href="#gpu-and-model-faq">FAQ</a> ·
  <a href="#limits-and-roadmap">Limits</a>
</p>

MaxTrata is a community fork of [Strata](https://github.com/Niko1221/Strata)
targeting NVIDIA Maxwell 2nd-gen (`sm_52`) and Pascal (`sm_61`) hardware. It runs
[Inkling 2 Mini](https://huggingface.co/strata-engine/Inkling-2-Mini-Strata)
SQ-10 `.strata` packs on the `strata-inkling` engine and
[Qwen4-35B-A3B](https://huggingface.co/strata-engine/Qwen4-35B-A3B-Strata)
Compact `.strata` packs on the main `strata` engine built with the `q4_lite`
geometry. Experts stay in VRAM across one to four GPUs and fall back to host
memory when they do not all fit.

### Supported models and GPU targets

| GPU target | Status | Models |
|---|---|---|
| NVIDIA Maxwell 2nd-gen `sm_52` (compiled `52-real;61-real` dual-arch fatbin) | **Supported** — Linux/Windows x86-64, CUDA 12.8/12.9; tested on M5000 + M2000 + P4000 | **Inkling 2 Mini** (`SQ-10` `.strata` pack validated); **Qwen4-35B-A3B** (Compact `.strata` + PLE-Q4, exact validated with no-draft/MTP/DFlash2) |
| NVIDIA Maxwell `sm_50` / `sm_53` | Not supported | — |
| NVIDIA Pascal `sm_61` (P4000/P5000/P6000/P2000/P1000, Tesla P40/P4, GTX 10-series) | **Supported** — same dual-arch fatbin; tested on Quadro P4000 (single and mixed with sm_52 cards) | **Inkling 2 Mini** (`SQ-10` `.strata` pack validated); **Qwen4-35B-A3B** (Compact `.strata` + PLE-Q4, exact validated with no-draft/MTP/DFlash2) |
| Other Strata models or backends | Not supported by MaxTrata | Qwen3.8-Flash-Next, Qwen3.6-35B-A3B, NemoChonk, etc.; desktop app, AMD/SYCL/Metal and vision are not claimed |

Only the **Inkling 2 Mini SQ-10** pack is fully benchmarked here; other Inkling
tiers are not claimed. **Qwen4-35B-A3B** has quality-exact validation on both
`sm_52` and `sm_61` with the main `strata` engine: the Compact `.strata` pack
plus PLE-Q4, no-draft, the model-card MTP sidecar and DFlash2 all pass the
fixed-prompt token+logit baseline (`docs/QWEN4_35B.md`, section 18). Balanced,
Ultra and long context are not validated yet. MaxTrata ports the Inkling 2 Mini
kernel families and enables the main Qwen4 `q4_lite` and DFlash2/MTP draft
routes on sm_52/sm_61; it is not the full Strata product.

### Find your GPU

Use this quick lookup to see whether a specific NVIDIA card is supported. Run
`strata-inkling --gpu-probe` (or `strata --version` plus the model's launch
flags) to confirm the card reports compute capability **5.2** or **6.1**.

| GPU model / family | Compute capability | Status | Runs |
|---|---|---|---|
| **Quadro M5000**, M6000, M6000 24GB, M4000, M2000 | `sm_52` (5.2) | **Supported** — M5000 and M2000 tested | Inkling 2 Mini; Qwen4-35B-A3B Compact |
| **GeForce GTX 980 Ti**, GTX 980, GTX 970, GTX 960, GTX 950, GTX TITAN X | `sm_52` (5.2) | **Supported** — same dual-arch binary | Inkling 2 Mini; Qwen4-35B-A3B Compact |
| **Tesla M40**, Tesla M60, Tesla M4, Tesla M6; GRID M60/M6 boards | `sm_52` (5.2) | **Supported** | Inkling 2 Mini; Qwen4-35B-A3B Compact |
| **Quadro P4000**, P5000, P6000, P2000, P1000, P600, P620 | `sm_61` (6.1) | **Supported** — P4000 tested; others verify with `--gpu-probe` | Inkling 2 Mini; Qwen4-35B-A3B Compact |
| **GeForce GTX 1080 Ti**, GTX 1080, GTX 1070 Ti, GTX 1070, GTX 1060, GTX 1050 Ti, GTX 1050, Titan Xp | `sm_61` (6.1) | **Supported** — same dual-arch binary | Inkling 2 Mini; Qwen4-35B-A3B Compact |
| **Tesla P40**, Tesla P4 | `sm_61` (6.1) | **Supported** | Inkling 2 Mini; Qwen4-35B-A3B Compact |
| GTX 750 / 750 Ti, GTX 950M / 960M, Quadro M1200 / M520 / M2000M, Jetson Nano | `sm_50` / `sm_53` | **Not supported** — first-generation Maxwell / Maxwell 1.0 tiers | — |
| Tesla P100, Quadro GP100, other GP100 cards | `sm_60` (6.0) | **Not supported** | — |

Detailed model lists are in [All NVIDIA compute-5.2 (sm_52) GPUs](#all-nvidia-compute-52-sm_52-gpus)
and [All NVIDIA compute-6.1 (sm_61) GPUs](#all-nvidia-compute-61-sm_61-gpus).

MaxTrata is independent of Strata and Basalt. It keeps Strata's MIT licence and
gratefully builds on Strata's engine and pack format. The README layout takes
inspiration from the Strata and [Basalt](https://github.com/jesdga95/basalt)
READMEs.

## What MaxTrata does

- **Runs Inkling 2 Mini on Maxwell.** Stock Strata's Inkling backend targets
  compute capability 7.0+, Blackwell, and modern FP16/BF16/tensor paths. MaxTrata
  adds an sm_52 build path with FP32 fallbacks and Maxwell-specific kernels.
  The ported kernel families are:
  - **Dense/decode (`ink_maxwell_kernels.cuh`):** Q8ROW small-M GEMV/controller
    kernels and argmax, plus shared mixed Q8ROW/BF16 paths.
  - **MoE and prefill:** 32-token shared-weight S_K prefill tiles, S_K MoE,
    SF4 shared-weight prefill/GEMV, and direct F32 dequantization for cuBLAS.
  - **Attention:** prefill KV/bias sharing, tiled long-context prefill, M=2
    shared verify attention, and split draft attention.
  - **Speculative decode:** DSpark draft/verify kernels
    (`ink_dspark_kernels.cuh`), prompt-lookup drafting, and screened head/top-k
    paths (`ink_head_screen.cuh`).
  - **Memory formats and transport:** software E4M3 FP8 K/V (opt-in), peer
    transport, host hybrid fallback, and opt-in ep3 hotswap/placement.
- **Runs Qwen4-35B-A3B on Maxwell/Pascal.** The main `strata` engine builds with
  `STRATA_GEOMETRY=q4_lite` for `sm_52` and `sm_61`, using exact scalar/DP4A Q4S
  expert kernels and FP32 fallbacks below the Tensor-Core paths. Compact
  `.strata` + PLE-Q4 is validated quality-exact with no draft, model-card MTP
  (`--spec 2`) and DFlash2 (`--spec 6`).
- **Speeds up decode without Tensor Cores.** Quantized weights are decoded with
  integer/bit operations (LOP3, PRMT, SHFL lookup tables, magic-float mantissa
  injection for int8-to-float) and accumulated on the FP32 pipe; activations and
  weights are reused through the dedicated 96 KiB shared-memory/L1 split.
- **Speeds up prefill.** The engine uses 32-token shared-weight S_K prefill
  tiles, SF4 shared-weight decoding, direct F32 dequantization before cuBLAS,
  cuBLAS controllers, and shared-memory attention KV/bias reuse.
- **Speculative decode on Maxwell.** DSpark drafting, prompt-lookup drafting,
  M=2 shared verify attention, split draft attention, and exact screened head /
  screen kernels are ported and tuned for sm_52.
- **Adapts to the GPU set.** A hardware planner probes every selected card's
  compute capability, SM count, CUDA cores, clock, bandwidth, VRAM and pairwise
  P2P, then chooses single-GPU, all-GPU expert parallelism, or 2-4 stage
  layer-split. Expert placement uses VRAM capacity and lane cost; P2P is used
  when measured faster, otherwise pinned-host transport. CPU-assisted hybrid
  prefill is auto-gated for weak/non-resident configurations, and the Inkling
  serve path has async prompt/shared-prefix checkpoints and a bounded
  cross-slot prefix cache.
- **Works with one to four Maxwell/Pascal GPUs.** Any mix of sm_52 and sm_61
  cards is handled by the planner. 2,630-token prompt and 16K context tuning,
  opt-in hot-expert swapping, and built-in `strata tune` scenarios are included.

## How it differs

### From Strata

| | Strata | MaxTrata |
|---|---|---|
| Primary hardware | Modern NVIDIA (RTX 20/30/40/50, Blackwell), AMD, Apple, Intel | NVIDIA Maxwell `sm_52` and Pascal `sm_61` (M5000, M6000, M2000, P4000, GTX 900/10-class) |
| Inkling CUDA backend | Requires compute capability 7.0+ paths; stock source fails to build Inkling for sm_52 (36 `__hfma2` errors in an attempted 0.1.83 sm_52 build) | Adds opt-in `STRATA_INK_MAXWELL` build, FP32 fallbacks, Maxwell kernels, DSpark and screen paths |
| Hardware math | Tensor cores, FP16/BF16, FP8/FP4 where supported | No tensor cores, no native half arithmetic; sm_52 emulates DP4A with bit tricks, sm_61 uses native `__dp4a`; uses LOP3/PRMT/SHFL, FP32 dot, shared-memory tiling |
| Multi-GPU | Adaptive planner and full feature set on supported hardware | Hardware-adaptive 1-4 GPU planner with sm_52/sm_61 EP/layer-split, including mixed-arch EP; cost-weighted expert placement; 3-GPU hotswap opt-in |
| Feature scope | Full Strata model catalog, app, server, vision, modern backends | Inkling 2 Mini SQ-10 plus Qwen4-35B-A3B Compact on the main `q4_lite` route, validated on sm_52/sm_61; other Strata models/backends are not claimed |

MaxTrata does not replace Strata. For supported modern GPUs use upstream
Strata; use MaxTrata when you want to run the Inkling shape engine on Maxwell.

### From Basalt

Basalt is a local inference engine optimized for NVIDIA Blackwell (`sm_120` /
`sm_121`, DGX Spark), with NVFP4/FP8 tensor cores, trellis-quantized packs and
multi-GPU peer/player modes. MaxTrata targets the opposite end of NVIDIA's
lineup:

- Maxwell has no tensor cores, no DP4A, and no native FP16 arithmetic, so the
  speed work is bit-trick dequantization, FP32 GEMM/GEMV, shared-memory reuse
  and launch fusion rather than tensor-core MMA.
- Basalt's hybrid design keeps experts in system RAM and streams them; MaxTrata
  places all experts that fit in the combined VRAM of the selected Maxwell
  cards, with host spill only when they do not fit.
- MaxTrata uses the Strata `.strata` Inkling and Qwen4 Compact pack paths and
  inherits Strata's serving conventions; it is not a Basalt pack reader.

### From other local engines

- Unlike CPU-first inference (llama.cpp CPU/GGML paths), MaxTrata keeps experts
  on old CUDA GPUs in VRAM across multiple cards and uses custom CUDA kernels;
  host memory is a capacity fallback, not the primary compute device.
- Unlike engines that require Tensor Cores or modern FP16, MaxTrata is designed
  to keep older workstation cards useful: a Quadro M5000 8 GB and two M2000
  4 GB cards can run the 10.5 GB SQ-10 pack with all experts resident.

## Benchmarks

**Measured on:** HP Z440 (Xeon E5-2673 v4, 22.5 GiB RAM), Linux, driver
580.178.04, CUDA 12.8 sm_52 build, model Inkling 2 Mini SQ-10
(`Inkling-2-Mini-SQ-10.strata`, 10,471,526,400 bytes).

**Workload:** `--serve --native ... --ctx 4096 --kv fp16 --draft ...`,
fresh 36-token prompt, `GEN 128`, greedy. Both engines used
`STRATA_INK_Q8ROW_F32=1 STRATA_INK_HEAD_SCREEN=1` for the "Maxwell flags" columns
(the stock-default column has neither flag). Values are decode tok/s; each cell
is one or two runs on the same rig, and throughput varies a few percent with
thermal state.

| GPUs | Stock Strata baseline (default flags) | Stock Strata baseline (+ Maxwell flags) | MaxTrata draft off | MaxTrata draft on |
|---|---:|---:|---:|---:|
| 1: M5000 8 GB | 9.56 | 18.89 | **23.10** | not supported¹ |
| 2: M5000 + M2000 | 9.74 | 21.06 | **30.25** | **33.54** |
| 3: M5000 + 2× M2000 | 8.64 | 17.05 | **30.45** | **35.87** |

Speedup over the stock Strata baseline with the same Maxwell flags:
**1.22×** on 1 GPU, **1.44×** on 2 GPUs, **1.79×** on 3 GPUs for draft-off
decode; with DSpark draft-on, **1.59×** on 2 GPUs and **2.10×** on 3 GPUs.
Against stock Strata defaults, MaxTrata is **2.4× / 3.1× / 3.5×** faster.

- **What "stock Strata" means here:** unmodified upstream Strata (tested
  `origin/main`, 0.1.83) does **not** build the Inkling backend for `sm_52`
  (`__hfma2` errors in `ink_5060ti_fp8.cuh` / `ink_rtx5090_fp8.cuh`). The stock
  columns are the last pre-MaxTrata Maxwell-compatible baseline (`de67e23`),
  built and run with the same flags and model; it has no 3-GPU expert-parallel
  mode, so its 3-GPU row uses 3-stage layer-split.
- 1-GPU MaxTrata uses hybrid host experts because SQ-10 is 10.5 GB on an 8 GB
  card. 1-GPU draft-on currently hits a pre-existing Maxwell CUDA graph capture
  error (CUDA 901); use `--draft off` on one GPU.
- Commands used: 1 GPU `--gpus 0`; 2 GPUs `--gpus 0,1 --ep-split 0.28`; 3 GPUs
  `--gpus 0,1,2 --ep-split 0.28`. CUDA index 0 is the M5000; indices 1/2 are
  the M2000s on this rig. Stock baseline used `--layer-split auto` for 3 GPUs
  and `--layer-split off --ep-split 0.28` for 2 GPUs.
- Longer-context measurements and per-phase profiling are kept in the
  development notes; this public tree contains the engine, tooling and tests.

### Qwen4-35B-A3B Compact on P4000 + M5000 + M2000 (2026-12)

**Measured on:** Z440 with CUDA 0 P4000 (`sm_61`), M5000 and M2000 (`sm_52`),
CUDA 12.8, engine 0.1.87, Qwen4-35B-A3B Compact `.strata` + PLE-Q4. Exact
default Q4S path, 128 greedy tokens, deterministic (`--spec 2 --suffix-draft 0
--kv int8 --max-context 4096 --prefill 512 --expert-cache auto --kv-grow
--ple-io direct`). All tokens and emitted-position logits match the committed
no-draft baseline.

| Card | Prompt | No draft | Model-card MTP `--spec 2` | DFlash2 `--spec 6` |
|---|---|---:|---:|---:|
| P4000 (`--gpu 0`) | long_492 | 33.45 | 40.23 | **43.19** |
| P4000 | math_odd_sum | 32.07 | 37.33 | **44.96** |
| P4000 | short_greeting | 33.70 | **36.73** | 35.52 |
| M5000 (`--gpu 2`) | long_492 | 28.72 | 33.44 | **35.82** |
| M5000 | math_odd_sum | 27.95 | 34.95 | **36.91** |
| M5000 | short_greeting | 28.82 | **31.90** | 30.02 |

Values are decode tok/s. DFlash2 is the faster opt-in drafter on long/math
prompts; the model-card MTP sidecar is the exact fallback and slightly faster
on short greetings. Exact Q4S code-mask kernels and CPU L3 prefetch later lifted
DFlash2 to ~45.5/47.7/37.2 tok/s on P4000 and ~37.2/38.9/31.1 on M5000 in
pre-merge comparable runs; on the post-v0.2.44 engine 0.1.96 with the exact
one-row-per-warp HC Q8 read the latest 128-token DFlash2 spot checks
(long/math/short) are 43.6/44.8/36.0 on P4000 and 36.1/37.7/30.3 on M5000.
An opt-in P4000+M5000
all-resident layer split (`--gpu 2,0 --layer-split 18 --serve`, DFlash2 spec 6)
measured ~40.2/47.7/49.8 tok/s on short/math/long vs ~36.5/40.7/44.6 on P4000
alone in serve mode; its quality is tracked separately as the
`p4000-m5000-ls18-exact` serve baseline. Prompt processing is ~184 tok/s on
P4000, ~134 tok/s on M5000 and ~128 tok/s on a 3-GPU layer split with DFlash2
(~137 no-draft): without Tensor Cores the q4_lite prefill
runs scalar Q4S and FP32 dense fallbacks. Balanced/Ultra, long context,
multi-slot and vision are not validated. Details and flags:
[AGENTS_DEPLOY.md](AGENTS_DEPLOY.md) section 8 and
[docs/QWEN4_35B.md](docs/QWEN4_35B.md).

### Current mixed-GPU Inkling numbers

With the P4000 added, mixed-arch EP changes the Inkling picture: P4000+M5000
gives 273.0 ppts / 31.8 tok/s on a 1024-token prompt; all three cards give
287.3 ppts / 38.1 tok/s at 2,630 tokens (replay 285.2 / 38.07). Two-card
P4000+M5000 adaptive mixed EP gives 284.9 ppts at 7,848 tokens and 299.7 ppts /
38.87 tok/s in the 16K window. The recorded measurements and stress cases are
in [docs/INKLING_MAXWELL.md](docs/INKLING_MAXWELL.md) and
[AGENTS_DEPLOY.md](AGENTS_DEPLOY.md). The table above is the original two/three
Maxwell-card baseline.

## Releases

Pushing a tag matching `v*` (for example `v0.3.2`) runs the **Maxwell release**
GitHub Actions workflow and creates a GitHub release from
[RELEASE_NOTES.md](RELEASE_NOTES.md), with the change history in
[CHANGELOG.md](CHANGELOG.md). It builds and publishes:

- Linux x86-64, CUDA 12.8, dual-arch `sm_52` + `sm_61`:
  `MaxTrata-<version>-linux-x86_64-sm52-sm61.tar.gz`
- Windows x86-64, CUDA 12.8, dual-arch `sm_52` + `sm_61`:
  `MaxTrata-<version>-windows-x86_64-sm52-sm61.zip`

Each archive contains `bin/strata-inkling` (Inkling 2 Mini) and `bin/strata`
(Qwen4-35B-A3B `q4_lite`) and has a matching `.sha256` file. The workflow also uploads both
packages as Actions artifacts. It can be run manually from the Actions tab;
manual builds are named `<latest-changelog-version>-dev-<short-sha>`.

> **Agent deployment and tuning:** see
> [AGENTS_DEPLOY.md](AGENTS_DEPLOY.md) for release download, GPU selection and
> maximum sm_52/sm_61 throughput settings.

## Quick start

Requirements: Linux or Windows x86-64, CUDA 12.8/12.9 (CUDA 13 cannot compile
Maxwell), CMake + Ninja, and enough RAM for host fallback. General build
requirements are in [docs/SOURCE_INSTALL.md](docs/SOURCE_INSTALL.md); the
Maxwell flags are shown below for Linux (the Windows build uses the same CMake
flags with `nvcc.exe` and the Visual Studio x64 developer environment).

```sh
git clone https://github.com/Chazyl/MaxTrata.git
cd MaxTrata

cmake -S engine -B build -G Ninja \
  -DCMAKE_CUDA_COMPILER=/usr/local/cuda-12.8/bin/nvcc \
  -DSTRATA_ENABLE_CUDA=ON \
  -DSTRATA_INK_MAXWELL=ON \
  -DCMAKE_CUDA_ARCHITECTURES="52-real;61-real" \
  -DSTRATA_INK_CUDA_ARCHS="52-real;61-real" \
  -DSTRATA_BUILD_TESTS=OFF \
  -DCMAKE_BUILD_TYPE=Release
cmake --build build --target strata-inkling -j"$(nproc)"
```

Use `52-real` alone for the sm_52-only regression gate; the default Maxwell
build is the dual-arch `52-real;61-real` fatbin.

Get the Inkling 2 Mini SQ-10 pack (not bundled), then run, for example on the
measured 3-GPU rig:

```sh
STRATA_INK_Q8ROW_F32=1 STRATA_INK_HEAD_SCREEN=1 \
  ./build/src/inkling2/strata-inkling --serve \
  --native /path/to/Inkling-2-Mini-SQ-10.strata \
  --gpus 0,1,2 --ep-split 0.28 --ctx 4096 --kv fp16 --draft on
```

For 2 GPUs use `--gpus 0,1 --ep-split 0.28`; for 1 GPU use `--gpus 0 --draft off`.
Omit `--ep-split` to let the hardware planner choose mode and placement from the
cards it probes. `--gpu-probe` prints the detected GPU descriptors as JSON.

For **Qwen4-35B-A3B Compact**, build the main engine with the Qwen4 geometry and
the Maxwell/Pascal gates:

```sh
cmake -S engine -B build-q4lite -G Ninja \
  -DCMAKE_CUDA_COMPILER=/usr/local/cuda-12.8/bin/nvcc \
  -DSTRATA_ENABLE_CUDA=ON -DSTRATA_NATIVE_EXPERTS=ON \
  -DSTRATA_BUILD_TESTS=OFF -DCMAKE_BUILD_TYPE=Release \
  -DSTRATA_EXPERIMENTAL_SM60=ON -DSTRATA_INK_MAXWELL=ON \
  -DCMAKE_CUDA_ARCHITECTURES="52-real;61-real" \
  -DSTRATA_INK_CUDA_ARCHS="52-real;61-real" \
  -DSTRATA_GEOMETRY=q4_lite
cmake --build build-q4lite --target strata -j"$(nproc)"
```

Download the model-card files `Qwen4-35B-A3B-Compact.strata` and
`Qwen4-35B-A3B-PLE-Q4.gguf` from
[strata-engine/Qwen4-35B-A3B-Strata](https://huggingface.co/strata-engine/Qwen4-35B-A3B-Strata);
conversion, run and DFlash2/MTP commands are in
[AGENTS_DEPLOY.md](AGENTS_DEPLOY.md) section 8. The optional
`Qwen4-35B-A3B-MTP.strata` and DFlash2 packs are quality-exact on P4000/M5000;
DFlash2 is the faster opt-in draft, MTP the fallback.

MaxTrata also carries the Strata Terminal/server integration and its Maxwell
tuning scenarios:

- `ink_q8row_f32`: enable `STRATA_INK_Q8ROW_F32=1`
- `ink_head_screen`: enable `STRATA_INK_HEAD_SCREEN=1`
- `ink_ep_parallel`: multi-GPU expert parallel with engine auto-placement
- `ink_hotswap`: hot-expert swaps for long prefill on 3 Maxwell GPUs (`STRATA_INK_HOTSWAP=auto` turns them on at 16K+ context or with 4+ serve slots)

Inspect them with `strata tune --help` (or `strata tune auto`). Hardware-specific
hotswap and expected-work placement remain opt-in; explicit user flags win.

## Hardware and multi-GPU

Tested configuration:

| Card | nvidia-smi / CUDA default index | VRAM | CUDA cores | Bandwidth (reported/measured) | Compute capability |
|---|---:|---:|---:|---:|---:|
| Quadro P4000 | 0 / 0 | 8 GB | 1792 | 243.3 GB/s reported | 6.1 |
| Quadro M5000 | 2 / 1 | 8 GB | 2048 | 211.5 GB/s | 5.2 |
| Quadro M2000 | 1 / 2 | 4 GB | 768 | 105.7 GB/s | 5.2 |

CUDA's default device order and `nvidia-smi` order differ on this rig; the main
`strata` `--gpu` path uses PCI order (P4000, M2000, M5000) while CUDA's default
enumeration is P4000, M5000, M2000. Confirm names with
`nvidia-smi --query-gpu=index,name --format=csv` or `--gpu-probe` before
choosing a single-card index.

### All NVIDIA compute-5.2 (sm_52) GPUs

The build targets CUDA compute capability **5.2** (second-generation Maxwell,
GM200/GM204/GM206). NVIDIA's sm_52 hardware list:

- **GeForce desktop:** GeForce GTX TITAN X, GTX 980 Ti, GTX 980, GTX 970,
  GTX 960, GTX 950 (including GM206-based OEM variants)
- **GeForce notebook:** GeForce GTX 980 (notebook), GTX 980M, GTX 970M,
  GTX 965M, GeForce 910M
- **Quadro desktop:** Quadro M6000 24GB, Quadro M6000, Quadro M5000,
  Quadro M4000, Quadro M2000
- **Quadro notebook:** Quadro M5500M, Quadro M2200, Quadro M620
- **Tesla / data center:** Tesla M40, Tesla M60 (and Tesla M4, Tesla M6)
- **vGPU / OEM boards** built on the same GM200/GM204/GM206 chips, such as
  GRID M60-1Q/4A/8Q and GRID M6-8Q

**Physically tested here:** Quadro P4000 (8 GB, `sm_61`), Quadro M5000 (8 GB)
and Quadro M2000 (4 GB). Other sm_52/sm_61 cards use the same build and adaptive
planner, but are not individually validated; they still need enough combined
VRAM/system RAM for the model and K/V cache. Run `--gpu-probe` to confirm your
card reports compute capability 5.2 or 6.1.

**Not supported by this build:** the other Maxwell tiers — SM 5.0 (for example
GTX 750/750 Ti, GTX 950M/960M, Quadro M1200/M520/M2000M) and SM 5.3 (Jetson
Nano). Unlisted OEM/mobile boards should be checked with `--gpu-probe` rather
than assumed.

### All NVIDIA compute-6.1 (sm_61) GPUs

The same dual-arch binary runs on second-generation Pascal compute capability
**6.1** (`sm_61`, GP104/GP106/GP107):

- **GeForce desktop:** GeForce GTX 1080 Ti, GTX 1080, GTX 1070 Ti, GTX 1070,
  GTX 1060, GTX 1050 Ti, GTX 1050, Titan Xp
- **GeForce notebook:** GTX 1080, GTX 1070, GTX 1060 and GTX 1050 mobile
  variants
- **Quadro desktop:** Quadro P6000, P5000, P4000, P2000, P1000, P600, P620
- **Tesla / data center:** Tesla P40, Tesla P4
- **vGPU / OEM boards** built on the same GP104/GP106/GP107 chips

**Physically tested here:** Quadro P4000 (8 GB, single and mixed with M5000 +
M2000). Other `sm_61` cards use the same build and adaptive planner but are not
individually validated. **Not supported:** GP100-based cards such as Tesla P100
and Quadro GP100 (compute capability 6.0), plus pre-Pascal Maxwell tiers above.

The planner reads each card's properties at start (SM count, clock, CUDA cores,
memory size, memory clock/bus, P2P matrix). It reports a `hardware plan:` line.
Validated on the P4000 + M5000 + M2000 rig (including mixed-arch EP, 1/2/3-card
subsets and reordered lists) and earlier on 1 M5000 + 2 M2000; 4-GPU EP and
mixed-VRAM placement are covered by planner unit tests and simulated matrices,
not by a physical 4-card rig here. On the current rig all pairs report P2P=0
(PHB), so peer transport falls back to pinned host memory; P2P is probed per
pair and used when available.

**Pascal `sm_61` is enabled:** the dual-arch `52-real;61-real` fatbin runs on
sm_61 cards (validated on a Quadro P4000 alone and mixed with sm_52 cards) and
uses native `__dp4a` (`IDP.4A.S8.S8`) where sm_52 uses 4x `vmad`. The planner
and EP capability table admit both compute capabilities, including mixed-arch
EP; `STRATA_INK_MAXWELL=ON` with `52-real` still builds the sm_52-only
regression gate. Same-CC and mixed sm_52/sm_61 measurement details are in
[AGENTS_DEPLOY.md](AGENTS_DEPLOY.md) and
[docs/INKLING_MAXWELL.md](docs/INKLING_MAXWELL.md).

**Checked limits:**

- 1-GPU draft-on: unsupported on this build due to the Maxwell graph-capture
  CUDA 901 error; draft-off works (hybrid host experts).
- 4-GPU EP: planner/unit tests only, no physical four-card validation.
- `--spec-check 32` still reports the pre-existing `DIFFERS` result from hybrid
  nondeterminism; speculative-vs-plain tokens matched in the checked runs.
- FP8 K/V is opt-in and lossy; `--kv auto` stays FP16 by default.
- Inkling 2 Mini SQ-10 is fully measured here. Qwen4-35B-A3B Compact + PLE-Q4
  is quality-exact tested on P4000 (`sm_61`) and M5000 (`sm_52`) for no-draft,
  the model-card MTP sidecar and DFlash2 (single-card exact decode/quality,
  with an opt-in 2-GPU serve baseline and a 3-GPU layer-split smoke); DFlash2 remains the faster opt-in on
  math/long prompts, MTP is exact and slightly faster only on short greetings.
  Balanced/Ultra, vision, long contexts, batched/multi-slot serving and other
  prompts/quality are not claimed.
- Qwen4 prefill is scalar/FP32 on Maxwell/Pascal (no Tensor Cores); compact
  decode is exact but still well below dense-GPU speeds, and 70 tok/s is not
  reached yet.

## GPU and model FAQ

### Can I run LLMs on a Quadro M5000 or Quadro M2000?
Yes. Both are Maxwell `sm_52` cards and run the same dual-arch binary. A Quadro
M5000 8 GB can run **Inkling 2 Mini SQ-10** with `--draft off` using hybrid
host experts; two M5000/M2000-class cards run expert-parallel decode
(~30 tok/s draft-off, ~34 tok/s draft-on on the tested M5000 + M2000 pair).
**Qwen4-35B-A3B Compact + PLE-Q4** is also tested on the M5000. See
[Benchmarks](#benchmarks) and [AGENTS_DEPLOY.md](AGENTS_DEPLOY.md).

### Does MaxTrata support the Quadro P4000, GTX 1080 Ti, or GTX 1060?
Yes. These are Pascal `sm_61` / compute capability 6.1 cards and use the same
dual-arch `sm_52` + `sm_61` release package. A single Quadro P4000 was tested
with both Inkling 2 Mini and Qwen4-35B-A3B; mixed `sm_52` + `sm_61` expert
parallel is also supported. Other GTX 10-series cards use the same binary but
are not individually validated; run `--gpu-probe`.

### Can I run Qwen4-35B-A3B on Maxwell or Pascal?
Yes, the Compact `.strata` pack with PLE-Q4 runs on the main `strata` engine
(`bin/strata`) with exact Q4S validation on P4000 (`sm_61`) and M5000 (`sm_52`)
for no-draft, model-card MTP and DFlash2. Balanced/Ultra, vision, long context
and multi-slot serving are not validated yet. Qwen4 requires the one-time pack
conversion in [AGENTS_DEPLOY.md](AGENTS_DEPLOY.md) section 8.

### Which NVIDIA GPUs are not supported?
MaxTrata does not support Maxwell `sm_50` (GTX 750/750 Ti, GTX 950M/960M) or
`sm_53` (Jetson Nano), GP100 `sm_60` cards such as the Tesla P100/Quadro GP100,
or modern RTX 20/30/40/50 cards (use upstream [Strata](https://github.com/Niko1221/Strata)).
AMD, Apple/Intel and other Strata backends are not part of MaxTrata.

### Does MaxTrata run Qwen3.8-Flash-Next, Qwen3.6-35B-A3B, or NemoChonk?
No. MaxTrata supports **Inkling 2 Mini SQ-10** and **Qwen4-35B-A3B Compact**
only; other Strata models, the desktop app, vision and other backends are not
claimed.

## Limits and roadmap

- **Current focus:** correctness and throughput of Inkling 2 Mini and
  Qwen4-35B-A3B on Maxwell `sm_52` and Pascal `sm_61`.
- **Next steps:** Qwen4 exact decode/prefill optimization (Q4S code-specialized
  kernels, dense Q8/HC paths, CPU-pool overlap, and a Maxwell/Pascal tiled Q4S
  prefill GEMM); Balanced/Ultra/long-context and multi-slot validation.
- **Implemented for Inkling:** reusable prefix/block checkpoint cache with
  cross-slot LRU pool and async checkpoints, CPU-assisted hybrid prefill on
  weak/non-resident configurations, and adaptive mixed-arch multi-GPU planning.
- **Closed experiments:** bitwise FP8-to-FP32 dequantization was exact and ~2×
  faster in isolation but reverted because SQ-10 has no MX8 experts; weight
  cache-policy hints and 64-token S_K prefill tiles were neutral or slower.
- **Opt-in by design:** hardware-specific behaviour (hotswap, placement
  overrides, FP8 K/V, DFlash2/MTP drafting) remains opt-in and never changes
  upstream defaults outside the Maxwell scope.

## Repository history

- `be56693` — **Strata 0.1.71 fork baseline**: exact tree of upstream Strata
  commit `8db8753d55850a1e36cf61db19faf8f08fa90f30`, rooted so this public
  repository is self-contained and pushable.
- `8b6e49e` — **MaxTrata engine**: one clean squash of the **349 commits**
  developed since that fork point, containing code, build, tests, tooling and
  licence changes (planning, docs, specs, reviews and logs excluded).
- Upstream releases merged since: Strata **v0.2.35**, **v0.2.36** and
  **v0.2.44**; later commits add dual-arch `sm_61`, adaptive multi-GPU/CPU
  prefill/prefix-cache work, and Qwen4-35B-A3B main-engine support with exact
  DFlash2/MTP validation.

## Credits and licence

- MaxTrata is a fork of [Strata](https://github.com/Niko1221/Strata), MIT
  licensed. Strata's engine, pack format, Terminal and server are the work of
  Niko1221 and the Strata contributors.
- The README format and presentation are inspired by Strata's README and by
  [Basalt](https://github.com/jesdga95/basalt) (MIT), which also started from
  Strata. No affiliation with either project is implied.
- Inkling 2 Mini is by Thinking Machines Lab; SQ-10 is the Strata pack used for
  all measurements here.
- MaxTrata's changes are released under the repository's [MIT licence](LICENSE).
