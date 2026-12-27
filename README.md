<h1 align="center">MaxTrata</h1>

<p align="center"><b>Strata's Inkling 2 Mini and Qwen4-35B-A3B engine for NVIDIA Maxwell 2nd-gen and Pascal GPUs (sm_52 + sm_61).</b><br>
Tuned for cards with no Tensor Cores and no hardware FP16 math; sm_52 uses bit-trick DP4A emulation and sm_61 uses native DP4A.</p>

<p align="center">
  <a href="#what-maxtrata-does">What it does</a> ·
  <a href="#how-it-differs">How it differs</a> ·
  <a href="#benchmarks">Benchmarks</a> ·
  <a href="#quick-start">Quick start</a> ·
  <a href="#hardware-and-multi-gpu">Hardware</a> ·
  <a href="#limits-and-roadmap">Limits</a>
</p>

MaxTrata is a community fork of [Strata](https://github.com/Niko1221/Strata)'s
`strata-inkling` engine — the Inkling 2 Mini (`.strata` v1.1) shape engine —
targeting NVIDIA Maxwell 2nd-gen (`sm_52`) and Pascal (`sm_61`) hardware. It runs
[Inkling 2 Mini](https://huggingface.co/strata-engine/Inkling-2-Mini-Strata)
SQ-10 `.strata` packs locally, keeps MoE experts in VRAM across one to four GPUs,
and falls back to host memory when they do not all fit.

### Supported models and GPU targets

| GPU target | Status | Models |
|---|---|---|
| NVIDIA Maxwell 2nd-gen `sm_52` (compiled `52-real;61-real` dual-arch fatbin) | **Supported** — Linux/Windows x86-64, CUDA 12.8/12.9; tested on M5000 + M2000 | **Inkling 2 Mini** (`SQ-10` `.strata` pack validated); **Qwen4-35B-A3B** (Compact `.strata` + PLE-Q4 smoke validated) |
| NVIDIA Maxwell `sm_50` / `sm_53` | Not supported | — |
| NVIDIA Pascal `sm_61` (P4000/P40/P4/GTX 10-series) | **Supported** — same dual-arch fatbin; tested on Quadro P4000 (single and mixed with sm_52 cards) | **Inkling 2 Mini** (`SQ-10` `.strata` pack validated); **Qwen4-35B-A3B** (Compact `.strata` + PLE-Q4 smoke validated) |
| Other Strata models or backends | Not supported by MaxTrata | Qwen3.8-Flash-Next, Qwen3.6-35B-A3B, NemoChonk, etc.; desktop app, AMD/SYCL/Metal and vision are not claimed |

Only the **Inkling 2 Mini SQ-10** pack is fully benchmarked here; other Inkling
tiers are not claimed. **Qwen4-35B-A3B** has quality-exact validation on both
`sm_52` and `sm_61` with the main `strata` engine: the Compact `.strata` pack
plus PLE-Q4, no-draft, the model-card MTP sidecar and DFlash2 all pass the
fixed-prompt token+logit baseline (`docs/QWEN4_35B.md`, section 16). Balanced,
Ultra and long context are not validated yet. MaxTrata ports the Inkling 2 Mini kernel
families and enables the main Qwen4 `q4_lite` route, not the full Strata
product.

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
  when measured faster, otherwise pinned-host transport.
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
| Feature scope | Full Strata model catalog, app, server, vision, modern backends | Focused on the Inkling 2 Mini SQ-10 path validated here; other Strata models/backends are not claimed |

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
- MaxTrata uses the Strata `.strata` Inkling pack path and inherits Strata's
  serving conventions; it is not a Basalt pack reader.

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

## Releases

Pushing a tag matching `v*` (for example `v0.2.0`) runs the **Maxwell release**
GitHub Actions workflow and creates a GitHub release from
[RELEASE_NOTES.md](RELEASE_NOTES.md), with the change history in
[CHANGELOG.md](CHANGELOG.md). It builds and publishes:

- Linux x86-64, CUDA 12.8, dual-arch `sm_52` + `sm_61`:
  `MaxTrata-<version>-linux-x86_64-sm52-sm61.tar.gz`
- Windows x86-64, CUDA 12.8, dual-arch `sm_52` + `sm_61`:
  `MaxTrata-<version>-windows-x86_64-sm52-sm61.zip`

Each archive has a matching `.sha256` file. The workflow also uploads both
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
  -DCMAKE_CUDA_ARCHITECTURES=52-real \
  -DSTRATA_INK_CUDA_ARCHS=52-real \
  -DSTRATA_BUILD_TESTS=OFF \
  -DCMAKE_BUILD_TYPE=Release
cmake --build build --target strata-inkling -j"$(nproc)"
```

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

| Card | CUDA index on test rig | VRAM | CUDA cores | Bandwidth (reported/measured) | Compute capability |
|---|---:|---:|---:|---:|---:|
| Quadro M5000 | 0 | 8 GB | 2048 | 211.5 GB/s | 5.2 |
| Quadro M2000 | 1, 2 | 4 GB each | 768 | 105.7 GB/s | 5.2 |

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

**Physically tested here:** Quadro M5000 (8 GB) and Quadro M2000 (4 GB).
Other sm_52 cards use the same build and adaptive planner, but are not
individually validated; they still need enough combined VRAM/system RAM for
the model and K/V cache. Run `--gpu-probe` to confirm your card reports
compute capability 5.2.

**Not supported by this build:** the other Maxwell tiers — SM 5.0 (for example
GTX 750/750 Ti, GTX 950M/960M, Quadro M1200/M520/M2000M) and SM 5.3 (Jetson
Nano). Unlisted OEM/mobile boards should be checked with `--gpu-probe` rather
than assumed.

The planner reads each card's properties at start (SM count, clock, CUDA cores,
memory size, memory clock/bus, P2P matrix). It reports a `hardware plan:` line.
Validated on the 1 M5000 + 2 M2000 rig with 1, 2, and 3 selected GPUs, including
reordered GPU lists; 4-GPU EP and mixed-VRAM placement are covered by planner
unit tests and simulated matrices, not by a physical 4-card rig here. P2P is
used between M2000 peers when available (the M5000/M2000 pair on this rig falls
back to pinned host transfer); the planner probes both directions.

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
  with a 3-GPU layer-split smoke); DFlash2 remains the faster opt-in on
  math/long prompts, MTP is exact and slightly faster only on short greetings.
  Balanced/Ultra, vision, long contexts, batched/multi-slot serving and other
  prompts/quality are not claimed.

## Limits and roadmap

- **Current focus:** correctness and throughput of Inkling 2 Mini on Maxwell
  `sm_52` and Pascal `sm_61`, especially 16K-context prefill and decode.
- **Next model:** wider Qwen4-35B-A3B validation on `sm_52` and `sm_61` (Balanced/Ultra packs, longer context and more prompts; Compact exact baseline, MTP and DFlash2 are now validated).
- **Future work under consideration:** reusable prefix/block K/V caching,
  CPU-assisted hybrid prefill, bitwise FP8-to-FP32 dequantization, and wider
  batched serving. These are not implemented yet.
- **Opt-in by design:** hardware-specific behaviour (hotswap, placement
  overrides, FP8 K/V) remains opt-in and never changes upstream defaults outside
  the Maxwell scope.

## Repository history

- `be56693` — **Strata 0.1.71 fork baseline**: exact tree of upstream Strata
  commit `8db8753d55850a1e36cf61db19faf8f08fa90f30`, rooted so this public
  repository is self-contained and pushable.
- `8b6e49e` — **MaxTrata engine**: one clean squash of the **349 commits**
  developed since that fork point, containing code, build, tests, tooling and
  licence changes (planning, docs, specs, reviews and logs excluded).
- Later commits on this branch update this README.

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
