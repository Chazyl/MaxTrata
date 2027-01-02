# Changelog

All notable changes to MaxTrata are recorded here. Release notes for the
latest release are in [RELEASE_NOTES.md](RELEASE_NOTES.md).

## [0.3.3] - 2026-12-30

### Changed

- **Q4S scalar prefill tile:** 8-warp/256-thread blocks (8 rows per block) and
  precomputed per-tile activation offsets in shared memory. Both are exact;
  prefill ABBA was +1.9% P4000 / +8.8% M5000 for the 8-warp block and
  +1.4% P4000 / +0.9% M5000 for the offset precompute, bringing measured prompt
  processing to ~188 tok/s on P4000 and ~147 tok/s on M5000.
- **DFlash2 draft GEMM:** signed-nibble Q4 unpack (`df2_s8n`) with no xsum
  DP4A chain; exact across variants 43/17/1, neutral on P4000 and mean +1.1%
  decode on M5000. Updated 128-token DFlash2 spot checks are 42.9/44.0/35.5
  tok/s on P4000 and 36.3/37.4/30.4 on M5000 (long/math/short).
- **README:** refreshed the measured Qwen4 prefill and DFlash2 numbers; other
  experiments in this pass were below the performance gate and reverted.
- **Docs:** refreshed deployment examples to 0.3.3.

## [0.3.2] - 2026-12-29

### Changed

- **README measured Qwen4 throughput:** refreshed prompt processing to ~184
  tok/s on P4000, ~134 tok/s on M5000 and ~128 tok/s on the 3-GPU layer split
  (with DFlash2); refreshed DFlash2 spot checks to 43.6/44.8/36.0 tok/s on
  P4000 and 36.1/37.7/30.3 on M5000 (long/math/short); refreshed the opt-in
  P4000 + M5000 layer-split serve numbers to ~40.2/47.7/49.8 vs
  ~36.5/40.7/44.6 on P4000 alone (short/math/long).
- **Release notes correction:** removed the reverted one-FADD Q4S decode and
  multi-entry verify live-state experiments from the 0.3.1 changelog and
  release notes.

## [0.3.1] - 2026-12-29

### Changed

- **Qwen4 prefill and DFlash2 work:** per-code Q4S scalar prefill kernel
  launches (+5.0% P4000 / +4.5% M5000 ABBA), cached-expert detection for the
  prefill stager (+7.6% P4000 / +4.5% M5000 ABBA), and a 4×4 DFlash2 Q4 GEMM
  for `sm_60`/`sm_61` (+0.7–1.1% P4000 / +0.4–0.9% M5000 ABBA). Other
  experiments were reverted and are not part of the release.
- **Qwen4 serve baseline:** added serve mode to the quality harness and the
  opt-in P4000 + M5000 all-resident split baseline
  (`--gpu 2,0 --layer-split 18 --serve`, DFlash2 spec 6). Its quality is
  tracked separately as `p4000-m5000-ls18-exact`.
- **README GPU and model guide:** added a "Find your GPU" lookup, the full
  Pascal `sm_61` GPU list, a GPU/model FAQ, and clearer Inkling 2 Mini +
  Qwen4-35B-A3B capability/support wording for search and onboarding.
- **Docs:** corrected the `v0.2.44` merge note and refreshed agent deployment
  examples to the current release version.

## [0.3.0] - 2026-12-28

### Added

- **Qwen4-35B-A3B on Maxwell/Pascal:** the main `strata` engine now builds with
  `STRATA_GEOMETRY=q4_lite` for dual-arch `sm_52` + `sm_61` and supports the
  Qwen4-35B-A3B Compact `.strata` pack with PLE-Q4. Exact Q4S decode/verify
  kernels, grouped GEMV, Q4S code-mask kernels, CPU L3 prefetch and HC Q8
  reads are included; the optional model-card MTP sidecar and DFlash2 route
  are exact-validated on P4000 and M5000.
- **Qwen4 release binaries:** Linux and Windows archives now contain both
  `bin/strata-inkling` (Inkling 2 Mini) and `bin/strata` (Qwen4-35B-A3B
  `q4_lite`).
- **Qwen4 quality harness:** fixed prompts, logits digests and baseline checks
  under `engine/tests/qwen4/` (`q4_quality.py`).
- **Two-card mixed EP K/V window:** adapts the global K/V window to free VRAM,
  with a bounded fallback when the preferred window does not fit; P4000
  single-card CPU-prefill is kept off on fast GPUs, and sm_61 M=1 Q8_ROW GEMV
  uses prequantized activation paths.

### Changed

- **Upstream base:** merged Strata `v0.2.44` / engine 0.1.96 into the Maxwell
  fork; dual-arch `52-real;61-real` builds and the Qwen4-35B-A3B exact work
  remain. The upstream sm_60 HFMA2 attention kernel is compiled out for
  sm_52/sm_61.
- **Q4S page-locked tier:** off by default on sm_52/sm_61 (its free-RAM-sized
  tier changed the CPU/GPU miss split and broke exact repeatability);
  `STRATA_Q4S_PCIE_TIER=1` opts in. The default Q4S decode/verify path is
  exact; `STRATA_Q4S_Q8=1` opts into the faster lossy Q8_1 activation path.
- **Post-merge HC Q8 read:** one row per warp for multi-token HC Q8 down reads
  on sm_52/sm_61.

### Validated

- Qwen4-35B-A3B exact baselines pass byte-identically on P4000 (`p4000-sm61-exact`)
  and M5000 (`m5000-sm52-exact`) for no-draft, DFlash2 (`--spec 6`) and MTP
  (`--spec 2`) after the merge.
- Qwen4 Compact + PLE-Q4 128-token greedy decode (exact, no-draft / MTP /
  DFlash2): P4000 33.45 / 40.23 / 43.19 tok/s and M5000 28.72 / 33.44 / 35.82
  tok/s on `long_492`; latest post-0.2.44 DFlash2 spot checks are
  43.2 / 44.5 / 35.6 tok/s on P4000 and 36.2 / 37.6 / 30.3 on M5000.
- Inkling 2 Mini dual-arch binary passes the Maxwell SASS audit and the P4000 +
  M5000 bench smoke (34.4 tok/s draft off, 34.8 tok/s draft on at ctx 256).

## [0.2.4] - 2026-12-24

### Added

- **Pascal `sm_61` and dual-arch packages:** the Maxwell release workflow now
  builds Linux and Windows packages with
  `-DCMAKE_CUDA_ARCHITECTURES="52-real;61-real"` and
  `-DSTRATA_INK_CUDA_ARCHS="52-real;61-real"` (real-only `sm_52` + `sm_61`
  SASS, no PTX), packaged as `MaxTrata-<version>-<platform>-sm52-sm61`.
  Validated on a Quadro P4000 (single and mixed with sm_52 cards); `sm_61`
  uses native `__dp4a` (`IDP.4A.S8.S8`), `sm_52` uses 4× `vmad`, and a source
  build with `52-real` remains the sm_52-only regression gate.
- **Mixed `sm_52` + `sm_61` expert parallel:** the planner admits both compute
  capabilities and all supported cards in one EP plan, including mixed-arch
  pairs and triples. Measured draft-off: P4000 only ~26 tok/s, P4000 + M5000
  ~37.6 tok/s, P4000 + M5000 + M2000 ~38.7 tok/s; lookup drafting measured
  72.8–84.9 tok/s on mixed EP.

### Changed

- **Two-card mixed EP K/V placement:** reserves the unembed screen and a
  4K-token global K/V window on the primary card when the peer still holds all
  experts. At 4K all global K/V stays in VRAM; at 16K the first 5,120
  positions stay in VRAM and the tail maps to host. Measured `0,1` draft off:
  1024/2630/4096 prompts 270.0/263.1/267.3 ppts and 37.85/38.15/37.5 tok/s;
  7848 prefill 258.3 ppts (digest `9b15fed64ef16980`). `--kv-offload off`
  auto-sizes a 16K startup to about 12.5K instead of clamping to 256 tokens.
- **Build-graph check:** now allows enabled DSpark headers in the Maxwell
  build-graph validation.

## [0.2.3] - 2026-12-24

### Added

- **Multi-slot hotswap auto:** `STRATA_INK_HOTSWAP=auto` now also enables on
  the Maxwell 3-GPU all-VRAM plan when the server is configured with 4 or more
  slots, below the 16K single-slot gate. The default swap budget is now 512
  (256 bound at 8 slots; 512 measured +1.9% there, neutral at 2 slots, GEN 16
  and single-slot). Measured hotswap off -> auto, aggregate tokens/wall:
  16K 4 slots 8.37 -> 8.99, 16K 8 slots 6.89 -> 7.90, 8K 8 slots
  6.90 -> 7.92, 4K 8 slots 6.42 -> 7.29; 2 slots stay neutral.
- **Async prompt-checkpoint parity harness:** added measurements and checks
  across 65/256/512/513/1024/1025/1540-token prompts, two repetitions and
  multi-slot isolation; documented shape-dependent checkpoint behavior and
  corrected the prefix-pool block accounting.

### Changed

- **Multi-slot main-card K/V reserve:** ep3 still reserves the full configured
  context for a single slot, but multi-slot loads now reserve only the initial
  mapped window and grow on demand; this stops the 4+ GiB main-card reserve at
  8 slots and 16K from pushing experts to host memory.
- **48-row host K/V prefill tile:** when prefill reads a mapped-host K/V tail,
  one KV tile is shared across 48 query rows instead of 32. Measured prefill
  7848 tokens 173.3 -> 179.6 ppts and 16380 at 32K context 146.2 -> 156.5 ppts;
  greedy tokens stayed identical, with all-VRAM/decode neutral.

## [0.2.2] - 2026-12-23

### Fixed

- Shortened the `prefix_cache_mib` settings help text to fit the settings card
  (140-character limit); fixes the failing Minimal serving runtime test.

## [0.2.1] - 2026-12-23

### Added

- **`--prefix-cache-mib auto`:** the cross-slot prefix pool is sized from the host
  RAM free at serve start (256 MiB + 64 MiB per slot, after reserving the larger
  of 4 GiB and a quarter of it, capped at 1,024 MiB; `STRATA_INK_PREFIX_CACHE_MAX_MIB`
  changes the cap; off under 128 MiB of headroom). The engine default stays 0 (off);
  the Terminal passes `auto` for a CUDA Inkling server, and the run config key
  `prefix_cache_mib` sets a number instead (0 turns it off). The pool logs the
  cost of each kept and restored block.
- **Batched MoE profiling:** `STRATA_INK_MOE_VERIFY_PROF=1` now reports the MoE
  phases for multi-slot batched decode as well as single-sequence decode.

### Changed

- **Hotswap `auto` mode:** `STRATA_INK_HOTSWAP=auto` turns the ep3 hotswap on only
  on the Maxwell 3-GPU all-VRAM plan with a configured context of 16K or more
  (the `strata tune` gate); `=1` still forces it. The tune scenario
  `ink_hotswap` now asks for `auto`.
- **Hotswap first trigger:** the default `STRATA_INK_HOTSWAP_MIN_TOKENS` is 512,
  one full prefill chunk. A swap after a single 350-token chunk measured a 6%
  prefill loss (no later chunk to win back the copy), so it waits for a full
  chunk.
- **Host K/V tail prefill sharing:** when prefill reads a mapped-host K/V tail,
  one KV tile is shared across 32 query rows instead of 16, halving mapped-host
  K/V reads per prefill chunk.
- Recorded fresh same-build hotswap/placement prefill numbers and the
  summation-order parity analysis (why hotswap can flip near-tie tokens, and
  why a canonical placement-invariant reduction is not wired) in
  `docs/INKLING_MAXWELL.md`.

## [0.2.0] - 2026-12-22

### Added

- **Cross-slot shared-prefix pool:** opt-in host-RAM pool
  (`--prefix-cache-mib N` / `STRATA_INK_PREFIX_CACHE_MIB`) that saves pinned
  text-prefix blocks from one slot and restores the longest matching block in
  another slot, with LRU eviction.
- **Async checkpoint save/restore:** CUDA prompt-end checkpoints are copied on
  a copy stream instead of the compute stream; steady-state save pause measured
  26.4 ms -> 0.2 ms on the Z440 rig. `STRATA_INK_ASYNC_CKPT_SAVE=0` restores the
  old synchronous behavior.
- **Single-pass prompt checkpoint capture:** opt-in
  `STRATA_INK_ASYNC_PROMPT_CKPT=1` removes the extra `prompt_len-1` prefill
  split and its one-token forward step.
- **Windows x86-64 release target:** the Maxwell release workflow now builds
  `MaxTrata-<version>-windows-x86_64-sm52.zip` beside the Linux archive, using
  CUDA 12.8.1 and `sm_52`.

### Changed

- **Long-context DSpark drafting:** default `STRATA_INK_DSPARK_MAXDRAFT` is
  now 1 below 2,048 context and 2 from 2,048 context. The two-row DSpark window
  and faster int8 screen conversion improve long-context drafting (p7848
  32.45 -> 34.77 tok/s, +7% paired; p2630 neutral to +1.5%).
- **Cross-lane hotswap balancing:** the opt-in ep3 hotswap path can move hot
  experts between any two lanes (`main->peer`, `peer->main`, `peer<->peer`);
  measured prefill 2630 189 -> 203 ppts, 7848 185 -> 203, 16380 177 -> 193.
- **Prefill attention tuning:** tile order, score registers and loop unrolling
  reduce attention overhead on sm_52.
- **Upstream base:** synced with Strata v0.2.36 / engine 0.1.87; Maxwell fork
  changes remain opt-in or scoped to the sm_52 path.

### Fixed

- Shared-prefix reuse and pooling now preserve the slot's own shared checkpoint.
- Real shared-prefix RSS probe and single-pass prefill checkpoint reuse tests
  were hardened; mock prefix suite covers 60 tests.
- Windows x86-64 is accepted by the `STRATA_INK_MAXWELL` CMake platform check.

### Release engineering

- Releases are published on `v*` tags with explicit changelog/release notes,
  Linux and Windows artifacts, and SHA-256 checksums.

## [0.1.0] - 2026-12-20

- Initial public MaxTrata release.
- Maxwell `sm_52` Inkling build with FP32 fallbacks and tuned decode/prefill
  kernels; 1-4 GPU adaptive expert-parallel/layer-split planner.
- DSpark speculative drafting, prompt lookup, screened head paths, FP8 K/V
  opt-in, hotswap opt-in and agent deployment guide.
- Linux x86-64 CUDA 12.8 release archive and release workflow.
