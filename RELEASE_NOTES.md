# MaxTrata 0.3.2

MaxTrata 0.3.2 refreshes the README with the measured Qwen4 throughput numbers
and corrects the 0.3.1 release notes. Binaries are unchanged from 0.3.1.

## Highlights

- **Updated Qwen4 measurements in the README:**
  - Prompt processing: ~184 tok/s on P4000, ~134 tok/s on M5000 and ~128 tok/s
    on the 3-GPU layer split with DFlash2 (~137 no-draft).
  - 128-token DFlash2 spot checks (long/math/short): 43.6/44.8/36.0 tok/s on
    P4000 and 36.1/37.7/30.3 on M5000.
  - Opt-in P4000 + M5000 layer-split serve (`--gpu 2,0 --layer-split 18
    --serve`, DFlash2 spec 6): ~40.2/47.7/49.8 tok/s on short/math/long vs
    ~36.5/40.7/44.6 on P4000 alone.
- **Release-note correction:** the v0.3.1 notes incorrectly listed the exact
  one-FADD Q4S decode and multi-entry verify live-state reduction as shipped.
  Both experiments were below the performance gate and reverted; they are not
  in 0.3.1 or 0.3.2.
- **What actually shipped in 0.3.1:** per-code Q4S scalar prefill kernels,
  cached-expert detection for the prefill stager, the 4×4 DFlash2 Q4 GEMM on
  `sm_60`/`sm_61`, the quality-harness serve mode, and the P4000 + M5000
  layer-split serve baseline tracking.

## Platforms and downloads

- **Linux x86-64:** `MaxTrata-0.3.2-linux-x86_64-sm52-sm61.tar.gz`
- **Windows x86-64:** `MaxTrata-0.3.2-windows-x86_64-sm52-sm61.zip`
- Matching `.sha256` files are published beside each archive.

Both archives contain `bin/strata-inkling` (Inkling 2 Mini) and `bin/strata`
(Qwen4-35B-A3B `q4_lite`) for real-only dual-arch `sm_52` + `sm_61` SASS.
Supported models remain **Inkling 2 Mini** (`SQ-10` `.strata`, fully
benchmarked) and **Qwen4-35B-A3B** (Compact `.strata` + PLE-Q4, exact-validated
for no-draft, MTP and DFlash2). Qwen4 Balanced/Ultra, vision, long context and
multi-slot serving are not validated. Model packs are not bundled.

## Validation and limits

- CI builds the Linux and Windows dual-arch packages containing both engines;
  Windows remains CI-built and has not been run on physical Maxwell/Pascal
  hardware.
- Physical measurements are from the Z440 P4000 + M5000 + M2000 rig. Other
  `sm_52`/`sm_61` cards use the same binary but are not individually validated.
- Throughput varies a few percent with thermal state. The layer-split serve
  quality is tracked separately as `p4000-m5000-ls18-exact`; do not compare its
  hashes to single-card generate baselines.

**Full changelog:** [CHANGELOG.md](CHANGELOG.md)
