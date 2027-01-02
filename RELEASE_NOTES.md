# MaxTrata 0.3.3

MaxTrata 0.3.3 follows up the Qwen4 exact prefill work with retained measured
improvements on Maxwell `sm_52` and Pascal `sm_61`.

## Highlights

- **Q4S scalar prefill tile:** 8-warp/256-thread blocks with 8 rows per block
  and precomputed tile activation offsets in shared memory. Both changes are
  exact. Measured prefill ABBA:
  - 8-warp blocks: +1.9% P4000 / +8.8% M5000
  - activation-offset precompute: +1.4% P4000 / +0.9% M5000
  - resulting prompt processing: ~188 tok/s P4000, ~147 tok/s M5000 (README
    also keeps the 3-GPU layer-split figure at ~129 tok/s with DFlash2)
- **DFlash2 draft GEMM:** signed-nibble Q4 unpack without xsum DP4A chains.
  Exact across variants 43/17/1, neutral on P4000 and mean +1.1% decode on
  M5000. Refreshed 128-token DFlash2 spot checks (long/math/short):
  - P4000: 42.9/44.0/35.5 tok/s
  - M5000: 36.3/37.4/30.4 tok/s
- **Opt-in layer split stays as documented:** P4000 + M5000 serve
  (`--gpu 2,0 --layer-split 18 --serve`, DFlash2 spec 6) ~40.2/47.7/49.8 tok/s
  on short/math/long vs ~36.5/40.7/44.6 on P4000 alone.
- **README and docs:** updated with the measured numbers and current 0.3.3
  examples. Other experiments in this pass did not clear the performance gate
  and were reverted; they are not part of this release.

## Platforms and downloads

- **Linux x86-64:** `MaxTrata-0.3.3-linux-x86_64-sm52-sm61.tar.gz`
- **Windows x86-64:** `MaxTrata-0.3.3-windows-x86_64-sm52-sm61.zip`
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
