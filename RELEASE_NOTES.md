# MaxTrata 0.3.0

MaxTrata 0.3.0 adds **Qwen4-35B-A3B** support on Maxwell `sm_52` and Pascal
`sm_61`, merges upstream Strata `v0.2.44`, and ships both engines in the Linux
and Windows release archives.

## Highlights

- **Qwen4-35B-A3B Compact on Maxwell and Pascal.** The main `strata` engine is
  now built with `STRATA_GEOMETRY=q4_lite` for dual-arch `sm_52` + `sm_61`.
  It supports the Qwen4-35B-A3B Compact `.strata` pack with PLE-Q4, using the
  exact Q4S decode/verify path. The optional model-card MTP sidecar and
  DFlash2 route are exact-validated on P4000 and M5000.
- **Both engines in every archive.** Linux and Windows packages now contain
  `bin/strata-inkling` (Inkling 2 Mini) and `bin/strata` (Qwen4-35B-A3B
  `q4_lite`), both built for real-only `sm_52` + `sm_61` SASS.
- **Measured Qwen4 decode.** 128-token greedy decode, Compact + PLE-Q4
  (no-draft / model-card MTP / DFlash2): P4000 33.45 / 40.23 / 43.19 tok/s;
  M5000 28.72 / 33.44 / 35.82 tok/s on `long_492`. Latest post-0.2.44
  DFlash2 spot checks are 43.2 / 44.5 / 35.6 tok/s on P4000 and
  36.2 / 37.6 / 30.3 tok/s on M5000. Prompt processing is ~154 tok/s on
  P4000, ~124 tok/s on M5000 and ~126 tok/s on a 3-GPU layer split.
- **Exact Q4S quality harness.** `engine/tests/qwen4/q4_quality.py` checks
  fixed prompts and logits digests against the committed baseline. The default
  Q4S path is exact; `STRATA_Q4S_Q8=1` opts into the faster lossy Q8_1 path.
  The Q4S page-locked tier is off by default on `sm_52`/`sm_61`
  (`STRATA_Q4S_PCIE_TIER=1` opts in).
- **Upstream and Maxwell updates.** Merged Strata `v0.2.44` / engine 0.1.96;
  compiled out the upstream sm_60 HFMA2 attention kernel for `sm_52`/`sm_61`;
  adapted the two-card mixed-EP global K/V window to free VRAM with a bounded
  fallback; kept CPU prefill off on a single fast P4000; prequantized M=1
  Q8_ROW GEMV on `sm_61`; one row per warp for multi-token HC Q8 down reads.

## Platforms and downloads

- **Linux x86-64:** `MaxTrata-0.3.0-linux-x86_64-sm52-sm61.tar.gz`
- **Windows x86-64:** `MaxTrata-0.3.0-windows-x86_64-sm52-sm61.zip`
- Matching `.sha256` files are published beside each archive.

Supported models today: **Inkling 2 Mini** (`SQ-10` `.strata`, fully
benchmarked) and **Qwen4-35B-A3B** (Compact `.strata` + PLE-Q4, exact-validated
for no-draft, MTP and DFlash2). Qwen4 Balanced/Ultra, vision, long contexts and
batched/multi-slot serving are not validated yet. Model packs are not bundled.

## Upgrade notes

- Use `bin/strata-inkling` for Inkling 2 Mini and `bin/strata` for Qwen4.
  Existing Inkling commands remain compatible.
- Qwen4 pack conversion, profile and run commands are in
  [AGENTS_DEPLOY.md](AGENTS_DEPLOY.md) section 8. The Compact pack requires
  one-time conversion from the model-card files.
- `STRATA_INK_MAXWELL=ON` defaults to `52-real;61-real`; set both arch flags to
  `52-real` for the strict `sm_52`-only regression gate.
- The default Q4S activation path is exact; `STRATA_Q4S_Q8=1` is faster but
  lossy. `STRATA_Q4S_PCIE_TIER=1` re-enables the off-by-default page-locked
  tier. Hotswap and mixed-placement modes can change tokens near ties.

## Validation and limits

- CI builds the Linux and Windows dual-arch packages for this tag; Windows is
  CI-built and has not been run on physical Maxwell/Pascal hardware.
- Physical measurements are from the Z440 P4000 + M5000 + M2000 rig. Qwen4 is
  scalar/FP32 on Maxwell/Pascal (no Tensor Cores): compact decode is exact but
  below modern-GPU speeds, and 70 tok/s is not reached yet.
- Windows remains compile-verified only. Other `sm_52`/`sm_61` cards use the
  same build and planner but are not individually validated; contexts beyond
  documented measurements and other models/backends are not claimed.

**Full changelog:** [CHANGELOG.md](CHANGELOG.md)
