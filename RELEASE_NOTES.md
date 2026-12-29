# MaxTrata 0.3.1

MaxTrata 0.3.1 is a Qwen4-35B-A3B performance and quality-harness follow-up on
Maxwell `sm_52` and Pascal `sm_61`, plus a clearer GPU/model guide in the
README.

## Highlights

- **Qwen4 exact Q4S work:** per-code Q4S scalar prefill kernel launches, cached
  expert detection for the prefill stager, exact one-FADD Q4S code decode, a
  4×4 DFlash2 Q4 GEMM on `sm_60`/`sm_61`, and a smaller multi-entry verify live
  state. The default Q4S path remains exact.
- **New Qwen4 serve baseline:** the quality harness now has a serve mode and
  tracks the opt-in P4000 + M5000 all-resident layer split
  (`--gpu 2,0 --layer-split 18 --serve`, DFlash2 spec 6). Measured serve
  decode was ~47.5/49.1/51.9 tok/s on short/math/long prompts, versus
  ~41.7/41.8/45.7 on P4000 alone. This placement changes tokens near ties, so
  its quality is tracked separately as `p4000-m5000-ls18-exact`; check it with
  `q4_quality.py --serve`, not the single-card baseline labels.
- **Better GPU discovery:** README now includes a "Find your GPU" table, the
  full NVIDIA Pascal `sm_61` GPU list, a GPU/model FAQ, and both Inkling 2 Mini
  and Qwen4-35B-A3B capability tables.
- **Agent docs:** updated release examples to 0.3.1 and corrected the upstream
  merge note to `v0.2.44`.

## Platforms and downloads

- **Linux x86-64:** `MaxTrata-0.3.1-linux-x86_64-sm52-sm61.tar.gz`
- **Windows x86-64:** `MaxTrata-0.3.1-windows-x86_64-sm52-sm61.zip`
- Matching `.sha256` files are published beside each archive.

Both archives contain `bin/strata-inkling` (Inkling 2 Mini) and `bin/strata`
(Qwen4-35B-A3B `q4_lite`) for real-only dual-arch `sm_52` + `sm_61` SASS.
Supported models remain **Inkling 2 Mini** (`SQ-10` `.strata`, fully
benchmarked) and **Qwen4-35B-A3B** (Compact `.strata` + PLE-Q4, exact-validated
for no-draft, MTP and DFlash2). Qwen4 Balanced/Ultra, vision, long context and
multi-slot serving are not validated. Model packs are not bundled.

## Upgrade notes

- All commands and flags from 0.3.0 remain compatible. Use `bin/strata-inkling`
  for Inkling 2 Mini and `bin/strata` for Qwen4.
- The P4000 + M5000 layer-split serve configuration is opt-in; the default
  single-card and automatic planner paths are unchanged.
- `STRATA_Q4S_Q8=1` remains the opt-in lossy faster path; the default Q4S path
  stays exact. Q4S page-locked tier remains off by default on `sm_52`/`sm_61`.
- Hotswap, mixed-placement and opt-in layer-split modes can change decoded
  tokens near ties; use explicit flags for reproducible baselines.

## Validation and limits

- CI builds the Linux and Windows dual-arch packages containing both engines;
  Windows remains CI-built and has not been run on physical Maxwell/Pascal
  hardware.
- Physical measurements are from the Z440 P4000 + M5000 + M2000 rig. Other
  `sm_52`/`sm_61` cards use the same binary but are not individually validated.
- Qwen4 prefill on Maxwell/Pascal is scalar/FP32 (no Tensor Cores); compact
  decode is exact but below modern-GPU speeds. Contexts beyond documented
  measurements, other models/backends and vision are not claimed.

**Full changelog:** [CHANGELOG.md](CHANGELOG.md)
