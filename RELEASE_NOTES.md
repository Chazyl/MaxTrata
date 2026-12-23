# MaxTrata 0.2.2

MaxTrata 0.2.2 is the 0.2.1 follow-up with the settings-card help fix. It
includes automatic hotswap and prefix-cache gating, faster host-spill prefill,
and batched decode diagnostics.

## Fixed

- Shortened the `prefix_cache_mib` settings help text to fit the 140-character
  card limit; the Minimal serving runtime test now passes.

## Highlights

- **Hotswap `auto` mode.** `STRATA_INK_HOTSWAP=auto` enables expert hotswap only
  on the Maxwell 3-GPU all-VRAM plan with a configured context of 16K or more.
  `STRATA_INK_HOTSWAP=1` still forces hotswap when you want it elsewhere. The
  `strata tune` scenario `ink_hotswap` now requests `auto`.
- **Hotswap waits for a full chunk.** The default
  `STRATA_INK_HOTSWAP_MIN_TOKENS` is now 512, one full prefill chunk. A swap
  after a single 350-token chunk measured a 6% prefill loss because no later
  chunk could win back the copy cost.
- **Automatic prefix-cache sizing.** `--prefix-cache-mib auto` sizes the
  cross-slot prefix pool from free host RAM at serve start: 256 MiB plus 64 MiB
  per slot, after reserving the larger of 4 GiB and a quarter of free RAM, with
  a 1,024 MiB cap (`STRATA_INK_PREFIX_CACHE_MAX_MIB` overrides the cap; off
  under 128 MiB of headroom). The engine default remains off; the Terminal
  passes `auto` for a CUDA Inkling server, and `prefix_cache_mib` in the run
  config sets an explicit number (0 disables it). The pool logs each kept and
  restored block's cost.
- **Faster host-spill prefill.** When prefill reads a mapped-host K/V tail, one
  KV tile is now shared across 32 query rows instead of 16, halving mapped-host
  K/V reads per prefill chunk.
- **Batched MoE profiling.** `STRATA_INK_MOE_VERIFY_PROF=1` now reports MoE
  phases for multi-slot batched decode as well as single-sequence decode.

## Platforms and downloads

- **Linux x86-64:** `MaxTrata-0.2.2-linux-x86_64-sm52.tar.gz`
- **Windows x86-64:** `MaxTrata-0.2.2-windows-x86_64-sm52.zip`
- Matching `.sha256` files are published beside each archive.

Supported model today remains **Inkling 2 Mini (`SQ-10` `.strata` pack
validated)** on Maxwell 2nd-gen `sm_52` (Linux/Windows x86-64, CUDA 12.8/12.9).
Pascal `sm_61` and Qwen4-35B-A3B are upcoming and not enabled yet. The model
pack is not bundled.

## Upgrade notes

- Existing commands from 0.2.0 remain compatible. `STRATA_INK_HOTSWAP=1` still
  forces swaps; `auto` is the new selective mode.
- `prefix_cache_mib` accepts a number or `auto`; `0` keeps the pool off.
- Hotswap changes expert placement and cross-lane summation order, so decoded
  tokens can differ from a no-hotswap baseline. Use `=1`/`auto` only when that
  is acceptable; keep explicit placement/flags for reproducible baselines.
- The engine's own default for `STRATA_INK_HOTSWAP` remains off; only the
  Terminal/tune wiring asks for `auto` in its qualifying 16K+ 3-GPU plan.

## Validation and limits

- Builds: Linux and Windows `sm_52` packages are built by GitHub Actions for
  this tag; Windows remains CI-built and has not been run on physical Maxwell
  hardware.
- The new hotswap/placement numbers and parity analysis are in the development
  notes, not repeated here; hotswap and prefix caching remain opt-in features.
- Existing limits from 0.2.0 still apply: physical validation is on the Z440
  M5000 + 2× M2000 rig, contexts beyond 32K and non-Maxwell builds are not
  claimed, hybrid nondeterminism can cause token divergence around token 28,
  and FP8 K/V is opt-in and lossy.

**Full changelog:** [CHANGELOG.md](CHANGELOG.md)
