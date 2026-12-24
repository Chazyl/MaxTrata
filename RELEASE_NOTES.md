# MaxTrata 0.2.3

MaxTrata 0.2.3 improves multi-slot serving and host-spill prefill on Maxwell
(`sm_52`) GPUs, with no new required flags or model changes.

## Highlights

- **More usable main-card VRAM with multiple slots.** The ep3 planner no longer
  reserves the whole configured context per slot for the main-card K/V on a
  multi-slot load. It keeps the initial mapped window and grows on demand, so
  experts are not pushed to host RAM at high slot counts. Single-slot behavior
  is unchanged (the full context stays on the card).
- **Hotswap `auto` covers multi-slot serve.** `STRATA_INK_HOTSWAP=auto` now
  also enables on the 3-GPU all-VRAM plan when 4 or more serve slots are
  configured, below the 16K single-slot gate. The swap-budget default is now
  512. Aggregate tokens/wall (hotswap off -> auto): 16K 4 slots 8.37 -> 8.99,
  16K 8 slots 6.89 -> 7.90, 8K 8 slots 6.90 -> 7.92, 4K 8 slots 6.42 -> 7.29;
  2 slots stay neutral.
- **Faster host-spill prefill.** The host K/V prefetch path now shares one tile
  across 48 query rows instead of 32. Measured prefill: 7848 tokens
  173.3 -> 179.6 ppts, and 16380 tokens at 32K context 146.2 -> 156.5 ppts.
  Greedy tokens stayed identical; all-VRAM prefill and decode were neutral.
- **Prompt-checkpoint parity evidence.** Added a parity harness over
  65/256/512/513/1024/1025/1540-token prompts, two repetitions and multi-slot
  isolation, and documented shape-dependent checkpoint behavior; corrected the
  prefix-pool block accounting.

## Platforms and downloads

- **Linux x86-64:** `MaxTrata-0.2.3-linux-x86_64-sm52.tar.gz`
- **Windows x86-64:** `MaxTrata-0.2.3-windows-x86_64-sm52.zip`
- Matching `.sha256` files are published beside each archive.

Supported model today remains **Inkling 2 Mini (`SQ-10` `.strata` pack
validated)** on Maxwell 2nd-gen `sm_52` (Linux/Windows x86-64, CUDA 12.8/12.9).
Pascal `sm_61` and Qwen4-35B-A3B are upcoming and not enabled yet.

## Upgrade notes

- No new required flags. Existing commands from 0.2.2 remain compatible.
- `STRATA_INK_HOTSWAP=auto` now qualifies more multi-slot configurations; use
  `STRATA_INK_HOTSWAP=0`/off if you need to disable it. Hotswap changes expert
  placement and summation order, so decoded tokens can differ from a strict
  no-hotswap baseline.
- `STRATA_INK_HOTSWAP=1` still forces hotswap; explicit user flags win.

## Validation and limits

- CI builds the Linux and Windows `sm_52` packages for this tag; Windows remains
  CI-built and has not been run on physical Maxwell hardware.
- Physical measurements are from the Z440 M5000 + 2× M2000 rig; contexts beyond
  32K, non-Maxwell builds and other models are not claimed.
- Existing limits apply: hybrid nondeterminism can change tokens around token
  28, and FP8 K/V is opt-in and lossy.

**Full changelog:** [CHANGELOG.md](CHANGELOG.md)
