# MaxTrata 0.2.4

MaxTrata 0.2.4 adds Pascal `sm_61` support, dual-arch `sm_52` + `sm_61`
release packages, and mixed-arch expert parallel for Inkling 2 Mini.

## Highlights

- **Pascal `sm_61` support in one dual-arch binary.** Linux and Windows packages
  are built with real-only `52-real;61-real` SASS (no PTX). The same archive
  runs on Maxwell `sm_52` cards (M5000/M2000) and Pascal `sm_61` cards
  (P4000/P40/P4/GTX 10-series). `sm_61` uses native `__dp4a`
  (`IDP.4A.S8.S8`); `sm_52` uses the 4× `vmad` fallback. `__dp4a` and the
  `sm_52` path are bit-exact; summation order still varies by placement.
- **P4000 validation.** A Quadro P4000 was tested singly and mixed with the
  Z440's M5000 + M2000. Fresh 36-token greedy draft-off: P4000 alone ~26 tok/s;
  P4000 + M5000 mixed EP ~37.6 tok/s; P4000 + M5000 + M2000 mixed EP
  ~38.7 tok/s (2630-token prefill 287.3 ppts / decode 38.1 tok/s). Lookup
  drafting measured 72.8–84.9 tok/s on mixed EP.
- **Mixed `sm_52` + `sm_61` expert parallel.** The planner admits supported
  `sm_52`/`sm_61` cards in one EP plan, including mixed-arch pairs and triples,
  and falls back to layer split when the cards do not fit. Explicit
  `--layer-split` still forces layer split and `--ep-split` keeps the legacy
  placement.
- **Two-card mixed EP K/V placement.** The primary card reserves the unembed
  screen and a 4K-token global K/V window when the peer holds all experts: at
  4K all global K/V stays in VRAM; at 16K the first 5,120 positions stay in
  VRAM (the 352 MiB tail maps to host). Measured `0,1` draft off:
  1024/2630/4096 prompts 270.0/263.1/267.3 ppts and 37.85/38.15/37.5 tok/s;
  7848 prefill 258.3 ppts (digest `9b15fed64ef16980`). `--kv-offload off` now
  auto-sizes a 16K startup to about 12.5K instead of clamping to 256 tokens.
- **Build-graph check fix.** Enabled DSpark headers are now accepted by the
  Maxwell build-graph validation.

## Platforms and downloads

- **Linux x86-64:** `MaxTrata-0.2.4-linux-x86_64-sm52-sm61.tar.gz`
- **Windows x86-64:** `MaxTrata-0.2.4-windows-x86_64-sm52-sm61.zip`
- Matching `.sha256` files are published beside each archive.

Supported model today remains **Inkling 2 Mini (`SQ-10` `.strata` pack
validated)** on `sm_52` and `sm_61` (Linux/Windows x86-64, CUDA 12.8/12.9).
Qwen4-35B-A3B is upcoming for both architectures and not enabled yet. The model
pack is not bundled.

## Upgrade notes

- v0.2.3 single-arch `sm_52` archives are superseded by the dual-arch
  `sm_52-sm61` archives; update download names accordingly.
- Existing commands from 0.2.3 remain compatible. `STRATA_INK_MAXWELL=ON`
  defaults to `52-real;61-real`; set both arch flags to `52-real` for the
  strict `sm_52`-only regression gate.
- `--gpus` uses CUDA ordinals; note `--gpu N` selects one ordinal while a bare
  `--gpus 1` means "one GPU" (ordinal 0). Use `--gpus 0,1` or `--gpus 1,0` for
  explicit lists. Do not assume `nvidia-smi` order matches CUDA order; use
  `--gpu-probe`.
- Mixed EP changes cross-lane summation order, so decoded tokens can differ
  from single-GPU or other placements near ties (one mixed EP `0,1` run flipped
  at token 28). Use the `hardware plan:` line to confirm mode and transport.
  P2P is unavailable on the tested PHB rig, so mixed EP uses pinned-host
  transport.

## Validation and limits

- CI builds the Linux and Windows dual-arch packages for this tag; Windows
  remains CI-built and has not been run on physical Maxwell/Pascal hardware.
- Physical measurements are from the Z440 P4000 + M5000 + M2000 rig; other
  `sm_52`/`sm_61` cards use the same build and planner but are not individually
  validated. Contexts beyond 32K, non-Maxwell/Pascal builds and other models are
  not claimed.
- Existing limits apply: hybrid nondeterminism can change tokens around token
  28, hotswap changes placement/summation order, and FP8 K/V is opt-in/lossy.

**Full changelog:** [CHANGELOG.md](CHANGELOG.md)
