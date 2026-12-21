# MaxTrata 0.2.0

MaxTrata 0.2.0 brings faster long-context drafting and prefill on Maxwell
(`sm_52`) GPUs, asynchronous prompt checkpointing, cross-slot prefix reuse, and
the first Windows x86-64 release build.

## Highlights

- **Faster long-context drafting.** DSpark now uses a two-row window for long
  contexts, a faster int8 screen conversion, and a default draft cap of 1 below
  2,048 context and 2 from 2,048 context. On the Z440 rig, prompt 7848 improved
  from 32.45 to 34.77 tok/s (+7% paired; +4% sweep); prompt 2630 was neutral to
  +1.5%. Long-context decoded tokens can differ from the old cap of 1.
- **Faster prefill hotswap on 3 GPUs.** Opt-in `STRATA_INK_HOTSWAP=1` now
  balances hot experts across any two lanes (main, peer and peer-to-peer)
  instead of only moving them to the main card. Measured prefill: 2630
  189 -> 203 ppts, 7848 185 -> 203, 16380 177 -> 193 (and 198 with
  `STRATA_INK_EP_PLACE=1` at 16380). Hotswap changes cross-lane summation order,
  so decoded tokens can differ.
- **Prompt checkpointing without blocking the first token.** CUDA prompt-end
  checkpoints are saved on a copy stream. In the steady-state measurement the
  save pause dropped from 26.4 ms to 0.2 ms. Warm branch restores took
  0.07-0.14 s and reused 1,536-1,539 tokens on the tested 1,540-token prompt.
- **Cross-slot shared-prefix pool.** `--prefix-cache-mib N` (or
  `STRATA_INK_PREFIX_CACHE_MIB`) keeps pinned text-prefix blocks in host RAM and
  restores the longest match into another slot, with LRU eviction. Opt-in,
  default off; works on CUDA without a layer split. A 256-token block took
  52-54 MiB on the test rig; a full 1,024-token block is about 180-200 MiB.
- **Optional single-pass prompt capture.**
  `STRATA_INK_ASYNC_PROMPT_CKPT=1` captures the checkpoint during the final
  prefill chunk and removes the extra `prompt_len-1` step. Opt-in because it
  changes the last prompt token's batch shape.
- **Prefill attention tuning.** Tile order, score registers and loop unrolling
  reduce sm_52 attention overhead.

## Platforms and downloads

- **Linux x86-64:** `MaxTrata-0.2.0-linux-x86_64-sm52.tar.gz`
- **Windows x86-64:** `MaxTrata-0.2.0-windows-x86_64-sm52.zip`
- Each archive has a matching `.sha256` file. The Windows archive includes the
  CUDA 12.8 runtime/cuBLAS DLLs when present in the build toolkit.

Verify downloads before running:

```sh
sha256sum -c MaxTrata-0.2.0-linux-x86_64-sm52.tar.gz.sha256
```

```powershell
Get-FileHash -Algorithm SHA256 .\MaxTrata-0.2.0-windows-x86_64-sm52.zip
Get-Content .\MaxTrata-0.2.0-windows-x86_64-sm52.zip.sha256
```

Both packages contain `bin/strata-inkling` (`.exe` on Windows), README,
LICENSE, notices, `CHANGELOG.md` and `RELEASE_NOTES.md`. The model pack is not
bundled; use an Inkling 2 Mini SQ-10 `.strata` pack. CUDA 12.8/12.9 is required
(CUDA 13 cannot target Maxwell), and Linux hardware validation remains the
tested Z440 M5000 + 2x M2000 rig. The Windows package is CI-built and has not
been run on physical Maxwell hardware yet.

## Upgrade notes

- Existing commands and defaults from 0.1.0 remain compatible. The new DSpark
  draft cap at 2,048+ context applies unless you set
  `STRATA_INK_DSPARK_MAXDRAFT` explicitly; set it to `1` if you need the old
  behavior.
- `STRATA_INK_ASYNC_CKPT_SAVE=0` restores synchronous checkpoint copies.
- `STRATA_INK_HOTSWAP=1`, `--prefix-cache-mib` and
  `STRATA_INK_ASYNC_PROMPT_CKPT=1` remain opt-in.
- On Windows, pass `--ep-split` explicitly on multi-GPU systems when you want
  expert parallelism; the automatic planner prefers layer split on Windows.
- For maximum throughput, keep `STRATA_INK_Q8ROW_F32=1` and
  `STRATA_INK_HEAD_SCREEN=1` set on sm_52.

## Validation and limits

- New shared-prefix mock coverage: 60 tests; real reuse, pool and draft-on
  checks were rerun on the Z440 rig.
- Still untested: other Maxwell cards beyond the M5000/M2000 pair, contexts
  beyond 32K, SSD-backed experts, non-Maxwell builds, and physical Windows
  Maxwell GPUs.
- Repeated identical runs can diverge around token 28 from the pre-existing
  hybrid nondeterminism; FP8 K/V is opt-in and lossy.

**Full changelog:** [CHANGELOG.md](CHANGELOG.md)
