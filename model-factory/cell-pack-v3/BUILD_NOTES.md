# BUILD_NOTES — Cell pack v3 (iteration 2: MORE DATA, v1 recipe)

Status: FINAL — built 2026-12-07 from the deepened harvest. All numbers
below are from `build_meta.json` and post-build verification.

## Why v3 exists, and what the data axis actually offered

Iteration 1 (v2, residual targets) failed cleanly (0.0905 vs v1's
0.2008); the recorded conclusion was to keep the v1 raw-target recipe
and pull the next lever: more training data. Before building, the
Tahoe-100M PANC-1 universe was audited for what "more" can mean:

- **No new drugs exist.** Tahoe's `drug_metadata` holds 379 drugs;
  the v1 pack already uses all 379 (322 train + 57 held-out eval).
  The full PANC-1 set yields **zero** additional drug conditions.
- **Almost no new conditions exist.** The v1 harvest already found
  1,303 of the ~1,344 sample conditions for PANC-1; the only unbuilt
  ones were the 33 that fell under the 30-treated-cell floor (26 of
  them train-drug conditions).
- **The remaining axis is depth**: more cells per condition → less
  noisy pseudobulks → cleaner LFC targets for every row. That is what
  v3 is.

## What was done

1. **Deepened harvest.** `harvest.py --stride 24 --offset 6` pulled
   shards 6, 30, 54, … (all fresh indices, none overlapping the v1
   harvest) on top of the existing pull in `../cell-data/extracted`.
   The sandbox proxy cut nearly every ~100 MB download at least once
   (huggingface_hub resume handled it) and the top-up was stopped
   early when the training platform queue became the critical path.
   Final depth: **191 shards** (v1: 152), **224,839 PANC-1 cells**
   (v1: 180,741, +24%) and 132,112 AsPC-1 cells (v1: 101,111, +31%).
2. **Rebuild with the v1 builder's rules, unchanged** (`build_pack_v3.py`
   is the v1 builder with only the split/output changes listed below):
   same gene universe, pseudobulk, plate-matched DMSO controls, raw-LFC
   target rule, prompt format, and ≥30/≥30 cell floors.
3. **Split frozen to v1.** The eval drug list is forced to v1's 57
   drugs from `../cell-pack/build_meta.json` (asserted in the builder);
   train/eval drug disjointness asserted. `eval_panc1.jsonl`,
   `eval_aspc1.jsonl`, and `profiles_aspc1.npz` shipped in this pack
   are **byte-identical copies of v1's files** (verified with `cmp`),
   so the eval protocol — prompts, measured profiles, scorer, and the
   0.2008 bar — is exactly v1's. `profiles_panc1.npz` = deepened train
   profiles (train.jsonl order) followed by v1's eval profiles in
   eval-file order (verified: eval rows match v1's matrix exactly).

## Counts: v1 → v3

| | v1 | v3 |
|---|---|---|
| Harvest shards | 152 | 191 |
| PANC-1 cells harvested | 180,741 | 224,839 |
| Train rows | 1,069 | **1,070** |
| Train drugs | 322 | 322 |
| New train conditions | — | 1 (`smp_2033`) |
| Median treated cells / train row | 117 | **151** |
| Mean treated cells / train row | 137.5 | 170.7 |
| Skipped conditions (both lines) | 200 | 165 |

Read plainly: at the depth reachable tonight, deepening bought
**denoising, not scale** — every train row's target is computed from
~24–29% more cells (LFC sampling noise scales ~1/√n, so ≈0.88×),
25 of v1's 26 sub-floor train conditions stayed sub-floor (their
harvested counts are far below 30 even at this depth), and exactly
one new row crossed. A materially deeper harvest (stride 12 or 8,
~2–4× cells) remains possible; it is a download-time decision, not a
method change.

## Verification performed

- All 2,410 rows pass the v1 format checks (target = exactly 100
  tokens, 50 `+` / 50 `−`; prompt ends with `Target: ` and contains
  the Mean Global block).
- Train/eval drug sets disjoint (empty intersection, asserted in the
  builder and re-checked after the build); eval drug set equals v1's.
- Eval files byte-identical to v1 (`cmp`); profiles matrix shape
  1,271 × 19,720 with meta order == train-file order + eval-file order;
  eval LFC rows identical to v1's npz.

## Build incidents (recorded, not hidden)

- The builder was OOM-killed twice inside the sandbox's shared memory
  cap during the profiles-assembly step (the main process peaked at
  only ~1.4 GB RSS; the kills track to cell-level memory pressure,
  aggravated by a wasteful repeated-decompression loop in the first
  merge implementation). The build was restructured to dump train
  profiles to a tmp npz in-process and merge in a separate
  memory-lean finisher (`merge_profiles.py`, peak 302 MB), which
  completed cleanly. All pack files above come from the completed run
  and were re-verified after the fact.
- The full per-condition skipped list for v3 was held in the killed
  processes' memory and was not preserved; `build_meta.json` records
  the count (165) and the reason pattern (every printed example was
  `treated cells < 30`, as were all 200 of v1's).
