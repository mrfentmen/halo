# BUILD_NOTES — Eval protocol v2 (pooled-harvest ground truth)

Status: FINAL — built 2026-12-07 for improvement loop iteration 3.

## Why this exists

Iteration 2's supplementary analysis found the frozen eval profiles
(themselves built from the shallow v1 harvest) had become the
bottleneck: v1 partly fits the shallow harvest's noise realization, so
adapters trained on other harvests are mis-ranked against it. Protocol
lesson recorded in cell-run-v3/results.json: deepen the eval profiles,
re-score every adapter, only then compare. Eval protocol v2 is that
fix, formalized.

## Definition

- **Ground truth**: measured LFC profiles recomputed from the POOLED
  harvest in `../cell-data/extracted` — 191 shards = v1's 152 +
  iteration 2's 39 fresh shards. PANC-1: 224,839 cells (v1: 180,741,
  +24%). AsPC-1: 132,112 cells (v1: 101,111, +31%).
- **Same everything else**: same 57 held-out PANC-1 drugs / 201
  conditions, same 1,139 AsPC-1 conditions (375 drugs), same frozen v1
  eval files (generations pair positionally to them; measured profiles
  pair by sample id), same validated scorer code path (raw Pearson Δ
  on top-50 DEGs), run under /usr/bin/python3 (numpy 1.26.4).
- PANC-1 profiles: `profiles_panc1_pooled.npz` is the deepened npz
  from cell-pack-v3/deepened_eval (built from the pooled extraction),
  copied unchanged; all 201 eval samples verified present among its
  1,271 conditions.
- AsPC-1 profiles: `profiles_aspc1_pooled.npz` built fresh by
  `build_aspc1_pooled.py` (build_deep_eval.py's accumulation verbatim,
  AsPC-1 only; the deep-eval build computed these profiles but never
  saved them). 1,173 conditions built; the 34 beyond the frozen 1,139
  crossed the 30-cell floor only at pooled depth and are NOT scored —
  the eval set stays frozen. No frozen eval sample is missing.

## Cell counts per eval condition, old (v1 profiles) → new (pooled)

| line | treated cells, median | treated, mean | control cells, median | control, mean |
|---|---|---|---|---|
| PANC-1 (201 conds) | 132 → **162** | 146.3 → **178.3** | 309 → **385** | 337.3 → **411.1** |
| AsPC-1 (1,139 conds) | 72 → **84** | 84.4 → **109.5** | 172 → 172 | 174.9 → **231.8** |

Per-condition counts: `eval_panc1_pooled.jsonl` /
`eval_aspc1_pooled.jsonl` (pooled) vs `../cell-pack/eval_*.jsonl` (v1).

## Scorer validation (before any number was trusted)

`score_eval_v2.py` was run against the FROZEN profiles first and
reproduces every published frozen-protocol number digit-for-digit
(PANC-1 baseline 0.05578554990967472; base/v1/v2/v3 per-seed values;
AsPC-1 baseline 0.0789266411002004 and all four sides). Against the
pooled PANC-1 profiles it reproduces iteration 2's supplementary
numbers exactly (base 0.0192, v1 0.1709, v3 0.1864, baseline 0.0548,
same per-seed values). Zero parse failures in every pass.

## Caveats

- **Prompt drift (carried from iteration 2, now quantified for both
  lines)**: generations were produced from the frozen v1 eval prompts,
  but pooled control pools change the Source top-1000 lists — 74 of
  201 PANC-1 eval prompts and 430 of 1,139 AsPC-1 eval prompts differ
  from their pooled-harvest counterparts. Generations pair to
  conditions by sample id / frozen file order, exactly as in iteration
  2's supplementary analysis. The drift cuts both ways (every side was
  generated under the same frozen prompts) but it is a real
  conditioning mismatch between generation prompts and ground-truth
  profiles, and it is larger on AsPC-1.
- Targets still rank RAW LFC (the v1 convention); absolutes are NOT
  comparable to CellGemma's published 0.56 (residual convention).
- The frozen protocol remains the record of iterations 0–2; eval v2
  governs adapter comparisons from iteration 3 on.
