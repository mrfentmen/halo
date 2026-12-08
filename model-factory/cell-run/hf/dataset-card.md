---
license: cc0-1.0
task_categories:
  - text-generation
language:
  - en
tags:
  - single-cell
  - drug-response
  - tahoe-100m
  - cellgemma
  - white-circle-halo-competition
configs:
  - config_name: default
    data_files:
      - split: train
        path: train.jsonl
      - split: eval_panc1
        path: eval_panc1.jsonl
      - split: eval_aspc1
        path: eval_aspc1.jsonl
---

# Tahoe PANC-1 / AsPC-1 drug-response pack (CellGemma format, pooled harvest)

**This dataset was created for the White Circle Halo Competition.**

## What it is

SFT and eval rows in CellGemma's format, built from the public
[tahoebio/Tahoe-100M](https://huggingface.co/datasets/tahoebio/Tahoe-100M)
single-cell perturbation dataset (CC0-1.0). Each row pairs a baseline cell
state (ranked top expressed genes of a plate-matched DMSO control
pseudobulk) and a drug perturbation with the measured response: the ranked
top-50 up- and down-regulated genes by log-fold-change against that
control.

Training rows are **PANC-1** (KRAS p.G12D heterozygous, pancreatic ductal
adenocarcinoma). The eval splits are held-out PANC-1 drugs and the full
**AsPC-1** panel (KRAS p.G12D homozygous; a second pancreatic line, never
trained on) as a cross-line generalization test.

This is the deepened-harvest pack (v3): a second, disjoint Tahoe harvest
pooled with the first, raising the median treated cells per training row
from 117 to 151 — the same conditions with cleaner measured targets. No
new drug conditions exist beyond the first pack: Tahoe-100M lists 379
drugs and all of them are already in the split (322 train + 57 eval).

## Splits

| File | Rows | Drugs | Use |
|---|---|---|---|
| `train.jsonl` | 1,070 | 322 | Training (PANC-1) |
| `eval_panc1.jsonl` | 201 | 57 held-out | Eval — split by drug, disjoint from train |
| `eval_aspc1.jsonl` | 1,139 | 375 | Eval only — cross-line |

Measured per-condition log-fold-change profiles over the 19,720-gene
CellGemma universe (`profiles_panc1.npz`, `profiles_aspc1.npz`) accompany
the rows for the Pearson-Δ scoring harness.

The governing eval protocol (eval v2) additionally scores generations
against pooled profiles built from both harvests:
`eval_panc1_pooled.jsonl` / `eval_aspc1_pooled.jsonl` with
`profiles_panc1_pooled.npz` / `profiles_aspc1_pooled.npz`. Under that
protocol the fine-tuned adapter scores 0.1864 on the PANC-1 held-out rows
(base model 0.0192); see the companion adapter card.

## Row schema

`prompt`, `target`, `cell_line`, `drug`, `smiles`, `concentration_uM`,
`sample`, `plate`, `n_cells_treated`, `n_cells_control`. For Halo SFT the
`prompt` becomes the user turn and the `target` the assistant turn under
the Gemma 4 chat template.

## How it was built

Deterministic builder (seed 20261206): pseudobulk treated cells per
condition against plate-matched DMSO controls, top-50 up/down DEGs by
measured log-fold-change. Two documented deviations from CellGemma's own
data recipe: (1) targets rank **raw measured** log-fold-change, not the
residual against the mean-shift prediction — scores computed against this
pack are therefore **not comparable** to CellGemma's published numbers,
which use the residual convention; (2) the Source block is a control
pseudobulk profile, not a single cell. Full build record and verification
are in the builders' BUILD_NOTES in the competition submission repository
(model-factory/cell-pack-v3, model-factory/cell-eval-v2).

## Source and license

All measurements derive from Tahoe-100M (Tahoe Bio, CC0-1.0). This pack is
a reformatting and subsetting of that public data; no new measurements were
made and no model generated any part of it.

## Competition

White Circle Halo Competition, track `ft-gemma`. Used to post-train
`google/cellgemma-e4b` with Halo's `scripts/training/sft.py`.
