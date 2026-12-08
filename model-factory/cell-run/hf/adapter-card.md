---
license: gemma
base_model: google/cellgemma-e4b
library_name: peft
pipeline_tag: text-generation
tags:
  - lora
  - cellgemma
  - single-cell
  - drug-response
  - white-circle-halo-competition
---

# CellGemma PANC-1 KRAS G12D LoRA adapter (pooled-harvest)

**This adapter was created for the White Circle Halo Competition.**

## What it is

A LoRA adapter (r64, alpha 128, on q/k/v/o/gate/up/down) for
`google/cellgemma-e4b`, post-trained with Halo's own trainer
(`scripts/training/sft.py` from the Halo competition branch, unmodified) to
predict a drug's ranked gene-expression response in **PANC-1**, a KRAS G12D
pancreatic cancer cell line. Given a baseline cell state (ranked highly
expressed genes) and a drug perturbation, the model answers in CellGemma's
format: ranked lists of up-regulated (`+GENE`) and down-regulated (`−GENE`)
genes. It is a drug-response predictor for one cell line — not a treatment,
not a cure claim, and not a general pancreatic model.

This is the pooled-harvest adapter (iteration 3, "v3"): the standing best
adapter of the entry. A later rerun on the pooled harvest reproduced it
bit-for-bit (identical adapter md5), so there is no separate v4 adapter.

## Training

- Data: 1,070 PANC-1 examples built from
  [tahoebio/Tahoe-100M](https://huggingface.co/datasets/tahoebio/Tahoe-100M)
  (CC0-1.0) — see the companion dataset card. This pack deepens the first
  harvest (median 151 treated cells per row vs 117), giving cleaner
  measured targets for the same conditions. Split by drug; the eval drugs
  never appear in training.
- Config: LoRA r64 / alpha 128, lr 1e-4 cosine, completions-only loss,
  max_length 8192, batch 2 × accum 2, 3 epochs (762 steps), seed 20261206.
- Hardware: one NVIDIA H100 (Modal). Trainer time 1,648 s; final train loss
  avg 4.434. Run: Modal app ap-uyymUpzCLnFoSGdkILSNuc, exit 0.
- CellGemma ships no chat template; the canonical Gemma 4 template from
  `google/gemma-4-E4B-it` is used unmodified, and the base weights are
  untouched.

## Results (Pearson Δ on the top-50 DEGs, vs measured profiles)

Governing protocol (eval v2): the saved generations scored against the
pooled deepened-harvest measured profiles for the same eval conditions.

| Eval | Base | Tuned | Mean-shift baseline |
|---|---|---|---|
| PANC-1 held-out drugs, 201 rows / 57 drugs, 3 seeds per side | 0.0192 | **0.1864** | 0.0548 |
| AsPC-1 cross-line, 1,139 rows / 375 drugs, 1 seed per side | −0.0507 | −0.0563 | 0.0778 |

Per-seed PANC-1 means: base 0.0275 / 0.0121 / 0.0180; tuned 0.1887 /
0.1863 / 0.1841. Zero parse failures in every generation pass.

Under the earlier frozen protocol (the first, shallower harvest's
profiles), this adapter scores 0.1697 and the first (v1) adapter 0.2008 —
the first adapter leads only under that superseded protocol; under the
governing pooled protocol this adapter leads it 0.1864 to 0.1709.

## Limitations — read before use

- **No cross-line transfer.** On AsPC-1 (a second KRAS G12D pancreatic line,
  never trained on), the tuned model scores the same as the base model and
  below the mean-shift baseline. A probe run verified the adapter does not
  activate on AsPC-1 prompts. This is a **one-line specialist** (PANC-1),
  not a general pancreatic or drug-response model.
- **Target convention.** The training targets rank raw measured
  log-fold-change. CellGemma was natively trained to rank the residual
  against the mean-shift prediction, so absolute scores here are **not
  comparable** to CellGemma's published 0.56 (residual convention), and the
  base model's near-zero score partly reflects that mismatch. The
  base-vs-tuned comparison above is internally consistent (identical
  scoring on both sides).
- Research artifact from a competition entry. Not validated for any
  clinical, diagnostic, or drug-discovery decision.

## Competition

White Circle Halo Competition, track `ft-gemma`. Base model:
`google/cellgemma-e4b`. Training and eval code, config and full results are
in the competition submission repository (model-factory/cell-run-v3,
model-factory/cell-pack-v3, model-factory/cell-run-v4).
