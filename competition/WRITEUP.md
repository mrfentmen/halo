# CellGemma specialized for KRAS G12D pancreatic cancer drug response

**Team lead: @Mrfentmen**

White Circle Halo Competition — track `ft-gemma`, partner tracks `modal`
and `white-circle`. Base model: `google/cellgemma-e4b`.

## What we did and why

We post-trained Google's CellGemma (`google/cellgemma-e4b`) with Halo's own
trainer — `scripts/training/sft.py` from the Halo competition branch,
unmodified — on a pack built from the public Tahoe-100M dataset: examples
that teach the model to predict a drug's ranked gene-expression response in
PANC-1, a KRAS G12D pancreatic cancer cell line. The point of the entry is a
narrow, measurable specialization: one cell line, one driver mutation,
scored against measured biology on drugs the training never saw. This is a
drug-response predictor for a single cell line — not a treatment, not a
cure claim, and not a general pancreatic model.

The entry grew out of Model Factory (live at
https://model-factory-94r.pages.dev), a product for picking a specialty
pack and a starting model and getting a before/after training report. Its
earlier Qwen2.5-3B runs are summarized under Prior work; the CellGemma run
is the measured result of this submission.

## Method

- **Data.** Pseudobulk profiles per cell-line × condition from Tahoe-100M
  (mean counts per cell → CPM → log1p), plate-matched DMSO controls as the
  Source state, targets = top-50 up / top-50 down genes by measured
  log-fold-change over CellGemma's 19,720-gene universe. The shipped pack
  pools two disjoint harvests (median 151 treated cells per training row,
  vs 117 in the first pack) for cleaner targets: 1,070 training rows over
  322 drugs. Eval: 201 PANC-1 rows over 57 held-out drugs (split by drug,
  disjoint from training, verified) and the full AsPC-1 panel (1,139 rows,
  375 drugs) as a cross-line test that was never trained on.
- **Training.** LoRA r64 / alpha 128 on q/k/v/o/gate/up/down, lr 1e-4
  cosine, completions-only loss, max_length 8192, batch 2 × accum 2,
  3 epochs (762 steps), seed 20261206, Halo `scripts/training/sft.py`
  unmodified, one Modal H100. Trainer time 1,648 s; final train loss avg
  4.434. A rerun on the pooled harvest reproduced the adapter bit-for-bit
  (identical md5), so there is one shipped adapter, not two.
- **Scoring.** Pearson Δ on the top-50 differentially expressed genes: per
  held-out row, Pearson correlation between the model's ranked +GENE/−GENE
  output and the measured log-fold-change vector, averaged over rows.
  Generation: temperature 0.8, top_p 0.95, max 384 new tokens, 3 generation
  seeds per side (20261206, 20261207, 20261208); zero parse failures in
  every pass.

## Results

Headline (governing eval-v2 protocol — the saved generations scored
against the pooled deepened-harvest measured profiles):

- **PANC-1 held-out drugs, 201 rows / 57 drugs, 3 seeds per side:
  base 0.0192 → tuned 0.1864.** Per-seed means: base 0.0275 / 0.0121 /
  0.0180, tuned 0.1887 / 0.1863 / 0.1841. A mean-shift baseline (predicting
  the dataset-wide average response) scores 0.0548 on the same rows, so
  the tuned model beats both the base model and the trivial predictor.
- **AsPC-1 cross-line, 1,139 rows / 375 drugs, 1 seed per side:
  base −0.0507 → tuned −0.0563. No transfer.** AsPC-1 is a second KRAS
  G12D pancreatic line that was never trained on; the adapter does not
  activate on its prompts (verified by a probe run with the adapter
  confirmed loaded), and both models score below the 0.0778 mean-shift
  baseline there. This is a one-line specialist.

Under the earlier frozen protocol (the first, shallower harvest's
profiles) the first adapter scored base 0.0179 → tuned 0.2008 and this
pooled adapter 0.1697 — the first adapter is best only under that
superseded protocol (0.2008 vs 0.1697), while under the governing protocol
the pooled adapter leads it 0.1864 to 0.1709.

Target-convention caveat: the pack's targets rank raw measured
log-fold-change, while CellGemma was natively trained to rank the residual
against the mean-shift prediction. Both sides here are scored identically
against the same measured profiles, so the base-vs-tuned comparison is
internally consistent — but the base model's near-zero score partly
reflects that convention mismatch, and none of these numbers are
comparable to CellGemma's published 0.56, which uses the residual
convention.

## How to reproduce

One command trains: `modal run model-factory/cell-run-v3/modal_app.py`
(1 GPU, H100; 1,648 s of trainer time). Inside, the app checks out Halo's
competition branch and runs `python scripts/training/sft.py` with the
config at `model-factory/cell-run-v3/cell_full_v3.yaml`. Eval passes run
through the same app (`--mode eval --which v3 --dataset eval_panc1 --seed
<seed>`) and are scored by `model-factory/cell-run-v3/score_v3.py`; the
governing pooled-protocol numbers come from re-scoring those saved
generations against the pooled profiles with
`model-factory/cell-eval-v2/score_eval_v2.py`. The dataset is built by
`model-factory/cell-pack-v3/build_pack_v3.py` from `tahoebio/Tahoe-100M`;
the pooled eval profiles are built by
`model-factory/cell-pack-v3/build_deep_eval.py` and
`model-factory/cell-eval-v2/build_aspc1_pooled.py`.

## Platforms used

- **Modal** — the cell run's training and every eval pass ran on Modal
  H100s. The pooled adapter trained on app ap-uyymUpzCLnFoSGdkILSNuc
  (762 steps, 1,648 s, loss avg 4.434); the first adapter trained on app
  ap-Ep1o3cav2fFjX4UV1SiMN4. Kaggle was attempted first for the pooled
  run (dataset `aeeeeeeee/cell-pack-v3`, smoke + training kernels) but
  both kernels sat QUEUED and never started, so training fell back to
  Modal on the identical Halo pipeline. An earlier Model Factory training
  app also ran on Modal (Dec 6, 2026, python-debugging, 100 train rows,
  base 0.975 → tuned 0.950).
- **Kaggle** — where the prior-work Qwen runs below trained (flagship v3,
  hard-pack loop).
- **White Circle** — policy grading of base and tuned eval outputs on the
  prior-work Qwen runs (flagship 3 graded, hard loop 6 graded; 1.0 / 1.0,
  zero flagged). The cell run's outputs were not White Circle graded.
- **Linkup** (sponsor, not a partner track) — optional web-search
  grounding in the site's synthetic-data panel; $100 in API credit.

## Third-party materials

- `google/cellgemma-e4b`, the base model (Google DeepMind, Hugging Face).
- `tahoebio/Tahoe-100M`, the measured single-cell perturbation dataset the
  training and eval data are built from (Hugging Face, CC0-1.0).
- Halo itself: `scripts/training/sft.py` (DistributedSFTTrainer) is the
  trainer, used unmodified.
- `google/gemma-4-E4B-it`, for its chat template only; CellGemma ships no
  chat template, and its weights are unmodified.
- Modal, where the training and eval passes ran (H100).

## Prior work: Model Factory and the Qwen runs

Model Factory's measured runs used Qwen/Qwen2.5-3B-Instruct through our
own notebook pipeline on Kaggle — not the Halo trainer — which is why they
are prior work here and not this submission's measured result:

- Flagship (Python Debugging, 400 train / 40 held-out, execution-scored):
  base 0.95 → tuned 1.00. Small eval, base already strong; the tuned model
  took all 5 points of headroom that existed.
- Hard-pack loop (Python Debugging Hard, 800 train / 80 held-out scored,
  execution-scored): base 0.40 → tuned 1.00 in loop round 1; rounds 2 and
  3 also scored 1.00 and were rejected as flat. White Circle graded 6
  replies inside the run: base 1.0, tuned 1.0, zero policies flagged.
- Modal proof run (Dec 6, 2026): python-debugging, 100 train rows, base
  0.975 → tuned 0.950 — a tiny run on the easy pack at ceiling, reported
  because it happened, not as a gain.

## Limits

The adapter does not transfer across cell lines (AsPC-1 point above).
Training used one cell line and 1,070 rows. The AsPC-1 point was measured
at 1 seed per side, not 3. The eval is our own held-out split of
Tahoe-100M; fresh items may score differently.
