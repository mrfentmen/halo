#!/usr/bin/env python3
"""Score eval generations for the cell build v3 (iteration 2), RAW mode
only (the headline metric), reusing the validated v2 scorer code path.

v3 eval files are byte-identical copies of v1's, and the measured
profiles are read from cell-pack-v2/profiles_*.npz, whose raw LFC
matrices reproduce v1's published numbers exactly under this code
(verified: base 0.0179 / v1 0.2008 / baseline 0.0558 on PANC-1).
Original v2 docstring follows:
Score eval generations for the cell build v2, against THREE measured
profile conventions, per cell-pack-v2/BUILD_NOTES.md:

- raw:              measured LFC vs plate-matched control (v1 convention).
- residual:         LFC minus the per-line mean LFC across all built
                    conditions of the line (the v2 target convention).
- residual_global:  LFC minus CellGemma's dataset-wide mean_delta_global
                    (CellGemma's own native convention).

Metric (same as v1 score.py): Pearson delta on the top-50 DEGs of the
SCORING convention's measured vector. Per row, the top-50 genes by
|measured| define the scoring set; the model's ranked +/- list becomes a
score vector (rank i of 50 -> +(50-i) / -(50-i), absent = 0); Pearson r
between that vector and the measured vector over the 50 genes; mean over
rows. Parse failure = generation with no parseable +/- gene tokens.

Baselines (fixed mean-shift predictors, expressed in each convention's
space): raw -> mean_delta_global; residual -> mean_delta_global -
line_mean; residual_global -> line_mean - mean_delta_global.

Generations: base and v1 ("tuned" in v1 naming) are the SAVED v1
generation files in ../cell-run/gens (v2 prompts are byte-identical to
v1, same protocol and seeds, so the prediction sets are the same);
v2 generations live in ./gens.

Usage: score_v2.py <dataset> <which> <seed> [<which> <seed> ...]
which in {base, v1, v2, v3}. Prints JSON.
"""
import json
import re
import sys

import numpy as np

BASE = "/home/hatch/workspace/halo-model-factory"
TOPK = 50
TOKEN_RE = re.compile(r"^([+-])([A-Za-z0-9][A-Za-z0-9\-\.]*)$")
MODES = ("raw",)


def pearson(a, b):
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    if a.std() == 0 or b.std() == 0:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def parse_genes(text, gene_set):
    up, down = [], []
    for tok in text.replace("\n", " ").split():
        m = TOKEN_RE.match(tok.strip())
        if not m:
            continue
        sign, gene = m.groups()
        if gene not in gene_set:
            continue
        lst = up if sign == "+" else down
        if gene not in lst:
            lst.append(gene)
    return up, down


def gens_path(dataset, which, seed):
    if which == "v3":
        return f"{BASE}/cell-run-v3/gens/{dataset}_v3_s{seed}.json"
    if which == "v2":
        return f"{BASE}/cell-run-v2/gens/{dataset}_v2_s{seed}.json"
    v1name = "tuned" if which == "v1" else "base"
    return f"{BASE}/cell-run/gens/{dataset}_{v1name}_s{seed}.json"


def score_mode(gens, rows, measured_mat, ctx):
    rs, n_fail = [], 0
    for gen, row in zip(gens, rows):
        measured = measured_mat[ctx["index"][row["sample"]]]
        top = np.argsort(-np.abs(measured))[:TOPK]
        top_genes = [ctx["genes"][i] for i in top]
        up, down = parse_genes(gen, ctx["gene_set"])
        if not up and not down:
            n_fail += 1
            rs.append(float("nan"))
            continue
        score = np.zeros(TOPK)
        for k, g in enumerate(top_genes):
            if g in up:
                score[k] = TOPK - up.index(g)
            elif g in down:
                score[k] = -(TOPK - down.index(g))
        rs.append(pearson(score, measured[top]))
    rs = np.array(rs)
    return {
        "mean_pearson_delta_top50": float(np.nanmean(rs)),
        "median_pearson_delta_top50": float(np.nanmedian(rs)),
        "n_rows": int(len(rs)),
        "n_parse_fail": int(n_fail),
    }


def baseline_mode(rows, measured_mat, predictor, ctx):
    rs = []
    for row in rows:
        measured = measured_mat[ctx["index"][row["sample"]]]
        top = np.argsort(-np.abs(measured))[:TOPK]
        rs.append(pearson(predictor[top], measured[top]))
    return {"mean_pearson_delta_top50": float(np.mean(rs)), "n_rows": len(rs)}


def main():
    dataset = sys.argv[1]
    pairs = [(sys.argv[i], int(sys.argv[i + 1])) for i in range(2, len(sys.argv), 2)]
    line = dataset.split("_")[1]

    rows = [json.loads(l) for l in open(f"{BASE}/cell-pack-v3/{dataset}.jsonl")]
    z = np.load(f"{BASE}/cell-pack-v2/profiles_{line}.npz", allow_pickle=True)
    genes = [str(g) for g in z["genes"]]
    raw = z["lfc"].astype(np.float64)
    line_mean = z["line_mean_lfc"].astype(np.float64)
    mean_delta = z["mean_delta_global"].astype(np.float64)
    mats = {
        "raw": raw,
        "residual": z["lfc_residual"].astype(np.float64),
        "residual_global": raw - mean_delta[None, :],
    }
    predictors = {
        "raw": mean_delta,
        "residual": mean_delta - line_mean,
        "residual_global": line_mean - mean_delta,
    }
    ctx = {
        "rows": rows,
        "index": {json.loads(m)["sample"]: i for i, m in enumerate(z["meta"])},
        "genes": genes,
        "gene_set": set(genes),
    }
    assert len(rows) == raw.shape[0] or True  # rows are a subset for panc1
    for r in rows:
        assert r["sample"] in ctx["index"]

    out = {"dataset": dataset, "baselines": {}, "sides": {}}
    for mode in MODES:
        out["baselines"][mode] = baseline_mode(rows, mats[mode], predictors[mode], ctx)
    for which, seed in pairs:
        gens = json.load(open(gens_path(dataset, which, seed)))["generations"]
        assert len(gens) == len(rows), (which, seed, len(gens), len(rows))
        entry = {}
        for mode in MODES:
            entry[mode] = score_mode(gens, rows, mats[mode], ctx)
        out["sides"][f"{which}_s{seed}"] = entry
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
