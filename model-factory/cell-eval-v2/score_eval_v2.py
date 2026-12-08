#!/usr/bin/env python3
"""Score eval generations under FROZEN or EVAL-V2 (pooled) profiles.

Iteration 3 scorer. The scoring code path (parse, rank-score vector,
top-50 |measured| set, Pearson) is copied verbatim from the validated
score_v3.py / score_deepened.py path: RAW Pearson delta on top-50 DEGs,
generations paired positionally to the frozen v1 eval files, measured
profiles paired by sample id. Run under /usr/bin/python3 (numpy
1.26.4) - REQUIRED to reproduce the published numbers.

Protocols:
- frozen: measured profiles = cell-pack-v2/profiles_{line}.npz raw LFC
  (identical matrices to the v1 pack; reproduces every published
  frozen-protocol number).
- pooled (eval protocol v2): measured profiles =
  cell-eval-v2/profiles_{line}_pooled.npz, built from the pooled
  harvest (191 shards; v1 + iteration-2 top-up).

Baseline: the fixed mean-shift predictor (CellGemma mean_delta_global
vector) scored identically, as in every prior run.

Usage: score_eval_v2.py <frozen|pooled> <eval_panc1|eval_aspc1>
       <which> <seed> [<which> <seed> ...]
which in {base, v1, v2, v3, v4}. Prints JSON.
"""
import json
import re
import sys

import numpy as np

BASE = "/home/hatch/workspace/halo-model-factory"
TOPK = 50
TOKEN_RE = re.compile(r"^([+-])([A-Za-z0-9][A-Za-z0-9\-\.]*)$")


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
    if which in ("v2", "v3", "v4"):
        return f"{BASE}/cell-run-{which}/gens/{dataset}_{which}_s{seed}.json"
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
    protocol, dataset = sys.argv[1], sys.argv[2]
    pairs = [(sys.argv[i], int(sys.argv[i + 1])) for i in range(3, len(sys.argv), 2)]
    line = dataset.split("_")[1]

    rows = [json.loads(l) for l in open(f"{BASE}/cell-pack/{dataset}.jsonl")]
    if protocol == "frozen":
        z = np.load(f"{BASE}/cell-pack-v2/profiles_{line}.npz", allow_pickle=True)
    else:
        z = np.load(f"{BASE}/cell-eval-v2/profiles_{line}_pooled.npz",
                    allow_pickle=True)
    genes = [str(g) for g in z["genes"]]
    raw = z["lfc"].astype(np.float64)
    md = json.load(open(
        f"{BASE}/cell-data/cellgemma/decoders/tahoe/mean_delta_global.json"))
    predictor = np.array([md[g] for g in genes], dtype=np.float64)
    ctx = {
        "index": {json.loads(m)["sample"]: i for i, m in enumerate(z["meta"])},
        "genes": genes,
        "gene_set": set(genes),
    }
    for r in rows:
        assert r["sample"] in ctx["index"], r["sample"]

    out = {"protocol": protocol, "dataset": dataset,
           "baseline": baseline_mode(rows, raw, predictor, ctx), "sides": {}}
    for which, seed in pairs:
        gens = json.load(open(gens_path(dataset, which, seed)))["generations"]
        assert len(gens) == len(rows), (which, seed, len(gens), len(rows))
        out["sides"][f"{which}_s{seed}"] = score_mode(gens, rows, raw, ctx)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
