#!/usr/bin/env python3
"""Supplementary scorer: identical code path to score_v3.py (raw mode)
but the measured profiles are the DEEPENED-harvest LFC vectors from
cell-pack-v3/deepened_eval/profiles_panc1_deepened.npz and the rows are
the deepened eval rows. Generations are the same saved sets (produced
from the v1 eval prompts; deepened prompts are checked for identity
separately). Run under /usr/bin/python3 (numpy 1.26.4) like the
validated scorer. Usage: score_deepened.py <which> <seed> [...]"""
import json, re, sys
import numpy as np

BASE = "/home/hatch/workspace/halo-model-factory"
TOPK = 50
TOKEN_RE = re.compile(r"^([+-])([A-Za-z0-9][A-Za-z0-9\-\.]*)$")

def pearson(a, b):
    a = np.asarray(a, dtype=np.float64); b = np.asarray(b, dtype=np.float64)
    if a.std() == 0 or b.std() == 0: return float("nan")
    return float(np.corrcoef(a, b)[0, 1])

def parse_genes(text, gene_set):
    up, down = [], []
    for tok in text.replace("\n", " ").split():
        m = TOKEN_RE.match(tok.strip())
        if not m: continue
        sign, gene = m.groups()
        if gene not in gene_set: continue
        lst = up if sign == "+" else down
        if gene not in lst: lst.append(gene)
    return up, down

def gens_path(which, seed):
    if which == "v3":
        return f"{BASE}/cell-run-v3/gens/eval_panc1_v3_s{seed}.json"
    name = "tuned" if which == "v1" else "base"
    return f"{BASE}/cell-run/gens/eval_panc1_{name}_s{seed}.json"

rows = [json.loads(l) for l in open(f"{BASE}/cell-pack-v3/deepened_eval/eval_panc1_deepened.jsonl")]
z = np.load(f"{BASE}/cell-pack-v3/deepened_eval/profiles_panc1_deepened.npz", allow_pickle=True)
genes = [str(g) for g in z["genes"]]
gene_set = set(genes)
index = {json.loads(m)["sample"]: i for i, m in enumerate(z["meta"])}
mat = z["lfc"].astype(np.float64)
md = json.load(open(f"{BASE}/cell-data/cellgemma/decoders/tahoe/mean_delta_global.json"))
pred = np.array([md[g] for g in genes], dtype=np.float64)

rs = []
for row in rows:
    meas = mat[index[row["sample"]]]
    top = np.argsort(-np.abs(meas))[:TOPK]
    rs.append(pearson(pred[top], meas[top]))
out = {"baseline_deepened": float(np.mean(rs)), "sides": {}}
for i in range(1, len(sys.argv), 2):
    which, seed = sys.argv[i], int(sys.argv[i + 1])
    gens = json.load(open(gens_path(which, seed)))["generations"]
    assert len(gens) == len(rows)
    rs, n_fail = [], 0
    for gen, row in zip(gens, rows):
        meas = mat[index[row["sample"]]]
        top = np.argsort(-np.abs(meas))[:TOPK]
        top_genes = [genes[j] for j in top]
        up, down = parse_genes(gen, gene_set)
        if not up and not down:
            n_fail += 1; rs.append(float("nan")); continue
        score = np.zeros(TOPK)
        for k, g in enumerate(top_genes):
            if g in up: score[k] = TOPK - up.index(g)
            elif g in down: score[k] = -(TOPK - down.index(g))
        rs.append(pearson(score, meas[top]))
    out["sides"][f"{which}_s{seed}"] = {
        "mean_pearson_delta_top50": float(np.nanmean(rs)), "n_parse_fail": int(n_fail)}
print(json.dumps(out, indent=1))
