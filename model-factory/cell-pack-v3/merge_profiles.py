"""Finisher for the v3 pack (memory-lean rewrite): merge
profiles_train_tmp.npz (deepened train LFC rows, train.jsonl order)
with v1's eval profiles into profiles_panc1.npz (train rows first,
then v1 eval rows in v1 eval-file order). Each npz member is read
exactly once; the output array is preallocated and filled in place."""
import json, os, resource
import numpy as np

HERE = "/home/hatch/workspace/halo-model-factory/cell-pack-v3"
PACK1 = "/home/hatch/workspace/halo-model-factory/cell-pack"

def rss():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // 1024

zt = np.load(os.path.join(HERE, "profiles_train_tmp.npz"), allow_pickle=True)
train_lfc = zt["lfc"]
train_meta = [str(m) for m in zt["meta"]]
genes = [str(g) for g in zt["genes"]]
print(f"train part: {train_lfc.shape}, rss {rss()} MB", flush=True)
del zt
z1 = np.load(os.path.join(PACK1, "profiles_panc1.npz"), allow_pickle=True)
assert [str(g) for g in z1["genes"]] == genes
lfc1 = z1["lfc"]
idx1 = {json.loads(m)["sample"]: i for i, m in enumerate(z1["meta"])}
print(f"v1 part: {lfc1.shape}, rss {rss()} MB", flush=True)
eval_rows = [json.loads(l) for l in open(os.path.join(PACK1, "eval_panc1.jsonl"))]
out = np.empty((len(train_meta) + len(eval_rows), lfc1.shape[1]),
               dtype=np.float32)
out[:len(train_meta)] = train_lfc
for j, r in enumerate(eval_rows):
    out[len(train_meta) + j] = lfc1[idx1[r["sample"]]]
meta = train_meta + [json.dumps({"sample": r["sample"], "drug": r["drug"],
                                 "concentration_uM": r["concentration_uM"],
                                 "plate": r["plate"]}) for r in eval_rows]
del lfc1, train_lfc, z1
print(f"merged: {out.shape}, rss {rss()} MB; saving...", flush=True)
np.savez_compressed(os.path.join(HERE, "profiles_panc1.npz"),
                    genes=np.array(genes), lfc=out, meta=np.array(meta))
print(f"profiles_panc1.npz written, rss {rss()} MB", flush=True)
