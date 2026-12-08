#!/usr/bin/env python3
"""Conversation-wrap cell-pack-v3 train.jsonl exactly as v1/v2
({"prompt": [{"role": "user", ...}, {"role": "assistant", ...}]}).
Eval conv files are byte-identical copies of cell-run/data (the frozen
v1 wraps of the frozen v1 eval files)."""
import json, os, shutil

BASE = "/home/hatch/workspace/halo-model-factory"
SRC = os.path.join(BASE, "cell-pack-v3")
DST = os.path.join(BASE, "cell-run-v3", "data")
V1DATA = os.path.join(BASE, "cell-run", "data")

rows = [json.loads(l) for l in open(os.path.join(SRC, "train.jsonl"))]
with open(os.path.join(DST, "train_conv.jsonl"), "w") as f:
    for r in rows:
        rec = {"prompt": [
            {"role": "user", "content": r["prompt"]},
            {"role": "assistant", "content": r["target"]},
        ]}
        f.write(json.dumps(rec) + "\n")
print(f"train_conv.jsonl: {len(rows)} rows")
for fn in ("eval_panc1_conv.jsonl", "eval_aspc1_conv.jsonl"):
    shutil.copyfile(os.path.join(V1DATA, fn), os.path.join(DST, fn))
    print(f"{fn}: copied byte-identical from cell-run/data")
