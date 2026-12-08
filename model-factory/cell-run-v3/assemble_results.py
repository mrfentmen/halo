#!/usr/bin/env python3
"""Assemble cell-run-v3/results.json from score_v3.py output.

IMPORTANT: score_v3.py must run under /usr/bin/python3 (numpy 1.26.4).
The .cellvenv numpy (2.5.5) produces different argsort tie-breaking on
the LFC top-50 selection and does NOT reproduce v1's published numbers;
the system numpy reproduces them exactly (validated 2026-12-07 on the
saved v1 generations: base 0.0179, v1 0.2008, baseline 0.0558 PANC-1;
base -0.0490, v1 -0.0504, baseline 0.0789 AsPC-1, all seeds, zero
parse failures)."""
import json
import subprocess
import sys

import numpy as np

BASE = "/home/hatch/workspace/halo-model-factory/cell-run-v3"
PY = "/usr/bin/python3"
SEEDS = [20261206, 20261207, 20261208]
BAR = 0.2008  # v1 PANC-1 raw mean (published 0.20085)


def run_score(dataset, pairs):
    args = [PY, f"{BASE}/score_v3.py", dataset]
    for which, seed in pairs:
        args += [which, str(seed)]
    out = subprocess.run(args, capture_output=True, text=True, check=True)
    return json.loads(out.stdout)


def summarize(scored, which, seeds):
    per = {}
    for s in seeds:
        v = scored["sides"][f"{which}_s{s}"]["raw"]
        per[str(s)] = {
            "mean_pearson_delta_top50": v["mean_pearson_delta_top50"],
            "median_pearson_delta_top50": v["median_pearson_delta_top50"],
            "n_rows": v["n_rows"],
            "n_parse_fail": v["n_parse_fail"],
        }
    means = [per[str(s)]["mean_pearson_delta_top50"] for s in seeds]
    return {
        "per_seed": per,
        "mean_of_means": float(np.mean(means)),
        "std_of_means": float(np.std(means)),
    }


def main():
    train_info = json.load(open(f"{BASE}/train_info.json"))
    panc1 = run_score(
        "eval_panc1",
        [("base", s) for s in SEEDS]
        + [("v1", s) for s in SEEDS]
        + [("v3", s) for s in SEEDS],
    )
    aspc1 = run_score(
        "eval_aspc1",
        [("base", 20261206), ("v1", 20261206), ("v3", 20261206)],
    )
    v3_mean = summarize(panc1, "v3", SEEDS)["mean_of_means"]
    keep = v3_mean > BAR
    results = {
        "run": "halo-cell-full-v3",
        "iteration": "improvement loop iteration 2: more training data "
                     "(deepened harvest), v1 raw-target recipe",
        "date": "2026-12-07",
        "base_model": "google/cellgemma-e4b",
        "training": train_info,
        "eval_protocol": {
            "metric": "Pearson delta on top-50 DEGs, RAW scoring (the "
                      "headline convention): per row, Pearson r between "
                      "the model's ranked +/- gene list (rank scores) "
                      "and the measured LFC vector over the 50 genes "
                      "with largest |measured LFC|; mean over rows. "
                      "Measured profiles: cell-pack (v1) profiles via "
                      "cell-pack-v2 npz matrices (verified identical).",
            "scorer": "cell-run-v3/score_v3.py (v2 scorer code path) "
                      "run under /usr/bin/python3 (numpy 1.26.4) — "
                      "REQUIRED: it reproduces v1's published numbers "
                      "exactly from the saved v1 generations; the "
                      ".cellvenv numpy 2.5.5 does not (argsort "
                      "tie-breaking differs).",
            "generation": "sampling, temperature 0.8, top_p 0.95, max "
                          "384 new tokens, batch 8, bf16 on Modal H100 "
                          "— identical harness and conditions to the "
                          "v1/v2 evals. Base and v1 sides are scored "
                          "from their saved v1 generations (prompts "
                          "byte-identical); only v3 generations are new.",
            "panc1_repeats": "3 generation seeds per side "
                             "(20261206/07/08)",
            "aspc1_repeats": "1 generation seed per side (20261206)",
            "caveat": "Pack targets rank RAW measured LFC (v1/v3 "
                      "convention; CellGemma's native target is the "
                      "residual). Absolute values are NOT comparable "
                      "to CellGemma's published 0.56.",
        },
        "eval_panc1_heldout_drugs": {
            "n_rows": 201,
            "drugs": 57,
            "mean_shift_baseline": panc1["baselines"]["raw"],
            "base": summarize(panc1, "base", SEEDS),
            "v1": summarize(panc1, "v1", SEEDS),
            "v3": summarize(panc1, "v3", SEEDS),
        },
        "eval_aspc1_crossline": {
            "n_rows": 1139,
            "drugs": 375,
            "mean_shift_baseline": aspc1["baselines"]["raw"],
            "base": summarize(aspc1, "base", [20261206]),
            "v1": summarize(aspc1, "v1", [20261206]),
            "v3": summarize(aspc1, "v3", [20261206]),
        },
        "verdict": {
            "rule": "v3 becomes current best only if its PANC-1 raw "
                    "mean beats v1's 0.2008.",
            "v3_panc1_raw_mean": v3_mean,
            "bar": BAR,
            "decision": ("KEEP - v3 becomes current best" if keep
                         else "ROLLBACK - v1 remains current best"),
        },
    }
    with open(f"{BASE}/results.json", "w") as f:
        json.dump(results, f, indent=1)
    print(json.dumps(results["verdict"], indent=1))
    print("PANC-1 v3 per-seed:",
          {s: round(results["eval_panc1_heldout_drugs"]["v3"]["per_seed"][str(s)]["mean_pearson_delta_top50"], 4)
           for s in SEEDS})
    print("AsPC-1 v3:",
          round(results["eval_aspc1_crossline"]["v3"]["mean_of_means"], 4))


if __name__ == "__main__":
    sys.exit(main())
