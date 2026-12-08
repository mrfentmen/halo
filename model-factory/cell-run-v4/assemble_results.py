#!/usr/bin/env python3
"""Assemble cell-run-v4/results.json: score every side under BOTH
protocols with the validated eval-v2 scorer (subprocess calls to
cell-eval-v2/score_eval_v2.py under /usr/bin/python3) and write the
full record with verdicts."""
import json
import statistics
import subprocess
import sys

BASE = "/home/hatch/workspace/halo-model-factory"
SCORER = f"{BASE}/cell-eval-v2/score_eval_v2.py"
SEEDS_P = [20261206, 20261207, 20261208]
SEEDS_A = [20261206]
SIDES = ["base", "v1", "v2", "v3", "v4"]


def run(protocol, dataset, seeds):
    args = ["/usr/bin/python3", SCORER, protocol, dataset]
    for side in SIDES:
        for s in seeds:
            args += [side, str(s)]
    out = subprocess.run(args, capture_output=True, text=True)
    if out.returncode != 0:
        print(out.stdout)
        print(out.stderr)
        sys.exit(1)
    return json.loads(out.stdout)


def side_block(scored, side, seeds):
    per = {}
    for s in seeds:
        e = scored["sides"][f"{side}_s{s}"]
        per[str(s)] = e
    means = [per[str(s)]["mean_pearson_delta_top50"] for s in seeds]
    return {
        "per_seed": per,
        "mean_of_means": float(statistics.mean(means)),
        "std_of_means": float(statistics.stdev(means)) if len(means) > 1 else 0.0,
    }


def table(protocol, dataset, seeds):
    scored = run(protocol, dataset, seeds)
    t = {
        "n_rows": scored["sides"][f"base_s{seeds[0]}"]["n_rows"],
        "mean_shift_baseline": scored["baseline"],
    }
    for side in SIDES:
        t[side] = side_block(scored, side, seeds)
    return t


def main():
    frozen_p = table("frozen", "eval_panc1", SEEDS_P)
    frozen_a = table("frozen", "eval_aspc1", SEEDS_A)
    pooled_p = table("pooled", "eval_panc1", SEEDS_P)
    pooled_a = table("pooled", "eval_aspc1", SEEDS_A)

    best_side = max(("v1", "v2", "v3"),
                    key=lambda s: pooled_p[s]["mean_of_means"])
    best_val = pooled_p[best_side]["mean_of_means"]
    v4_val = pooled_p["v4"]["mean_of_means"]

    results = {
        "run": "halo-cell-full-v4",
        "iteration": "improvement loop iteration 3: eval protocol v2 (pooled-harvest ground truth) + v4 = pooled-data run of the v1 recipe",
        "date": "2026-12-07",
        "base_model": "google/cellgemma-e4b",
        "platform": "Modal H100 via the sandbox bridge (~/workspace/modal-bridge/modal.sh). Kaggle NOT used this iteration, per the iteration brief: iteration 2's Kaggle kernels never left QUEUED after hours.",
        "training": {
            "framework": "Halo scripts/training/sft.py (DistributedSFTTrainer)",
            "app_id": "ap-MhfKrk030id2Ub6OJgZrrL",
            "config": "cell-run-v4/cell_full_v4.yaml (identical hyper-parameters to v1)",
            "data": "cell-pack-v3/train.jsonl (1,070 PANC-1 rows, conversation-wrapped) - the POOLED-harvest pack: built from all 191 shards in cell-data/extracted (v1's 152 + iteration 2's 39), raw-LFC targets, v1 builder rules. This is the deepest PANC-1 training data that exists; no new drug conditions exist in Tahoe-100M beyond the 379 already used.",
            "method": "FRESH LoRA from google/cellgemma-e4b (not from v1/v2/v3): r=64 alpha=128 on q/k/v/o/gate/up/down, lr 1e-4 cosine, completions-only loss, max_length 8192, batch 2 x accum 2",
            "epochs": 3,
            "steps": 762,
            "seed": 20261206,
            "train_runtime_s": 1670,
            "final_train_loss_avg": 4.434,
            "adapter": "cell-run-v4/adapter/ (adapter_model.safetensors verified: 516 tensors, 279,122,120 bytes, header offsets match file size; all 8 checkpoint files downloaded) and Modal volume halo-cell-adapter-v4:/adapter (checkpoint-762)",
            "adapter_md5": "ffdcaf209e69c9aa08344b7c12efe601",
            "identity_note": "The v4 adapter is BYTE-IDENTICAL to the v3 adapter (same md5; v3 adapter_md5 ffdcaf209e69c9aa08344b7c12efe601). Same training pack (cell-pack-v3 IS the pooled-harvest pack v3 was trained on), same recipe, same seed, same image/hardware reproduced v3 bit-for-bit, and the v4 PANC-1 generations are likewise identical to v3's (scores equal to full float precision; gens files differ only in the wall_s metadata tail). v4 is therefore not a new adapter: it is a bit-exact reproduction of v3, and its scores are v3's scores. This is stated plainly rather than dressed as a new result.",
            "modal_volume": "halo-cell-adapter-v4",
        },
        "eval_protocol_v2": {
            "definition": "Eval protocol v2 (cell-eval-v2/BUILD_NOTES.md): measured profiles recomputed from the POOLED harvest (191 shards; PANC-1 224,839 cells, AsPC-1 132,112) replace the shallow-harvest frozen profiles as ground truth. Same 57 held-out PANC-1 drugs / 201 conditions, same 1,139 AsPC-1 conditions, same frozen v1 eval prompts and generation protocol, same validated scorer code path, RAW Pearson delta on top-50 DEGs as headline.",
            "scorer": "cell-eval-v2/score_eval_v2.py under /usr/bin/python3 (numpy 1.26.4). Validated before use: against frozen profiles it reproduces every published frozen number digit-for-digit; against pooled PANC-1 profiles it reproduces iteration 2's supplementary numbers exactly (base 0.0192, v1 0.1709, v3 0.1864, baseline 0.0548, same per-seed values).",
            "parse_failures": "Zero in every scored pass under both protocols, both lines, all sides.",
            "caveats": [
                "Prompt drift: generations were produced from the frozen v1 eval prompts, while pooled control pools change the Source top-1000 lists - 74 of 201 PANC-1 eval prompts and 430 of 1,139 AsPC-1 eval prompts differ from their pooled-harvest counterparts. Every side was generated under the same frozen prompts and pairs to conditions by sample id, exactly as in iteration 2's supplementary analysis; the mismatch is recorded, not hidden.",
                "Pack targets rank RAW measured LFC (v1 convention; CellGemma's native target is the residual). Absolutes are NOT comparable to CellGemma's published 0.56 under either protocol.",
                "AsPC-1 incident: the first v4 AsPC-1 eval pass reached 1,088/1,139 rows before a sandbox runtime restart killed the local client; the generations were unrecoverable (ephemeral app, results return to the client only), the orphaned app was stopped, and the pass was re-run in full.",
            ],
        },
        "frozen_protocol": {
            "note": "Frozen protocol (v1 shallow-harvest profiles) numbers, reproduced by the validated scorer from the saved generations; identical to the published record of iterations 0-2 (v4's row is new: scored from its fresh generations, which are identical to v3's).",
            "eval_panc1_heldout_drugs": frozen_p,
            "eval_aspc1_crossline": frozen_a,
        },
        "eval_v2_protocol": {
            "eval_panc1_heldout_drugs": pooled_p,
            "eval_aspc1_crossline": pooled_a,
        },
        "verdict": {
            "question_a_best_under_eval_v2": {
                "side": best_side,
                "panc1_raw_mean": best_val,
                "note": "v3 and v4 are the same adapter (byte-identical), so the eval-v2 best is the pooled-harvest adapter at 0.1864, ahead of v1 (0.1709), v2 (0.0694) and base (0.0192); mean-shift baseline 0.0548.",
            },
            "question_b_v4_vs_eval_v2_best": {
                "rule": "v4 becomes current best only if its PANC-1 raw mean under eval protocol v2 beats the eval-v2 best among v1/v2/v3.",
                "v4_panc1_raw_mean_eval_v2": v4_val,
                "bar": best_val,
                "decision": "TIE BY IDENTITY - v4 does not beat the bar because v4 IS the bar: the v4 adapter is byte-identical to v3 (see training.identity_note). There is no separate v4 adapter to keep or roll back. The governing fact for the parent: under eval protocol v2 the current best adapter is the pooled-harvest adapter (cell-run-v3/adapter == cell-run-v4/adapter) at 0.1864, superseding v1, which remains best only under the superseded frozen protocol (0.2008).",
            },
            "aspc1": "Cross-line: still no transfer for any adapter under either protocol (eval v2: base -0.0507, v1 -0.0555, v2 -0.0629, v3/v4 -0.0563, baseline 0.0778).",
        },
        "apps": {
            "training": "ap-MhfKrk030id2Ub6OJgZrrL",
            "eval_panc1_v4": "3 ephemeral apps, one per seed (20261206/07/08)",
            "eval_aspc1_v4": "first pass orphaned by a sandbox runtime restart at 1,088/1,139 rows (app stopped by hand, generations lost) and re-run in full",
        },
    }
    with open(f"{BASE}/cell-run-v4/results.json", "w") as f:
        json.dump(results, f, indent=1)
    print("written cell-run-v4/results.json")
    print("eval-v2 PANC-1 means:",
          {s: pooled_p[s]["mean_of_means"] for s in SIDES},
          "baseline", pooled_p["mean_shift_baseline"]["mean_pearson_delta_top50"])
    print("eval-v2 AsPC-1 means:",
          {s: pooled_a[s]["mean_of_means"] for s in SIDES},
          "baseline", pooled_a["mean_shift_baseline"]["mean_pearson_delta_top50"])
    print("frozen PANC-1 means:",
          {s: frozen_p[s]["mean_of_means"] for s in SIDES})


if __name__ == "__main__":
    main()
