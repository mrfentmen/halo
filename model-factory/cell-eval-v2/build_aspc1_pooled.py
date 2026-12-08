#!/usr/bin/env python3
"""Build POOLED-harvest AsPC-1 measured profiles for eval protocol v2.

Iteration 3 (eval protocol v2): the ground truth for both eval lines is
rebuilt from the POOLED harvest in ../cell-data/extracted (191 shards =
v1's 152 + iteration 2's 39 fresh shards; 132,112 AsPC-1 cells vs the
101,111 the v1 profiles were built from).

This is build_deep_eval.py's accumulation code verbatim, restricted to
AsPC-1 (CVCL_0152) and dumping the artifacts build_deep_eval.py computed
but never saved for this line:
- profiles_aspc1_pooled.npz: genes / lfc (ALL built AsPC-1 conditions) /
  meta, same format as profiles_panc1_deepened.npz.
- eval_aspc1_pooled.jsonl: the built AsPC-1 rows (prompts + pooled cell
  counts), same schema as the pack eval files.
- build_aspc1_summary.json: condition counts + prompt-drift count vs
  the frozen v1 eval file.

PANC-1 pooled profiles already exist (cell-pack-v3/deepened_eval,
built from the same pooled extraction) and are copied, not rebuilt.
"""
import ast, json, os
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "cell-data")
MIN_TREATED_CELLS = 30
MIN_CONTROL_CELLS = 30
TOP_DEG = 50
TOP_SOURCE = 1000
LIB_SIZE = 1e6
LINE = "CVCL_0152"
LNAME = "AsPC-1"


def parse_conc(s):
    v = ast.literal_eval(s)
    drug, conc, unit = v[0]
    return drug.strip(), float(conc), unit


def main():
    md = json.load(open(os.path.join(
        DATA, "cellgemma", "decoders", "tahoe", "mean_delta_global.json")))
    universe = sorted(md.keys())
    gene_to_u = {g: i for i, g in enumerate(universe)}
    n_univ = len(universe)
    print(f"gene universe: {n_univ} genes", flush=True)

    gm = pd.read_parquet(os.path.join(DATA, "metadata", "gene_metadata.parquet"))
    token_to_u = {}
    for tok, sym in zip(gm["token_id"].to_numpy(), gm["gene_symbol"].to_numpy()):
        u = gene_to_u.get(str(sym).upper())
        if u is not None:
            token_to_u[int(tok)] = u
    print(f"token ids mapping into universe: {len(token_to_u)}", flush=True)

    sm = pd.read_parquet(os.path.join(DATA, "metadata", "sample_metadata.parquet"))
    sample_info = {}
    for row in sm.itertuples():
        drug, conc, unit = parse_conc(row.drugname_drugconc)
        sample_info[row.sample] = {"drug": drug, "conc": conc, "unit": unit,
                                   "plate": row.plate}

    sums = {}
    ncells = {}
    smiles_by_sample = {}
    files = sorted(f for f in os.listdir(os.path.join(DATA, "extracted"))
                   if f.endswith(".parquet"))
    print(f"extracted files: {len(files)}", flush=True)
    total_line_cells = 0
    for fn in files:
        t = pq.read_table(os.path.join(DATA, "extracted", fn))
        genes_l = t.column("genes").to_pylist()
        exprs_l = t.column("expressions").to_pylist()
        samples = t.column("sample").to_pylist()
        lines = t.column("cell_line_id").to_pylist()
        smiles = t.column("canonical_smiles").to_pylist()
        for genes, exprs, sample, line, smi in zip(
                genes_l, exprs_l, samples, lines, smiles):
            if line != LINE:
                continue
            total_line_cells += 1
            key = (line, sample)
            acc = sums.get(key)
            if acc is None:
                acc = np.zeros(n_univ, dtype=np.float64)
                sums[key] = acc
                ncells[key] = 0
            ncells[key] += 1
            if smi and sample not in smiles_by_sample:
                smiles_by_sample[sample] = smi
            g = np.asarray(genes[1:], dtype=np.int64)
            e = np.asarray(exprs[1:], dtype=np.float64)
            keep = np.array([token_to_u.get(int(tok), -1) for tok in g],
                            dtype=np.int64)
            m = keep >= 0
            if m.any():
                np.add.at(acc, keep[m], e[m])
    print(f"AsPC-1 cells accumulated: {total_line_cells}; "
          f"(line, sample) groups: {len(sums)}", flush=True)

    def log_profile(key):
        acc = sums[key]
        n = ncells[key]
        mean_counts = acc / max(n, 1)
        tot = mean_counts.sum()
        if tot <= 0:
            return None
        return np.log1p(mean_counts / tot * LIB_SIZE)

    controls = {}
    ctrl_cells = {}
    for (line, sample), info in ((k, sample_info.get(k[1])) for k in sums):
        if info is None:
            continue
        if info["drug"] == "DMSO_TF" or info["conc"] == 0.0:
            ck = (line, info["plate"])
            acc = sums[(line, sample)]
            if ck not in controls:
                controls[ck] = np.zeros(n_univ, dtype=np.float64)
                ctrl_cells[ck] = 0
            controls[ck] += acc
            ctrl_cells[ck] += ncells[(line, sample)]
    ctrl_log = {}
    for ck, acc in controls.items():
        n = ctrl_cells[ck]
        mean_counts = acc / max(n, 1)
        tot = mean_counts.sum()
        ctrl_log[ck] = np.log1p(mean_counts / tot * LIB_SIZE) if tot > 0 else None
    print(f"control profiles: {len(ctrl_log)} (line x plate)", flush=True)

    mean_delta = np.array([md[g] for g in universe], dtype=np.float64)

    def top_genes(profile, k=TOP_SOURCE):
        idx = np.argsort(-profile, kind="stable")
        out = []
        for i in idx:
            if profile[i] > 0:
                out.append(universe[i])
            if len(out) >= k:
                break
        return " ".join(out)

    PREAMBLE = (
        "Examine how the single-cell sample, captured in 'Source:', responds "
        "transcriptionally to the perturbation under the stated experimental "
        "conditions. You are given the dataset-wide average prediction in 'Mean "
        "Global prediction:' and you need to predict the residual from that mean "
        "to the true final expression."
    )

    rows = []
    profiles = []
    skipped = []
    for (line, sample), info in sorted(
            ((k, sample_info.get(k[1])) for k in sums), key=lambda x: x[0]):
        if info is None:
            skipped.append((line, sample, "sample not in sample_metadata"))
            continue
        if info["drug"] == "DMSO_TF" or info["conc"] == 0.0:
            continue
        ck = (line, info["plate"])
        if ck not in ctrl_log or ctrl_log[ck] is None:
            skipped.append((line, sample, "no control profile"))
            continue
        if ncells[(line, sample)] < MIN_TREATED_CELLS:
            skipped.append((line, sample,
                            f"treated cells {ncells[(line, sample)]} < {MIN_TREATED_CELLS}"))
            continue
        if ctrl_cells[ck] < MIN_CONTROL_CELLS:
            skipped.append((line, sample, "control cells below minimum"))
            continue
        treated_log = log_profile((line, sample))
        if treated_log is None:
            skipped.append((line, sample, "empty treated profile"))
            continue
        control_log = ctrl_log[ck]
        lfc = treated_log - control_log
        order_desc = sorted(range(n_univ), key=lambda i: (-lfc[i], universe[i]))
        order_asc = sorted(range(n_univ), key=lambda i: (lfc[i], universe[i]))
        ups = [universe[i] for i in order_desc if lfc[i] > 0][:TOP_DEG]
        downs = [universe[i] for i in order_asc if lfc[i] < 0][:TOP_DEG]
        target = " ".join([f"+{g}" for g in ups] + [f"-{g}" for g in downs])
        baseline = np.maximum(0.0, control_log + mean_delta)
        smi = smiles_by_sample.get(sample, "")
        pert = f"Drug name: {info['drug']}\n"
        if smi:
            pert += f"Drug SMILES: {smi}\n"
        pert += f"Concentration: {'%g' % info['conc']} {info['unit']}"
        prompt = (f"{PREAMBLE}\n\n{pert}\n\n"
                  f"Source: {top_genes(control_log)}\n\n"
                  f"Mean Global prediction: {top_genes(baseline)}\n"
                  f"Target: ")
        rows.append({
            "prompt": prompt,
            "target": target,
            "cell_line": LNAME,
            "drug": info["drug"],
            "smiles": smi,
            "concentration_uM": info["conc"],
            "sample": sample,
            "plate": info["plate"],
            "n_cells_treated": ncells[(line, sample)],
            "n_cells_control": ctrl_cells[ck],
        })
        profiles.append({
            "sample": sample, "drug": info["drug"],
            "concentration_uM": info["conc"], "plate": info["plate"],
            "lfc": lfc.astype(np.float32),
        })
    print(f"AsPC-1 built conditions: {len(rows)}; skipped: {len(skipped)}",
          flush=True)

    with open(os.path.join(HERE, "eval_aspc1_pooled.jsonl"), "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    np.savez_compressed(
        os.path.join(HERE, "profiles_aspc1_pooled.npz"),
        genes=np.array(universe),
        lfc=np.stack([p["lfc"] for p in profiles]),
        meta=np.array([json.dumps({k: p[k] for k in
                                   ("sample", "drug",
                                    "concentration_uM", "plate")})
                       for p in profiles]))

    # prompt drift vs the frozen v1 eval file, paired by sample id
    v1_rows = [json.loads(l) for l in open(os.path.join(
        HERE, "..", "cell-pack", "eval_aspc1.jsonl"))]
    pooled_by_sample = {r["sample"]: r for r in rows}
    n_diff = 0
    missing = []
    for r in v1_rows:
        p = pooled_by_sample.get(r["sample"])
        if p is None:
            missing.append(r["sample"])
        elif p["prompt"] != r["prompt"]:
            n_diff += 1
    summary = {
        "line": LNAME,
        "shards": len(files),
        "aspc1_cells_pooled": total_line_cells,
        "conditions_built": len(rows),
        "frozen_eval_rows": len(v1_rows),
        "frozen_eval_samples_missing_from_pooled": missing,
        "extra_conditions_beyond_frozen_eval": len(rows) - len(v1_rows) + len(missing),
        "prompts_differing_from_v1_eval": n_diff,
        "skipped_conditions": len(skipped),
    }
    with open(os.path.join(HERE, "build_aspc1_summary.json"), "w") as f:
        json.dump(summary, f, indent=1)
    print(json.dumps(summary, indent=1), flush=True)


if __name__ == "__main__":
    main()
