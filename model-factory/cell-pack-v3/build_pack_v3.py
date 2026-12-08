#!/usr/bin/env python3
"""Build the v3 (DEEPENED harvest) CellGemma-format SFT pack from Tahoe-100M cells.

v3 differences from v1 (cell-pack/build_pack.py), everything else identical:
- The harvest in ../cell-data/extracted was deepened (stride-24 offset-6
  top-up, ~2x shards), so every condition pseudobulk pools ~2x the cells.
- The PANC-1 train/eval split is NOT re-drawn: the eval drug list is
  forced to v1's (../cell-pack/build_meta.json) and asserted equal.
- eval_panc1.jsonl / eval_aspc1.jsonl shipped in this pack are
  BYTE-IDENTICAL copies of v1's files, and profiles_aspc1.npz is a
  byte-identical copy of v1's; profiles_panc1.npz = deepened train
  profiles + v1's eval profiles (in eval-file order), so the shipped
  pack stays exactly consistent with the frozen eval files.
- build_meta.json records the v1-vs-v3 comparison.

Original v1 docstring follows.
Build the CellGemma-format SFT pack from harvested Tahoe-100M cells.

Inputs (../cell-data/):
- extracted/*.parquet   PANC-1 + AsPC-1 cells harvested by harvest.py
- metadata/sample_metadata.parquet   sample -> drug, concentration, plate
- metadata/gene_metadata.parquet     token_id -> gene_symbol
- cellgemma/decoders/tahoe/mean_delta_global.json
    CellGemma's own Tahoe mean-shift vector; its 19,720 keys are the
    protein-coding gene universe used for ranking and LFC (CellGemma's
    preprocessing subsets to protein-coding genes).

Method (all choices documented in BUILD_NOTES.md):
- Drop index 0 of genes/expressions (CLS marker token / -2.0 marker value).
- Accumulate raw-count sums per (cell line, sample) over the gene universe.
- Pseudobulk profile = mean counts per cell; library-size normalize to
  sum 1e6; log1p. Control for a treated sample = pooled DMSO cells of the
  same line on the same plate (plate-matched, per the Tahoe README).
- LFC(gene) = treated log-profile - control log-profile.
- Target = top 50 genes by LFC descending as +GENE, then top 50 by LFC
  ascending as -GENE (ties broken by gene symbol; sign must match).
- Prompt = CellGemma's verbatim preamble + drug block + Source (top-1,000
  control genes by profile value, >0 only) + Mean Global prediction
  (top-1,000 of max(0, control + mean_delta_global)) + "Target: ".
- Split is by DRUG: a drug's conditions are entirely in train or eval.
- AsPC-1 rows are eval-only (cross-line generalization set).
"""
import ast, json, os, random, sys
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
SEED = 20261206
EVAL_TARGET_ROWS = 200

PREAMBLE = (
    "Examine how the single-cell sample, captured in 'Source:', responds "
    "transcriptionally to the perturbation under the stated experimental "
    "conditions. You are given the dataset-wide average prediction in 'Mean "
    "Global prediction:' and you need to predict the residual from that mean "
    "to the true final expression."
)

LINE_NAMES = {"CVCL_0480": "PANC-1", "CVCL_0152": "AsPC-1"}


def _watchdog():
    import threading, time
    def run():
        while True:
            with open("/proc/self/status") as f:
                for line in f:
                    if line.startswith("VmRSS"):
                        print(f"[rss] {line.strip()}", flush=True)
            time.sleep(15)
    threading.Thread(target=run, daemon=True).start()


_watchdog()


def parse_conc(s):
    v = ast.literal_eval(s)
    drug, conc, unit = v[0]
    return drug.strip(), float(conc), unit


def main():
    # ---- gene universe -------------------------------------------------
    md = json.load(open(os.path.join(
        DATA, "cellgemma", "decoders", "tahoe", "mean_delta_global.json")))
    universe = sorted(md.keys())  # deterministic gene order for profiles
    gene_to_u = {g: i for i, g in enumerate(universe)}
    mean_delta = np.array([md[g] for g in universe], dtype=np.float64)
    n_univ = len(universe)
    print(f"gene universe: {n_univ} genes")

    gm = pd.read_parquet(os.path.join(DATA, "metadata", "gene_metadata.parquet"))
    token_to_u = {}
    for tok, sym in zip(gm["token_id"].to_numpy(), gm["gene_symbol"].to_numpy()):
        u = gene_to_u.get(str(sym).upper())
        if u is not None:
            token_to_u[int(tok)] = u
    print(f"token ids mapping into universe: {len(token_to_u)}")

    sm = pd.read_parquet(os.path.join(DATA, "metadata", "sample_metadata.parquet"))
    sample_info = {}
    for row in sm.itertuples():
        drug, conc, unit = parse_conc(row.drugname_drugconc)
        sample_info[row.sample] = {"drug": drug, "conc": conc, "unit": unit,
                                   "plate": row.plate}

    # ---- accumulate count sums per (line, sample) ----------------------
    sums = {}    # (line, sample) -> np.float64[n_univ]
    ncells = {}  # (line, sample) -> int
    smiles_by_sample = {}
    files = sorted(f for f in os.listdir(os.path.join(DATA, "extracted"))
                   if f.endswith(".parquet"))
    print(f"extracted files: {len(files)}")
    for fn in files:
        t = pq.read_table(os.path.join(DATA, "extracted", fn))
        genes_l = t.column("genes").to_pylist()
        exprs_l = t.column("expressions").to_pylist()
        samples = t.column("sample").to_pylist()
        lines = t.column("cell_line_id").to_pylist()
        smiles = t.column("canonical_smiles").to_pylist()
        for genes, exprs, sample, line, smi in zip(
                genes_l, exprs_l, samples, lines, smiles):
            key = (line, sample)
            acc = sums.get(key)
            if acc is None:
                acc = np.zeros(n_univ, dtype=np.float64)
                sums[key] = acc
                ncells[key] = 0
            ncells[key] += 1
            if smi and sample not in smiles_by_sample:
                smiles_by_sample[sample] = smi
            g = np.asarray(genes[1:], dtype=np.int64)      # drop CLS marker
            e = np.asarray(exprs[1:], dtype=np.float64)
            keep = np.array([token_to_u.get(int(tok), -1) for tok in g],
                            dtype=np.int64)
            m = keep >= 0
            if m.any():
                np.add.at(acc, keep[m], e[m])
    print(f"(line, sample) groups: {len(sums)}")

    def log_profile(key):
        acc = sums[key]
        n = ncells[key]
        mean_counts = acc / max(n, 1)
        tot = mean_counts.sum()
        if tot <= 0:
            return None
        return np.log1p(mean_counts / tot * LIB_SIZE)

    # ---- plate-matched controls per line -------------------------------
    controls = {}  # (line, plate) -> log profile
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
    print(f"control profiles: {len(ctrl_log)} (line x plate)")

    def top_genes(profile, k=TOP_SOURCE):
        idx = np.argsort(-profile, kind="stable")
        out = []
        for i in idx:
            if profile[i] > 0:
                out.append(universe[i])
            if len(out) >= k:
                break
        return " ".join(out)

    # ---- build rows -----------------------------------------------------
    rows = {"PANC-1": [], "AsPC-1": []}
    profiles = {"PANC-1": [], "AsPC-1": []}  # for later Pearson-delta eval
    skipped = []
    for (line, sample), info in sorted(
            ((k, sample_info.get(k[1])) for k in sums), key=lambda x: x[0]):
        if info is None:
            skipped.append((line, sample, "sample not in sample_metadata"))
            continue
        if info["drug"] == "DMSO_TF" or info["conc"] == 0.0:
            continue  # controls are sources, not rows
        lname = LINE_NAMES[line]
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
        rows[lname].append({
            "prompt": prompt,
            "target": target,
            "cell_line": lname,
            "drug": info["drug"],
            "smiles": smi,
            "concentration_uM": info["conc"],
            "sample": sample,
            "plate": info["plate"],
            "n_cells_treated": ncells[(line, sample)],
            "n_cells_control": ctrl_cells[ck],
        })
        profiles[lname].append({
            "sample": sample, "drug": info["drug"],
            "concentration_uM": info["conc"], "plate": info["plate"],
            "lfc": lfc.astype(np.float32),
        })
    for lname in rows:
        print(f"{lname}: candidate rows={len(rows[lname])}")
    print(f"skipped conditions: {len(skipped)}")
    for s in skipped[:10]:
        print("  skip:", s)

    # free the accumulation structures before the profiles assembly
    del sums, controls, ctrl_log
    # ---- split PANC-1 by drug: FORCED to v1's eval list ----------------
    panc = rows["PANC-1"]
    v1_meta = json.load(open(os.path.join(HERE, "..", "cell-pack",
                                          "build_meta.json")))
    eval_drugs = set(v1_meta["eval_drugs_panc1"])
    drugs = sorted({r["drug"] for r in panc})
    assert eval_drugs <= set(drugs), "an eval drug vanished from the build"
    train = [r for r in panc if r["drug"] not in eval_drugs]
    evalp_built = [r for r in panc if r["drug"] in eval_drugs]
    assert not ({r["drug"] for r in train} & {r["drug"] for r in evalp_built})
    print(f"PANC-1 split (forced v1 list): train={len(train)} rows / "
          f"{len(drugs)-len(eval_drugs)} drugs; eval(built, discarded)="
          f"{len(evalp_built)} rows / {len(eval_drugs)} drugs")

    def dump(rs, path):
        with open(path, "w") as f:
            for r in rs:
                f.write(json.dumps(r) + "\n")
    dump(train, os.path.join(HERE, "train.jsonl"))

    # eval files: byte-identical copies of v1's (frozen protocol)
    import shutil
    for fn in ("eval_panc1.jsonl", "eval_aspc1.jsonl", "profiles_aspc1.npz"):
        shutil.copyfile(os.path.join(HERE, "..", "cell-pack", fn),
                        os.path.join(HERE, fn))
    print("copied v1 eval_panc1.jsonl, eval_aspc1.jsonl, profiles_aspc1.npz "
          "byte-identical")

    # profiles: dump the deepened TRAIN profiles to a tmp npz now (light),
    # then merge with v1's eval profiles in a separate light process.
    prof_by_sample = {}
    for p, r in zip(profiles["PANC-1"], panc):
        prof_by_sample[r["sample"]] = p
    train_ps = [prof_by_sample[r["sample"]] for r in train]
    np.savez_compressed(
        os.path.join(HERE, "profiles_train_tmp.npz"),
        genes=np.array(universe),
        lfc=np.stack([p["lfc"] for p in train_ps]),
        meta=np.array([json.dumps({k: p[k] for k in
                                   ("sample", "drug",
                                    "concentration_uM", "plate")})
                       for p in train_ps]))
    print(f"profiles_train_tmp.npz: {len(train_ps)} train rows", flush=True)
    del profiles, prof_by_sample, train_ps
    import subprocess, sys
    rc = subprocess.run([sys.executable,
                         os.path.join(HERE, "merge_profiles.py")]).returncode
    assert rc == 0, f"merge_profiles.py failed rc={rc}"
    eval_rows_v1 = eval_rows = [json.loads(l) for l in open(
        os.path.join(HERE, "..", "cell-pack", "eval_panc1.jsonl"))]

    # v1 comparison numbers
    v1_train = [json.loads(l) for l in open(
        os.path.join(HERE, "..", "cell-pack", "train.jsonl"))]
    import statistics
    meta = {
        "pack": "v3 (deepened harvest, v1 recipe, frozen v1 eval split)",
        "train_rows": len(train),
        "train_drugs": len({r["drug"] for r in train}),
        "eval_panc1_rows": len(eval_rows_v1),
        "eval_aspc1_rows": sum(1 for _ in open(
            os.path.join(HERE, "eval_aspc1.jsonl"))),
        "eval_drugs_panc1": sorted(eval_drugs),
        "eval_split_identical_to_v1": True,
        "eval_files_byte_identical_to_v1": True,
        "v1_train_rows": len(v1_train),
        "v1_train_drugs": len({r["drug"] for r in v1_train}),
        "train_median_cells_v3": statistics.median(
            r["n_cells_treated"] for r in train),
        "train_median_cells_v1": statistics.median(
            r["n_cells_treated"] for r in v1_train),
        "train_min_cells_v3": min(r["n_cells_treated"] for r in train),
        "new_train_conditions_vs_v1": sorted(
            {r["sample"] for r in train} - {r["sample"] for r in v1_train}),
        "n_skipped": len(skipped),
        "skipped": [list(s) for s in skipped],
        "min_treated_cells": MIN_TREATED_CELLS,
        "min_control_cells": MIN_CONTROL_CELLS,
        "seed": SEED,
    }
    with open(os.path.join(HERE, "build_meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
    print("wrote train.jsonl, profiles_panc1.npz, build_meta.json")
    print(f"train rows: v1 {len(v1_train)} -> v3 {len(train)}; "
          f"new conditions: {len(meta['new_train_conditions_vs_v1'])}")


if __name__ == "__main__":
    main()
