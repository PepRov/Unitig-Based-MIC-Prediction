#!/usr/bin/env python3
"""UMP NB02: select genomic dimension using inner-validation results only.

Reads completed dimension-specific analyses. Selects p, lambda and alpha in
each outer training set, then retrieves the corresponding held-out predictions.
No regression fitting or re-estimation is performed. All existing results are
read-only. The independently dimension-selected zero-unitig control and the
zero-unitig control at the selected UMP dimension are both retained.
"""
from __future__ import annotations

import argparse
import fcntl
import importlib.util
from pathlib import Path
import sys

DIMENSIONS = (64, 128, 256, 512, 1024)
BASE_P = 256
SCHEMA = "UMP_NB02_Dimension_Selection_v1"


def load_original():
    path = Path(__file__).resolve().with_name("UMP_NB02_Local_MIC_Prediction.py")
    if not path.is_file():
        raise RuntimeError(f"Required existing script not found: {path}")
    spec = importlib.util.spec_from_file_location("ump_nb02_original_prediction", path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    m.require(m.P == BASE_P and m.RHO == 0.4
              and m.LAMBDAS == (0.0, 0.1, 0.2, 0.4, 0.6, 0.8)
              and m.ALPHAS == (1.0, 10.0, 100.0, 1000.0),
              "Existing prediction script has different agreed settings.")
    return m


def load_releases(base, m):
    releases = {}
    hashes = {}
    for p in DIMENSIONS:
        folder = base / f"predictions_p{p}"
        path = folder / "UMP_NB02_MIC_Prediction_Complete.json"
        m.require(path.is_file(), f"Completed p={p} prediction release not found.")
        r = m.read_json(path)
        m.require(r["status"] == "complete" and r["binding"]["p"] == p,
                  f"Invalid prediction release for p={p}.")
        for name in ("UMP_NB02_Inner_Candidate_Summary.csv",
                     "UMP_NB02_Outer_Selections.csv",
                     "UMP_NB02_Heldout_Predictions.csv",
                     "UMP_NB02_Inner_Fold_Assignments.csv",
                     "UMP_NB02_Prediction_Configuration.json",
                     "UMP_NB02_Pooled_Performance.csv"):
            f = folder / name
            m.require(f.is_file() and m.sha256(f) == r["outputs"][name],
                      f"p={p} output checksum differs: {name}")
        releases[p] = r
        hashes[str(p)] = m.sha256(path)
    ref = releases[BASE_P]
    b = ref["binding"]
    fields = ("mc_nb26_sha256", "nb01_strain_order_sha256", "strains", "observations",
              "antibiotics", "rho", "lambda_grid", "alpha_grid", "outer_folds",
              "inner_folds", "inner_seed", "selection", "solver", "lsqr_atol_btol",
              "lsqr_iteration_limit", "bootstrap_replicates",
              "minimum_meaningful_RMSE_gain", "numpy_version", "scipy_version", "threads")
    for p, r in releases.items():
        other = r["binding"]
        m.require(all(other[k] == b[k] for k in fields),
                  f"p={p} analysis settings differ from the frozen reference.")
        m.require(other["embedding_binding"]["spectral_binding"] ==
                  b["embedding_binding"]["spectral_binding"],
                  f"p={p} does not share the same spectral release.")
        m.require(r["outputs"]["UMP_NB02_Inner_Fold_Assignments.csv"] ==
                  ref["outputs"]["UMP_NB02_Inner_Fold_Assignments.csv"],
                  f"p={p} inner fold assignments differ.")
        if p != BASE_P:
            m.require(other["reference_p256_complete_sha256"] == hashes[str(BASE_P)],
                      f"p={p} is not bound to the frozen p={BASE_P} release.")
    binding = {
        "schema": SCHEMA, "dimensions": list(DIMENSIONS),
        "prediction_releases_sha256": hashes,
        "selection_rule": "minimum mean inner-fold RMSE; exact ties: smaller p, smaller lambda, larger alpha",
        "zero_unitig_controls": "independently selected p and same p as selected UMP",
        "strains": m.N, "observations": m.N_OBS,
        "bootstrap_replicates": m.N_BOOT, "bootstrap_seed": m.SEED + 100,
        "minimum_meaningful_RMSE_gain": m.MIN_RMSE_GAIN,
    }
    return releases, binding


def setting_key(r):
    return (r["mean_inner_rmse"], r["p"], r["lambda"], -r["alpha"])


def choose(candidates, m):
    by_fold = {}
    for o in m.OUTER:
        subset = [r for r in candidates if r["outer_fold"] == o]
        expected = {(p, lam, a) for p in DIMENSIONS for lam in m.LAMBDAS for a in m.ALPHAS}
        m.require(len(subset) == len(expected)
                  and {(r["p"], r["lambda"], r["alpha"]) for r in subset} == expected,
                  f"Outer fold {o}: incomplete or duplicate inner-validation candidates.")
        u = min(subset, key=setting_key)
        z = min((r for r in subset if r["lambda"] == 0), key=setting_key)
        zs = min((r for r in subset if r["lambda"] == 0 and r["p"] == u["p"]), key=setting_key)
        by_fold[o] = {"UMP": u, "zero_unitig": z, "zero_unitig_same_p": zs}
    return by_fold


def load_inner(base, m, np):
    candidates = []
    per_dimension = {}
    for p in DIMENSIONS:
        folder = base / f"predictions_p{p}"
        table = []
        for r in m.read_csv(folder / "UMP_NB02_Inner_Candidate_Summary.csv"):
            row = {"p": p, "outer_fold": int(r["outer_fold"]),
                   "lambda": float(r["lambda"]), "alpha": float(r["alpha"]),
                   "mean_inner_rmse": float(r["mean_inner_rmse"])}
            m.require(np.isfinite(row["mean_inner_rmse"]) and row["mean_inner_rmse"] >= 0,
                      "Invalid mean inner-fold RMSE.")
            table.append(row)
        candidates.extend(table)
        selections = m.read_csv(folder / "UMP_NB02_Outer_Selections.csv")
        m.require(len(selections) == len(m.OUTER)
                  and {int(r["outer_fold"]) for r in selections} == set(m.OUTER),
                  f"p={p}: invalid outer selection table.")
        per_dimension[p] = {}
        for s in selections:
            o = int(s["outer_fold"])
            subset = [r for r in table if r["outer_fold"] == o]
            u = min(subset, key=setting_key)
            z = min((r for r in subset if r["lambda"] == 0), key=setting_key)
            m.require(u["lambda"] == float(s["selected_lambda"])
                      and u["alpha"] == float(s["selected_alpha"])
                      and z["alpha"] == float(s["zero_unitig_alpha"])
                      and abs(u["mean_inner_rmse"] - float(s["UMP_mean_inner_RMSE"])) <= 1e-12
                      and abs(z["mean_inner_rmse"] - float(s["zero_unitig_mean_inner_RMSE"])) <= 1e-12,
                      f"p={p}, outer {o}: stored selections do not match inner results.")
            per_dimension[p][o] = (u, z)
    return choose(candidates, m), per_dimension


def selection_rows(selected, m):
    out = []
    for o in m.OUTER:
        u = selected[o]["UMP"]
        z = selected[o]["zero_unitig"]
        zs = selected[o]["zero_unitig_same_p"]
        out.append({
            "outer_fold": o, "UMP_p": u["p"], "UMP_lambda": u["lambda"],
            "UMP_alpha": u["alpha"], "UMP_mean_inner_RMSE": u["mean_inner_rmse"],
            "zero_unitig_p": z["p"], "zero_unitig_alpha": z["alpha"],
            "zero_unitig_mean_inner_RMSE": z["mean_inner_rmse"],
            "zero_unitig_same_p_alpha": zs["alpha"],
            "zero_unitig_same_p_mean_inner_RMSE": zs["mean_inner_rmse"],
        })
    return out


def read_heldout(base, p, per_dimension, m, np):
    folder = base / f"predictions_p{p}"
    rows = m.read_csv(folder / "UMP_NB02_Heldout_Predictions.csv")
    rows.sort(key=lambda r: int(r["interaction_row"]))
    m.require(len(rows) == m.N_OBS and [int(r["interaction_row"]) for r in rows] ==
              list(range(m.N_OBS)), f"p={p}: incomplete or duplicated held-out rows.")
    identity = [
        (r["biosample"], r["antibiotic"], int(r["outer_fold"]),
         int(r["model_c_pathogen_row"]), int(r["antibiotic_coordinate_row"]))
        for r in rows
    ]
    y = np.array([float(r["observed_log2_mic"]) for r in rows])
    pred = {name: np.array([float(r["predicted_log2_mic_" + name]) for r in rows])
            for name in ("MC", "zero_unitig", "UMP")}
    m.require(np.isfinite(y).all() and all(np.isfinite(v).all() for v in pred.values()),
              f"p={p}: nonfinite held-out MIC or prediction.")
    for r in rows:
        u, z = per_dimension[p][int(r["outer_fold"])]
        m.require(float(r["selected_lambda"]) == u["lambda"]
                  and float(r["selected_alpha"]) == u["alpha"]
                  and float(r["zero_unitig_alpha"]) == z["alpha"],
                  f"p={p}: held-out predictions do not use the selected inner settings.")
    return identity, y, pred


def assemble(base, selected, per_dimension, m, np):
    identity, y, baseline = read_heldout(base, BASE_P, per_dimension, m, np)
    i = np.array([x[3] for x in identity], dtype=np.int64)
    outer = np.array([x[2] for x in identity], dtype=np.int64)
    ab = np.array([x[4] for x in identity], dtype=np.int64)
    m.require(set(outer.tolist()) == set(m.OUTER) and set(i.tolist()) == set(range(m.N))
              and set(ab.tolist()) == set(range(m.NA)),
              "Held-out reference does not cover all strains, antibiotics and outer folds.")
    strain_folds = {}
    for row in identity:
        s, fold = row[3], row[2]
        if s in strain_folds:
            m.require(strain_folds[s] == fold, "A strain occurs in multiple outer folds.")
        strain_folds[s] = fold
    preds = {"MC": baseline["MC"], "UMP": np.full(m.N_OBS, np.nan),
             "zero_unitig": np.full(m.N_OBS, np.nan),
             "zero_unitig_same_p": np.full(m.N_OBS, np.nan)}
    curve = []
    for p in DIMENSIONS:
        if p == BASE_P:
            ids, yy, pp = identity, y, baseline
        else:
            ids, yy, pp = read_heldout(base, p, per_dimension, m, np)
        m.require(ids == identity and np.array_equal(yy, y)
                  and np.array_equal(pp["MC"], baseline["MC"]),
                  f"p={p}: held-out observations or frozen MC predictions differ.")
        for name, v in pp.items():
            curve.append({"p": p, "model": name, "observations": m.N_OBS,
                          **m.metrics(y, v, np)})
        for o in m.OUTER:
            mask = outer == o
            if selected[o]["UMP"]["p"] == p:
                preds["UMP"][mask] = pp["UMP"][mask]
                preds["zero_unitig_same_p"][mask] = pp["zero_unitig"][mask]
            if selected[o]["zero_unitig"]["p"] == p:
                preds["zero_unitig"][mask] = pp["zero_unitig"][mask]
    m.require(all(np.isfinite(v).all() for v in preds.values()),
              "Dimension-selected held-out predictions are incomplete.")
    return identity, y, i, ab, preds, curve


def paired_intervals(y, preds, i, m, np):
    # Reuse the original NB02 strain bootstrap with the same seed. All four
    # comparisons use identical resampled strains.
    primary = m.paired_bootstrap(
        y, {k: preds[k] for k in ("MC", "UMP", "zero_unitig")}, i, np)
    matched = m.paired_bootstrap(
        y, {"MC": preds["MC"], "UMP": preds["UMP"],
            "zero_unitig": preds["zero_unitig_same_p"]}, i, np)
    for r in matched:
        if r["model"] == "UMP" and r["reference"] == "zero_unitig":
            primary.append({**r, "reference": "zero_unitig_same_p"})
            break
    return primary


def show(result, work):
    print("\nDimension-selected pooled held-out performance:", flush=True)
    for r in result["pooled_performance"]:
        print(f"{r['model']}: RMSE={r['RMSE']:.6f}, MSE={r['MSE']:.6f}, MAE={r['MAE']:.6f}",
              flush=True)
    print("\nPaired strain-bootstrap RMSE gain (positive = improvement):", flush=True)
    for r in result["paired_bootstrap"]:
        print(f"{r['model']} vs {r['reference']}: {r['RMSE_gain']:.6f} "
              f"(95% CI {r['RMSE_gain_CI_lower']:.6f}, {r['RMSE_gain_CI_upper']:.6f})", flush=True)
    print("\nDIMENSION SELECTION COMPLETE:", work / "UMP_NB02_Dimension_Selection_Complete.json",
          flush=True)


def self_test(m, np):
    # Rank candidate RMSEs only; no held-out predictions are arguments.
    rows = []
    for o in m.OUTER:
        for p in DIMENSIONS:
            for lam in m.LAMBDAS:
                for a in m.ALPHAS:
                    # Different best dimensions for UMP and the control.
                    target = DIMENSIONS[-1] if lam > 0 else DIMENSIONS[0]
                    score = 1 + abs(p-target)/10000 + abs(lam-0.1) + (0 if a == 1 else 1)
                    rows.append({"outer_fold": o, "p": p, "lambda": lam,
                                 "alpha": a, "mean_inner_rmse": score})
    selected = choose(rows, m)
    for o in m.OUTER:
        m.require(selected[o]["UMP"]["p"] == DIMENSIONS[-1] and
                  selected[o]["UMP"]["lambda"] == 0.1 and
                  selected[o]["zero_unitig"]["p"] == DIMENSIONS[0] and
                  selected[o]["zero_unitig_same_p"]["p"] == DIMENSIONS[-1],
                  "Inner-only dimension selection self-test failed.")
    print("SELF-TEST PASSED: dimension selection uses inner RMSE only; "
          "both zero-unitig controls verified.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parent.parent)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    m = load_original()
    np, scipy, _, _ = m.modules()
    if args.self_test:
        self_test(m, np)
        return

    root = args.root.expanduser().resolve()
    m.require(root.is_dir(), f"Project root not found: {root}")
    if (sys.platform == "darwin" and len(root.parts) >= 3 and root.parts[1] == "Volumes"):
        m.require(Path(*root.parts[:3]).is_mount(), "External drive is not mounted.")
    base = root / "02_Data/02_Analysis_Data/UMP_NB02_Local"
    releases, binding = load_releases(base, m)
    work = base / "dimension_selection"
    work.mkdir(exist_ok=True)
    with (work / ".UMP_NB02_Dimension_Selection.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError("Another dimension selection process is running.")
        final = work / "UMP_NB02_Dimension_Selection_Complete.json"
        if final.exists():
            result = m.read_json(final)
            m.require(result["binding"] == binding and result["status"] == "complete",
                      "Existing dimension selection release is incompatible.")
            for name, digest in result["outputs"].items():
                m.require((work/name).is_file() and m.sha256(work/name) == digest,
                          f"Dimension selection output checksum mismatch: {name}")
            print("Verified completed dimension selection; reusing results.", flush=True)
            show(result, work)
            return

        # Select using only the saved inner-validation candidate scores. Do not
        # use any held-out outcome or performance measurement to choose p.
        selected, per_dimension = load_inner(base, m, np)
        rows_selection = selection_rows(selected, m)
        sel_path = work / "UMP_NB02_Selected_Dimensions.csv"
        m.write_csv(sel_path, rows_selection)
        print("Dimensions selected from inner validation only:", flush=True)
        for r in rows_selection:
            print(f"Outer {r['outer_fold']}: UMP p={r['UMP_p']}, lambda={r['UMP_lambda']:.1f}, "
                  f"alpha={r['UMP_alpha']:g}; zero-unitig p={r['zero_unitig_p']}, "
                  f"alpha={r['zero_unitig_alpha']:g}", flush=True)

        identity, y, i, ab, preds, curve = assemble(base, selected, per_dimension, m, np)
        pooled = [{"model": k, "observations": m.N_OBS, **m.metrics(y, v, np)}
                  for k, v in preds.items()]
        boot = paired_intervals(y, preds, i, m, np)
        by_ab = []
        for j in range(m.NA):
            mask = ab == j
            names = {identity[k][1] for k in np.flatnonzero(mask)}
            m.require(len(names) == 1, "Antibiotic identity mismatch.")
            name = next(iter(names))
            for model, v in preds.items():
                by_ab.append({"antibiotic": name, "model": model,
                              "observations": int(mask.sum()), **m.metrics(y[mask], v[mask], np)})
        rows_pred = []
        for k, ident in enumerate(identity):
            bio, antibiotic, o, strain_row, ab_row = ident
            u, z, zs = (selected[o][name] for name in
                        ("UMP", "zero_unitig", "zero_unitig_same_p"))
            rows_pred.append({
                "interaction_row": k, "biosample": bio, "antibiotic": antibiotic,
                "outer_fold": o, "model_c_pathogen_row": strain_row,
                "antibiotic_coordinate_row": ab_row, "observed_log2_mic": float(y[k]),
                "predicted_log2_mic_MC": float(preds["MC"][k]),
                "predicted_log2_mic_UMP": float(preds["UMP"][k]),
                "predicted_log2_mic_zero_unitig": float(preds["zero_unitig"][k]),
                "predicted_log2_mic_zero_unitig_same_p": float(preds["zero_unitig_same_p"][k]),
                "UMP_p": u["p"], "UMP_lambda": u["lambda"], "UMP_alpha": u["alpha"],
                "zero_unitig_p": z["p"], "zero_unitig_alpha": z["alpha"],
                "zero_unitig_same_p_alpha": zs["alpha"],
            })
        tables = {
            "UMP_NB02_Dimension_Selection_Heldout_Predictions.csv": rows_pred,
            "UMP_NB02_Dimension_Selection_Pooled_Performance.csv": pooled,
            "UMP_NB02_Dimension_Selection_Paired_Bootstrap.csv": boot,
            "UMP_NB02_Dimension_Selection_Antibiotic_Performance.csv": by_ab,
            "UMP_NB02_Dimension_Performance.csv": curve,
        }
        for name, rows in tables.items():
            m.write_csv(work/name, rows)
        result = {"binding": binding, "status": "complete",
                  "outputs": {name: m.sha256(work/name) for name in [sel_path.name, *tables]},
                  "selected_dimensions": rows_selection, "pooled_performance": pooled,
                  "paired_bootstrap": boot, "additional_regression_fits": 0}
        m.write_json(final, result)
        show(result, work)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nInterrupted. Existing dimension-specific predictions remain unchanged.", file=sys.stderr)
        sys.exit(130)
    except Exception as exc:
        print(f"\nSTOP: {exc}", file=sys.stderr)
        sys.exit(1)
