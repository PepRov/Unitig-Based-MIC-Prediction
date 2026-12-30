#!/usr/bin/env python3
"""NB03.3: antibiotic-specific continuous conditional mean calibration.

Uses the six previously specified Gaussian bandwidth multipliers, selected
within each outer training set from the frozen NB03 cross-fitted pairs. All
outer evaluation predictions remain the frozen NB02/MC predictions until
calibration is applied. No outer evaluation MIC is used to estimate or select
a calibration function. The training-only inner bandwidth scores are tuning
scores, not independent evaluation scores: base-model cross-fits can share
training observations within the outer training set.
"""
from __future__ import annotations

import argparse
import csv
import fcntl
import hashlib
import json
import os
from pathlib import Path
import sys
import time

N, N_OBS, NA = 9058, 50460, 26
OUTER, INNER = (1, 2, 3, 4, 5), (1, 2, 3)
MULTIPLIERS = (0.05, 0.10, 0.20, 0.40, 0.80, 1.60)
MODELS = ("MC", "zero_unitig", "UMP", "CCM-MC", "CCM-UMP")
COMPARISONS = (("UMP", "MC"), ("UMP", "zero_unitig"),
               ("CCM-MC", "MC"), ("CCM-UMP", "UMP"),
               ("CCM-UMP", "CCM-MC"), ("CCM-UMP", "MC"))
N_BOOT, BOOT_SEED = 2000, 2126
CHUNK = 256
SCHEMA = "UMP_NB03_Conditional_Mean_Calibration_v1"


def require(ok, msg):
    if not ok:
        raise RuntimeError(msg)


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda: f.read(8*1024**2), b""):
            h.update(b)
    return h.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def read_csv(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write_json(path, obj):
    tmp = path.with_name(path.name + ".partial")
    tmp.write_text(json.dumps(obj, indent=2, sort_keys=True)+"\n", encoding="utf-8")
    os.replace(tmp, path)


def write_csv(path, rows):
    require(bool(rows), f"Empty output: {path}")
    tmp = path.with_name(path.name+".partial")
    with tmp.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    os.replace(tmp, path)


def checked(folder, recorded, name):
    path = folder / name
    require(path.is_file() and sha256(path) == recorded[name],
            f"Frozen input missing or checksum mismatch: {path}")
    return path


def gaussian_means(rx, ry, q, multipliers, np):
    """Original CCM Gaussian local constant estimator; multiplicities retained."""
    rx, ry, q, multipliers = [np.asarray(z, dtype=np.float64)
                              for z in (rx, ry, q, multipliers)]
    require(len(rx) > 0 and len(rx) == len(ry) and
            all(z.ndim == 1 and np.isfinite(z).all() for z in (rx, ry, q, multipliers))
            and len(multipliers) > 0 and np.all(multipliers > 0),
            "Invalid Gaussian calibration input.")
    sd = float(np.std(rx, ddof=1)) if len(rx) > 1 else 0.0
    if sd == 0.0:
        return np.full((len(q), len(multipliers)), ry.mean()), sd
    q = np.clip(q, rx.min(), rx.max())
    ux, ix, counts = np.unique(rx, return_inverse=True, return_counts=True)
    sums = np.bincount(ix, weights=ry)
    out = np.empty((len(q), len(multipliers)))
    for start in range(0, len(q), CHUNK):
        block = q[start:start+CHUNK]
        d2 = ((block[:, None]-ux[None, :])/sd)**2
        d2 -= d2.min(axis=1, keepdims=True)
        for k, mult in enumerate(multipliers):
            w = np.exp(-d2/(2*mult*mult))
            out[start:start+len(block), k] = (w @ sums)/(w @ counts)
    require(np.isfinite(out).all(), "Nonfinite Gaussian conditional mean.")
    return out, sd


def calibrate_one(x, y, inner, isolates, q, np):
    """Tune on cross-fitted outer-training pairs; query has no response argument."""
    total_sse = np.zeros(len(MULTIPLIERS), dtype=np.float64)
    n_inner = 0
    for k in INNER:
        tr, va = inner != k, inner == k
        require(tr.any() and va.any(), "Empty antibiotic-specific inner partition.")
        require(not np.intersect1d(isolates[tr], isolates[va]).size,
                "Calibration inner isolate overlap.")
        pred, _ = gaussian_means(x[tr], y[tr], x[va], MULTIPLIERS, np)
        total_sse += np.sum((pred-y[va, None])**2, axis=0)
        n_inner += int(va.sum())
    require(n_inner == len(x), "Incomplete bandwidth-selection coverage.")
    mse = total_sse/n_inner
    # Same as original NB22: larger bandwidth on an exact tie.
    best = int(np.flatnonzero(mse == mse.min())[-1])
    multiplier = MULTIPLIERS[best]
    pred, sd = gaussian_means(x, y, q, (multiplier,), np)
    rows = [
        {"bandwidth_multiplier": float(mult), "inner_observations": n_inner,
         "inner_MSE": float(mse[k]), "selected": k == best,
         "reference_prediction_SD": sd}
        for k, mult in enumerate(MULTIPLIERS)
    ]
    return pred[:, 0], rows, {
        "bandwidth_multiplier": multiplier, "reference_prediction_SD": sd,
        "bandwidth_log2_MIC": multiplier*sd,
        "reference_observations": len(x), "evaluation_observations": len(q),
        "evaluation_below_reference_range": int(np.sum(q < x.min())),
        "evaluation_above_reference_range": int(np.sum(q > x.max())),
    }


def load_frozen(root, np):
    base = root / "02_Data/02_Analysis_Data"
    ref = base / "UMP_NB03_Local/inner_predictions"
    release_path = ref / "UMP_NB03_Inner_Predictions_Complete.json"
    release = read_json(release_path)
    b = release["binding"]
    require(release["status"] == "complete" and
            release["training_prediction_rows"] == (len(OUTER)-1)*N_OBS and
            b["strains"] == N and b["observations"] == N_OBS and b["antibiotics"] == NA and
            b["outer_folds"] == list(OUTER) and b["inner_folds"] == list(INNER),
            "Unexpected NB03 inner prediction release.")
    selection = base / "UMP_NB02_Local/dimension_selection"
    sel_path = selection / "UMP_NB02_Dimension_Selection_Complete.json"
    require(sha256(sel_path) == b["nb02_selection_sha256"],
            "NB02 dimension selection differs from NB03 input.")
    sel = read_json(sel_path)
    require(sel["status"] == "complete", "NB02 selection not complete.")
    held_name = "UMP_NB02_Dimension_Selection_Heldout_Predictions.csv"
    held_path = checked(selection, sel["outputs"], held_name)
    require(sha256(held_path) == b["nb02_heldout_sha256"],
            "Frozen held-out predictions differ from NB03.")
    rows = read_csv(held_path)
    rows.sort(key=lambda r: int(r["interaction_row"]))
    require(len(rows) == N_OBS and [int(r["interaction_row"]) for r in rows] == list(range(N_OBS)),
            "Incomplete or duplicate frozen interaction identities.")
    i = np.array([int(r["model_c_pathogen_row"]) for r in rows], dtype=np.int64)
    j = np.array([int(r["antibiotic_coordinate_row"]) for r in rows], dtype=np.int64)
    outer = np.array([int(r["outer_fold"]) for r in rows], dtype=np.int64)
    y = np.array([float(r["observed_log2_mic"]) for r in rows])
    preds = {name: np.array([float(r["predicted_log2_mic_"+column]) for r in rows])
             for name, column in (("MC", "MC"), ("UMP", "UMP"),
                                  ("zero_unitig", "zero_unitig_same_p"))}
    require(np.array_equal(preds["zero_unitig"],
                           np.array([float(r["predicted_log2_mic_zero_unitig"]) for r in rows])),
            "Zero-unitig controls now differ: verify comparator naming.")
    require(set(i.tolist()) == set(range(N)) and set(j.tolist()) == set(range(NA)) and
            set(outer.tolist()) == set(OUTER) and np.isfinite(y).all() and
            all(np.isfinite(v).all() for v in preds.values()),
            "Invalid frozen cohort or predictions.")
    bios = [None]*N
    antibiotics = [None]*NA
    isolate_fold = np.full(N, -1, dtype=np.int64)
    for k, r in enumerate(rows):
        ni, nj = i[k], j[k]
        if bios[ni] is None:
            bios[ni] = r["biosample"]
            isolate_fold[ni] = outer[k]
        if antibiotics[nj] is None:
            antibiotics[nj] = r["antibiotic"]
        require(bios[ni] == r["biosample"] and antibiotics[nj] == r["antibiotic"] and
                isolate_fold[ni] == outer[k], "Frozen isolate or antibiotic identity mismatch.")
    require(len(set(bios)) == N and len(set(antibiotics)) == NA,
            "Duplicate isolate or antibiotic identities.")
    perf = {r["model"]: r for r in sel["pooled_performance"]}
    for name, p in preds.items():
        prev = "zero_unitig_same_p" if name == "zero_unitig" else name
        require(abs(float(np.mean((y-p)**2))-float(perf[prev]["MSE"])) <= 1e-10,
                f"{name} frozen MSE mismatch.")

    # Verify the exact saved inner fold assignment used in both models.
    amap = base / "UMP_NB02_Local/predictions_p1024/UMP_NB02_Inner_Fold_Assignments.csv"
    require(sha256(amap) == b["inner_assignments_sha256"], "Frozen inner assignment differs.")
    maps = {o: np.full(N, -1, dtype=np.int64) for o in OUTER}
    for r in read_csv(amap):
        o, n, k = int(r["outer_fold"]), int(r["model_c_pathogen_row"]), int(r["inner_fold"])
        require(o in maps and 0 <= n < N and k in INNER and maps[o][n] == -1 and
                isolate_fold[n] != o, "Invalid inner assignment.")
        maps[o][n] = k
    for o in OUTER:
        require(np.all(maps[o][isolate_fold == o] == -1) and
                np.isin(maps[o][isolate_fold != o], INNER).all(),
                f"Outer {o}: incomplete frozen inner partition.")

    # Verify all released NB03 files and detailed numerical reproduction checks.
    require(len(release["outer_reports"]) == len(OUTER), "Missing NB03 fold reports.")
    records = {int(r["outer_fold"]): r for r in release["outer_reports"]}
    require(set(records) == set(OUTER), "Invalid NB03 fold report set.")
    for o in OUTER:
        folder = f"outer_{o:02d}"
        meta = read_json(checked(ref, release["outputs"], folder+"/UMP_NB03_Outer_Complete.json"))
        path = checked(ref, release["outputs"], folder+"/UMP_NB03_Inner_Predictions.csv")
        require(meta == records[o] and meta["status"] == "complete" and meta["binding"] == b and
                meta["outer_fold"] == o and meta["predictions_sha256"] == sha256(path) and
                meta["training_observations"] == int((outer != o).sum()) and
                meta["outer_evaluation_observations"] == int((outer == o).sum()),
                f"Outer {o}: NB03 report mismatch.")
        for model, tol in (("MC", b["MC_reproduction_tolerances"]),
                           ("UMP", b["UMP_reproduction_tolerances"])):
            r = meta[model+"_reproduction"]
            require(r["RMS_difference"] <= tol[0] and
                    r["maximum_absolute_difference"] <= tol[1],
                    f"Outer {o}: {model} numerical reproduction failed.")
    print(f"Verified {N:,} isolates, {NA} antibiotics, {N_OBS:,} MIC observations, "
          f"{release['training_prediction_rows']:,} cross-fitted training rows.", flush=True)
    binding = {
        "schema": SCHEMA, "script_sha256": sha256(Path(__file__).resolve()),
        "nb03_inner_release_sha256": sha256(release_path),
        "nb02_selection_sha256": sha256(sel_path), "nb02_heldout_sha256": sha256(held_path),
        "inner_assignments_sha256": sha256(amap), "strains": N, "observations": N_OBS,
        "antibiotics": NA, "outer_folds": list(OUTER), "inner_folds": list(INNER),
        "bandwidth_multipliers": list(MULTIPLIERS),
        "estimator": "Gaussian conditional mean on log2 MIC; reference sample SD times multiplier",
        "boundary_rule": "clip query to reference prediction range; reference mean for constant X",
        "tie_rule": "preserve observation multiplicity; larger multiplier on exact inner MSE tie",
        "selection": "per model, antibiotic and outer training set; pooled MSE on inner folds of cross-fitted training pairs",
        "inner_scores_scope": "training-only tuning scores; base model cross-fits share inner training observations",
        "outer_evaluation": "frozen five isolate-disjoint folds; no outer evaluation MIC in calibration",
        "zero_unitig_control": "unmodified same-p NB02 zero-unitig comparator; no calibration",
        "bootstrap_replicates": N_BOOT, "bootstrap_seed": BOOT_SEED,
        "numpy_version": np.__version__,
    }
    d = {"ref": ref, "release": release, "rows": rows, "i": i, "j": j, "outer": outer,
         "y": y, "preds": preds, "bios": bios, "antibiotics": antibiotics, "maps": maps}
    return d, binding


def load_reference(d, o, np):
    path = d["ref"] / f"outer_{o:02d}/UMP_NB03_Inner_Predictions.csv"
    rows = read_csv(path)
    rows.sort(key=lambda r: int(r["interaction_row"]))
    expected = np.flatnonzero(d["outer"] != o)
    idx = np.array([int(r["interaction_row"]) for r in rows], dtype=np.int64)
    require(np.array_equal(idx, expected), f"Outer {o}: inner predictions incomplete or leaked.")
    i, j, y = d["i"][idx], d["j"][idx], d["y"][idx]
    inner = np.array([int(r["inner_fold"]) for r in rows], dtype=np.int64)
    require(np.array_equal(inner, d["maps"][o][i]), f"Outer {o}: inner fold mismatch.")
    for k, r in enumerate(rows):
        require(int(r["outer_evaluation_fold"]) == o and
                int(r["model_c_pathogen_row"]) == i[k] and
                int(r["antibiotic_coordinate_row"]) == j[k] and
                r["biosample"] == d["bios"][i[k]] and
                r["antibiotic"] == d["antibiotics"][j[k]] and
                float(r["observed_log2_mic"]) == y[k],
                f"Outer {o}: inner MIC or identity mismatch at interaction {idx[k]}.")
    x = {model: np.array([float(r["inner_predicted_log2_mic_"+model]) for r in rows])
         for model in ("MC", "UMP")}
    require(all(np.isfinite(v).all() for v in x.values()), "Nonfinite reference predictions.")
    require(not np.intersect1d(i, d["i"][d["outer"] == o]).size,
            "Outer evaluation isolates entered reference data.")
    return i, j, y, inner, x


def process_fold(d, binding, o, folder, np):
    marker_name = "UMP_NB03_Calibration_Outer_Complete.json"
    marker_path = folder/marker_name
    pred_name = "UMP_NB03_Calibration_Outer_Predictions.csv"
    tune_name = "UMP_NB03_Bandwidth_Selection.csv"
    selected_name = "UMP_NB03_Selected_Bandwidths.csv"
    if marker_path.exists():
        r = read_json(marker_path)
        require(r["status"] == "complete" and r["binding"] == binding and r["outer_fold"] == o,
                f"Outer {o} calibration checkpoint differs.")
        for name in (pred_name, tune_name, selected_name):
            checked(folder, r["outputs"], name)
        print(f"Outer {o}: reusing verified calibration.", flush=True)
        return r
    started = time.monotonic()
    i, j, y, inner, x = load_reference(d, o, np)
    idx = np.flatnonzero(d["outer"] == o)
    ej = d["j"][idx]
    cal = {model: np.full(len(idx), np.nan) for model in ("MC", "UMP")}
    tune, selected = [], []
    for a in range(NA):
        ref = j == a
        query = ej == a
        require(ref.any() and query.any(), f"Outer {o}: missing antibiotic {d['antibiotics'][a]}.")
        for model in ("MC", "UMP"):
            # The only query input is the original model's frozen prediction.
            pred, grid, info = calibrate_one(
                x[model][ref], y[ref], inner[ref], i[ref], d["preds"][model][idx[query]], np)
            cal[model][query] = pred
            prefix = {"outer_fold": o, "antibiotic": d["antibiotics"][a], "model": "CCM-"+model}
            tune.extend({**prefix, **r} for r in grid)
            selected.append({**prefix, **info})
        print(f"Outer {o} | {d['antibiotics'][a]}: bandwidths selected; calibrated predictions complete.",
              flush=True)
    require(all(np.isfinite(v).all() for v in cal.values()), "Incomplete calibration.")
    require(len(selected) == NA*2 and len(tune) == NA*2*len(MULTIPLIERS),
            "Incomplete bandwidth selection.")
    rows = []
    for k, n in enumerate(idx):
        old = d["rows"][n]
        rows.append({"interaction_row": int(n), "biosample": old["biosample"],
                     "antibiotic": old["antibiotic"], "outer_fold": o,
                     "model_c_pathogen_row": int(d["i"][n]),
                     "antibiotic_coordinate_row": int(d["j"][n]),
                     "observed_log2_mic": float(d["y"][n]),
                     "predicted_log2_mic_MC": float(d["preds"]["MC"][n]),
                     "predicted_log2_mic_zero_unitig": float(d["preds"]["zero_unitig"][n]),
                     "predicted_log2_mic_UMP": float(d["preds"]["UMP"][n]),
                     "predicted_log2_mic_CCM-MC": float(cal["MC"][k]),
                     "predicted_log2_mic_CCM-UMP": float(cal["UMP"][k])})
    for name, data in ((pred_name, rows), (tune_name, tune), (selected_name, selected)):
        write_csv(folder/name, data)
    r = {"status": "complete", "binding": binding, "outer_fold": o,
         "evaluation_observations": len(rows), "selected_bandwidths": len(selected),
         "outputs": {name: sha256(folder/name) for name in (pred_name, tune_name, selected_name)}}
    write_json(marker_path, r)
    print(f"OUTER FOLD {o} CALIBRATION COMPLETE: {time.monotonic()-started:.1f} s.", flush=True)
    return r


def metrics(y, p, np):
    err = p-y
    mse = float(np.mean(err**2))
    return {"RMSE": mse**0.5, "MSE": mse, "MAE": float(np.mean(np.abs(err)))}


def bootstrap(y, predictions, i, np):
    counts = np.bincount(i, minlength=N)
    require(np.all(counts > 0), "Missing isolate in bootstrap.")
    sse = {name: np.bincount(i, weights=(p-y)**2, minlength=N)
           for name, p in predictions.items()}
    gains = np.empty((N_BOOT, len(COMPARISONS), 2))
    rng = np.random.default_rng(BOOT_SEED)
    for b in range(N_BOOT):
        sample = rng.integers(0, N, size=N)
        num = counts[sample].sum()
        mse = {name: v[sample].sum()/num for name, v in sse.items()}
        for k, (model, ref) in enumerate(COMPARISONS):
            gains[b, k] = [np.sqrt(mse[ref])-np.sqrt(mse[model]), mse[ref]-mse[model]]
    rows = []
    for k, (model, ref) in enumerate(COMPARISONS):
        m, r = metrics(y, predictions[model], np), metrics(y, predictions[ref], np)
        rows.append({"model": model, "reference": ref, "bootstrap_isolates": N,
                     "bootstrap_replicates": N_BOOT,
                     "RMSE_gain": r["RMSE"]-m["RMSE"],
                     "RMSE_gain_CI_lower": float(np.quantile(gains[:,k,0], .025)),
                     "RMSE_gain_CI_upper": float(np.quantile(gains[:,k,0], .975)),
                     "MSE_gain": r["MSE"]-m["MSE"],
                     "MSE_gain_CI_lower": float(np.quantile(gains[:,k,1], .025)),
                     "MSE_gain_CI_upper": float(np.quantile(gains[:,k,1], .975))})
    return rows


def finalise(d, binding, work, reports, np):
    rows, tune, selected = [], [], []
    outputs = {}
    for o, report in zip(OUTER, reports):
        folder = work/f"outer_{o:02d}"
        for name in report["outputs"]:
            outputs[f"outer_{o:02d}/{name}"] = sha256(folder/name)
        name = "UMP_NB03_Calibration_Outer_Complete.json"
        outputs[f"outer_{o:02d}/{name}"] = sha256(folder/name)
        rows.extend(read_csv(folder/"UMP_NB03_Calibration_Outer_Predictions.csv"))
        tune.extend(read_csv(folder/"UMP_NB03_Bandwidth_Selection.csv"))
        selected.extend(read_csv(folder/"UMP_NB03_Selected_Bandwidths.csv"))
    rows.sort(key=lambda r: int(r["interaction_row"]))
    require(len(rows) == N_OBS and [int(r["interaction_row"]) for r in rows] == list(range(N_OBS)),
            "Calibrated held-out interactions incomplete or duplicated.")
    y = np.array([float(r["observed_log2_mic"]) for r in rows])
    require(np.array_equal(y, d["y"]), "Held-out outcomes differ from NB02.")
    for k, r in enumerate(rows):
        old = d["rows"][k]
        require(all(r[key] == old[key] for key in
                    ("biosample", "antibiotic", "outer_fold", "model_c_pathogen_row", "antibiotic_coordinate_row")),
                f"Calibrated held-out identity differs at row {k}.")
    pred = {model: np.array([float(r["predicted_log2_mic_"+model]) for r in rows]) for model in MODELS}
    require(all(np.isfinite(p).all() for p in pred.values()), "Nonfinite held-out predictions.")
    for model in ("MC", "UMP", "zero_unitig"):
        require(np.array_equal(pred[model], d["preds"][model]), f"Frozen {model} predictions changed.")
    require(len(selected) == len(OUTER)*NA*2 and len(tune) == len(selected)*len(MULTIPLIERS),
            "Incorrect full cohort bandwidth selection count.")
    require(len({(r["outer_fold"], r["antibiotic"], r["model"]) for r in selected}) == len(selected),
            "Duplicate selected bandwidth.")
    pooled = [{"model": model, "observations": N_OBS, **metrics(y, p, np)} for model, p in pred.items()]
    by_ab, by_fold = [], []
    for a, ab in enumerate(d["antibiotics"]):
        mask = d["j"] == a
        by_ab.extend({"antibiotic": ab, "model": model, "observations": int(mask.sum()),
                      **metrics(y[mask], p[mask], np)} for model, p in pred.items())
    for o in OUTER:
        mask = d["outer"] == o
        by_fold.extend({"outer_fold": o, "model": model, "observations": int(mask.sum()),
                        **metrics(y[mask], p[mask], np)} for model, p in pred.items())
    boot = bootstrap(y, pred, d["i"], np)
    tables = {
        "UMP_NB03_Calibrated_Heldout_Predictions.csv": rows,
        "UMP_NB03_Performance.csv": pooled,
        "UMP_NB03_Antibiotic_Performance.csv": by_ab,
        "UMP_NB03_Outer_Fold_Performance.csv": by_fold,
        "UMP_NB03_Selected_Bandwidths.csv": selected,
        "UMP_NB03_Bandwidth_Selection.csv": tune,
        "UMP_NB03_Paired_Bootstrap.csv": boot,
    }
    for name, data in tables.items():
        write_csv(work/name, data)
        outputs[name] = sha256(work/name)
    marker = work/"UMP_NB03_Calibration_Complete.json"
    write_json(marker, {"status": "complete", "binding": binding, "outputs": outputs,
                        "pooled_performance": pooled, "paired_bootstrap": boot})
    print("\nHeld-out performance:", flush=True)
    for r in pooled:
        print(f"{r['model']}: RMSE={r['RMSE']:.6f}, MSE={r['MSE']:.6f}, MAE={r['MAE']:.6f}")
    print("\nPaired isolate-bootstrap RMSE gain (positive = improvement):")
    for r in boot:
        print(f"{r['model']} vs {r['reference']}: {r['RMSE_gain']:.6f} "
              f"(95% CI {r['RMSE_gain_CI_lower']:.6f}, {r['RMSE_gain_CI_upper']:.6f})")
    print("CALIBRATION COMPLETE:", marker, flush=True)


def self_test(np):
    z, _ = gaussian_means([0,1,2], [3,3,3], [-2,0,1,2,4], MULTIPLIERS, np)
    np.testing.assert_allclose(z, 3)
    z, _ = gaussian_means([1,1,1], [1,3,5], [0,1,2], MULTIPLIERS, np)
    np.testing.assert_allclose(z, 3)
    z, _ = gaussian_means([0,0,2], [1,3,7], [0,2,-4,4], (.05,), np)
    np.testing.assert_allclose(z[:,0], [2,7,2,7], atol=1e-10)
    rng = np.random.default_rng(111)
    x = rng.normal(size=12)
    x[1] = x[0]
    y = rng.normal(size=12)
    q = rng.normal(size=10)
    z, sd = gaussian_means(x,y,q,MULTIPLIERS,np)
    clipped = np.clip(q,x.min(),x.max())
    for k, h in enumerate(MULTIPLIERS):
        w = np.exp(-((clipped[:,None]-x[None,:])/sd)**2/(2*h*h))
        np.testing.assert_allclose(z[:,k], (w@y)/w.sum(axis=1), atol=1e-12)
    inner = np.repeat(INNER,4)
    isolates = np.arange(12)
    p, rows, info = calibrate_one(x,np.ones(12)*3,inner,isolates,q,np)
    np.testing.assert_allclose(p,3)
    # Constant predicted reference values make all bandwidths exactly tied.
    _, rows, info = calibrate_one(np.ones(12),y,inner,isolates,q,np)
    require(info["bandwidth_multiplier"] == max(MULTIPLIERS), "Tie rule failed.")
    try:
        calibrate_one(x,y,inner,np.zeros(12),q,np)
    except RuntimeError:
        pass
    else:
        raise RuntimeError("Self-test failed to reject inner isolate overlap.")
    print("SELF-TEST PASSED: Gaussian conditional mean agrees with direct calculation.")
    print("Constant reference, observation multiplicity, endpoint extension, bandwidth tie rule "
          "and isolate-disjoint calibration verified.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parent.parent)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    for key in ("OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OMP_NUM_THREADS",
                "MKL_NUM_THREADS", "BLIS_NUM_THREADS"):
        os.environ[key] = "2"
    try:
        import numpy as np
    except ImportError as exc:
        raise RuntimeError("NumPy is required. Run: python3 -m pip install numpy") from exc
    if args.self_test:
        self_test(np)
        return
    root = args.root.expanduser().resolve()
    require(root.is_dir(), f"Project root missing: {root}")
    if (sys.platform == "darwin" and len(root.parts) >= 3 and root.parts[1] == "Volumes"):
        require(Path(*root.parts[:3]).is_mount(), "External drive not mounted.")
    d, binding = load_frozen(root, np)
    work = root/"02_Data/02_Analysis_Data/UMP_NB03_Local/calibration"
    work.mkdir(parents=True, exist_ok=True)
    print("Output directory:", work, flush=True)
    with (work/".UMP_NB03_Calibration.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        config = work/"UMP_NB03_Calibration_Configuration.json"
        if config.exists():
            require(read_json(config) == binding, "Existing calibration configuration differs.")
        else:
            write_json(config,binding)
        reports=[]
        for o in OUTER:
            folder=work/f"outer_{o:02d}"
            folder.mkdir(exist_ok=True)
            reports.append(process_fold(d,binding,o,folder,np))
        finalise(d,binding,work,reports,np)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nInterrupted. Completed fold checkpoints are retained.", file=sys.stderr)
        sys.exit(130)
    except Exception as exc:
        print(f"STOP: {exc}", file=sys.stderr)
        sys.exit(1)
