#!/usr/bin/env python3
"""NB03.2: regenerate training-only MC and UMP cross-fitted predictions.

Original MC fold-specific candidate embeddings and ridge settings are
preserved. UMP uses the dimension-selected NB02 release and its three original
inner-fold assignments. Both models use the same inner-fold partition here.
The held-out original predictions are checked, not replaced. No calibration,
bandwidth selection or new outer performance evaluation is performed.
"""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import importlib.util
import io
import os
from pathlib import Path
import sys
import time
import zipfile

SCHEMA = "UMP_NB03_Inner_Predictions_v1"
P = 1024
MC_EMBEDDINGS = "UMP_NB03_MC_Selected_Embeddings.zip"
MC_TOL = 1e-4
MC_MAX_ITER = 2000
# Numerical reproduction checks, not performance or selection criteria.
MC_PRED_RMS_TOL = 1e-3
MC_PRED_MAX_TOL = 1e-2
UMP_PRED_RMS_TOL = 1e-6
UMP_PRED_MAX_TOL = 1e-5


def load_nb02():
    path = Path(__file__).resolve().with_name("UMP_NB02_Local_Dimension_Prediction.py")
    if not path.is_file():
        raise RuntimeError(f"Required existing script not found: {path}")
    spec = importlib.util.spec_from_file_location("ump_nb02_prediction", path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    m.require((m.N, m.N_OBS, m.NA) == (9058, 50460, 26)
              and m.TOL == 1e-9 and m.ITER_LIMIT == 2000
              and m.OUTER == (1, 2, 3, 4, 5) and m.INNER == (1, 2, 3),
              "Existing NB02 prediction script settings differ.")
    m.P = P
    return m, path


def checked_output(folder, marker, name, m):
    path = folder / name
    m.require(path.is_file() and m.sha256(path) == marker["outputs"][name],
              f"Frozen output missing or checksum mismatch: {path}")
    return path


def mc_design(w, a, i, j, np):
    # Exact NB26 interaction ordering and float32 arithmetic.
    return np.einsum("nr,ns->nrs", w[i], a[j], optimize=True).reshape(
        len(i), w.shape[1] * a.shape[1]).astype(np.float32, copy=False)


def fit_mc(w, a, i, j, y, tr, va, alpha, np, Ridge):
    began = time.monotonic()
    x = mc_design(w, a, i[tr], j[tr], np)
    model = Ridge(alpha=float(alpha), fit_intercept=True, solver="lsqr",
                  tol=MC_TOL, max_iter=MC_MAX_ITER, copy_X=False)
    model.fit(x, y[tr])
    del x
    x = mc_design(w, a, i[va], j[va], np)
    pred = np.asarray(model.predict(x), dtype=np.float64)
    del x
    if not np.isfinite(pred).all():
        raise RuntimeError("Nonfinite MC predictions.")
    return pred, {"elapsed_seconds": time.monotonic() - began}


def fit_ump(w, a, i, j, y, tr, va, alpha, m, np, LO, lsqr):
    beta, intercept, stats = m.fit_ridge(
        w, a, i[tr], j[tr], y[tr], alpha, np, LO, lsqr)
    pred = m.predict(w, a, i[va], j[va], beta, intercept, np)
    return pred, stats


def check_split(i, outer, o, tr, va, inner, m, np):
    m.require(tr.any() and va.any() and not np.any(tr & va),
              "Empty or overlapping model split.")
    m.require(not np.any(tr & (outer == o)),
              "Outer evaluation outcome entered training.")
    m.require(not np.intersect1d(i[tr], i[va]).size,
              "Isolate overlap between training and evaluation.")
    if inner:
        m.require(not np.any(va & (outer == o)),
                  "Outer evaluation outcome entered inner validation.")


def verify_reproduction(name, new, frozen, m, np):
    delta = new - frozen
    rms = float(np.sqrt(np.mean(delta**2)))
    maxabs = float(np.max(np.abs(delta)))
    tol_rms, tol_max = ((MC_PRED_RMS_TOL, MC_PRED_MAX_TOL)
                        if name == "MC" else (UMP_PRED_RMS_TOL, UMP_PRED_MAX_TOL))
    print(f"{name}: outer prediction reproduction RMS difference={rms:.8g}; "
          f"maximum={maxabs:.8g}", flush=True)
    m.require(rms <= tol_rms and maxabs <= tol_max,
              f"{name} outer predictions do not reproduce the frozen release "
              f"within the numerical tolerances (RMS {tol_rms:g}, max {tol_max:g}). "
              "No calibration inputs released for this fold.")
    return {"RMS_difference": rms, "maximum_absolute_difference": maxabs,
            "RMS_tolerance": tol_rms, "maximum_tolerance": tol_max}


def load_data(root, m, module_path, np, scipy, sklearn):
    d = m.load_inputs(root, np, scipy)
    base = d["base"]
    selection_dir = base / "dimension_selection"
    select_path = selection_dir / "UMP_NB02_Dimension_Selection_Complete.json"
    marker = m.read_json(select_path)
    m.require(marker["status"] == "complete" and
              marker["binding"]["observations"] == m.N_OBS and
              marker["binding"]["strains"] == m.N,
              "Invalid NB02 dimension-selection release.")
    settings = {int(r["outer_fold"]): r for r in marker["selected_dimensions"]}
    m.require(len(settings) == len(marker["selected_dimensions"]) and
              set(settings) == set(m.OUTER) and
              all(int(r["UMP_p"]) == P and float(r["UMP_lambda"]) in m.LAMBDAS
                  and float(r["UMP_alpha"]) in m.ALPHAS for r in settings.values()),
              "Dimension-selected UMP settings differ from frozen p=1024 analysis.")

    held = checked_output(selection_dir, marker,
                           "UMP_NB02_Dimension_Selection_Heldout_Predictions.csv", m)
    held_rows = m.read_csv(held)
    held_rows.sort(key=lambda r: int(r["interaction_row"]))
    m.require(len(held_rows) == m.N_OBS and
              [int(r["interaction_row"]) for r in held_rows] == list(range(m.N_OBS)),
              "Incomplete or duplicated NB02 held-out predictions.")
    for k, r in enumerate(held_rows):
        n, a, o = int(d["i"][k]), int(d["j"][k]), int(d["outer"][k])
        s = settings[o]
        m.require(r["biosample"] == d["biosamples"][n] and
                  r["antibiotic"] == d["antibiotic_names"][a] and
                  int(r["model_c_pathogen_row"]) == n and
                  int(r["antibiotic_coordinate_row"]) == a and int(r["outer_fold"]) == o and
                  float(r["observed_log2_mic"]) == d["y"][k] and
                  float(r["predicted_log2_mic_MC"]) == d["mc"][k] and
                  int(r["UMP_p"]) == int(s["UMP_p"]) and
                  float(r["UMP_lambda"]) == float(s["UMP_lambda"]) and
                  float(r["UMP_alpha"]) == float(s["UMP_alpha"]),
                  f"NB02 identity or settings mismatch at interaction {k}.")
    d["ump"] = np.array([float(r["predicted_log2_mic_UMP"]) for r in held_rows])
    m.require(np.isfinite(d["ump"]).all(), "Nonfinite frozen UMP prediction.")

    pdir = base / f"predictions_p{P}"
    pmarker_path = pdir / "UMP_NB02_MIC_Prediction_Complete.json"
    pmarker = m.read_json(pmarker_path)
    m.require(pmarker["status"] == "complete" and pmarker["binding"]["p"] == P and
              m.sha256(pmarker_path) ==
              marker["binding"]["prediction_releases_sha256"][str(P)],
              "Frozen dimension-specific release differs.")
    for name in ("mc_nb26_sha256", "nb01_strain_order_sha256", "embedding_binding",
                 "embedding_files", "p", "lsqr_atol_btol", "lsqr_iteration_limit",
                 "inner_seed", "inner_folds"):
        m.require(d["binding"][name] == pmarker["binding"][name],
                  f"Frozen UMP input mismatch: {name}")
    # Load the saved threefold partition: the same one is used for both models.
    fpath = checked_output(pdir, pmarker, "UMP_NB02_Inner_Fold_Assignments.csv", m)
    maps = {o: np.full(m.N, -1, dtype=np.int64) for o in m.OUTER}
    for r in m.read_csv(fpath):
        o, n, k = int(r["outer_fold"]), int(r["model_c_pathogen_row"]), int(r["inner_fold"])
        m.require(o in maps and 0 <= n < m.N and k in m.INNER and
                  maps[o][n] == -1 and d["strain_fold"][n] != o,
                  "Invalid frozen inner assignment.")
        maps[o][n] = k
    for o, a in maps.items():
        m.require(np.all(a[d["strain_fold"] == o] == -1) and
                  np.isin(a[d["strain_fold"] != o], m.INNER).all() and
                  set(a[a > 0].tolist()) == set(m.INNER),
                  f"Outer {o}: incomplete inner assignments.")
    saved_inner = {}
    for o in m.OUTER:
        path = checked_output(pdir, pmarker,
                               f"outer_{o:02d}/UMP_NB02_Inner_Results.json", m)
        r = m.read_json(path)
        m.require(r["outer_fold"] == o, "Frozen inner result fold mismatch.")
        saved_inner[o] = r["fits"]

    # Only keep the UMP candidate embeddings used in the selected folds.
    selected_lam = {float(r["UMP_lambda"]) for r in settings.values()}
    d["embeddings"] = {k: v for k, v in d["embeddings"].items() if k in selected_lam}

    ref = root / "02_Data/01_Reference_Data/MC"
    mc_zip = ref / MC_EMBEDDINGS
    m.require(mc_zip.is_file(), f"MC candidate archive not found: {mc_zip}")
    with zipfile.ZipFile(ref / m.NB26_NAME) as z:
        fold_rows = m.zip_csv(z, "26_nested_outer_fold_results.csv")
        catalog = m.zip_csv(z, "26_model_c_candidate_embedding_catalog.csv")
        original_preds = m.zip_csv(z, "26_nested_pathogen_out_predictions.csv.gz")
    mc_settings = {int(r["outer_fold"]): r for r in fold_rows}
    m.require(len(mc_settings) == len(fold_rows) and set(mc_settings) == set(m.OUTER),
              "MC original outer selection missing.")
    cat = {r["candidate_id"]: r for r in catalog}
    m.require(len(cat) == len(catalog), "MC candidate catalogue has duplicate IDs.")
    select_ids = {r["selected_candidate_id"] for r in mc_settings.values()}
    mc_w = {}
    digests = {}
    with zipfile.ZipFile(mc_zip) as z:
        m.require(len(z.namelist()) == len(set(z.namelist())),
                  "MC candidate archive has duplicate member names.")
        for cid in sorted(select_ids):
            r = cat[cid]
            m.require(r["validation_status"] == "passed" and int(r["pathogens"]) == m.N and
                      int(r["maximum_dimension"]) == 256,
                      f"MC candidate catalogue entry invalid: {cid}")
            name = r["embedding_file"]
            raw = z.read(name)
            digest = hashlib.sha256(raw).hexdigest()
            m.require(digest == r["checkpoint_sha256"],
                      f"Original MC embedding checksum mismatch: {cid}")
            with np.load(io.BytesIO(raw), allow_pickle=False) as f:
                w = f["pathogen_embedding"]
                eig = f["pathogen_eigenvalues"]
            m.require(w.shape == (m.N, 256) and w.dtype == np.float32 and
                      eig.shape == (256,) and np.isfinite(w).all() and
                      np.isfinite(eig).all() and np.all(eig >= 0),
                      f"Invalid original MC embedding: {cid}")
            mc_w[cid] = np.ascontiguousarray(w)
            digests[cid] = digest
    for o, r in mc_settings.items():
        p, alpha = int(r["selected_pathogen_dimension"]), float(r["selected_ridge_alpha"])
        m.require(p in (16, 32, 64, 128, 256) and alpha in m.ALPHAS,
                  f"MC outer {o}: invalid original hyperparameters.")
    for r in original_preds:
        if r["model"] != "Model C":
            continue
        s = mc_settings[int(r["outer_fold"])]
        m.require(r["candidate_id"] == s["selected_candidate_id"] and
                  int(r["pathogen_coordinates"]) == int(s["selected_pathogen_dimension"]) and
                  float(r["alpha"]) == float(s["selected_ridge_alpha"]) and
                  float(r["rho"]) == float(s["selected_rho"]),
                  "MC frozen prediction settings differ from original outer selection.")

    d.update(settings=settings, mc_settings=mc_settings, mc_w=mc_w, maps=maps,
             saved_inner=saved_inner, a32=np.ascontiguousarray(d["a"], dtype=np.float32))
    binding = {
        "schema": SCHEMA, "nb02_selection_sha256": m.sha256(select_path),
        "nb02_p1024_release_sha256": m.sha256(pmarker_path),
        "nb02_heldout_sha256": m.sha256(held), "mc_nb26_sha256": d["binding"]["mc_nb26_sha256"],
        "inner_assignments_sha256": m.sha256(fpath), "mc_candidate_sha256": digests,
        "mc_candidate_archive_sha256": m.sha256(mc_zip), "nb02_script_sha256": m.sha256(module_path),
        "nb03_script_sha256": m.sha256(Path(__file__).resolve()),
        "strains": m.N, "observations": m.N_OBS, "antibiotics": m.NA,
        "outer_folds": list(m.OUTER), "inner_folds": list(m.INNER),
        "MC_solver": "original NB26 float32 interaction matrix, sklearn Ridge LSQR",
        "MC_tol": MC_TOL, "MC_max_iter": MC_MAX_ITER,
        "MC_reproduction_tolerances": [MC_PRED_RMS_TOL, MC_PRED_MAX_TOL],
        "UMP_solver": "original NB02 implicit LSQR",
        "UMP_reproduction_tolerances": [UMP_PRED_RMS_TOL, UMP_PRED_MAX_TOL],
        "base_model_settings": "frozen selected settings specific to each outer training set",
        "inner_partitions": "same frozen NB02 inner isolate folds for MC and UMP",
        "numpy_version": np.__version__, "scipy_version": scipy.__version__,
        "sklearn_version": sklearn.__version__,
    }
    return d, binding


def process_fold(d, o, folder, binding, m, np, LO, lsqr, Ridge):
    marker_path = folder / "UMP_NB03_Outer_Complete.json"
    pred_path = folder / "UMP_NB03_Inner_Predictions.csv"
    if marker_path.exists():
        r = m.read_json(marker_path)
        m.require(r["binding"] == binding and r["outer_fold"] == o and
                  r["status"] == "complete" and pred_path.is_file() and
                  m.sha256(pred_path) == r["predictions_sha256"],
                  f"Outer {o}: invalid existing checkpoint.")
        print(f"Outer {o}: reusing verified predictions.", flush=True)
        return r

    outer, i, j, y = (d[k] for k in ("outer", "i", "j", "y"))
    s, c = d["settings"][o], d["mc_settings"][o]
    lam, ua = float(s["UMP_lambda"]), float(s["UMP_alpha"])
    cid = c["selected_candidate_id"]
    cp, ca = int(c["selected_pathogen_dimension"]), float(c["selected_ridge_alpha"])
    uw = d["embeddings"][lam]
    cw = d["mc_w"][cid][:, :cp]
    tr, va = outer != o, outer == o
    check_split(i, outer, o, tr, va, False, m, np)
    print(f"Outer {o}: MC {cid}, p={cp}, alpha={ca:g}; "
          f"UMP p={P}, lambda={lam:g}, alpha={ua:g}", flush=True)

    # Reproduction checks use frozen predictions only, not outer outcomes.
    mc_new, _ = fit_mc(cw, d["a32"], i, j, y, tr, va, ca, np, Ridge)
    mc_check = verify_reproduction("MC", mc_new, d["mc"][va], m, np)
    up_new, _ = fit_ump(uw, d["a"], i, j, y, tr, va, ua, m, np, LO, lsqr)
    up_check = verify_reproduction("UMP", up_new, d["ump"][va], m, np)
    obs_inner = d["maps"][o][i]
    inner_mc = np.full(m.N_OBS, np.nan)
    inner_ump = np.full(m.N_OBS, np.nan)
    fit_reports = []
    for k in m.INNER:
        tr = (obs_inner > 0) & (obs_inner != k)
        va = obs_inner == k
        check_split(i, outer, o, tr, va, True, m, np)
        pmc, mstats = fit_mc(cw, d["a32"], i, j, y, tr, va, ca, np, Ridge)
        pup, ustats = fit_ump(uw, d["a"], i, j, y, tr, va, ua, m, np, LO, lsqr)
        frozen_r = d["saved_inner"][o][m.fit_key(lam, ua, k)]
        delta = abs(m.rmse(y[va], pup, np) - float(frozen_r["validation_rmse"]))
        m.require(delta <= 1e-6 and int(frozen_r["n_train"]) == int(tr.sum()) and
                  int(frozen_r["n_validation"]) == int(va.sum()),
                  f"Outer {o}, inner {k}: frozen UMP inner validation mismatch.")
        inner_mc[va], inner_ump[va] = pmc, pup
        fit_reports.append({"inner_fold": k, "n_train": int(tr.sum()),
                            "n_validation": int(va.sum()), "UMP_inner_RMSE_difference": delta,
                            "MC_elapsed_seconds": mstats["elapsed_seconds"],
                            "UMP_elapsed_seconds": ustats["elapsed_seconds"]})
        print(f"Outer {o} | inner {k}: complete — "
              f"MC {mstats['elapsed_seconds']:.1f} s, UMP {ustats['elapsed_seconds']:.1f} s.", flush=True)

    tr = outer != o
    m.require(np.isfinite(inner_mc[tr]).all() and np.isfinite(inner_ump[tr]).all() and
              np.isnan(inner_mc[~tr]).all() and np.isnan(inner_ump[~tr]).all(),
              "Incomplete or leaked training-only cross-fitted predictions.")
    rows = []
    for n in np.flatnonzero(tr):
        rows.append({
            "outer_evaluation_fold": o, "inner_fold": int(obs_inner[n]),
            "interaction_row": int(n), "biosample": d["biosamples"][i[n]],
            "antibiotic": d["antibiotic_names"][j[n]],
            "model_c_pathogen_row": int(i[n]), "antibiotic_coordinate_row": int(j[n]),
            "observed_log2_mic": float(y[n]),
            "inner_predicted_log2_mic_MC": float(inner_mc[n]),
            "inner_predicted_log2_mic_UMP": float(inner_ump[n]),
        })
    m.write_csv(pred_path, rows)
    r = {"status": "complete", "binding": binding, "outer_fold": o,
         "training_observations": len(rows), "outer_evaluation_observations": int((~tr).sum()),
         "MC_reproduction": mc_check, "UMP_reproduction": up_check,
         "inner_fits": fit_reports, "predictions_sha256": m.sha256(pred_path)}
    m.write_json(marker_path, r)
    print(f"OUTER FOLD {o} INNER PREDICTIONS COMPLETE: {len(rows):,} observations.", flush=True)
    return r


def self_test(m, np, LO, lsqr, Ridge):
    m.self_test(np, LO, lsqr)
    rng = np.random.default_rng(103)
    w = rng.normal(size=(12, 4)).astype(np.float32)
    a = rng.normal(size=(3, 3)).astype(np.float32)
    i = np.repeat(np.arange(12), 3)
    j = np.tile(np.arange(3), 12)
    outer = np.repeat(np.repeat([1, 2, 3], 4), 3)
    y = rng.normal(size=len(i))
    tr, va = outer != 1, outer == 1
    check_split(i, outer, 1, tr, va, False, m, np)
    x = mc_design(w, a, i, j, np)
    expected = np.vstack([np.outer(w[k], a[l]).ravel() for k, l in zip(i, j)])
    np.testing.assert_array_equal(x, expected)
    p, _ = fit_mc(w, a, i, j, y, tr, va, 1, np, Ridge)
    original = Ridge(alpha=1.0, fit_intercept=True, solver="lsqr",
                     tol=1e-4, max_iter=2000, copy_X=False)
    original.fit(expected[tr].copy(), y[tr])
    np.testing.assert_allclose(p, original.predict(expected[va]), atol=1e-6, rtol=0)
    # Outer MIC outcomes must not affect generated predictions.
    changed = y.copy()
    changed[va] += 100
    q, _ = fit_mc(w, a, i, j, changed, tr, va, 1, np, Ridge)
    np.testing.assert_array_equal(p, q)
    try:
        check_split(i, outer, 1, np.ones(len(i), dtype=bool), va, False, m, np)
    except RuntimeError:
        pass
    else:
        raise RuntimeError("Self-test failed to reject a leaking split.")
    print("SELF-TEST PASSED: original MC float32 interaction design, ridge settings "
          "and outer-outcome exclusion verified.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parent.parent)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    m, mp = load_nb02()
    np, scipy, LO, lsqr = m.modules()
    try:
        import sklearn
        from sklearn.linear_model import Ridge
    except ImportError as e:
        raise RuntimeError("scikit-learn is required. Run: python3 -m pip install scikit-learn") from e
    if args.self_test:
        self_test(m, np, LO, lsqr, Ridge)
        return
    root = args.root.expanduser().resolve()
    m.require(root.is_dir(), f"Project root missing: {root}")
    if (sys.platform == "darwin" and len(root.parts) >= 3 and root.parts[1] == "Volumes"):
        m.require(Path(*root.parts[:3]).is_mount(), "External drive not mounted.")
    d, binding = load_data(root, m, mp, np, scipy, sklearn)
    work = root / "02_Data/02_Analysis_Data/UMP_NB03_Local/inner_predictions"
    work.mkdir(parents=True, exist_ok=True)
    print("Output directory:", work, flush=True)
    with (work / ".UMP_NB03.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        config = work / "UMP_NB03_Inner_Predictions_Configuration.json"
        if config.exists():
            m.require(m.read_json(config) == binding, "Existing NB03 configuration differs.")
        else:
            m.write_json(config, binding)
        reports, outputs = [], {}
        for o in m.OUTER:
            folder = work / f"outer_{o:02d}"
            folder.mkdir(exist_ok=True)
            reports.append(process_fold(d, o, folder, binding, m, np, LO, lsqr, Ridge))
            for name in ("UMP_NB03_Outer_Complete.json", "UMP_NB03_Inner_Predictions.csv"):
                path = folder / name
                outputs[str(path.relative_to(work))] = m.sha256(path)
        total = sum(r["training_observations"] for r in reports)
        m.require(total == (len(m.OUTER)-1) * m.N_OBS,
                  "Total cross-fitted training observation count differs.")
        marker = work / "UMP_NB03_Inner_Predictions_Complete.json"
        m.write_json(marker, {"status": "complete", "binding": binding, "outputs": outputs,
                              "training_prediction_rows": total, "outer_reports": reports})
        print(f"Verified {total:,} training-only cross-fitted prediction rows.", flush=True)
        print("INNER PREDICTIONS COMPLETE:", marker, flush=True)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nInterrupted. Completed verified fold checkpoints are retained.", file=sys.stderr)
        sys.exit(130)
    except Exception as exc:
        print(f"STOP: {exc}", file=sys.stderr)
        sys.exit(1)
