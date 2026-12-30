#!/usr/bin/env python3
"""UMP NB02: nested pathogen-out MIC prediction for p=64, 128, 512 or 1024.

Fixed original MC outer folds; reproducible three-fold inner validation selects
lambda and alpha. The zero-unitig control independently selects alpha at lambda
= 0. The original MC nested held-out predictions are read-only comparators.
"""
from __future__ import annotations

import argparse
import csv
import fcntl
import gzip
import hashlib
import io
import json
import os
from pathlib import Path
import sys
import time
import zipfile

N, N_OBS, NA, P = 9058, 50460, 26, 256
BASE_P = 256
DIMENSIONS = (64, 128, 512, 1024)
RHO = 0.4
LAMBDAS = (0.0, 0.1, 0.2, 0.4, 0.6, 0.8)
ALPHAS = (1.0, 10.0, 100.0, 1000.0)
OUTER = (1, 2, 3, 4, 5)
INNER = (1, 2, 3)
SEED = 2026
N_BOOT = 2000
MIN_RMSE_GAIN = 0.02
THREADS = 2
TOL = 1e-9
ITER_LIMIT = 2000
SCHEMA = "UMP_NB02_MIC_Prediction_v1"
NB25_NAME = "25_model_c_pathogen_kernel_candidate_components.zip"
NB26_NAME = "26_model_c_nested_pathogen_out_and_reference_model_outputs.zip"
PRED_FIELDS = (
    "interaction_row", "biosample", "antibiotic", "outer_fold",
    "model_c_pathogen_row", "antibiotic_coordinate_row", "observed_log2_mic",
    "predicted_log2_mic_MC", "predicted_log2_mic_zero_unitig",
    "predicted_log2_mic_UMP", "selected_lambda", "selected_alpha",
    "zero_unitig_alpha",
)


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def modules():
    for key in ("OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OMP_NUM_THREADS",
                "MKL_NUM_THREADS", "BLIS_NUM_THREADS"):
        os.environ[key] = str(THREADS)
    try:
        import numpy as np
        import scipy
        from scipy.sparse.linalg import LinearOperator, lsqr
    except ImportError as exc:
        raise RuntimeError("NumPy and SciPy are required.") from exc
    return np, scipy, LinearOperator, lsqr


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda: f.read(8 * 1024**2), b""):
            h.update(b)
    return h.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, data):
    tmp = path.with_name(path.name + ".partial")
    tmp.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def write_csv(path, rows, fields=None):
    if fields is None:
        require(len(rows) > 0, f"No rows for {path.name}.")
        fields = list(rows[0])
    tmp = path.with_name(path.name + ".partial")
    with tmp.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    os.replace(tmp, path)


def read_csv(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def zip_csv(z, name):
    raw = z.read(name)
    if name.endswith(".gz"):
        raw = gzip.decompress(raw)
    return list(csv.DictReader(io.StringIO(raw.decode("utf-8-sig"), newline="")))


def zip_json(z, name):
    return json.loads(z.read(name).decode("utf-8-sig"))


def load_inputs(root, np, scipy):
    ref = root / "02_Data/01_Reference_Data/MC"
    nb01 = root / "02_Data/02_Analysis_Data/UMP_NB01_Local"
    base = root / "02_Data/02_Analysis_Data/UMP_NB02_Local"
    emb_dir = base / f"embeddings_p{P}"
    emb_marker = emb_dir / "UMP_NB02_Embeddings_Complete.json"
    nb25, nb26 = ref / NB25_NAME, ref / NB26_NAME
    order_path = nb01 / "UMP_NB01_Strain_Order.csv"
    for f in (nb25, nb26, order_path, emb_marker):
        require(f.is_file(), f"Required input not found: {f}")

    print("Verifying frozen MC inputs and UMP embeddings...", flush=True)
    em = read_json(emb_marker)
    eb = em["binding"]
    require(em["status"] == "complete" and em["observed_MIC_read"] is False,
            "Embedding release is not complete or phenotype-independent.")
    require(eb["strains"] == N and eb["genomic_dimension"] == P
            and eb["rho"] == RHO and eb["lambda_grid"] == list(LAMBDAS),
            "Embedding release settings differ from NB02 settings.")
    sb = eb["spectral_binding"]
    require(sha256(nb25) == sb["mc_nb25_sha256"],
            "Original NB25 archive checksum differs from spectral input.")
    order_sha = sha256(order_path)
    require(order_sha == sb["nb01_strain_order_sha256"], "NB01 strain order changed.")
    order = read_csv(order_path)
    require(len(order) == N
            and [int(r["model_c_row_index"]) for r in order] == list(range(N)),
            "Wrong NB01 strain order.")
    biosamples = [r["biosample"] for r in order]
    require(len(set(biosamples)) == N, "Duplicate BioSample in strain order.")
    bio_to_row = {b: i for i, b in enumerate(biosamples)}

    embeddings = {}
    emb_hashes = {}
    recs = {r["lambda"]: r for r in em["embeddings"]}
    require(len(em["embeddings"]) == len(LAMBDAS) and set(recs) == set(LAMBDAS),
            "Missing/duplicate embedding records.")
    for lam in LAMBDAS:
        r = recs[lam]
        require(r["binding"] == eb, f"lambda={lam}: embedding binding mismatch.")
        path = emb_dir / r["output"]
        require(path.is_file() and sha256(path) == r["output_sha256"],
                f"lambda={lam}: embedding checksum mismatch.")
        with np.load(path, allow_pickle=False) as z:
            w = np.ascontiguousarray(z["W"], dtype=np.float64)
            weights = z["component_weights"]
        require(w.shape == (N, P) and np.isfinite(w).all(), f"Invalid W for lambda={lam}.")
        np.testing.assert_allclose(
            weights, [(1-lam)*(1-RHO), (1-lam)*RHO, lam], rtol=0, atol=1e-12)
        embeddings[lam] = w
        emb_hashes[str(lam)] = r["output_sha256"]

    nb26_sha = sha256(nb26)
    with zipfile.ZipFile(nb26) as z:
        config = zip_json(z, "26_final_model_c_configuration.json")
        require(config["model_c_pathogens"] == N and config["observed_interactions"] == N_OBS
                and config["antibiotic_coordinates"] == NA
                and config["selected_rho"] == RHO and config["outer_validation_folds"] == len(OUTER)
                and config["selected_pathogen_dimension"] == BASE_P
                and config["candidate_ridge_alphas"] == list(ALPHAS),
                "Original MC configuration differs from planned fixed settings.")
        interactions = zip_csv(z, "26_model_c_aligned_interactions.csv.gz")
        fold_rows = zip_csv(z, "26_biosample_outer_fold_assignments.csv")
        pred_rows = zip_csv(z, "26_nested_pathogen_out_predictions.csv.gz")
        fold_results = zip_csv(z, "26_nested_outer_fold_results.csv")
        ab_idx = zip_csv(z, "26_final_model_c_antibiotic_embedding_index.csv")
        with np.load(io.BytesIO(z.read("26_final_model_c_embeddings.npz")),
                     allow_pickle=False) as f:
            a = np.ascontiguousarray(f["antibiotic_embedding"], dtype=np.float64)
    require(a.shape == (NA, NA) and np.isfinite(a).all(), "Invalid MC antibiotic embedding.")

    require(len(fold_rows) == N and len({r["biosample"] for r in fold_rows}) == N,
            "Wrong original outer fold assignments.")
    require({r["biosample"] for r in fold_rows} == set(biosamples),
            "Outer fold assignments do not cover the original strain cohort.")
    fold_by_bio = {r["biosample"]: int(r["outer_fold"]) for r in fold_rows}
    strain_fold = np.array([fold_by_bio[b] for b in biosamples], dtype=np.int64)
    require(set(strain_fold.tolist()) == set(OUTER), "Wrong original outer fold labels.")

    require(len(interactions) == N_OBS, "Wrong number of observed MICs.")
    i = np.array([int(r["model_c_pathogen_row"]) for r in interactions], dtype=np.int64)
    j = np.array([int(r["antibiotic_coordinate_row"]) for r in interactions], dtype=np.int64)
    y = np.array([float(r["log2_mic"]) for r in interactions], dtype=np.float64)
    require(np.all((i >= 0) & (i < N)) and np.all((j >= 0) & (j < NA))
            and np.isfinite(y).all(), "Invalid MIC interaction indices or values.")
    require(all(bio_to_row[r["biosample"]] == int(row) for r, row in zip(interactions, i)),
            "MIC strain alignment differs from original order.")
    require(len(set(i.tolist())) == N and len(set(j.tolist())) == NA,
            "MIC data do not cover all original strains and antibiotics.")

    antibiotic_names = [None] * NA
    for r, col in zip(interactions, j):
        if antibiotic_names[col] is None:
            antibiotic_names[col] = r["antibiotic"]
        require(antibiotic_names[col] == r["antibiotic"],
                "Inconsistent antibiotic coordinate alignment.")
    require(len(set(antibiotic_names)) == NA, "Duplicate antibiotic coordinate labels.")
    require(len(ab_idx) == NA and all("antibiotic" in r for r in ab_idx),
            "Unexpected original antibiotic embedding index schema.")
    # Prefer an explicit index when available; otherwise require the archived
    # index's documented row order to agree with the aligned interactions.
    if all("antibiotic_coordinate_row" in r for r in ab_idx):
        require(all(antibiotic_names[int(r["antibiotic_coordinate_row"])] == r["antibiotic"]
                    for r in ab_idx), "Antibiotic embedding index does not align.")
    else:
        require([r["antibiotic"] for r in ab_idx] == antibiotic_names,
                "Antibiotic embedding index does not align in row order.")
    outer = strain_fold[i]
    mc = np.full(N_OBS, np.nan, dtype=np.float64)
    for r in pred_rows:
        if r["model"] != "Model C":
            continue
        k = int(r["interaction_row"])
        require(0 <= k < N_OBS and not np.isfinite(mc[k]),
                "Missing or duplicate frozen MC prediction index.")
        require(r["biosample"] == interactions[k]["biosample"]
                and r["antibiotic"] == interactions[k]["antibiotic"]
                and int(r["model_c_pathogen_row"]) == int(i[k])
                and int(r["antibiotic_coordinate_row"]) == int(j[k])
                and int(r["outer_fold"]) == int(outer[k])
                and abs(float(r["observed_log2_mic"]) - y[k]) <= 1e-9,
                f"Frozen MC prediction does not match observed interaction {k}.")
        mc[k] = float(r["predicted_log2_mic"])
    require(np.isfinite(mc).all(), "Incomplete frozen MC held-out predictions.")
    original_folds = {int(r["outer_fold"]): r for r in fold_results}
    require(set(original_folds) == set(OUTER) and len(fold_results) == len(OUTER),
            "Missing original MC fold results.")
    for o in OUTER:
        mask = outer == o
        r = original_folds[o]
        require(int(mask.sum()) == int(r["evaluation_interactions"])
                and int((strain_fold == o).sum()) == int(r["evaluation_biosamples"])
                and int(r["biosample_overlap"]) == 0, f"Original MC outer fold {o} mismatch.")
        require(abs(rmse(y[mask], mc[mask], np) - float(r["model_c_rmse"])) <= 1e-5,
                f"Frozen MC fold {o} RMSE differs from its original summary.")
    print(f"Verified {N:,} strains, {NA} antibiotics, {N_OBS:,} MIC observations "
          f"and {len(OUTER)} original outer folds.", flush=True)

    binding = {
        "schema": SCHEMA,
        "mc_nb26_sha256": nb26_sha,
        "nb01_strain_order_sha256": order_sha,
        "embedding_binding": eb,
        "embedding_files": emb_hashes,
        "strains": N,
        "observations": N_OBS,
        "antibiotics": NA,
        "p": P,
        "rho": RHO,
        "lambda_grid": list(LAMBDAS),
        "alpha_grid": list(ALPHAS),
        "outer_folds": list(OUTER),
        "inner_folds": list(INNER),
        "inner_seed": SEED,
        "selection": "minimum mean inner-fold RMSE; ties: smaller lambda, then larger alpha",
        "solver": "matrix-free scipy LSQR, unpenalised training intercept",
        "lsqr_atol_btol": TOL,
        "lsqr_iteration_limit": ITER_LIMIT,
        "bootstrap_replicates": N_BOOT,
        "minimum_meaningful_RMSE_gain": MIN_RMSE_GAIN,
        "numpy_version": np.__version__,
        "scipy_version": scipy.__version__,
        "threads": THREADS,
    }
    return {
        "base": base, "binding": binding, "embeddings": embeddings,
        "a": a, "i": i, "j": j, "y": y, "mc": mc, "outer": outer,
        "strain_fold": strain_fold, "biosamples": biosamples,
        "antibiotic_names": antibiotic_names,
    }


def rmse(y, pred, np):
    return float(np.sqrt(np.mean((y - pred)**2)))


class RidgeDesign:
    """Centred implicit outer-product design, without materialising X."""
    def __init__(self, w, a, i, j, np, LinearOperator):
        self.np = np
        rows, self.i = np.unique(i, return_inverse=True)
        self.w = np.ascontiguousarray(w[rows], dtype=np.float64)
        self.a = a
        self.j = j
        self.p = w.shape[1]
        self.q = a.shape[1]
        self.na = a.shape[0]
        self.n = len(i)
        self.flat = self.i * self.na + j
        self.op = LinearOperator((self.n, self.p*self.q), matvec=self.matvec,
                                 rmatvec=self.rmatvec, dtype=np.float64)

    def raw(self, beta):
        b = self.np.asarray(beta).reshape(self.p, self.q)
        grid = (self.w @ b) @ self.a.T
        return grid[self.i, self.j]

    def matvec(self, beta):
        z = self.raw(beta)
        return z - z.mean()

    def rmatvec(self, residual):
        np = self.np
        u = np.asarray(residual).reshape(-1)
        u = u - u.mean()
        grid = np.bincount(self.flat, weights=u,
                           minlength=len(self.w)*self.na).reshape(len(self.w), self.na)
        return ((self.w.T @ grid) @ self.a).ravel()


def fit_ridge(w, a, i, j, y, alpha, np, LinearOperator, lsqr):
    started = time.monotonic()
    design = RidgeDesign(w, a, i, j, np, LinearOperator)
    yc = y - y.mean()
    result = lsqr(design.op, yc, damp=np.sqrt(alpha),
                  atol=TOL, btol=TOL, iter_lim=ITER_LIMIT, conlim=1e8)
    beta, stop, iterations = result[:3]
    require(stop in (0, 1, 2, 4, 5), f"LSQR did not converge (stop={stop}, iterations={iterations}).")
    require(np.isfinite(beta).all(), "Nonfinite ridge coefficients.")
    gradient = design.rmatvec(design.matvec(beta) - yc) + alpha * beta
    normalized_gradient = float(np.linalg.norm(gradient) /
                               max(1.0, np.linalg.norm(design.rmatvec(yc))))
    require(normalized_gradient <= 5e-5,
            f"Ridge normal-equation residual too large: {normalized_gradient:.3g}")
    intercept = float(y.mean() - design.raw(beta).mean())
    return beta.reshape(w.shape[1], a.shape[1]), intercept, {
        "iterations": int(iterations), "lsqr_stop": int(stop),
        "normalized_gradient": normalized_gradient,
        "elapsed_seconds": time.monotonic() - started,
    }


def predict(w, a, i, j, beta, intercept, np):
    grid = (w @ beta) @ a.T
    pred = grid[i, j] + intercept
    require(np.isfinite(pred).all(), "Nonfinite predicted MIC.")
    return pred


def inner_assignments(strain_fold, np):
    maps = {}
    rows = []
    for o in OUTER:
        train = np.flatnonzero(strain_fold != o)
        shuffled = np.random.default_rng(SEED + o).permutation(train)
        m = np.full(N, -1, dtype=np.int64)
        for k, ids in zip(INNER, np.array_split(shuffled, len(INNER))):
            require(len(ids) > 0, "Empty inner fold.")
            m[ids] = k
        require(np.all(m[strain_fold == o] == -1), "Outer evaluation strain in inner folds.")
        require(np.all(np.isin(m[train], INNER)), "Incomplete inner fold assignments.")
        maps[o] = m
        for r in train:
            rows.append({"outer_fold": o, "model_c_pathogen_row": int(r),
                         "inner_fold": int(m[r])})
    return maps, rows


def fit_key(lam, alpha, inner):
    return f"{lam:.1f}/{alpha:g}/{inner}"


def inner_results(d, o, m, folder, np, LinearOperator, lsqr, pilot):
    path = folder / "UMP_NB02_Inner_Results.json"
    if path.exists():
        state = read_json(path)
        require(state["binding"] == d["binding"] and state["outer_fold"] == o,
                f"Stale inner-validation checkpoint for outer fold {o}.")
    else:
        state = {"binding": d["binding"], "outer_fold": o, "fits": {}}
    fit = state["fits"]
    allowed = {fit_key(lam, a, k) for lam in LAMBDAS for a in ALPHAS for k in INNER}
    require(set(fit).issubset(allowed), "Unexpected checkpoint fit key.")
    obs_inner = m[d["i"]]
    for lam in LAMBDAS:
        w = d["embeddings"][lam]
        for alpha in ALPHAS:
            for k in INNER:
                key = fit_key(lam, alpha, k)
                tr = (obs_inner > 0) & (obs_inner != k)
                va = obs_inner == k
                require(tr.any() and va.any()
                        and not np.any((tr | va) & (d["outer"] == o)),
                        "Outer evaluation observation entered inner validation.")
                if key in fit:
                    r = fit[key]
                    require(r["outer_fold"] == o and r["lambda"] == lam and r["alpha"] == alpha
                            and r["inner_fold"] == k and r["n_train"] == int(tr.sum())
                            and r["n_validation"] == int(va.sum())
                            and np.isfinite(r["validation_rmse"]) and r["validation_rmse"] >= 0,
                            f"Invalid saved inner fit {key}.")
                else:
                    beta, intercept, stats = fit_ridge(
                        w, d["a"], d["i"][tr], d["j"][tr], d["y"][tr],
                        alpha, np, LinearOperator, lsqr)
                    pred = predict(w, d["a"], d["i"][va], d["j"][va], beta, intercept, np)
                    r = {
                        "outer_fold": o, "lambda": lam, "alpha": alpha, "inner_fold": k,
                        "n_train": int(tr.sum()), "n_validation": int(va.sum()),
                        "validation_rmse": rmse(d["y"][va], pred, np), **stats,
                    }
                    fit[key] = r
                    write_json(path, state)
                # Do not display partial validation scores while the grid is running.
                print(f"Outer {o} | lambda={lam:.1f} | alpha={alpha:g} | inner {k}: "
                      f"{r['iterations']} iterations, {r['elapsed_seconds']:.1f} s "
                      f"({len(fit)}/{len(allowed)} fits saved)", flush=True)
                if pilot:
                    print("PILOT COMPLETE: one of the planned inner fits is saved; "
                          "no outer evaluation was performed.", flush=True)
                    return None
    require(set(fit) == allowed, "Inner validation is incomplete.")
    return list(fit.values())


def select_settings(results, np):
    table = []
    for lam in LAMBDAS:
        for alpha in ALPHAS:
            subset = [r for r in results if r["lambda"] == lam and r["alpha"] == alpha]
            require(len(subset) == len(INNER), "Incomplete inner-validation candidate.")
            table.append({"lambda": lam, "alpha": alpha,
                          "mean_inner_rmse": float(np.mean([r["validation_rmse"] for r in subset]))})
    # Exact numerical ties favour smaller lambda and then stronger regularisation.
    key = lambda r: (r["mean_inner_rmse"], r["lambda"], -r["alpha"])
    return min(table, key=key), min((r for r in table if r["lambda"] == 0), key=key), table


def complete_outer(d, o, results, folder, np, LinearOperator, lsqr):
    selected, control, table = select_settings(results, np)
    tr = d["outer"] != o
    va = d["outer"] == o
    require(not np.intersect1d(d["i"][tr], d["i"][va]).size, "Outer strain leakage.")
    cache = {}
    stats = {}
    for name, setting in (("UMP", selected), ("zero_unitig", control)):
        lam, alpha = setting["lambda"], setting["alpha"]
        key = (lam, alpha)
        if key not in cache:
            beta, intercept, fit_stats = fit_ridge(
                d["embeddings"][lam], d["a"], d["i"][tr], d["j"][tr], d["y"][tr],
                alpha, np, LinearOperator, lsqr)
            pred = predict(d["embeddings"][lam], d["a"], d["i"][va], d["j"][va],
                           beta, intercept, np)
            cache[key] = (pred, fit_stats)
        stats[name] = cache[key][1]
        print(f"Outer {o}: selected {name} model fitted on outer training set.", flush=True)
    pu = cache[(selected["lambda"], selected["alpha"])][0]
    pz = cache[(0.0, control["alpha"])][0]
    rows = []
    for k, pred_u, pred_z in zip(np.flatnonzero(va), pu, pz):
        rows.append({
            "interaction_row": int(k), "biosample": d["biosamples"][d["i"][k]],
            "antibiotic": d["antibiotic_names"][d["j"][k]], "outer_fold": o,
            "model_c_pathogen_row": int(d["i"][k]), "antibiotic_coordinate_row": int(d["j"][k]),
            "observed_log2_mic": float(d["y"][k]),
            "predicted_log2_mic_MC": float(d["mc"][k]),
            "predicted_log2_mic_zero_unitig": float(pred_z),
            "predicted_log2_mic_UMP": float(pred_u),
            "selected_lambda": selected["lambda"], "selected_alpha": selected["alpha"],
            "zero_unitig_alpha": control["alpha"],
        })
    pred_path = folder / "UMP_NB02_Outer_Predictions.csv"
    write_csv(pred_path, rows, PRED_FIELDS)
    meta = {
        "binding": d["binding"], "outer_fold": o, "selected_UMP": selected,
        "selected_zero_unitig": control, "candidate_summary": table,
        "outer_fit_statistics": stats, "n_evaluation": int(va.sum()),
        "inner_results_sha256": sha256(folder / "UMP_NB02_Inner_Results.json"),
        "predictions_sha256": sha256(pred_path),
    }
    write_json(folder / "UMP_NB02_Outer_Complete.json", meta)
    print(f"OUTER FOLD {o} COMPLETE.", flush=True)
    return meta


def check_outer(d, o, folder):
    r = read_json(folder / "UMP_NB02_Outer_Complete.json")
    require(r["binding"] == d["binding"] and r["outer_fold"] == o,
            f"Stale outer fold checkpoint: {o}.")
    for file, key in (("UMP_NB02_Inner_Results.json", "inner_results_sha256"),
                      ("UMP_NB02_Outer_Predictions.csv", "predictions_sha256")):
        path = folder / file
        require(path.is_file() and sha256(path) == r[key], f"Outer {o} checkpoint checksum mismatch.")
    print(f"OUTER FOLD {o}: verified completed checkpoint.", flush=True)
    return r


def metrics(y, p, np):
    e = y-p
    mse = float(np.mean(e**2))
    return {"MSE": mse, "RMSE": mse**0.5, "MAE": float(np.mean(np.abs(e)))}


def paired_bootstrap(y, preds, i, np):
    # Resample strains, preserving the paired observations and all antibiotics.
    counts = np.bincount(i, minlength=N)
    require(np.all(counts > 0), "A strain is missing from the paired bootstrap.")
    sums = {name: np.bincount(i, weights=(y-p)**2, minlength=N)
            for name, p in preds.items()}
    comparisons = (("UMP", "MC"), ("UMP", "zero_unitig"), ("zero_unitig", "MC"))
    mse_gain = np.zeros((N_BOOT, len(comparisons)))
    rmse_gain = np.zeros_like(mse_gain)
    rng = np.random.default_rng(SEED + 100)
    for t in range(N_BOOT):
        sample = rng.integers(0, N, size=N)
        total = counts[sample].sum()
        b = {name: s[sample].sum()/total for name, s in sums.items()}
        for q, (new, ref) in enumerate(comparisons):
            mse_gain[t, q] = b[ref]-b[new]
            rmse_gain[t, q] = np.sqrt(b[ref])-np.sqrt(b[new])
    records = []
    for q, (new, ref) in enumerate(comparisons):
        mn, mr = metrics(y, preds[new], np), metrics(y, preds[ref], np)
        records.append({
            "model": new, "reference": ref, "bootstrap_strains": N,
            "bootstrap_replicates": N_BOOT,
            "MSE_gain": mr["MSE"]-mn["MSE"],
            "MSE_gain_CI_lower": float(np.quantile(mse_gain[:, q], 0.025)),
            "MSE_gain_CI_upper": float(np.quantile(mse_gain[:, q], 0.975)),
            "RMSE_gain": mr["RMSE"]-mn["RMSE"],
            "RMSE_gain_CI_lower": float(np.quantile(rmse_gain[:, q], 0.025)),
            "RMSE_gain_CI_upper": float(np.quantile(rmse_gain[:, q], 0.975)),
            "minimum_meaningful_RMSE_gain": MIN_RMSE_GAIN,
        })
    return records


def finalise(d, work, reports, np):
    rows = []
    selections = []
    candidate_rows = []
    for r in reports:
        o = r["outer_fold"]
        folder = work / f"outer_{o:02d}"
        rows.extend(read_csv(folder / "UMP_NB02_Outer_Predictions.csv"))
        u, c = r["selected_UMP"], r["selected_zero_unitig"]
        selections.append({"outer_fold": o, "selected_lambda": u["lambda"],
                           "selected_alpha": u["alpha"], "UMP_mean_inner_RMSE": u["mean_inner_rmse"],
                           "zero_unitig_alpha": c["alpha"],
                           "zero_unitig_mean_inner_RMSE": c["mean_inner_rmse"],
                           "evaluation_interactions": r["n_evaluation"]})
        candidate_rows.extend({"outer_fold": o, **s} for s in r["candidate_summary"])
    rows.sort(key=lambda r: int(r["interaction_row"]))
    require(len(rows) == N_OBS and [int(r["interaction_row"]) for r in rows] == list(range(N_OBS)),
            "Incomplete or duplicated outer predictions.")
    y = np.array([float(r["observed_log2_mic"]) for r in rows])
    require(np.array_equal(y, d["y"]), "Final held-out outcomes differ from source MIC observations.")
    require(all(int(r["model_c_pathogen_row"]) == int(d["i"][k])
                and int(r["antibiotic_coordinate_row"]) == int(d["j"][k])
                and int(r["outer_fold"]) == int(d["outer"][k])
                and r["biosample"] == d["biosamples"][d["i"][k]]
                and r["antibiotic"] == d["antibiotic_names"][d["j"][k]]
                for k, r in enumerate(rows)), "Final held-out identities do not match MC.")
    preds = {name: np.array([float(r["predicted_log2_mic_"+name]) for r in rows])
             for name in ("MC", "zero_unitig", "UMP")}
    require(np.array_equal(preds["MC"], d["mc"]) and all(np.isfinite(p).all() for p in preds.values()),
            "Final frozen MC prediction mismatch or nonfinite values.")
    pooled = [{"model": name, "observations": N_OBS, **metrics(y, pred, np)}
              for name, pred in preds.items()]
    by_ab = []
    for j, name in enumerate(d["antibiotic_names"]):
        mask = d["j"] == j
        for model, pred in preds.items():
            by_ab.append({"antibiotic": name, "model": model,
                          "observations": int(mask.sum()), **metrics(y[mask], pred[mask], np)})
    boot = paired_bootstrap(y, preds, d["i"], np)
    outputs = {
        "UMP_NB02_Heldout_Predictions.csv": (rows, PRED_FIELDS),
        "UMP_NB02_Outer_Selections.csv": (selections, None),
        "UMP_NB02_Inner_Candidate_Summary.csv": (candidate_rows, None),
        "UMP_NB02_Pooled_Performance.csv": (pooled, None),
        "UMP_NB02_Antibiotic_Performance.csv": (by_ab, None),
        "UMP_NB02_Paired_Bootstrap.csv": (boot, None),
    }
    for name, (data, fields) in outputs.items():
        write_csv(work / name, data, fields)
    release_files = list(outputs) + ["UMP_NB02_Inner_Fold_Assignments.csv",
                                     "UMP_NB02_Prediction_Configuration.json"]
    for o in OUTER:
        for name in ("UMP_NB02_Inner_Results.json", "UMP_NB02_Outer_Predictions.csv",
                     "UMP_NB02_Outer_Complete.json"):
            release_files.append(f"outer_{o:02d}/{name}")
    release = {
        "binding": d["binding"], "status": "complete",
        "outputs": {name: sha256(work / name) for name in release_files},
        "pooled_performance": pooled, "paired_bootstrap": boot,
    }
    write_json(work / "UMP_NB02_MIC_Prediction_Complete.json", release)
    print_summary(release, work)


def print_summary(r, work):
    print("\nPooled held-out performance:", flush=True)
    for m in r["pooled_performance"]:
        print(f"{m['model']}: RMSE={m['RMSE']:.6f}, MSE={m['MSE']:.6f}, MAE={m['MAE']:.6f}", flush=True)
    print("\nPaired strain-bootstrap RMSE gain (positive = improvement):", flush=True)
    for b in r["paired_bootstrap"]:
        print(f"{b['model']} vs {b['reference']}: {b['RMSE_gain']:.6f} "
              f"(95% CI {b['RMSE_gain_CI_lower']:.6f}, {b['RMSE_gain_CI_upper']:.6f})", flush=True)
    print("\nMIC PREDICTION COMPLETE:", work / "UMP_NB02_MIC_Prediction_Complete.json", flush=True)


def self_test(np, LinearOperator, lsqr):
    rng = np.random.default_rng(2026)
    w = rng.normal(size=(14, 5))
    a = rng.normal(size=(4, 4))
    i = rng.integers(0, len(w), size=65)
    j = rng.integers(0, len(a), size=65)
    y = rng.normal(size=len(i))
    # Repeated interaction pairs are intentionally included in this test.
    x = (w[i, :, None] * a[j, None, :]).reshape(len(i), -1)
    xc = x - x.mean(axis=0)
    design = RidgeDesign(w, a, i, j, np, LinearOperator)
    b = rng.normal(size=x.shape[1])
    u = rng.normal(size=len(i))
    np.testing.assert_allclose(design.matvec(b), xc @ b, atol=1e-12, rtol=1e-12)
    np.testing.assert_allclose(design.rmatvec(u), xc.T @ u, atol=1e-12, rtol=1e-12)
    for alpha in (1.0, 10.0, 100.0, 1000.0):
        beta, intercept, stats = fit_ridge(w, a, i, j, y, alpha, np, LinearOperator, lsqr)
        expected = np.linalg.solve(xc.T @ xc + alpha*np.eye(x.shape[1]),
                                   xc.T @ (y-y.mean()))
        expected_b0 = y.mean() - x.mean(axis=0) @ expected
        np.testing.assert_allclose(beta.ravel(), expected, rtol=1e-4, atol=5e-7)
        np.testing.assert_allclose(intercept, expected_b0, rtol=1e-4, atol=5e-7)
        np.testing.assert_allclose(predict(w, a, i, j, beta, intercept, np),
                                   x@expected + expected_b0, rtol=1e-4, atol=2e-6)
    print("SELF-TEST PASSED: implicit ridge regression agrees with the explicit design.")
    print("Training intercept and repeated interaction pairs verified.")



def reference_folds(d):
    base = d["base"]
    p256 = base / f"predictions_p{BASE_P}"
    config_path = p256 / "UMP_NB02_Prediction_Configuration.json"
    folds_path = p256 / "UMP_NB02_Inner_Fold_Assignments.csv"
    final_path = p256 / "UMP_NB02_MIC_Prediction_Complete.json"
    for p in (config_path, folds_path, final_path):
        require(p.is_file(), f"Frozen p={BASE_P} reference missing: {p}")
    config = read_json(config_path)
    final = read_json(final_path)
    require(final["status"] == "complete" and final["binding"] == config,
            "Frozen reference prediction release is incomplete.")
    for path in (config_path, folds_path):
        require(sha256(path) == final["outputs"][path.name],
                f"Frozen p={BASE_P} reference checksum differs: {path.name}")
    keys = (
        "mc_nb26_sha256", "nb01_strain_order_sha256", "strains", "observations",
        "antibiotics", "rho", "lambda_grid", "alpha_grid", "outer_folds", "inner_folds",
        "inner_seed", "selection", "solver", "lsqr_atol_btol", "lsqr_iteration_limit",
        "bootstrap_replicates", "minimum_meaningful_RMSE_gain",
        "numpy_version", "scipy_version", "threads",
    )
    require(config["p"] == BASE_P and all(config[k] == d["binding"][k] for k in keys),
            "Dimension comparison settings differ from the frozen p=256 analysis.")
    require(config["embedding_binding"]["spectral_binding"] ==
            d["binding"]["embedding_binding"]["spectral_binding"],
            "Dimension embeddings do not derive from the same spectral release.")
    rank_path = base / "UMP_NB02_Dimension_Embeddings_Complete.json"
    require(rank_path.is_file(), "Completed dimension embedding release not found.")
    rank = read_json(rank_path)
    require(rank["status"] == "complete" and rank["observed_MIC_read"] is False
            and rank["frozen_p256_unchanged"] is True and P in rank["eligible_dimensions"],
            f"p={P} is not eligible in the completed dimension embedding release.")
    expected_binding = dict(rank["binding"])
    expected_binding["genomic_dimension"] = P
    require(expected_binding == d["binding"]["embedding_binding"],
            "Dimension embedding binding differs from its completion marker.")
    d["binding"]["reference_p256_configuration_sha256"] = sha256(config_path)
    d["binding"]["reference_p256_inner_assignments_sha256"] = sha256(folds_path)
    d["binding"]["reference_p256_complete_sha256"] = sha256(final_path)
    d["binding"]["dimension_embedding_release_sha256"] = sha256(rank_path)
    return read_csv(folds_path)

def main():
    global P
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parent.parent)
    parser.add_argument("--dimension", type=int, choices=DIMENSIONS,
                        help="Genomic dimension to evaluate (one of the planned dimensions).")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--self-test", action="store_true")
    mode.add_argument("--pilot", action="store_true",
                      help="Fit and save only the first planned inner-validation fit.")
    args = parser.parse_args()
    np, scipy, LinearOperator, lsqr = modules()
    if args.self_test:
        self_test(np, LinearOperator, lsqr)
        return
    require(args.dimension is not None, "Specify --dimension 64, 128, 512 or 1024.")
    P = args.dimension
    root = args.root.expanduser().resolve()
    require(root.is_dir(), f"Project root not found: {root}")
    if (sys.platform == "darwin" and len(root.parts) >= 3 and root.parts[1] == "Volumes"):
        require(Path(*root.parts[:3]).is_mount(), "External drive is not mounted.")

    d = load_inputs(root, np, scipy)
    frozen_folds = reference_folds(d)
    work = d["base"] / f"predictions_p{P}"
    work.mkdir(parents=True, exist_ok=True)
    print("Output directory:", work, flush=True)
    with (work / ".UMP_NB02_MIC_Prediction.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError("Another NB02 MIC prediction process is running.")
        config = work / "UMP_NB02_Prediction_Configuration.json"
        if config.exists():
            require(read_json(config) == d["binding"], "Prediction configuration changed; do not mix runs.")
        else:
            write_json(config, d["binding"])
        final = work / "UMP_NB02_MIC_Prediction_Complete.json"
        if final.exists():
            r = read_json(final)
            require(r["binding"] == d["binding"] and r["status"] == "complete",
                    "Completed prediction analysis has a different binding.")
            for name, digest in r["outputs"].items():
                require((work/name).is_file() and sha256(work/name) == digest,
                        f"Completed output checksum mismatch: {name}")
            print("Verified completed prediction analysis; reusing outputs.", flush=True)
            print_summary(r, work)
            return
        arrays, rows = inner_assignments(d["strain_fold"], np)
        for row in rows:
            row["biosample"] = d["biosamples"][row["model_c_pathogen_row"]]
        require([{k: str(v) for k,v in row.items()} for row in rows] == frozen_folds,
                "Inner fold assignments differ from the frozen p=256 analysis.")
        print("INNER FOLD ASSIGNMENTS VERIFIED AGAINST FROZEN p=256.", flush=True)
        write_csv(work / "UMP_NB02_Inner_Fold_Assignments.csv", rows)
        reports = []
        for o in OUTER:
            folder = work / f"outer_{o:02d}"
            folder.mkdir(exist_ok=True)
            if (folder / "UMP_NB02_Outer_Complete.json").exists():
                reports.append(check_outer(d, o, folder))
                if args.pilot:
                    print("PILOT COMPLETE: first outer fold already completed.", flush=True)
                    return
                continue
            results = inner_results(d, o, arrays[o], folder, np, LinearOperator, lsqr, args.pilot)
            if args.pilot:
                return
            reports.append(complete_outer(d, o, results, folder, np, LinearOperator, lsqr))
        require(len(reports) == len(OUTER), "Missing completed outer folds.")
        finalise(d, work, reports, np)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nInterrupted. Completed inner fits and outer folds are retained.", file=sys.stderr)
        sys.exit(130)
    except Exception as exc:
        print(f"\nSTOP: {exc}", file=sys.stderr)
        sys.exit(1)
