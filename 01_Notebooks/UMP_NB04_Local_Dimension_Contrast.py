#!/usr/bin/env python3
"""UMP NB04 — paired isolate-bootstrap comparison of unitig contribution.

Compare Delta(1024) - Delta(64), where Delta(p) is the RMSE reduction
relative to the zero-unitig control at the same p. Only the frozen NB02
held-out predictions are read; no model fitting or selection is performed.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import sys

N_ISOLATES = 9058
N_OBS = 50460
N_ANTIBIOTICS = 26
DIMENSIONS = (64, 128, 256, 512, 1024)
LOW_P, HIGH_P = 64, 1024
N_BOOT = 2000
SEED = 2126
FILES = ("UMP_NB02_Heldout_Predictions.csv", "UMP_NB02_MIC_Prediction_Complete.json")
IDENTITY = ("biosample", "antibiotic", "outer_fold", "model_c_pathogen_row",
            "antibiotic_coordinate_row")
MODELS = ("MC", "zero_unitig", "UMP")


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def read_json(path):
    require(path.is_file(), f"File not found: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def verified_file(path, expected):
    require(path.is_file(), f"File not found: {path}")
    digest = sha256(path)
    require(digest == expected, f"Frozen input checksum differs: {path}")
    return digest


def write_csv(path, rows):
    require(bool(rows), f"No output rows: {path}")
    tmp = path.with_name(path.name + ".partial")
    with tmp.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    os.replace(tmp, path)


def write_json(path, record):
    tmp = path.with_name(path.name + ".partial")
    tmp.write_text(json.dumps(record, indent=2, sort_keys=True, allow_nan=False) + "\n",
                   encoding="utf-8")
    os.replace(tmp, path)


def load_endpoint(base, p, selection, np):
    folder = base / f"predictions_p{p}"
    pred_path, release_path = (folder / x for x in FILES)
    release_hash = verified_file(
        release_path, selection["binding"]["prediction_releases_sha256"][str(p)])
    release = read_json(release_path)
    binding = release["binding"]
    require(release["status"] == "complete" and binding["p"] == p and
            binding["strains"] == N_ISOLATES and binding["observations"] == N_OBS and
            binding["antibiotics"] == N_ANTIBIOTICS and binding["bootstrap_replicates"] == N_BOOT,
            f"p={p}: incompatible frozen prediction release.")
    pred_hash = verified_file(pred_path, release["outputs"][FILES[0]])

    with pred_path.open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    rows.sort(key=lambda r: int(r["interaction_row"]))
    require(len(rows) == N_OBS and [int(r["interaction_row"]) for r in rows] == list(range(N_OBS)),
            f"p={p}: missing or duplicated interaction rows.")
    identity = [(r["biosample"], r["antibiotic"], int(r["outer_fold"]),
                 int(r["model_c_pathogen_row"]), int(r["antibiotic_coordinate_row"])) for r in rows]
    y = np.array([float(r["observed_log2_mic"]) for r in rows], dtype=np.float64)
    preds = {model: np.array([float(r[f"predicted_log2_mic_{model}"]) for r in rows],
                             dtype=np.float64) for model in MODELS}
    require(np.isfinite(y).all() and all(np.isfinite(a).all() for a in preds.values()),
            f"p={p}: nonfinite MIC or prediction.")
    release_metrics = {m["model"]: m["RMSE"] for m in release["pooled_performance"]}
    for model in MODELS:
        rmse = float(np.sqrt(np.mean((y - preds[model])**2)))
        require(abs(rmse - release_metrics[model]) <= 1e-10,
                f"p={p}: held-out RMSE does not reproduce the release for {model}.")

    saved = [c for c in release["paired_bootstrap"]
             if c["model"] == "UMP" and c["reference"] == "zero_unitig"]
    require(len(saved) == 1 and saved[0]["bootstrap_strains"] == N_ISOLATES and
            saved[0]["bootstrap_replicates"] == N_BOOT, f"p={p}: invalid paired bootstrap record.")
    return {"identity": identity, "y": y, "preds": preds, "release": release,
            "release_hash": release_hash, "prediction_hash": pred_hash, "bootstrap": saved[0]}


def check_identities(low, high, np):
    require(low["identity"] == high["identity"], "The endpoints do not share identical held-out rows.")
    require(np.array_equal(low["y"], high["y"]), "Observed MIC values differ across p.")
    require(np.array_equal(low["preds"]["MC"], high["preds"]["MC"]),
            "Frozen MC predictions differ across p.")
    ids = low["identity"]
    isolates = {}
    ab_names = {}
    for bio, antibiotic, fold, i, j in ids:
        require(bool(bio) and bool(antibiotic) and fold in (1, 2, 3, 4, 5),
                "Invalid BioSample, antibiotic, or outer fold.")
        require(isolates.setdefault(i, (bio, fold)) == (bio, fold),
                "An isolate index has inconsistent BioSample or outer fold.")
        require(ab_names.setdefault(j, antibiotic) == antibiotic,
                "An antibiotic coordinate has inconsistent antibiotic identity.")
    require(set(isolates) == set(range(N_ISOLATES)) and
            len({bio for bio, fold in isolates.values()}) == N_ISOLATES and
            set(fold for bio, fold in isolates.values()) == {1, 2, 3, 4, 5} and
            set(ab_names) == set(range(N_ANTIBIOTICS)) and len(set(ab_names.values())) == N_ANTIBIOTICS,
            "Incorrect isolate, antibiotic or fold coverage.")
    for k in ("mc_nb26_sha256", "nb01_strain_order_sha256", "rho", "lambda_grid",
              "alpha_grid", "outer_folds", "inner_folds", "inner_seed", "selection",
              "reference_p256_complete_sha256"):
        require(low["release"]["binding"][k] == high["release"]["binding"][k],
                f"Endpoint configuration mismatch: {k}.")
    require(low["release"]["outputs"]["UMP_NB02_Inner_Fold_Assignments.csv"] ==
            high["release"]["outputs"]["UMP_NB02_Inner_Fold_Assignments.csv"],
            "The endpoints have different inner fold assignments.")
    return np.array([row[3] for row in ids], dtype=np.int64)


def paired_bootstrap(y, i, predictions, n, n_boot, seed, np):
    """Each draw resamples n isolates jointly across all four prediction vectors."""
    require(len(predictions) == 4, "Expected zero-unitig and UMP predictions at both endpoints.")
    counts = np.bincount(i, minlength=n)
    require(len(counts) == n and np.all(counts > 0), "An isolate is missing.")
    sums = [np.bincount(i, weights=(y - pred)**2, minlength=n) for pred in predictions]
    point_rmse = np.array([np.sqrt(np.mean((y - pred)**2)) for pred in predictions])
    point = np.array([point_rmse[0]-point_rmse[1], point_rmse[2]-point_rmse[3]])
    draws = np.empty((n_boot, 2), dtype=np.float64)
    rng = np.random.default_rng(seed)
    for t in range(n_boot):
        # Same isolate multiplicities for the four prediction vectors; all their
        # MIC observations are retained. RMSE uses the sampled observation count.
        sample = rng.integers(0, n, size=n)
        total = counts[sample].sum()
        rmse = [np.sqrt(s[sample].sum()/total) for s in sums]
        draws[t] = (rmse[0]-rmse[1], rmse[2]-rmse[3])
    contrast = float(point[1] - point[0])
    contrast_draws = draws[:, 1] - draws[:, 0]
    return point, draws, contrast, contrast_draws


def summary_row(label, point, draws, np):
    lo, hi = np.quantile(draws, [0.025, 0.975])
    return {"comparison": label, "estimate": float(point), "CI95_lower": float(lo),
            "CI95_upper": float(hi)}


def self_test(np):
    # Isolate 0 has two MIC observations; isolate 1 has one; isolate 2 has three.
    i = np.array([0, 0, 1, 2, 2, 2])
    y = np.array([1., 3., 2., -1., 0., 5.])
    errors = [np.array(x) for x in ([1., 2., 3., 1., 0., 1.], [0., 1., 1., 0., 1., 1.],
                                     [2., 2., 3., 1., 1., 1.], [0., 0., 1., 0., 0., 1.])]
    preds = [y - e for e in errors]
    point, draws, contrast, contrasts = paired_bootstrap(y, i, preds, 3, 60, 2126, np)
    rng = np.random.default_rng(2126)
    direct = []
    for _ in range(60):
        sample = rng.integers(0, 3, size=3)
        rows = np.concatenate([np.flatnonzero(i == idx) for idx in sample])
        r = [np.sqrt(np.mean((y[rows]-p[rows])**2)) for p in preds]
        direct.append([r[0]-r[1], r[2]-r[3]])
    require(np.allclose(draws, direct, atol=1e-12, rtol=0),
            "Self-test: aggregated paired draws differ from direct row expansion.")
    require(np.allclose(contrasts, np.array(direct)[:,1] - np.array(direct)[:,0], atol=1e-12, rtol=0),
            "Self-test: paired contrast differs from direct calculation.")
    require(np.isclose(contrast, point[1]-point[0]), "Self-test: contrast direction is incorrect.")
    _, _, null, null_draws = paired_bootstrap(y, i, preds[:2]*2, 3, 60, 2126, np)
    require(null == 0 and np.all(null_draws == 0), "Self-test: identical endpoints do not give zero.")
    print("SELF-TEST PASSED: paired isolate bootstrap agrees with direct MIC-row resampling; identical endpoints give zero.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parent.parent)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    try:
        import numpy as np
    except ImportError as exc:
        raise RuntimeError("NumPy is required. Run: python3 -m pip install numpy") from exc
    self_test(np)
    if args.self_test:
        return

    root = args.root.expanduser().resolve()
    require(root.is_dir(), f"Project root not found: {root}")
    if (sys.platform == "darwin" and len(root.parts) >= 3 and root.parts[1] == "Volumes"):
        require(Path(*root.parts[:3]).is_mount(), "External drive is not mounted.")
    base = root / "02_Data/02_Analysis_Data/UMP_NB02_Local"
    selection_path = base / "dimension_selection/UMP_NB02_Dimension_Selection_Complete.json"
    selection = read_json(selection_path)
    b = selection["binding"]
    require(selection["status"] == "complete" and b["dimensions"] == list(DIMENSIONS)
            and b["strains"] == N_ISOLATES and b["observations"] == N_OBS
            and b["bootstrap_replicates"] == N_BOOT and b["bootstrap_seed"] == SEED,
            "NB02 dimension selection settings do not match the frozen analysis.")

    print("Verifying frozen p=64 and p=1024 prediction releases...", flush=True)
    low = load_endpoint(base, LOW_P, selection, np)
    high = load_endpoint(base, HIGH_P, selection, np)
    i = check_identities(low, high, np)
    print(f"Verified {N_ISOLATES:,} isolates, {N_OBS:,} MIC observations, {N_ANTIBIOTICS} antibiotics and 5 outer folds.")
    y = low["y"]
    preds = [d["preds"][m] for d in (low, high) for m in ("zero_unitig", "UMP")]
    point, draws, contrast, contrast_draws = paired_bootstrap(y, i, preds, N_ISOLATES, N_BOOT, SEED, np)

    report = [summary_row(f"Delta(p={p})", point[j], draws[:,j], np)
              for j, p in enumerate((LOW_P, HIGH_P))]
    # The original NB02 bootstrap used this same seed and isolate index. Verify
    # both marginal CIs before interpreting the paired contrast.
    for p, row, d in zip((LOW_P, HIGH_P), report, (low, high)):
        saved = d["bootstrap"]
        for a, bkey in (("estimate", "RMSE_gain"), ("CI95_lower", "RMSE_gain_CI_lower"),
                         ("CI95_upper", "RMSE_gain_CI_upper")):
            require(abs(row[a] - saved[bkey]) <= 1e-10,
                    f"p={p}: paired bootstrap does not reproduce NB02 ({a}).")
    print("Verified both original endpoint RMSE reductions and confidence intervals.")
    report.append(summary_row("Delta(p=1024)-Delta(p=64)", contrast, contrast_draws, np))
    work = root / "02_Data/02_Analysis_Data/UMP_NB04_Local/dimension_contrast"
    work.mkdir(parents=True, exist_ok=True)
    summary_path = work / "UMP_NB04_Dimension_Contrast.csv"
    boot_path = work / "UMP_NB04_Dimension_Contrast_Bootstrap.csv"
    complete_path = work / "UMP_NB04_Dimension_Contrast_Complete.json"
    write_csv(summary_path, report)
    write_csv(boot_path, [{"replicate": t+1, "Delta_p64": float(draws[t,0]),
                           "Delta_p1024": float(draws[t,1]), "contrast": float(contrast_draws[t])}
                          for t in range(N_BOOT)])
    result = {
        "status": "complete", "comparison": "Difference in RMSE reductions relative to the same-p zero-unitig control",
        "endpoint_dimensions": [LOW_P, HIGH_P], "isolates": N_ISOLATES, "observations": N_OBS,
        "antibiotics": N_ANTIBIOTICS, "bootstrap_replicates": N_BOOT, "bootstrap_seed": SEED,
        "bootstrap_method": "paired isolate resampling; identical resample across all four prediction vectors",
        "interval_method": "2.5th and 97.5th percentiles of paired contrast draws",
        "interpretation": "Positive contrast indicates greater RMSE reduction at p=1024 than p=64. "
                          "Retrospective endpoint contrast conditional on frozen held-out predictions; "
                          "not a test of all intermediate differences or of monotonicity, and no model refitting.",
        "input_sha256": {"dimension_selection": sha256(selection_path),
                         "p64_release": low["release_hash"], "p1024_release": high["release_hash"],
                         "p64_predictions": low["prediction_hash"], "p1024_predictions": high["prediction_hash"]},
        "results": report,
        "outputs": {summary_path.name: sha256(summary_path), boot_path.name: sha256(boot_path)}
    }
    write_json(complete_path, result)
    print("\nPaired isolate-bootstrap comparison (log2 MIC units):")
    for r in report:
        print(f"{r['comparison']}: {r['estimate']:.6f} (95% CI {r['CI95_lower']:.6f}, {r['CI95_upper']:.6f})")
    print("\nDIMENSION CONTRAST COMPLETE:", complete_path)


if __name__ == "__main__":
    try:
        main()
    except (RuntimeError, OSError, ValueError, KeyError) as exc:
        print(f"STOP: {exc}", file=sys.stderr)
        sys.exit(1)
