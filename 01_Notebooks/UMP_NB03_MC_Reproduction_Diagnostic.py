#!/usr/bin/env python3
"""Read-only diagnostic for reproducing original MC LSQR solver checkpoints.

Uses the original candidate embedding, original training rows and frozen outer
predictions; never computes comparison against outer observed MIC. No settings,
prior predictions or NB03 checkpoints are changed.
"""
from __future__ import annotations

import argparse
import importlib.util
from pathlib import Path
import sys
import time


def load_nb03():
    path = Path(__file__).resolve().with_name("UMP_NB03_Local_Inner_Predictions.py")
    if not path.is_file():
        raise RuntimeError(f"Required script missing: {path}")
    spec = importlib.util.spec_from_file_location("ump_nb03_inner", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def fit_prediction(n, m, np, Ridge, w, a, i, j, y, tr, va, alpha, tol, itmax):
    start = time.monotonic()
    design = n.mc_design(w, a, i[tr], j[tr], np)
    model = Ridge(alpha=float(alpha), fit_intercept=True, solver="lsqr",
                  tol=tol, max_iter=itmax, copy_X=False)
    model.fit(design, y[tr])
    del design
    it = int(np.asarray(model.n_iter_).ravel()[0])
    design = n.mc_design(w, a, i[va], j[va], np)
    p = np.asarray(model.predict(design), dtype=np.float64)
    del design
    m.require(np.isfinite(p).all(), "Nonfinite replay prediction.")
    return p, it, time.monotonic()-start


def diagnostic(n, m, np, Ridge, d, o):
    i, j, y, outer = (d[k] for k in ("i", "j", "y", "outer"))
    tr, va = outer != o, outer == o
    n.check_split(i, outer, o, tr, va, False, m, np)
    c = d["mc_settings"][o]
    p, alpha = int(c["selected_pathogen_dimension"]), float(c["selected_ridge_alpha"])
    w = d["mc_w"][c["selected_candidate_id"]][:, :p]
    print(f"Outer {o}: {c['selected_candidate_id']}, p={p}, alpha={alpha:g}", flush=True)
    print("Comparing only with original frozen MC predictions, not observed evaluation MIC.", flush=True)
    ref = d["mc"][va]
    records = []

    def replay(tol, lim, tag):
        pred, it, elapsed = fit_prediction(
            n, m, np, Ridge, w, d["a32"], i, j, y, tr, va, alpha, tol, lim)
        delta = pred-ref
        rms = float(np.sqrt(np.mean(delta**2)))
        maxabs = float(np.max(np.abs(delta)))
        records.append((rms, maxabs, it, tol, lim, tag))
        print(f"{tag}: iterations={it}, RMS difference={rms:.9g}, "
              f"maximum={maxabs:.9g}, {elapsed:.1f} s", flush=True)
        return it, rms, maxabs

    it, rms, maxabs = replay(n.MC_TOL, n.MC_MAX_ITER, "Original settings")
    if rms <= 1e-7 and maxabs <= 1e-6:
        print("EXACT NUMERICAL REPLAY VERIFIED at original settings.", flush=True)
        return
    # Explore a small neighbourhood of the current stopping iteration solely to
    # reconstruct an already-frozen prediction vector. Not hyperparameter tuning.
    for offset in (6, 7, 8, 9, 10, 11, 12, 13, 14, 15):
        limit = it+offset
        if not 1 <= limit <= n.MC_MAX_ITER:
            continue
        used, rms, maxabs = replay(0.0, limit, f"Fixed iteration limit={limit}")
        if rms <= 1e-7 and maxabs <= 1e-6:
            print(f"EXACT NUMERICAL REPLAY VERIFIED: original vector recovered "
                  f"at {used} iterations.", flush=True)
            return
    best = min(records)
    print(f"NO EXACT REPLAY: best iteration={best[2]}, RMS difference={best[0]:.9g}, "
          f"maximum={best[1]:.9g}.", flush=True)
    print("No calibration or analysis files were modified.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parent.parent)
    parser.add_argument("--outer-fold", type=int, choices=(1, 2, 3, 4, 5), default=4)
    args = parser.parse_args()
    n = load_nb03()
    m, mp = n.load_nb02()
    np, scipy, _, _ = m.modules()
    import sklearn
    from sklearn.linear_model import Ridge
    root = args.root.expanduser().resolve()
    m.require(root.is_dir(), f"Project root missing: {root}")
    if (sys.platform == "darwin" and len(root.parts) >= 3 and root.parts[1] == "Volumes"):
        m.require(Path(*root.parts[:3]).is_mount(), "External drive not mounted.")
    d, _ = n.load_data(root, m, mp, np, scipy, sklearn)
    diagnostic(n, m, np, Ridge, d, args.outer_fold)


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"STOP: {e}", file=sys.stderr)
        sys.exit(1)
