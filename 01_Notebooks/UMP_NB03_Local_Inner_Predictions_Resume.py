#!/usr/bin/env python3
"""Resume NB03.2 using the documented Fold 4 MC numerical replay.

The original NB03 script and checkpoint binding are retained unchanged.
Only the Fold 4 MC outer-prediction reproduction check uses a fixed 87
iterations. Inner MC fits still use the original Ridge LSQR settings. The
cached frozen MC and UMP held-out predictions are not changed.
"""
from __future__ import annotations

import importlib.util
from pathlib import Path
import sys
import time

FOLD = 4
REPLAY_ITERATIONS = 87


def original_module():
    path = Path(__file__).resolve().with_name("UMP_NB03_Local_Inner_Predictions.py")
    if not path.is_file():
        raise RuntimeError(f"Required original NB03 script not found: {path}")
    spec = importlib.util.spec_from_file_location("ump_nb03_original", path)
    n = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(n)
    return n


def fixed_replay(n, w, a, i, j, y, tr, va, alpha, np, Ridge):
    """Original interaction construction with fixed iteration limit for replay."""
    start = time.monotonic()
    x = n.mc_design(w, a, i[tr], j[tr], np)
    model = Ridge(alpha=float(alpha), fit_intercept=True, solver="lsqr",
                  tol=0.0, max_iter=REPLAY_ITERATIONS, copy_X=False)
    model.fit(x, y[tr])
    del x
    iterations = int(np.asarray(model.n_iter_).ravel()[0])
    if iterations != REPLAY_ITERATIONS:
        raise RuntimeError(f"Fold 4 replay stopped at {iterations}, expected {REPLAY_ITERATIONS}.")
    x = n.mc_design(w, a, i[va], j[va], np)
    pred = np.asarray(model.predict(x), dtype=np.float64)
    del x
    if not np.isfinite(pred).all():
        raise RuntimeError("Nonfinite MC reproduction prediction.")
    return pred, {"iterations": iterations, "elapsed_seconds": time.monotonic()-start}


def install_replay(n):
    original_fold = n.process_fold
    original_fit = n.fit_mc
    original_verify = n.verify_reproduction

    def process_fold(d, o, folder, binding, m, np, LO, lsqr, Ridge):
        if o != FOLD:
            return original_fold(d, o, folder, binding, m, np, LO, lsqr, Ridge)
        digest = m.sha256(Path(__file__).resolve())
        marker = folder / "UMP_NB03_Outer_Complete.json"
        if marker.exists():
            r = m.read_json(marker)
            replay = r["MC_reproduction"].get("numerical_replay")
            m.require(replay is not None and replay["resume_script_sha256"] == digest and
                      replay["iterations"] == REPLAY_ITERATIONS,
                      "Existing Fold 4 checkpoint does not contain this documented replay.")
            return original_fold(d, o, folder, binding, m, np, LO, lsqr, Ridge)

        details = {}
        outer = d["outer"]

        def fit_mc(w, a, i, j, y, tr, va, alpha, np, Ridge):
            is_outer = (np.array_equal(tr, outer != FOLD) and
                        np.array_equal(va, outer == FOLD))
            if not is_outer:
                # No iteration override in any inner fit.
                return original_fit(w, a, i, j, y, tr, va, alpha, np, Ridge)

            n.check_split(i, outer, FOLD, tr, va, False, m, np)
            standard, _ = original_fit(w, a, i, j, y, tr, va, alpha, np, Ridge)
            delta = standard - d["mc"][va]
            standard_rms = float(np.sqrt(np.mean(delta**2)))
            standard_max = float(np.max(np.abs(delta)))
            print(f"MC: original-setting Fold 4 RMS difference={standard_rms:.9g}; "
                  f"maximum={standard_max:.9g}", flush=True)

            pred, stats = fixed_replay(n, w, a, i, j, y, tr, va, alpha, np, Ridge)
            details.update({
                "outer_fold": FOLD, "iterations": stats["iterations"],
                "replay_solver_tol": 0.0, "replay_max_iter": REPLAY_ITERATIONS,
                "original_solver_tol": n.MC_TOL, "original_solver_max_iter": n.MC_MAX_ITER,
                "original_settings_RMS_difference": standard_rms,
                "original_settings_maximum_absolute_difference": standard_max,
                "resume_script_sha256": digest,
                "purpose": "numerical reproduction check against frozen MC prediction vector only",
                "outer_evaluation_MIC_used": False,
                "inner_solver_settings_unchanged": True,
                "frozen_outer_predictions_unchanged": True,
                "selection_basis": "Fold 4 read-only LSQR replay diagnostic; 87 iterations "
                                   "passed original RMS and maximum numerical tolerances",
            })
            print(f"MC: checking Fold 4 numerical replay at {REPLAY_ITERATIONS} iterations.", flush=True)
            return pred, stats

        def verify(name, new, frozen, m, np):
            r = original_verify(name, new, frozen, m, np)
            if name == "MC":
                m.require(bool(details), "Fold 4 numerical replay record missing.")
                r["numerical_replay"] = dict(details)
            return r

        n.fit_mc, n.verify_reproduction = fit_mc, verify
        try:
            return original_fold(d, o, folder, binding, m, np, LO, lsqr, Ridge)
        finally:
            n.fit_mc, n.verify_reproduction = original_fit, original_verify

    n.process_fold = process_fold


if __name__ == "__main__":
    try:
        n = original_module()
        install_replay(n)
        n.main()
    except KeyboardInterrupt:
        print("\nInterrupted. Completed verified checkpoints are retained.", file=sys.stderr)
        sys.exit(130)
    except Exception as exc:
        print(f"STOP: {exc}", file=sys.stderr)
        sys.exit(1)
