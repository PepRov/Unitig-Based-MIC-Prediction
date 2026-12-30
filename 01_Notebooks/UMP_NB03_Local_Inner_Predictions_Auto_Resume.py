#!/usr/bin/env python3
"""Resume NB03 with an automatic MC numerical reproduction check.

Preserves completed Fold 1–4 checkpoints. First tries the original MC solver
settings. If required, tests adjacent fixed iteration counts up to 20 away
from the original stopping iteration, stopping at the first replay satisfying
the unchanged numerical tolerances. Only frozen outer MC predictions are used
as the reference. Inner MIC fits always retain the original solver settings.
"""
from __future__ import annotations

import importlib.util
from pathlib import Path
import sys
import time

MAX_OFFSET = 20
AUTO_FOLDS = (5,)


def import_script(name, stem):
    path = Path(__file__).resolve().with_name(name + ".py")
    if not path.is_file():
        raise RuntimeError(f"Required script missing: {path}")
    spec = importlib.util.spec_from_file_location(stem, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def fit_with_iterations(n, w, a, i, j, y, tr, va, alpha, np, Ridge, tol, limit):
    start = time.monotonic()
    x = n.mc_design(w, a, i[tr], j[tr], np)
    model = Ridge(alpha=float(alpha), fit_intercept=True, solver="lsqr",
                  tol=tol, max_iter=limit, copy_X=False)
    model.fit(x, y[tr])
    del x
    iterations = int(np.asarray(model.n_iter_).ravel()[0])
    x = n.mc_design(w, a, i[va], j[va], np)
    pred = np.asarray(model.predict(x), dtype=np.float64)
    del x
    if not np.isfinite(pred).all():
        raise RuntimeError("Nonfinite MC replay prediction.")
    return pred, {"iterations": iterations, "elapsed_seconds": time.monotonic()-start}


def errors(pred, frozen, np):
    delta = pred-frozen
    return float(np.sqrt(np.mean(delta**2))), float(np.max(np.abs(delta)))


def auto_replay(n, m, np, frozen, evaluator):
    """Evaluator receives (tol, max_iter), with training rows closed over."""
    attempts = []

    def attempt(tol, limit, name):
        p, stats = evaluator(tol, limit)
        rms, mx = errors(p, frozen, np)
        record = {"solver_tol": tol, "max_iter": limit,
                  "iterations": stats["iterations"], "RMS_difference": rms,
                  "maximum_absolute_difference": mx,
                  "elapsed_seconds": stats["elapsed_seconds"]}
        attempts.append(record)
        print(f"{name}: iterations={record['iterations']}, "
              f"RMS difference={rms:.9g}, maximum={mx:.9g}, "
              f"{record['elapsed_seconds']:.1f} s", flush=True)
        passed = rms <= n.MC_PRED_RMS_TOL and mx <= n.MC_PRED_MAX_TOL
        return p, stats, passed

    pred, stats, passed = attempt(n.MC_TOL, n.MC_MAX_ITER, "MC original settings")
    original_iter = stats["iterations"]
    if passed:
        return pred, stats, attempts
    for offset in range(1, MAX_OFFSET+1):
        for step in (-offset, offset):
            limit = original_iter + step
            if not 1 <= limit <= n.MC_MAX_ITER:
                continue
            pred, stats, passed = attempt(0.0, limit, f"MC numerical replay at limit {limit}")
            if passed:
                print(f"MC numerical reproduction check passed at {stats['iterations']} iterations.",
                      flush=True)
                return pred, stats, attempts
    raise RuntimeError(f"No MC replay met the original numerical tolerances within "
                       f"+/-{MAX_OFFSET} iterations of {original_iter}. "
                       "No calibration inputs released for this fold.")


def install_auto(n):
    previous_fold = n.process_fold
    standard_fit = n.fit_mc
    standard_verify = n.verify_reproduction

    def process_fold(d, o, folder, binding, m, np, LO, lsqr, Ridge):
        if o not in AUTO_FOLDS:
            return previous_fold(d, o, folder, binding, m, np, LO, lsqr, Ridge)
        digest = m.sha256(Path(__file__).resolve())
        marker = folder / "UMP_NB03_Outer_Complete.json"
        if marker.exists():
            r = m.read_json(marker)
            replay = r["MC_reproduction"].get("automatic_numerical_replay")
            m.require(replay is not None and replay["auto_resume_script_sha256"] == digest,
                      "Existing automatic replay metadata differs.")
            return previous_fold(d, o, folder, binding, m, np, LO, lsqr, Ridge)

        outer = d["outer"]
        details = {}

        def fit_mc(w, a, i, j, y, tr, va, alpha, np, Ridge):
            if not (np.array_equal(tr, outer != o) and np.array_equal(va, outer == o)):
                # The numerical replay never applies to inner fitting.
                return standard_fit(w, a, i, j, y, tr, va, alpha, np, Ridge)
            n.check_split(i, outer, o, tr, va, False, m, np)
            def evaluate(tol, limit):
                return fit_with_iterations(n, w, a, i, j, y, tr, va, alpha, np, Ridge,
                                           tol, limit)
            pred, stats, attempts = auto_replay(n, m, np, d["mc"][va], evaluate)
            details.update({
                "outer_fold": o, "maximum_offset": MAX_OFFSET,
                "attempt_order": "original settings, -1, +1, -2, +2, ...",
                "stopping_rule": "first replay satisfying previous RMS and maximum tolerances",
                "attempts": attempts, "selected_verification_attempt": attempts[-1],
                "auto_resume_script_sha256": digest,
                "purpose": "numerical reproduction against existing frozen MC predictions only",
                "outer_evaluation_MIC_used": False, "inner_solver_settings_unchanged": True,
                "frozen_outer_predictions_unchanged": True,
            })
            return pred, stats

        def verify(name, new, frozen, m, np):
            r = standard_verify(name, new, frozen, m, np)
            if name == "MC":
                m.require(bool(details), "Missing automatic MC replay record.")
                r["automatic_numerical_replay"] = dict(details)
            return r

        n.fit_mc, n.verify_reproduction = fit_mc, verify
        try:
            return previous_fold(d, o, folder, binding, m, np, LO, lsqr, Ridge)
        finally:
            n.fit_mc, n.verify_reproduction = standard_fit, standard_verify

    n.process_fold = process_fold


if __name__ == "__main__":
    try:
        resume = import_script("UMP_NB03_Local_Inner_Predictions_Resume", "ump_nb03_resume")
        n = resume.original_module()
        resume.install_replay(n)
        install_auto(n)
        n.main()
    except KeyboardInterrupt:
        print("\nInterrupted. Completed verified checkpoints are retained.", file=sys.stderr)
        sys.exit(130)
    except Exception as exc:
        print(f"STOP: {exc}", file=sys.stderr)
        sys.exit(1)
