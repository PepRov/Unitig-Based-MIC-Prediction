#!/usr/bin/env python3
"""UMP NB02: prepare the other planned genomic dimensions.

Keep the frozen p=256 release unchanged. Use leading columns of that release
for p=64 and p=128. Construct p=512 and, only if every lambda including the
zero-unitig control has sufficient numerical positive rank, p=1024.
"""
from __future__ import annotations

import argparse
import fcntl
import importlib.util
import json
import os
from pathlib import Path
import sys
import time

PLANNED = (64, 128, 512, 1024)
BASE_P = 256


def load_original():
    path = Path(__file__).resolve().with_name("UMP_NB02_Local_Embeddings.py")
    if not path.is_file():
        raise RuntimeError(f"Required existing script not found: {path}")
    spec = importlib.util.spec_from_file_location("ump_nb02_original_embeddings", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.require(mod.P == BASE_P and mod.RHO == 0.4
                and mod.LAMBDAS == (0.0, 0.1, 0.2, 0.4, 0.6, 0.8),
                "Existing embedding script has different settings.")
    return mod


def scales(ranks, lam, rho, np):
    weights = np.array([(1-lam)*(1-rho), (1-lam)*rho, lam], dtype=np.float64)
    return weights, np.repeat(np.sqrt(weights), ranks)


def gram_for(h, s):
    g = (h * s[:, None]) * s[None, :]
    return (g + g.T) * 0.5


def numerical_rank(h, ranks, lam, rho, np, eigh):
    _, s = scales(ranks, lam, rho, np)
    g = gram_for(h, s)
    eig = eigh(g, eigvals_only=True, driver="evr", check_finite=False)
    largest = float(eig[-1])
    # Standard float64 numerical-rank tolerance; do not count round-off zeros.
    tol = g.shape[0] * np.finfo(np.float64).eps * max(0.0, largest)
    rank = int(np.count_nonzero(eig > tol))
    return {"lambda": lam, "positive_numerical_rank": rank,
            "rank_tolerance": float(tol), "largest_eigenvalue": largest,
            "eigenvalue_512": float(eig[-512]) if len(eig) >= 512 else None,
            "eigenvalue_1024": float(eig[-1024]) if len(eig) >= 1024 else None}


def read_frozen(base, binding, m, np):
    frozen_dir = base / f"embeddings_p{BASE_P}"
    marker = frozen_dir / "UMP_NB02_Embeddings_Complete.json"
    meta = m.read_json(marker)
    m.require(meta["status"] == "complete" and meta["binding"] == binding
              and meta["observed_MIC_read"] is False,
              "Frozen p=256 embedding release does not match spectral input.")
    by_lambda = {r["lambda"]: r for r in meta["embeddings"]}
    m.require(set(by_lambda) == set(m.LAMBDAS) and len(meta["embeddings"]) == len(m.LAMBDAS),
              "Missing or duplicated frozen p=256 embeddings.")
    for lam, r in by_lambda.items():
        path = frozen_dir / r["output"]
        m.require(r["binding"] == binding and path.is_file()
                  and m.sha256(path) == r["output_sha256"],
                  f"Frozen embedding checksum mismatch at lambda={lam}.")
    return frozen_dir, by_lambda


def save_prefix(base, p, lam, w, q, vals, weights, ranks, h, rho, binding, source,
                m, np, scipy):
    work = base / f"embeddings_p{p}"
    work.mkdir(parents=True, exist_ok=True)
    tag = f"{lam:.1f}".replace(".", "p")
    out = work / f"UMP_NB02_Embedding_lambda_{tag}_p{p}.npz"
    marker = work / f"UMP_NB02_Embedding_lambda_{tag}_p{p}_Complete.json"
    b = dict(binding)
    b["genomic_dimension"] = p
    if marker.exists():
        r = m.read_json(marker)
        m.require(r["binding"] == b and r["lambda"] == lam
                  and out.is_file() and m.sha256(out) == r["output_sha256"],
                  f"Stale or changed embedding release: p={p}, lambda={lam}.")
        print(f"p={p}, lambda={lam:.1f}: verified completed output.", flush=True)
        return r
    m.require(not out.exists(), f"Unmarked embedding output exists: {out}.")
    t = time.monotonic()
    w = np.ascontiguousarray(w[:, :p])
    q = np.ascontiguousarray(q[:, :p])
    vals = np.ascontiguousarray(vals[:p])
    m.require(w.shape == (m.N_EXPECTED, p) and q.shape == (sum(ranks), p)
              and vals.shape == (p,) and np.all(vals > 0)
              and np.isfinite(w).all() and np.isfinite(q).all(),
              "Invalid leading genomic coordinates.")
    target_weights, s = scales(ranks, lam, rho, np)
    np.testing.assert_allclose(weights, target_weights, rtol=0, atol=1e-12)
    g = gram_for(h, s)
    orth = float(np.max(np.abs(q.T @ q - np.eye(p))))
    residual = float(np.max(np.linalg.norm(g @ q - q * vals, axis=0) / np.maximum(1.0, vals)))
    cross = float(np.max(np.abs(w.T @ w - np.diag(vals))) / max(1.0, vals[0]))
    m.require(orth <= 1e-8 and residual <= 1e-7 and cross <= 1e-8,
              f"Embedding validation failed: p={p}, lambda={lam}.")
    tmp = out.with_name(out.name + ".partial")
    with tmp.open("wb") as f:
        np.savez(f, W=w, Q_p=q, eigenvalues=vals, component_weights=weights,
                 component_ranks=np.asarray(ranks, dtype=np.int64))
    os.replace(tmp, out)
    record = {
        "binding": b, "lambda": lam, "rho": rho, "genomic_dimension": p,
        "output": out.name, "output_sha256": m.sha256(out),
        "source": source,
        "component_weights": {name: float(v) for name,v in zip(m.COMPONENTS,weights)},
        "component_ranks": {name: int(r) for name,r in zip(m.COMPONENTS,ranks)},
        "largest_embedding_eigenvalue": float(vals[0]),
        "smallest_embedding_eigenvalue": float(vals[-1]),
        "maximum_Q_orthogonality_error": orth,
        "maximum_scaled_eigenpair_residual": residual,
        "maximum_scaled_W_cross_product_error": cross,
        "numpy_version": np.__version__, "scipy_version": scipy.__version__,
        "elapsed_seconds": time.monotonic()-t,
    }
    m.write_json(marker, record)
    print(f"p={p}, lambda={lam:.1f}: COMPLETE — W shape {w.shape}.", flush=True)
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parent.parent)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    m = load_original()
    np, scipy, eigh = m.modules()
    if args.self_test:
        m.self_test(np, eigh)
        rng = np.random.default_rng(2026)
        # The three blocks have the same three-dimensional column space.
        z = rng.normal(size=(10, 3))
        f, h, ranks = m.combined_basis([z, 2*z, 3*z], np)
        for lam in m.LAMBDAS:
            r = numerical_rank(h, ranks, lam, m.RHO, np, eigh)
            m.require(r["positive_numerical_rank"] == 3, "Numerical rank self-test failed.")
        print("SELF-TEST PASSED: numerical rank excludes round-off zeros.")
        return

    root = args.root.expanduser().resolve()
    m.require(root.is_dir(), f"Project root not found: {root}")
    if (sys.platform == "darwin" and len(root.parts) >= 3 and root.parts[1] == "Volumes"):
        m.require(Path(*root.parts[:3]).is_mount(), "External drive is not mounted.")
    base = root / "02_Data/02_Analysis_Data/UMP_NB02_Local"
    coords, binding = m.spectral_inputs(base, np)
    frozen_dir, frozen = read_frozen(base, binding, m, np)
    f_all, h, ranks = m.combined_basis(coords, np)
    del coords
    with (base / ".UMP_NB02_Dimension_Embeddings.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError("Another dimension embedding process is running.")

        rank_reports = [numerical_rank(h, ranks, lam, m.RHO, np, eigh) for lam in m.LAMBDAS]
        for r in rank_reports:
            print(f"lambda={r['lambda']:.1f}: numerical positive rank = "
                  f"{r['positive_numerical_rank']}", flush=True)
        min_rank = min(r["positive_numerical_rank"] for r in rank_reports)
        eligible = [p for p in PLANNED if p <= min_rank]
        m.require(all(p in eligible for p in PLANNED[:-1]),
                  "Numerical positive rank is insufficient for one of the planned dimensions up to 512.")
        if PLANNED[-1] not in eligible:
            print(f"p={PLANNED[-1]} omitted: at least one candidate lacks {PLANNED[-1]:,} numerically positive "
                  "components, so the same-dimension comparison would not be valid.", flush=True)
        max_high = max(p for p in eligible if p > BASE_P)
        b = dict(binding)
        b["frozen_p256_embedding_files"] = {
            str(lam): frozen[lam]["output_sha256"] for lam in m.LAMBDAS}
        b["dimension_rank_rule"] = "eig > matrix_dimension * float64_epsilon * largest_eigenvalue"
        b["eligible_dimensions"] = eligible
        rank_summary = {"binding": b, "planned_dimensions": list(PLANNED),
                        "eligible_dimensions": eligible, "rank_reports": rank_reports}
        m.write_json(base / "UMP_NB02_Dimension_Rank_Summary.json", rank_summary)

        output = {p: [] for p in eligible}
        for lam in m.LAMBDAS:
            r = frozen[lam]
            with np.load(frozen_dir / r["output"], allow_pickle=False) as z:
                w0, q0, v0 = z["W"], z["Q_p"], z["eigenvalues"]
                weights0 = z["component_weights"]
                m.require(tuple(z["component_ranks"]) == ranks, "Frozen component ranks differ.")
            m.require(w0.shape == (m.N_EXPECTED, BASE_P) and q0.shape == (sum(ranks), BASE_P)
                      and v0.shape == (BASE_P,), "Invalid frozen p=256 shapes.")
            for p in eligible:
                if p < BASE_P:
                    output[p].append(save_prefix(base, p, lam, w0, q0, v0, weights0,
                        ranks, h, m.RHO, b, "leading coordinates of frozen p=256", m, np, scipy))
            # A single eigenspace supplies the leading coordinates at larger dimensions.
            w, q, vals, weights, _ = m.embedding(f_all, h, ranks, lam, max_high, np, eigh)
            np.testing.assert_allclose(vals[:BASE_P], v0, rtol=1e-8, atol=1e-8)
            for p in eligible:
                if p > BASE_P:
                    output[p].append(save_prefix(base, p, lam, w, q, vals, weights,
                        ranks, h, m.RHO, b, f"leading coordinates of p={max_high}", m, np, scipy))
            del w, q, vals, w0, q0, v0

        for p, records in output.items():
            bb = dict(b)
            bb["genomic_dimension"] = p
            m.write_json(base / f"embeddings_p{p}/UMP_NB02_Embeddings_Complete.json", {
                "binding": bb, "status": "complete", "observed_MIC_read": False,
                "embeddings": records, "coordinate_definition": "W = F Q_p",
            })
        m.write_json(base / "UMP_NB02_Dimension_Embeddings_Complete.json", {
            **rank_summary, "status": "complete", "observed_MIC_read": False,
            "frozen_p256_unchanged": True,
        })
        print("\nDIMENSION EMBEDDINGS COMPLETE:", base / "UMP_NB02_Dimension_Embeddings_Complete.json",
              flush=True)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nInterrupted. Completed embedding files can be reused on rerun.", file=sys.stderr)
        sys.exit(130)
    except Exception as exc:
        print(f"\nSTOP: {exc}", file=sys.stderr)
        sys.exit(1)
