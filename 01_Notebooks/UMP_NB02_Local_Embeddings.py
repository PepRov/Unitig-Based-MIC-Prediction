#!/usr/bin/env python3
"""UMP NB02: construct the 256-dimensional genomic embedding for each agreed lambda.

Uses only the completed phenotype-independent spectral components. No observed
MIC is read. Original MC and NB01 files and spectral components remain read-only.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import fcntl

N_EXPECTED = 9058
COMPONENTS = ("Model3B", "Sequence", "Unitig")
RHO = 0.4
LAMBDAS = (0.0, 0.1, 0.2, 0.4, 0.6, 0.8)
P = 256
MAX_COMPONENTS = 512
THREADS = 2
SCHEMA = "UMP_NB02_Embeddings_v1"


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
        from scipy.linalg import eigh
    except ImportError as exc:
        raise RuntimeError("NumPy and SciPy are required.") from exc
    return np, scipy, eigh


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024**2), b""):
            h.update(chunk)
    return h.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, data):
    tmp = path.with_name(path.name + ".partial")
    tmp.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def spectral_inputs(base, np):
    marker = base / "UMP_NB02_Spectral_Complete.json"
    require(marker.is_file(), "Completed spectral release not found.")
    summary = read_json(marker)
    binding = summary["binding"]
    require(summary["status"] == "complete" and summary["observed_MIC_read"] is False,
            "Spectral release is not complete or phenotype-independent.")
    require(binding["strains"] == N_EXPECTED and binding["requested_components"] == MAX_COMPONENTS,
            "Spectral release has unexpected dimensions.")
    reports = {item["component"]: item for item in summary["components"]}
    require(len(summary["components"]) == len(COMPONENTS) and set(reports) == set(COMPONENTS),
            "Expected exactly the three original spectral components.")
    coordinates = []
    inputs = {}
    for label in COMPONENTS:
        record = reports[label]
        require(record["binding"] == binding, f"{label}: inconsistent spectral binding.")
        name = f"UMP_NB02_{label}_Spectral_Components.npz"
        require(record["output"] == name, f"{label}: unexpected spectral filename.")
        path = base / name
        require(path.is_file() and sha256(path) == record["output_sha256"],
                f"{label}: spectral output checksum mismatch.")
        with np.load(path, allow_pickle=False) as z:
            v = z["eigenvectors"]
            d = z["eigenvalues"]
        require(v.shape == (N_EXPECTED, len(d)) and 0 < len(d) <= MAX_COMPONENTS
                and len(d) == record["retained_positive_components"],
                f"{label}: inconsistent dimensions.")
        require(np.isfinite(v).all() and np.isfinite(d).all()
                and np.all(d > 0) and np.all(d[:-1] >= d[1:]),
                f"{label}: invalid spectral components.")
        err = float(np.max(np.abs(v.T @ v - np.eye(len(d)))))
        require(err <= 1e-8, f"{label}: invalid eigenvectors.")
        # F_c = V_c Lambda_c^(1/2), with the component eigenvalues retained.
        coordinates.append(np.asarray(v * np.sqrt(d), dtype=np.float64))
        inputs[label] = {"file": name, "sha256": record["output_sha256"],
                         "positive_components": int(len(d))}
        print(f"{label}: verified {len(d)} positive spectral components.", flush=True)
    return coordinates, {
        "schema": SCHEMA,
        "spectral_binding": binding,
        "spectral_inputs": inputs,
        "strains": N_EXPECTED,
        "rho": RHO,
        "lambda_grid": list(LAMBDAS),
        "genomic_dimension": P,
    }


def combined_basis(coordinates, np):
    ranks = tuple(int(c.shape[1]) for c in coordinates)
    f_all = np.concatenate(coordinates, axis=1)
    require(np.isfinite(f_all).all(), "Nonfinite component coordinates.")
    h = f_all.T @ f_all
    require(np.isfinite(h).all(), "Nonfinite combined cross-product.")
    return f_all, h, ranks


def embedding(f_all, h, ranks, lam, p, np, eigh):
    # Preserve the original relative MC weights:
    # (1-lambda)(1-rho), (1-lambda)rho, lambda.
    weights = np.array([(1-lam) * (1-RHO), (1-lam) * RHO, lam],
                       dtype=np.float64)
    require(np.all(weights >= 0) and np.isclose(weights.sum(), 1.0),
            "Invalid mixing weights.")
    scale = np.repeat(np.sqrt(weights), ranks)
    # F = F_all diag(scale); F^T F = diag(scale) H diag(scale).
    gram = (h * scale[:, None]) * scale[None, :]
    gram = (gram + gram.T) * 0.5
    d = gram.shape[0]
    require(1 <= p <= d, "Requested genomic dimension exceeds available components.")
    vals, q = eigh(gram, subset_by_index=(d-p, d-1), driver="evr",
                   lower=True, check_finite=False)
    vals = np.ascontiguousarray(vals[::-1])
    q = np.ascontiguousarray(q[:, ::-1])
    require(np.isfinite(vals).all() and np.isfinite(q).all() and np.all(vals > 0),
            f"lambda={lam}: requested dimension lacks strictly positive eigenvalues.")
    pivots = np.argmax(np.abs(q), axis=0)
    q *= np.where(q[pivots, np.arange(p)] < 0, -1.0, 1.0)
    # W = F Q_p; calculate without retaining a second copy of the full F.
    w = f_all @ (scale[:, None] * q)

    orth_error = float(np.max(np.abs(q.T @ q - np.eye(p))))
    residual = gram @ q - q * vals
    scaled_residual = float(np.max(np.linalg.norm(residual, axis=0) / np.maximum(1.0, vals)))
    w_error = float(np.max(np.abs(w.T @ w - np.diag(vals))) / max(1.0, vals[0]))
    require(np.isfinite(w).all(), "Nonfinite genomic embedding.")
    require(orth_error <= 1e-8, f"lambda={lam}: Q_p orthogonality check failed.")
    require(scaled_residual <= 1e-7, f"lambda={lam}: eigenpair residual check failed.")
    require(w_error <= 1e-8, f"lambda={lam}: genomic coordinate cross-product check failed.")
    if lam == 0:
        require(np.all(scale[sum(ranks[:2]):] == 0), "Zero-unitig control is not zero.")
    return w, q, vals, weights, {
        "lambda": float(lam),
        "rho": RHO,
        "genomic_dimension": int(p),
        "component_weights": {label: float(weight)
                              for label, weight in zip(COMPONENTS, weights)},
        "component_ranks": {label: int(r) for label, r in zip(COMPONENTS, ranks)},
        "largest_embedding_eigenvalue": float(vals[0]),
        "smallest_embedding_eigenvalue": float(vals[-1]),
        "maximum_Q_orthogonality_error": orth_error,
        "maximum_scaled_eigenpair_residual": scaled_residual,
        "maximum_scaled_W_cross_product_error": w_error,
    }


def stem(lam):
    tag = f"{lam:.1f}".replace(".", "p")
    return f"UMP_NB02_Embedding_lambda_{tag}_p{P}"


def run_one(lam, f_all, h, ranks, work, binding, np, scipy, eigh):
    out = work / (stem(lam) + ".npz")
    marker = work / (stem(lam) + "_Complete.json")
    if marker.exists():
        record = read_json(marker)
        require(record["binding"] == binding and record["lambda"] == lam,
                f"Stale or mismatched embedding output: {lam}")
        require(out.is_file() and sha256(out) == record["output_sha256"],
                f"Embedding checksum mismatch: {out.name}")
        print(f"lambda={lam:.1f}: verified completed embedding; reusing output.", flush=True)
        return record
    require(not out.exists(), f"Unmarked embedding output exists: {out}. Inspect before retrying.")
    started = time.monotonic()
    w, q, vals, weights, stats = embedding(f_all, h, ranks, lam, P, np, eigh)
    tmp = out.with_name(out.name + ".partial")
    with tmp.open("wb") as f:
        # Retain Q_p as well as W for a future frozen reference projection.
        np.savez(f, W=w, Q_p=q, eigenvalues=vals, component_weights=weights,
                 component_ranks=np.asarray(ranks, dtype=np.int64))
    os.replace(tmp, out)
    record = {
        "binding": binding,
        "output": out.name,
        "output_sha256": sha256(out),
        "numpy_version": np.__version__,
        "scipy_version": scipy.__version__,
        "elapsed_seconds": time.monotonic()-started,
        **stats,
    }
    write_json(marker, record)
    print(f"lambda={lam:.1f}: COMPLETE — W shape {w.shape}; "
          f"smallest eigenvalue {vals[-1]:.6g}; "
          f"{record['elapsed_seconds']:.1f} s.", flush=True)
    return record


def self_test(np, eigh):
    rng = np.random.default_rng(2026)
    coords = [rng.normal(size=(18, r)) for r in (6, 5, 7)]
    f_all, h, ranks = combined_basis(coords, np)
    for lam in LAMBDAS:
        w, q, vals, weights, stats = embedding(f_all, h, ranks, lam, 4, np, eigh)
        full_kernel = sum(a * (f @ f.T) for a, f in zip(weights, coords))
        eig, vec = np.linalg.eigh(full_kernel)
        expected_vals = eig[-4:][::-1]
        expected_gram = (vec[:, -4:] * eig[-4:]) @ vec[:, -4:].T
        np.testing.assert_allclose(vals, expected_vals, atol=1e-10, rtol=1e-10)
        np.testing.assert_allclose(w @ w.T, expected_gram, atol=1e-10, rtol=1e-10)
        d = np.repeat(np.sqrt(weights), ranks)
        np.testing.assert_allclose(w, (f_all * d) @ q, atol=1e-12)
    # At lambda=0 the third component must make no contribution.
    a, *_ = embedding(f_all, h, ranks, 0.0, 4, np, eigh)
    changed = [coords[0], coords[1], 1000 * coords[2]]
    ff, hh, rr = combined_basis(changed, np)
    b, *_ = embedding(ff, hh, rr, 0.0, 4, np, eigh)
    np.testing.assert_allclose(a @ a.T, b @ b.T, atol=1e-10, rtol=1e-10)
    print("SELF-TEST PASSED: W W^T agrees with the direct combined-kernel eigendecomposition.")
    print("Zero-unitig control verified at lambda=0.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parent.parent)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    np, scipy, eigh = modules()
    if args.self_test:
        self_test(np, eigh)
        return
    root = args.root.expanduser().resolve()
    require(root.is_dir(), f"Project root not found: {root}")
    if (sys.platform == "darwin" and len(root.parts) >= 3 and root.parts[1] == "Volumes"):
        require(Path(*root.parts[:3]).is_mount(), "External drive is not mounted.")
    base = root / "02_Data/02_Analysis_Data/UMP_NB02_Local"
    coordinates, binding = spectral_inputs(base, np)
    print("Constructing the combined component cross-product...", flush=True)
    f_all, h, ranks = combined_basis(coordinates, np)
    del coordinates
    work = base / f"embeddings_p{P}"
    work.mkdir(parents=True, exist_ok=True)
    print("Output directory:", work, flush=True)
    with (work / ".UMP_NB02_Embeddings.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError("Another NB02 embedding process is running.")
        records = [run_one(lam, f_all, h, ranks, work, binding, np, scipy, eigh)
                   for lam in LAMBDAS]
        summary = {
            "binding": binding,
            "status": "complete",
            "observed_MIC_read": False,
            "embeddings": records,
            "coordinate_definition": "W = F Q_p",
        }
        final = work / "UMP_NB02_Embeddings_Complete.json"
        write_json(final, summary)
        print("\nEMBEDDINGS COMPLETE:", final, flush=True)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nInterrupted. Verified completed embeddings can be reused on rerun.", file=sys.stderr)
        sys.exit(130)
    except Exception as exc:
        print(f"\nSTOP: {exc}", file=sys.stderr)
        sys.exit(1)
