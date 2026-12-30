#!/usr/bin/env python3
"""UMP NB02: prepare up to 512 positive spectral components of each kernel.

Run from 01_Notebooks on the external drive. The MC input archives and the
completed NB01 release are read-only. No observed MIC is loaded. Each completed
component is bound to its source by SHA-256 and can be reused on rerun.
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import fcntl
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import time
import zipfile

N_EXPECTED = 9058
MAX_COMPONENTS = 512
THREADS = 2
BLOCK = 256
SCHEMA = "UMP_NB02_Spectral_v1"
IDENTITY = ("model_c_row_index", "biosample", "assembly_accession")
NB25_NAME = "25_model_c_pathogen_kernel_candidate_components.zip"
NB25_ORDER = "25_model_c_pathogen_order.csv"
NB01_ORDER = "UMP_NB01_Strain_Order.csv"
NB01_KERNEL = "UMP_NB01_Unitig_Kernel.npy"
NB01_COMPLETE = "UMP_NB01_Kernel_Complete.json"
COMPONENTS = (
    ("Model3B", "25_model3b_pathogen_kernel_subset.npy"),
    ("Sequence", "25_sequence_kernel_locus_weighted.npy"),
    ("Unitig", NB01_KERNEL),
)


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def modules():
    # Set numerical-library thread limits before importing NumPy/SciPy.
    for key in ("OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OMP_NUM_THREADS",
                "MKL_NUM_THREADS", "BLIS_NUM_THREADS"):
        os.environ[key] = str(THREADS)
    try:
        import numpy as np
        import scipy
        from scipy.linalg import eigh
    except ImportError as e:
        raise RuntimeError(
            "NumPy and SciPy are required. Install SciPy in this Python environment "
            "with: python3 -m pip install scipy"
        ) from e
    return np, scipy, eigh


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(8 * 1024**2), b""):
            h.update(block)
    return h.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, obj):
    tmp = path.with_name(path.name + ".partial")
    tmp.write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def read_order(handle):
    rows = list(csv.DictReader(handle))
    require(len(rows) == N_EXPECTED, f"Expected {N_EXPECTED} strains, found {len(rows)}.")
    require(all(all(k in row and row[k] for k in IDENTITY) for row in rows),
            "Missing strain identity fields.")
    require([int(row["model_c_row_index"]) for row in rows] == list(range(N_EXPECTED)),
            "Strain rows are not in the original MC order.")
    for k in ("biosample", "assembly_accession"):
        require(len({row[k] for row in rows}) == N_EXPECTED, f"Duplicate {k}.")
    return [tuple(row[k] for k in IDENTITY) for row in rows]


def verify_sources(root):
    archive = root / "02_Data/01_Reference_Data/MC" / NB25_NAME
    nb01 = root / "02_Data/02_Analysis_Data/UMP_NB01_Local"
    marker_path = nb01 / NB01_COMPLETE
    order_path = nb01 / NB01_ORDER
    kernel_path = nb01 / NB01_KERNEL
    for p in (archive, marker_path, order_path, kernel_path):
        require(p.is_file(), f"Required input not found: {p}")

    marker = read_json(marker_path)
    require(marker["binding"]["strains"] == N_EXPECTED, "NB01 release has wrong strain count.")
    print("Verifying NB01 release and MC archive...", flush=True)
    unitig_sha = sha256(kernel_path)
    order_sha = sha256(order_path)
    require(unitig_sha == marker["files"][NB01_KERNEL],
            "NB01 kernel checksum differs from its completion marker.")
    require(order_sha == marker["strain_order_sha256"],
            "NB01 strain order changed since kernel construction.")
    archive_sha = sha256(archive)

    with zipfile.ZipFile(archive) as z:
        with io.TextIOWrapper(z.open(NB25_ORDER), encoding="utf-8-sig", newline="") as f:
            mc_order = read_order(f)
        require(all(z.namelist().count(name) == 1 for _, name in COMPONENTS[:2]),
                "Missing or duplicate MC kernel member.")
    with order_path.open(encoding="utf-8-sig", newline="") as f:
        unitig_order = read_order(f)
    require(mc_order == unitig_order, "MC and NB01 strain order mismatch.")

    binding = {
        "schema": SCHEMA,
        "mc_nb25_sha256": archive_sha,
        "nb01_kernel_sha256": unitig_sha,
        "nb01_complete_sha256": sha256(marker_path),
        "nb01_strain_order_sha256": order_sha,
        "strains": N_EXPECTED,
        "requested_components": MAX_COMPONENTS,
    }
    print(f"STRAIN ORDER VERIFIED: {N_EXPECTED:,} strains.", flush=True)
    return archive, kernel_path, binding


def inspect_kernel(raw, np, n, *, unitig=False):
    require(raw.shape == (n, n), f"Unexpected kernel shape: {raw.shape}")
    require(raw.dtype.kind == "f", f"Expected a floating-point kernel, found {raw.dtype}.")
    max_asym = 0.0
    min_val = float("inf")
    max_val = -float("inf")
    for i in range(0, n, BLOCK):
        j = min(i + BLOCK, n)
        rows = np.asarray(raw[i:j], dtype=np.float64)
        opposite = np.asarray(raw[:, i:j].T, dtype=np.float64)
        require(np.isfinite(rows).all(), "Nonfinite kernel entries.")
        max_asym = max(max_asym, float(np.max(np.abs(rows - opposite))))
        min_val = min(min_val, float(rows.min()))
        max_val = max(max_val, float(rows.max()))
    # Preserve the original matrices. Only the in-memory eigensolver copy is
    # averaged with its transpose to remove round-off-level asymmetry.
    require(max_asym <= 1e-6, f"Kernel is not symmetric within 1e-6: {max_asym:.3g}")
    diag = np.diag(raw).astype(np.float64)
    if unitig:
        require(np.allclose(diag, 1.0, atol=1e-9, rtol=0),
                "Frozen unitig kernel is not diagonal-normalised.")
        require(min_val >= -1 - 1e-9 and max_val <= 1 + 1e-9,
                "Frozen unitig kernel is outside [-1,1] within tolerance.")
    return {
        "input_dtype": str(raw.dtype),
        "kernel_min": min_val,
        "kernel_max": max_val,
        "diagonal_min": float(diag.min()),
        "diagonal_max": float(diag.max()),
        "maximum_input_asymmetry": max_asym,
    }


def symmetric_copy(raw, np, asymmetry):
    a = np.array(raw, dtype=np.float64, order="F", copy=True)
    if asymmetry:
        n = a.shape[0]
        for i in range(0, n, BLOCK):
            si = slice(i, min(i + BLOCK, n))
            for j in range(i, n, BLOCK):
                sj = slice(j, min(j + BLOCK, n))
                avg = (a[si, sj] + a[sj, si].T) * 0.5
                a[si, sj] = avg
                if i != j:
                    a[sj, si] = avg.T
    return a


def spectral(raw, count, np, eigh, *, unitig=False, progress=True):
    n = raw.shape[0]
    stats = inspect_kernel(raw, np, n, unitig=unitig)
    count = min(count, n)
    require(count >= 1, "Number of spectral components must be positive.")
    a = symmetric_copy(raw, np, stats["maximum_input_asymmetry"])
    if progress:
        print(f"Calculating the largest {count} eigenvalues and eigenvectors...", flush=True)
    started = time.monotonic()
    vals, vecs = eigh(a, subset_by_index=(n - count, n - 1),
                      driver="evr", lower=True, overwrite_a=True, check_finite=False)
    del a
    # eigh returns increasing eigenvalues; retain strictly positive ones in
    # descending order. No MIC-based filtering or kernel re-normalisation.
    keep = np.flatnonzero(vals > 0)[::-1]
    require(len(keep) > 0, "No positive spectral components were found.")
    vals = np.ascontiguousarray(vals[keep], dtype=np.float64)
    vecs = np.ascontiguousarray(vecs[:, keep], dtype=np.float64)
    # Choose a reproducible sign for each eigenvector when possible; its sign
    # does not affect the reconstructed kernel.
    pivots = np.argmax(np.abs(vecs), axis=0)
    signs = np.where(vecs[pivots, np.arange(len(vals))] < 0, -1.0, 1.0)
    vecs *= signs
    require(np.isfinite(vals).all() and np.isfinite(vecs).all(), "Nonfinite eigenpairs.")

    if progress:
        print("Verifying eigenvectors and eigenpair residuals...", flush=True)
    orth_error = float(np.max(np.abs(vecs.T @ vecs - np.eye(len(vals)))))
    residual_sq = np.zeros(len(vals), dtype=np.float64)
    for i in range(0, n, BLOCK):
        j = min(i + BLOCK, n)
        # Validate against the symmetrised operator actually decomposed.
        x = np.asarray(raw[i:j], dtype=np.float64)
        if stats["maximum_input_asymmetry"]:
            x = (x + np.asarray(raw[:, i:j].T, dtype=np.float64)) * 0.5
        residual = x @ vecs - vecs[i:j] * vals
        residual_sq += np.einsum("ij,ij->j", residual, residual)
    rel_residual = float(np.max(np.sqrt(residual_sq) / np.maximum(1.0, vals)))
    require(orth_error <= 1e-8, f"Eigenvector orthogonality check failed: {orth_error:.3g}")
    require(rel_residual <= 1e-6, f"Eigenpair residual check failed: {rel_residual:.3g}")
    stats.update({
        "requested_components": int(count),
        "retained_positive_components": int(len(vals)),
        "largest_eigenvalue": float(vals[0]),
        "smallest_retained_eigenvalue": float(vals[-1]),
        "maximum_orthogonality_error": orth_error,
        "maximum_scaled_eigenpair_residual": rel_residual,
        "elapsed_minutes_eigendecomposition_and_validation": (time.monotonic() - started) / 60,
        "input_symmetrisation": "round-off-level asymmetry averaged in memory only",
    })
    return vals, vecs, stats


def validate_release(meta, binding, out, label, member):
    require(meta["binding"] == binding and meta["component"] == label
            and meta["source_member"] == member, f"Stale or mismatched spectral release: {label}")
    require(out.is_file() and sha256(out) == meta["output_sha256"],
            f"Spectral output checksum mismatch: {out.name}")


def extract_member(archive, name, destination):
    with zipfile.ZipFile(archive) as z:
        require(z.namelist().count(name) == 1, f"Missing or duplicate ZIP member: {name}")
        with z.open(name) as src, destination.open("wb") as dst:
            shutil.copyfileobj(src, dst, 8 * 1024**2)
        require(destination.stat().st_size == z.getinfo(name).file_size,
                f"Extracted member size mismatch: {name}")


def run_one(label, member, archive, unitig_path, work, binding, np, scipy, eigh):
    out = work / f"UMP_NB02_{label}_Spectral_Components.npz"
    marker = work / f"UMP_NB02_{label}_Spectral_Complete.json"
    if marker.exists():
        meta = read_json(marker)
        validate_release(meta, binding, out, label, member)
        print(f"{label}: verified completed spectral components; reusing output.", flush=True)
        return meta
    require(not out.exists(), f"Unmarked spectral output exists: {out}. Inspect before retrying.")

    print(f"\n{label}: preparing kernel...", flush=True)
    # Only one MC matrix is staged at a time, and only in the UMP analysis folder.
    with tempfile.TemporaryDirectory(prefix="spectral_work_", dir=work) as t:
        if label == "Unitig":
            path = unitig_path
        else:
            path = Path(t) / member
            extract_member(archive, member, path)
        raw = np.load(path, mmap_mode="r", allow_pickle=False)
        require(raw.shape == (N_EXPECTED, N_EXPECTED), f"Unexpected {label} kernel shape: {raw.shape}.")
        vals, vecs, stats = spectral(raw, MAX_COMPONENTS, np, eigh, unitig=(label == "Unitig"))
        del raw

    tmp = out.with_name(out.name + ".partial")
    with tmp.open("wb") as f:
        np.savez(f, eigenvalues=vals, eigenvectors=vecs)
    os.replace(tmp, out)
    meta = {
        "binding": binding,
        "component": label,
        "source_member": member,
        "output": out.name,
        "output_sha256": sha256(out),
        "numpy_version": np.__version__,
        "scipy_version": scipy.__version__,
        "threads": THREADS,
        **stats,
    }
    write_json(marker, meta)
    print(f"{label}: COMPLETE — {len(vals)} positive spectral components.", flush=True)
    print(json.dumps(stats, indent=2), flush=True)
    return meta


def self_test(np, eigh):
    rng = np.random.default_rng(2026)
    x = rng.normal(size=(12, 7))
    k = x @ x.T
    d = np.sqrt(np.diag(k))
    k /= d[:, None] * d[None, :]
    vals, vecs, stats = spectral(k, 5, np, eigh, unitig=True, progress=False)
    expected = np.linalg.eigvalsh(k)[-5:][::-1]
    np.testing.assert_allclose(vals, expected, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(k @ vecs, vecs * vals, rtol=1e-12, atol=1e-12)
    # Exercise slight asymmetry, positive filtering, and rejection of invalid input.
    a = np.diag([5.0, 3.0, 1.0, 0.0, -1.0])
    a[0, 1] = 1e-9
    v, q, _ = spectral(a, 5, np, eigh, progress=False)
    assert len(v) == 3
    np.testing.assert_allclose((a + a.T) / 2 @ q, q * v, atol=1e-12)
    bad = a.copy()
    bad[0, 1] = 0.1
    try:
        spectral(bad, 3, np, eigh, progress=False)
    except RuntimeError as exc:
        require("symmetric" in str(exc), "Unexpected failure on nonsymmetric test matrix.")
    else:
        raise RuntimeError("Nonsymmetric test matrix was not rejected.")
    print("SELF-TEST PASSED: spectral components agree with direct eigendecomposition.")
    print("Maximum scaled eigenpair residual:", stats["maximum_scaled_eigenpair_residual"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parent.parent,
                        help="Project root (default: parent of 01_Notebooks).")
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
    archive, unitig_path, binding = verify_sources(root)
    work = root / "02_Data/02_Analysis_Data/UMP_NB02_Local"
    work.mkdir(parents=True, exist_ok=True)
    require(shutil.disk_usage(work).free >= 5 * 1024**3,
            "Less than 5 GiB of free space on the analysis drive.")
    print(f"NumPy {np.__version__}; SciPy {scipy.__version__}; {THREADS} threads.", flush=True)
    print(f"Output directory: {work}", flush=True)
    with (work / ".UMP_NB02_Spectral.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError("Another NB02 spectral process is running.")
        reports = [
            run_one(label, member, archive, unitig_path, work, binding, np, scipy, eigh)
            for label, member in COMPONENTS
        ]
        summary = {
            "binding": binding,
            "status": "complete",
            "completed_at": dt.datetime.now().astimezone().isoformat(),
            "components": reports,
            "coordinate_definition": "F = V multiplied by the square roots of positive eigenvalues",
            "observed_MIC_read": False,
        }
        write_json(work / "UMP_NB02_Spectral_Complete.json", summary)
        print("\nSPECTRAL COMPONENTS COMPLETE:", work / "UMP_NB02_Spectral_Complete.json", flush=True)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nInterrupted. Verified completed components can be reused on rerun.", file=sys.stderr)
        sys.exit(130)
    except Exception as exc:
        print(f"\nSTOP: {exc}", file=sys.stderr)
        sys.exit(1)
