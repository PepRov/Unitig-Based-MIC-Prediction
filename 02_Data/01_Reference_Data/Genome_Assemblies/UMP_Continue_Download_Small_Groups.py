#!/usr/bin/env python3
"""Continue UMP's existing 9058-assembly archive with ten-genome requests.

Place beside the CORRECTED original downloader and the tested batch-recovery
script in Genome_Assemblies. Use this script INSTEAD OF the original downloader
while finishing the remaining downloads. Do not run two downloaders at once.

The original downloader still owns the lock, inventory, batch boundaries,
receipts and final release. Existing verified 50-genome ZIPs are reused.
Each new 50-genome batch is acquired as five resumable groups of ten using the
previously tested recovery functions, then reconstructed and revalidated by
the original downloader. The last batch may have fewer than 50 genomes.
Only exact, originally selected genomes are accepted.
"""
import argparse
import importlib.util
import os
from pathlib import Path
import sys
import time


ROOT = Path(__file__).resolve().parent
GROUP_SIZE = 10


def load_recovery(root):
    path = root / "UMP_Recover_Failed_Batch.py"
    if not path.is_file():
        raise RuntimeError(f"Recovery script not found: {path}")
    spec = importlib.util.spec_from_file_location("ump_recovery", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def install_small_group_acquire(original, recovery, group_size=GROUP_SIZE):
    """Keep the original main/lock/release code; replace only new ZIP acquisition."""
    old_acquire = original.acquire

    def acquire(datasets, version, out, rows, batch, config):
        stem = f"Batch_{batch:03d}"
        zip_path = out / f"{stem}.zip"
        receipt = out / f"{stem}.json"

        # The original function verifies all receipts, checksums and identities.
        # It also verifies a completed but unreceipted reconstructed ZIP.
        if receipt.exists() or zip_path.exists():
            return old_acquire(datasets, version, out, rows, batch, config)

        # We are called inside original.main(), with its exclusive archive lock.
        # Do NOT call recovery.main(), which would try to acquire that lock again.
        directory = out / f"{stem}_Recovery" / f"groups_{group_size:02d}"
        directory.mkdir(parents=True, exist_ok=True)
        print(f"\n{stem}: acquiring {len(rows)} exact assemblies in groups of {group_size}.", flush=True)
        parts = []
        for start in range(0, len(rows), group_size):
            part = start // group_size + 1
            subgroup = rows[start:start + group_size]
            p, records = recovery.part_acquire(
                original, datasets, directory, batch, part, subgroup,
                config["inventory_sha256"]
            )
            parts.append((p, records))
            # A short pause between requests avoids rapid consecutive polling.
            if start + group_size < len(rows):
                time.sleep(2)

        # Preserve the smaller raw NCBI ZIPs and provenance. Repack only exact
        # requested FASTAs and their assembly-report entries, without altering
        # any FASTA bytes, and independently verify the result.
        recovery.combine(original, out, batch, rows, parts, config["inventory_sha256"])

        print("Automatic continuation: revalidating reconstructed batch now; no manual restart required.", flush=True)
        verified, _ = old_acquire(datasets, version, out, rows, batch, config)
        return verified, "downloaded"

    original.acquire = acquire
    return original


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, default=ROOT)
    ap.add_argument("--datasets", type=Path, default=Path.home() / "ncbi_tools/datasets")
    args = ap.parse_args()
    root = args.root.expanduser().resolve()
    if (sys.platform == "darwin" and len(root.parts) >= 3 and root.parts[1] == "Volumes") and not Path(*root.parts[:3]).is_mount():
        raise RuntimeError("External drive is not mounted.")
    recovery = load_recovery(root)
    original = recovery.load_original(root)
    if (root / "NCBI_ZIP_Archive/UMP_Download.lock").exists():
        raise RuntimeError("Download lock exists. Stop the active downloader before switching.")
    install_small_group_acquire(original, recovery)
    print("Small-group download mode: 10 assemblies per NCBI request.", flush=True)
    print("Original 50-assembly archive boundaries and all verification checks are unchanged.", flush=True)
    # Delegate to the original release code and its argument parser.
    old_argv = sys.argv[:]
    try:
        sys.argv = [str(root / "UMP_Download_Reference_Assemblies.py"),
                    "--root", str(root), "--datasets", str(args.datasets.expanduser())]
        original.main()
    finally:
        sys.argv = old_argv


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nInterrupted. Verified batches/subgroups retained. Rerun this same script.", file=sys.stderr)
        sys.exit(130)
    except Exception as exc:
        print("\nSTOP:", exc, file=sys.stderr)
        sys.exit(1)
