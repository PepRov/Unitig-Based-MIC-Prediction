#!/usr/bin/env python3
"""Recover a failed original 50-assembly batch using smaller exact-accession ZIPs.

Stop the main downloader before using this script. Save in Genome_Assemblies,
alongside the corrected UMP_Download_Reference_Assemblies.py. The original
download inventory, 50-assembly batch boundaries, and earlier verified ZIPs
are unchanged. A reconstructed ZIP contains only the original requested
whole-genome FASTAs and their exact NCBI assembly-report entries; original
subgroup ZIPs and checksums are retained for provenance. The normal downloader
will independently revalidate the reconstructed ZIP and create its own receipt.
"""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import zipfile

DEFAULT_ROOT = Path(__file__).resolve().parent


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def load_original(root):
    p = root / "UMP_Download_Reference_Assemblies.py"
    require(p.is_file(), f"Corrected original downloader not found: {p}")
    require("_from_genomic.fna" in p.read_text(), "Original FASTA filter must first be corrected.")
    spec = importlib.util.spec_from_file_location("ump_original_downloader", p)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    require(m.N == 9058 and m.BATCH_SIZE == 50, "Unexpected original downloader configuration.")
    return m


def part_acquire(m, datasets, directory, batch, part, rows, inventory_sha):
    stem = f"Part_{part:03d}"
    p = directory / (stem + ".zip")
    receipt = directory / (stem + ".json")
    wanted = [r["assembly_accession"] for r in rows]
    if receipt.exists():
        r = json.loads(receipt.read_text())
        require(p.is_file() and r["requested"] == wanted and r["inventory_sha256"] == inventory_sha,
                f"{stem}: existing receipt or requested accessions differ.")
        require(m.sha256(p) == r["zip_sha256"], f"{stem}: existing ZIP checksum mismatch.")
        records, _ = m.verify_zip(p, rows, batch)
        require(records == r["records"], f"{stem}: existing QC receipt mismatch.")
        print(f"{stem}: {len(rows)} reverified genomes", flush=True)
        return p, records
    if not p.exists():
        accfile = directory / (stem + "_accessions.txt")
        accfile.write_text("\n".join(wanted) + "\n")
        temp = directory / (stem + ".partial.zip")
        log = directory / (stem + ".log")
        cmd = [str(datasets), "download", "genome", "accession",
               "--inputfile", str(accfile), "--include", "genome",
               "--assembly-version", "all", "--no-progressbar",
               "--filename", str(temp)]
        for attempt in range(1, 6):
            temp.unlink(missing_ok=True)
            print(f"{stem}: downloading {len(rows)} exact accessions, attempt {attempt}/5", flush=True)
            with log.open("a", encoding="utf-8") as f:
                f.write(f"\nAttempt {attempt}, {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
                f.flush()
                try:
                    result = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, timeout=900)
                    rc = result.returncode
                except subprocess.TimeoutExpired:
                    rc = 124
                    f.write("\nDownload exceeded 15-minute timeout.\n")
            if rc == 0 and temp.is_file():
                break
            if attempt < 5:
                delay = min(30 * 2**(attempt-1), 180)
                print(f"{stem}: NCBI failure; retry in {delay}s", flush=True)
                time.sleep(delay)
        else:
            raise RuntimeError(f"{stem} failed all 5 attempts. Verified parts retained. See {log}.")
        # Never retry/substitute on an identity or assembly QC failure.
        try:
            records, _ = m.verify_zip(temp, rows, batch)
        except Exception:
            failed = directory / f"{stem}.qc_failed_{time.time_ns()}.zip"
            os.replace(temp, failed)
            print("Unverified part retained:", failed, flush=True)
            raise
        os.replace(temp, p)
    else:
        records, _ = m.verify_zip(p, rows, batch)
    m.put_json(receipt, {"batch": batch, "part": part, "inventory_sha256": inventory_sha,
                         "requested": wanted, "zip_sha256": m.sha256(p), "records": records})
    print(f"{stem}: {len(records)} verified genomes", flush=True)
    return p, records


def combine(m, archive, batch, rows, parts, inventory_sha):
    target = archive / f"Batch_{batch:03d}.zip"
    receipt = target.with_suffix(".json")
    require(not target.exists() and not receipt.exists(),
            "Target archive/receipt already exists; use normal downloader rather than overwriting.")
    pending = target.with_name(target.stem + ".reconstructed.partial.zip")
    reports = []
    original_records = []
    part_sources = []
    members = set()
    with zipfile.ZipFile(pending, "w", compression=zipfile.ZIP_DEFLATED,
                         compresslevel=3, allowZip64=True) as dst:
        for source, records in parts:
            part_sources.append({"path": str(source.relative_to(archive)), "sha256": m.sha256(source),
                                 "accessions": [r["assembly_accession"] for r in records]})
            with zipfile.ZipFile(source) as z:
                names = [p for p in z.namelist() if Path(p).name == "assembly_data_report.jsonl"]
                require(len(names) == 1, f"{source.name}: no unique assembly data report.")
                raw = {}
                for line in z.read(names[0]).splitlines():
                    if line.strip():
                        a = json.loads(line).get("accession")
                        if a:
                            require(a not in raw, f"Duplicate metadata accession {a}.")
                            raw[a] = line
                for r in records:
                    a, member = r["assembly_accession"], r["zip_member"]
                    require(a in raw and member not in members, f"Missing metadata or repeated genome: {a}")
                    reports.append(raw[a])
                    members.add(member)
                    original_records.append(r)
                    with z.open(member) as src, dst.open(member, "w", force_zip64=True) as out:
                        shutil.copyfileobj(src, out, 8 * 1024**2)
        dst.writestr("ncbi_dataset/data/assembly_data_report.jsonl", b"\n".join(reports) + b"\n")
    actual, extra = m.verify_zip(pending, rows, batch)
    require(actual == original_records and not extra, "Reconstructed ZIP failed exact part/whole verification.")
    require(len(actual) == len(rows), "Reconstructed batch incomplete.")
    provenance = archive / f"Batch_{batch:03d}_reconstructed_provenance.json"
    m.put_json(provenance, {"batch": batch, "status": "verified_reconstruction",
                            "inventory_sha256": inventory_sha, "zip_sha256": m.sha256(pending),
                            "requested": [r["assembly_accession"] for r in rows],
                            "source_parts": part_sources,
                            "note": "Lossless repackaging of requested FASTA bytes and source assembly-report records; original subgroup ZIPs retained."})
    require(not target.exists() and not receipt.exists(), "Target unexpectedly appeared; stop.")
    os.replace(pending, target)
    print(f"RECOVERED: Batch {batch:03d}, {len(actual)} exact verified assemblies.")
    print("Reconstructed ZIP:", target)
    print("Provenance:", provenance)
    print("Run the original downloader again; it will independently revalidate and receipt this batch.")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--batch", type=int, required=True)
    ap.add_argument("--group-size", type=int, default=10)
    ap.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    args = ap.parse_args()
    root = args.root.expanduser().resolve()
    require(root.is_dir(), "Genome_Assemblies folder unavailable.")
    require(not (sys.platform == "darwin" and len(root.parts) >= 3 and root.parts[1] == "Volumes") or Path(*root.parts[:3]).is_mount(),
            "External drive not mounted.")
    require(1 <= args.group_size < 50, "Group size must be between 1 and 49.")
    m = load_original(root)
    datasets = m.DEFAULT_DATASETS.expanduser().resolve()
    require(datasets.is_file() and os.access(datasets, os.X_OK), "NCBI datasets executable unavailable.")
    archive = root / "NCBI_ZIP_Archive"
    inventory = root / "UMP_NB01_Assembly_Inventory.csv"
    inventory_sha = m.sha256(inventory)
    config = json.loads((archive / "UMP_Archive_Configuration.json").read_text())
    require(config == {"inventory_sha256": inventory_sha, "expected_strains": 9058,
                       "batch_size": 50, "include": "genome", "assembly_version": "all"},
            "Existing archive configuration or original inventory changed.")
    all_rows = m.inventory_rows(inventory)
    total_batches = (len(all_rows)+49)//50
    require(1 <= args.batch <= total_batches, "Invalid batch number.")
    batch = args.batch
    selected = all_rows[(batch-1)*50:batch*50]
    require(all((archive / f"Batch_{j:03d}.json").is_file() and
                (archive / f"Batch_{j:03d}.zip").is_file() for j in range(1, batch)),
            "An earlier batch is incomplete; resume normal downloader first.")
    target = archive / f"Batch_{batch:03d}.zip"
    require(not target.exists() and not target.with_suffix(".json").exists(),
            "Target archive already exists. Run normal downloader; do not overwrite it.")
    # Use precisely the existing original lock; never delete another process's lock.
    lock = archive / "UMP_Download.lock"
    require(not lock.exists(), "Main downloader lock exists. Stop the main downloader before recovery.")
    fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    with os.fdopen(fd, "w") as f:
        f.write(str(os.getpid()) + "\n")
    try:
        directory = archive / f"Batch_{batch:03d}_Recovery" / f"groups_{args.group_size:02d}"
        directory.mkdir(parents=True, exist_ok=True)
        print(f"Recovering Batch {batch:03d}: {len(selected)} exact accessions in groups of {args.group_size}.")
        parts = []
        for start in range(0, len(selected), args.group_size):
            parts.append(part_acquire(m, datasets, directory, batch, start//args.group_size+1,
                                      selected[start:start+args.group_size], inventory_sha))
        combine(m, archive, batch, selected, parts, inventory_sha)
    finally:
        lock.unlink(missing_ok=True)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nInterrupted; verified subgroups retained. Rerun the same recovery command.", file=sys.stderr)
        sys.exit(130)
    except Exception as exc:
        print("\nSTOP:", exc, file=sys.stderr)
        sys.exit(1)
