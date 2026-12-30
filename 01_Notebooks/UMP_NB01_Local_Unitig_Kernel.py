#!/usr/bin/env python3
"""UMP NB01: local, phenotype-independent whole-genome unitig processing.

Run --stage prepare only AFTER the original UMP download is complete.
Then --stage index and --stage kernel. Completed stages are verified/reused.
An interrupted genome extraction can resume; an interrupted Fulgor build or
kernel calculation must restart that stage. Failed run directories are kept.
No MC files or MIC records are modified or read. Requires NumPy for kernel.
"""
import argparse
import csv
import datetime as dt
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import resource
import shutil
import subprocess
import sys
import time
import zipfile

ROOT = Path(__file__).resolve().parent.parent / "02_Data/01_Reference_Data/Genome_Assemblies"
MAMBA = Path.home() / "ump_tools/bin/micromamba"
ENV = Path.home() / "ump_tools/fulgor_env"
SRC = Path.home() / "ump_tools/fulgor_src"
N = 9058
BATCH = 50
K = 31
M = 19
THREADS = 2
RAM_GIB = 6
ACCESSION = re.compile(r"GC[AF]_\d{9}\.\d+")
IDENTITY = ("model_c_row_index", "biosample", "assembly_accession")
FIELDS = (*IDENTITY, "fasta_filename", "fasta_sha256", "bases", "contigs")


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for data in iter(lambda: f.read(8 * 1024**2), b""):
            h.update(data)
    return h.hexdigest()


def get_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def put_json(path, data):
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def read_csv(path):
    with Path(path).open(newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def put_csv(path, rows, fields):
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    os.replace(tmp, path)


def ordered_identity(rows):
    rows = sorted(rows, key=lambda r: int(r["model_c_row_index"]))
    require(len(rows) == N, f"Expected {N} original strains; found {len(rows)}.")
    require([int(r["model_c_row_index"]) for r in rows] == list(range(N)),
            "Original MC row order is incomplete or duplicated.")
    require(all(r["biosample"] and ACCESSION.fullmatch(r["assembly_accession"]) for r in rows),
            "Invalid BioSample or exact versioned assembly accession.")
    for key in ("biosample", "assembly_accession"):
        require(len({r[key] for r in rows}) == N, f"Duplicate {key}.")
    return rows


def matches(a, b, keys):
    return all(str(a[key]) == str(b[key]) for key in keys)


def download_release(root):
    archive = root / "NCBI_ZIP_Archive"
    complete = archive / "UMP_Genome_Download_Complete.json"
    require(complete.is_file(), "Download not complete. Wait for its completion JSON.")
    marker = get_json(complete)
    require(marker["status"] == "complete", "Download release is not complete.")
    config = marker["configuration"]
    require(config["expected_strains"] == N and config["batch_size"] == BATCH,
            "Unexpected original archive dimensions.")
    require(config["include"] == "genome" and config["assembly_version"] == "all",
            "Unexpected archive configuration.")
    require(get_json(archive / "UMP_Archive_Configuration.json") == config,
            "Archive configuration differs from completion marker.")
    inventory = root / "UMP_NB01_Assembly_Inventory.csv"
    qc = archive / "UMP_Genome_Assembly_QC.csv"
    summary = archive / "UMP_Genome_Download_Summary.csv"
    require(digest(inventory) == config["inventory_sha256"], "Original inventory hash mismatch.")
    require(digest(qc) == marker["qc_sha256"], "Downloaded QC hash mismatch.")
    require(digest(summary) == marker["summary_sha256"], "Download summary hash mismatch.")
    s = read_csv(summary)
    require(len(s) == 1 and s[0]["status"] == "complete" and int(s[0]["verified_strains"]) == N
            and int(s[0]["completed_batches"]) == (N+BATCH-1)//BATCH,
            "Download summary does not confirm all strains and batches.")
    inventory_rows = ordered_identity(read_csv(inventory))
    qc_rows = ordered_identity(read_csv(qc))
    for i, (a, q) in enumerate(zip(inventory_rows, qc_rows)):
        require(matches(a, q, IDENTITY), f"QC identity mismatch at row {i}.")
        require(q["status"] == "verified" and q["reported_biosample"] == q["biosample"],
                f"Unverified genome at row {i}.")
        require(int(q["batch"]) == i//BATCH+1 and q["zip_file"] == f"Batch_{i//BATCH+1:03d}.zip",
                f"Unexpected batch at row {i}.")
        require(re.fullmatch(r"[0-9a-f]{64}", q["fasta_sha256"]) is not None,
                f"Missing FASTA checksum at row {i}.")
        require(3_000_000 <= int(q["bases"]) <= 8_000_000 and int(q["contigs"]) > 0,
                f"Assembly QC outside original bounds at row {i}.")
    bind = {"download_complete_sha256": digest(complete),
            "inventory_sha256": config["inventory_sha256"],
            "qc_sha256": marker["qc_sha256"], "strains": N}
    return archive, qc_rows, bind


def prepare(archive, qc_rows, work, binding):
    assemblies = work / "assemblies"
    assemblies.mkdir(exist_ok=True)
    manifest = work / "UMP_NB01_Strain_Order.csv"
    listing = work / "UMP_NB01_FASTA_List.txt"
    marker = work / "UMP_NB01_Prepare_Complete.json"
    records = []
    print("Preparing exact whole-genome FASTAs on the external drive.", flush=True)
    for start in range(0, N, BATCH):
        batch = start//BATCH+1
        rows = qc_rows[start:start+BATCH]
        receipt = get_json(archive / f"Batch_{batch:03d}.json")
        require(receipt["batch"] == batch and receipt["inventory_sha256"] == binding["inventory_sha256"],
                f"Batch {batch}: receipt/inventory mismatch.")
        require(receipt["requested"] == [q["assembly_accession"] for q in rows],
                f"Batch {batch}: requested accession list mismatch.")
        require(len(receipt["records"]) == len(rows), f"Batch {batch}: incomplete receipt.")
        archive_path = archive / f"Batch_{batch:03d}.zip"
        require(digest(archive_path) == receipt["zip_sha256"], f"Batch {batch}: ZIP checksum mismatch.")
        with zipfile.ZipFile(archive_path) as z:
            for q, receipt_row in zip(rows, receipt["records"]):
                require(matches(q, receipt_row, (*IDENTITY, "zip_file", "zip_member",
                                                "fasta_sha256", "status", "bases", "contigs",
                                                "reported_biosample")),
                        f"Batch {batch}: row receipt mismatch.")
                name = f'{int(q["model_c_row_index"]):05d}_{q["assembly_accession"]}.fna'
                target = assemblies / name
                if target.exists():
                    require(digest(target) == q["fasta_sha256"],
                            f"Existing FASTA checksum mismatch: {name}; investigate, not overwritten.")
                else:
                    tmp = target.with_name(target.name + ".partial")
                    with z.open(q["zip_member"]) as inp, tmp.open("wb") as out:
                        shutil.copyfileobj(inp, out, 8 * 1024**2)
                    require(digest(tmp) == q["fasta_sha256"], f"Extracted FASTA checksum mismatch: {name}.")
                    os.replace(tmp, target)
                records.append({**{key: q[key] for key in IDENTITY},
                                "fasta_filename": name, "fasta_sha256": q["fasta_sha256"],
                                "bases": q["bases"], "contigs": q["contigs"]})
        print(f"Batch {batch:03d}: {len(records):,}/{N:,} FASTAs verified", flush=True)
    require(len(records) == N, "Assembly extraction incomplete.")
    put_csv(manifest, records, FIELDS)
    tmp = listing.with_name(listing.name + ".tmp")
    tmp.write_text("".join(str(assemblies / r["fasta_filename"]) + "\n" for r in records))
    os.replace(tmp, listing)
    put_json(marker, {"binding": binding, "strains": N, "manifest_sha256": digest(manifest),
                      "list_sha256": digest(listing)})
    print("PREPARE COMPLETE:", manifest, flush=True)


def check_prepared(work, binding, qc_rows, verify_fastas=False):
    marker_path = work / "UMP_NB01_Prepare_Complete.json"
    require(marker_path.is_file(), "Run --stage prepare first.")
    marker = get_json(marker_path)
    require(marker["binding"] == binding and marker["strains"] == N,
            "Prepared release belongs to another download.")
    manifest = work / "UMP_NB01_Strain_Order.csv"
    listing = work / "UMP_NB01_FASTA_List.txt"
    require(digest(manifest) == marker["manifest_sha256"] and digest(listing) == marker["list_sha256"],
            "Prepared release manifest or input list has changed.")
    rows = read_csv(manifest)
    require(len(rows) == N, "Prepared manifest incomplete.")
    expected_paths = []
    for i, (a, q) in enumerate(zip(rows, qc_rows)):
        require(matches(a, q, (*IDENTITY, "fasta_sha256", "bases", "contigs")),
                f"Prepared identity mismatch at row {i}.")
        fname = f'{i:05d}_{q["assembly_accession"]}.fna'
        require(a["fasta_filename"] == fname, "Unexpected FASTA filename.")
        f = work / "assemblies" / fname
        require(f.is_file(), f"Missing prepared FASTA: {f}")
        if verify_fastas:
            require(digest(f) == q["fasta_sha256"], f"Prepared FASTA checksum mismatch: {fname}")
        expected_paths.append(str(f))
        if verify_fastas and (i+1) % 500 == 0:
            print(f"Reverified {i+1:,}/{N:,} extracted FASTAs", flush=True)
    require(listing.read_text().splitlines() == expected_paths, "FASTA list order differs from MC.")
    return rows, marker


def get_fulgor():
    exe = SRC / "build/fulgor"
    require(MAMBA.is_file() and ENV.is_dir() and exe.is_file(), "Compiled Fulgor environment not found.")
    return [str(MAMBA), "run", "-p", str(ENV), str(exe)]


def run_logged(cmd, log):
    print("Running Fulgor; log:", log, flush=True)
    with log.open("w", encoding="utf-8") as f:
        f.write(json.dumps(cmd) + "\n")
        f.flush()
        # Inherit terminal stdout so that progress is visible; tee both streams.
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                text=True, errors="replace", bufsize=1)
        try:
            for line in proc.stdout:
                print(line, end="", flush=True)
                f.write(line)
                f.flush()
            rc = proc.wait()
        except KeyboardInterrupt:
            proc.terminate()
            try:
                proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
            raise
    require(rc == 0, f"Fulgor exited {rc}; inspect {log}.")


def new_run(work, name):
    d = work / (name + "_" + dt.datetime.now().strftime("%Y%m%dT%H%M%S%f"))
    d.mkdir()
    return d


def raise_fd_limit():
    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    target = 16384 if hard == resource.RLIM_INFINITY else min(16384, hard)
    if soft < target:
        try:
            resource.setrlimit(resource.RLIMIT_NOFILE, (target, hard))
        except (ValueError, OSError):
            pass
    soft, _ = resource.getrlimit(resource.RLIMIT_NOFILE)
    print("Open-file limit:", soft, flush=True)
    require(soft >= 2048 or soft == resource.RLIM_INFINITY,
            "File-descriptor limit below 2048; adjust before Fulgor construction.")


def index(work, binding, qc_rows):
    _, prepare_marker = check_prepared(work, binding, qc_rows, verify_fastas=True)
    marker = work / "UMP_NB01_Index_Complete.json"
    if marker.exists():
        verify_index(work, binding, prepare_marker)
        print("INDEX COMPLETE: reusing verified Fulgor index.", flush=True)
        return
    raise_fd_limit()
    cmd = get_fulgor()
    run = new_run(work, "index")
    tmp = run / "tmp"
    tmp.mkdir()
    base = run / "UMP_Whole_Genome"
    source_commit = subprocess.check_output(["git", "-C", str(SRC), "rev-parse", "HEAD"], text=True).strip()
    tool_help = subprocess.check_output(cmd + ["help"], text=True, stderr=subprocess.STDOUT)
    require("v4.2.0" in tool_help, "Fulgor differs from verified version 4.2.0.")
    run_logged(cmd + ["build", "-l", str(work / "UMP_NB01_FASTA_List.txt"),
                      "-o", str(base), "-k", str(K), "-m", str(M),
                      "-d", str(tmp), "-g", str(RAM_GIB), "-t", str(THREADS),
                      "--check"], run / "Fulgor_Build.log")
    fur = base.with_suffix(".fur")
    require(fur.is_file() and fur.stat().st_size > 0, "Expected non-empty Fulgor .fur output absent.")
    r = {"binding": binding, "prepare_manifest_sha256": prepare_marker["manifest_sha256"],
         "index_path": str(fur.relative_to(work)), "index_sha256": digest(fur),
         "fulgor_version": "4.2.0", "source_git_commit": source_commit, "k": K, "m": M,
         "threads": THREADS, "ram_gib": RAM_GIB, "built_in_check_requested": True}
    put_json(marker, r)
    print("INDEX COMPLETE:", fur, flush=True)


def verify_index(work, binding, prepare_marker):
    marker = work / "UMP_NB01_Index_Complete.json"
    require(marker.is_file(), "Run --stage index first.")
    r = get_json(marker)
    require(r["binding"] == binding and r["prepare_manifest_sha256"] == prepare_marker["manifest_sha256"]
            and r["k"] == K and r["m"] == M and r["fulgor_version"] == "4.2.0",
            "Index release does not match prepared cohort or agreed settings.")
    fur = work / r["index_path"]
    require(digest(fur) == r["index_sha256"], "Fulgor index checksum mismatch.")
    return r, fur


def verify_dump(work, binding, index_marker):
    marker = work / "UMP_NB01_Dump_Complete.json"
    require(marker.is_file(), "Fulgor dump marker is absent.")
    d = get_json(marker)
    require(d["binding"] == binding and d["index_sha256"] == index_marker["index_sha256"],
            "Dump belongs to a different Fulgor index.")
    run = work / d["run_dir"]
    for name, sha in d["files"].items():
        require(digest(run / name) == sha, f"Dump file checksum mismatch: {name}")
    return run / "UMP_Dump"


def dump(work, binding, index_marker, fur):
    if (work / "UMP_NB01_Dump_Complete.json").exists():
        return verify_dump(work, binding, index_marker)
    run = new_run(work, "dump")
    base = run / "UMP_Dump"
    run_logged(get_fulgor() + ["dump", "-i", str(fur), "-o", str(base)], run / "Fulgor_Dump.log")
    names = [f"UMP_Dump.{s}" for s in ("unitigs.fa", "color_sets.txt", "filenames.txt", "metadata.txt")]
    hashes = {}
    for name in names:
        f = run / name
        require(f.is_file() and f.stat().st_size > 0, f"Missing Fulgor dump output: {name}")
        hashes[name] = digest(f)
    put_json(work / "UMP_NB01_Dump_Complete.json",
             {"binding": binding, "index_sha256": index_marker["index_sha256"],
              "run_dir": run.name, "files": hashes})
    return base


def numpy_module():
    # Limit BLAS worker threads before NumPy imports its numerical libraries.
    for key in ("OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OMP_NUM_THREADS",
                "MKL_NUM_THREADS", "BLIS_NUM_THREADS"):
        os.environ[key] = str(THREADS)
    try:
        import numpy as np
    except ImportError:
        raise RuntimeError("NumPy is required for --stage kernel. Install it in the Python environment used to run this script.")
    return np


class WeightedGram:
    """Exact feature multiplicity, no dense strain x unitig matrix.

    For sparse presence patterns or sparse ABSENCE patterns, add integer
    weights directly. Complementing a binary feature negates its centred
    vector, so its centred outer product is unchanged. Dense patterns use
    512-column weighted blocks and float64 BLAS.
    """
    def __init__(self, np, n, block=512, sparse=64):
        self.np, self.n, self.block, self.sparse = np, n, block, sparse
        self.G = np.zeros((n, n), dtype=np.float64)
        self.B = np.zeros((n, block), dtype=np.float64)
        self.pos = 0
        self.variable = self.invariant = self.sparse_patterns = self.dense_patterns = 0

    def add(self, ids, count):
        np, n = self.np, self.n
        require(count >= 0, "Negative unitig multiplicity.")
        if count == 0:
            return
        ids = np.asarray(ids, dtype=np.intp)
        size = len(ids)
        if size == 0 or size == n:
            self.invariant += count
            return
        self.variable += count
        if n-size <= self.sparse and n-size < size:
            mask = np.ones(n, dtype=bool)
            mask[ids] = False
            ids = np.nonzero(mask)[0]
            size = len(ids)
        if size <= self.sparse:
            self.G[np.ix_(ids, ids)] += count
            self.sparse_patterns += 1
        else:
            self.B[ids, self.pos] = np.sqrt(float(count))
            self.pos += 1
            self.dense_patterns += 1
            if self.pos == self.block:
                self.flush()

    def flush(self):
        if self.pos:
            X = self.B[:, :self.pos]
            self.G += X @ X.T
            self.B[:, :self.pos] = 0.0
            self.pos = 0

    def finish(self):
        np, n, G = self.np, self.n, self.G
        self.flush()
        require(self.variable > 0, "No variable unitigs.")
        # J G J, with J = I - 11^T / n.
        means = G.mean(axis=1)
        grand = means.mean()
        G -= means[:, None]
        G -= means[None, :]
        G += grand
        diag = np.diag(G).copy()
        require(np.all(np.isfinite(diag)) and np.all(diag > 0),
                "A strain has a zero/nonpositive centred unitig-vector norm.")
        scale = np.sqrt(diag)
        G /= scale[:, None]
        G /= scale[None, :]
        return G, diag


def file_metadata(path):
    values = {}
    for line in path.read_text().splitlines():
        if "=" in line:
            key, value = line.split("=", 1)
            values[key.strip()] = int(value.strip())
    return values


def count_unitigs(base, meta, np):
    suffix = str(base) + ".unitigs.fa"
    counts = np.zeros(meta["num_color_sets"], dtype=np.int64)
    units = windows = 0
    cid = None
    length = 0
    with open(suffix, encoding="ascii") as f:
        for line in f:
            line = line.strip()
            if line.startswith(">"):
                if cid is not None:
                    require(length >= K, "Unitig shorter than k.")
                    windows += length-K+1
                match = re.search(r"color_set_id=(\d+)", line)
                require(match is not None, "Invalid unitig colour-set header.")
                new = int(match.group(1))
                require(0 <= new < len(counts), "Unknown colour-set identifier.")
                require(cid is None or new >= cid, "Unitigs not sorted by colour set as documented.")
                cid, length = new, 0
                counts[cid] += 1
                units += 1
            elif line:
                require(cid is not None, "Sequence before the first FASTA header.")
                require(re.fullmatch(r"[ACGTacgt]+", line) is not None, "Invalid unitig sequence.")
                length += len(line)
        require(cid is not None and length >= K, "Empty or incomplete unitig FASTA.")
        windows += length-K+1
    require(units == meta["num_unitigs"], "Unitig count disagrees with Fulgor metadata.")
    require(windows == meta["num_kmers"], "Unitig 31-mer count disagrees with Fulgor metadata.")
    return counts, int(units), int(windows)


def build_kernel(work, binding, qc_rows):
    np = numpy_module()
    rows, prepare_marker = check_prepared(work, binding, qc_rows)
    index_marker, fur = verify_index(work, binding, prepare_marker)
    final = work / "UMP_NB01_Kernel_Complete.json"
    out = work / "UMP_NB01_Unitig_Kernel.npy"
    stats_path = work / "UMP_NB01_Unitig_Kernel_Summary.json"
    counts_path = work / "UMP_NB01_Unitig_Pattern_Multiplicities.npy"
    if final.exists():
        r = get_json(final)
        require(r["binding"] == binding and r["index_sha256"] == index_marker["index_sha256"],
                "Existing kernel belongs to a different index.")
        for f in (out, stats_path, counts_path):
            require(digest(f) == r["files"][f.name], f"Kernel artifact checksum mismatch: {f.name}")
        print("KERNEL COMPLETE: reusing verified output.", flush=True)
        return
    base = dump(work, binding, index_marker, fur)
    meta = file_metadata(Path(str(base) + ".metadata.txt"))
    require(meta["k"] == K and meta["num_colors"] == N and meta["num_unitigs"] > 0,
            "Fulgor metadata does not match the agreed dimensions.")
    names = Path(str(base) + ".filenames.txt").read_text().splitlines()
    mapping = {a["fasta_filename"]: i for i, a in enumerate(rows)}
    require(len(names) == N, "Fulgor filename count differs from MC.")
    try:
        color_to_row = np.array([mapping[Path(name).name] for name in names], dtype=np.intp)
    except KeyError as e:
        raise RuntimeError(f"Unrecognized Fulgor input filename: {e}") from e
    require(np.array_equal(np.sort(color_to_row), np.arange(N)),
            "Fulgor color-to-MC mapping is incomplete or duplicated.")
    counts, total_units, windows = count_unitigs(base, meta, np)
    print(f"{total_units:,} unitigs; {windows:,} 31-mers; {len(counts):,} colour sets.", flush=True)
    gram = WeightedGram(np, N)
    started = time.monotonic()
    seen = 0
    with Path(str(base) + ".color_sets.txt").open(encoding="ascii") as f:
        for cid, line in enumerate(f):
            require(cid < len(counts), "More colour sets than metadata.")
            fields = line.split()
            require(fields and fields[0].startswith("size="), "Malformed colour-set line.")
            size = int(fields[0].split("=")[1])
            ids = np.fromiter((int(x) for x in fields[1:]), dtype=np.intp, count=len(fields)-1)
            require(size == len(ids) and size > 0 and np.all((ids >= 0) & (ids < N))
                    and (size <= 1 or np.all(ids[1:] > ids[:-1])),
                    "Invalid colour membership or duplicate strain.")
            gram.add(color_to_row[ids], int(counts[cid]))
            seen += 1
            if seen % 10000 == 0 or seen == len(counts):
                print(f"Colour sets {seen:,}/{len(counts):,}; "
                      f"elapsed {(time.monotonic()-started)/60:.1f} min", flush=True)
    require(seen == len(counts), "Fewer colour sets than metadata.")
    G, diag = gram.finish()
    require(gram.variable + gram.invariant == total_units, "Lost unitig multiplicity.")
    max_asym = 0.0
    minval = 1.0
    maxval = -1.0
    for i in range(0, N, 256):
        block = G[i:i+256]
        require(np.all(np.isfinite(block)), "Non-finite kernel value.")
        max_asym = max(max_asym, float(np.max(np.abs(block-G[:, i:i+256].T))))
        minval = min(minval, float(block.min()))
        maxval = max(maxval, float(block.max()))
    require(max_asym < 1e-9 and np.allclose(np.diag(G), 1, atol=1e-9, rtol=0)
            and minval >= -1-1e-9 and maxval <= 1+1e-9,
            "Kernel symmetry, diagonal or range validation failed.")
    # PSD follows from the weighted Gram construction; this is a numerical spot check,
    # not a full eigenvalue decomposition of the large kernel.
    rng = np.random.default_rng(42)
    qforms = []
    for _ in range(8):
        v = rng.standard_normal(N)
        qforms.append(float(v @ (G @ v)))
    require(min(qforms) >= -1e-7, "Kernel quadratic-form check failed.")
    for f, a in ((out, G), (counts_path, counts)):
        tmp = f.with_name(f.name + ".tmp")
        with tmp.open("wb") as fp:
            np.save(fp, a, allow_pickle=False)
        os.replace(tmp, f)
    stats = {"status": "complete", "strains": N, "k": K, "m": M,
             "unitigs": total_units, "variable_unitigs": gram.variable,
             "invariant_unitigs": gram.invariant, "distinct_color_sets": len(counts),
             "used_color_sets": int(np.count_nonzero(counts)),
             "sparse_patterns": gram.sparse_patterns, "dense_patterns": gram.dense_patterns,
             "distinct_31mers": windows, "min_centered_squared_norm": float(diag.min()),
             "maximum_asymmetry": max_asym, "kernel_min": minval, "kernel_max": maxval,
             "kernel_diagonal_min": float(np.diag(G).min()),
             "kernel_diagonal_max": float(np.diag(G).max()),
             "minimum_test_quadratic_form": min(qforms), "dtype": str(G.dtype),
             "kernel_shape": list(G.shape), "numpy_version": np.__version__,
             "elapsed_minutes_kernel": (time.monotonic()-started)/60,
             "unitig_definition": "Fulgor color-consistent unitigs; equal weight per variable unitig",
             "multiplicity": "retained; complement for sparse absent side preserves centered Gram",
             "psd_check": "Gram construction plus eight numerical quadratic forms, not full eigenspectrum"}
    put_json(stats_path, stats)
    put_json(final, {"binding": binding, "index_sha256": index_marker["index_sha256"],
                     "strain_order_sha256": prepare_marker["manifest_sha256"],
                     "files": {f.name: digest(f) for f in (out, stats_path, counts_path)}})
    print(json.dumps(stats, indent=2), flush=True)
    print("KERNEL COMPLETE:", out, flush=True)


def self_test():
    np = numpy_module()
    # Include multiple weights, sparse presence, sparse absence, dense patterns,
    # a zero-multiplicity pattern and an invariant pattern; compare to expansion.
    n = 7
    patterns = [
        ([0], 3), ([1, 2, 3, 4, 5, 6], 2), ([1, 2, 3], 7),
        ([0, 2, 4, 6], 4), ([0, 1, 2, 3, 4, 5, 6], 5),
        ([4, 5], 6), ([6], 0), ([1, 3, 5], 1)
    ]
    g = WeightedGram(np, n, block=2, sparse=1)
    full = []
    for ids, count in patterns:
        g.add(ids, count)
        v = np.zeros(n)
        v[ids] = 1
        full.extend([v.copy() for _ in range(count)])
    actual, diag = g.finish()
    U = np.column_stack(full)
    U -= U.mean(axis=0)
    norms = np.linalg.norm(U, axis=1)
    expected = (U @ U.T) / norms[:, None] / norms[None, :]
    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(diag, norms**2, rtol=1e-12, atol=1e-12)
    require(g.invariant == 5 and g.variable == U.shape[1]-5 and g.dense_patterns > 0
            and g.sparse_patterns > 0, "Self-test failed to exercise expected calculation paths.")
    print("SELF-TEST PASSED: weighted kernel equals expanded unitig matrix.")
    print("Maximum absolute difference:", float(np.max(np.abs(actual-expected))))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--stage", choices=("prepare", "index", "kernel", "all"), default="prepare")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return
    root = args.root.expanduser().resolve()
    require(root.is_dir(), "Genome_Assemblies directory unavailable.")
    if (sys.platform == "darwin" and len(root.parts) >= 3 and root.parts[1] == "Volumes"):
        require(Path(*root.parts[:3]).is_mount(), "External drive not mounted; no local write.")
    archive, qc_rows, binding = download_release(root)
    work = root.parent.parent / "02_Analysis_Data/UMP_NB01_Local"
    work.mkdir(parents=True, exist_ok=True)
    require(shutil.disk_usage(work).free >= 100*10**9, "Less than 100 GB free; inspect external drive capacity.")
    print(f"Verified complete original download: {N:,} strains. Work: {work}", flush=True)
    print(f"External free space: {shutil.disk_usage(work).free/10**9:.1f} GB", flush=True)
    with (work / ".UMP_NB01_Local.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError("Another UMP NB01 local process is running.")
        if args.stage in ("prepare", "all"):
            prepare(archive, qc_rows, work, binding)
        if args.stage in ("index", "all"):
            index(work, binding, qc_rows)
        if args.stage in ("kernel", "all"):
            build_kernel(work, binding, qc_rows)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nInterrupted: verified prior stages retained; rerun the same stage.", file=sys.stderr)
        sys.exit(130)
    except Exception as exc:
        print(f"\nSTOP: {exc}", file=sys.stderr)
        sys.exit(1)
