#!/usr/bin/env python3
"""Archive exact versioned MC reference assemblies on an external drive.

No MICs or modelling are performed. The script requires the original 9058-row
UMP_NB01_Assembly_Inventory.csv, downloads only genomic FASTA data packages,
and keeps a checksummed, resumable archive. Python standard library only.

NCBI CLI documentation:
https://www.ncbi.nlm.nih.gov/datasets/docs/v2/reference-docs/command-line/datasets/download/genome/datasets_download_genome_accession/
"""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time
import zipfile

DEFAULT_ROOT = Path(__file__).resolve().parent
DEFAULT_DATASETS = Path.home() / 'ncbi_tools' / 'datasets'
N = 9058
BATCH_SIZE = 50
ACC_RE = re.compile(r'GC[AF]_\d{9}\.\d+')
DNA_RE = re.compile(rb'[ACGTRYSWKMBDHVNacgtryswkmbdhvn]+')
MB = 10**6

def require(ok, message):
    if not ok:
        raise RuntimeError(message)

def sha256(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(8 * 1024**2), b''):
            h.update(chunk)
    return h.hexdigest()

def put_json(path, obj):
    temp = path.with_name(path.name + '.tmp')
    temp.write_text(json.dumps(obj, indent=2, sort_keys=True) + '\n')
    os.replace(temp, path)

def put_csv(path, rows, fields):
    temp = path.with_name(path.name + '.tmp')
    with temp.open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    os.replace(temp, path)

def inventory_rows(path):
    with path.open('r', newline='', encoding='utf-8-sig') as f:
        reader = csv.DictReader(f)
        keys = ('model_c_row_index', 'biosample', 'assembly_accession')
        require(set(keys) <= set(reader.fieldnames or []),
                'Inventory lacks the required original MC columns.')
        rows = [{k: r[k] for k in keys} for r in reader]
    rows.sort(key=lambda r: int(r['model_c_row_index']))
    require(len(rows) == N, f'Expected {N} original MC strains, found {len(rows)}.')
    require([int(r['model_c_row_index']) for r in rows] == list(range(N)),
            'Original MC row indices are missing, duplicated or not zero-based.')
    require(all(r['biosample'] and r['biosample'] == r['biosample'].strip() and
                ACC_RE.fullmatch(r['assembly_accession']) for r in rows),
            'Missing BioSample or non-exact/versionless accession.')
    require(len({r['biosample'] for r in rows}) == N and
            len({r['assembly_accession'] for r in rows}) == N,
            'Duplicate original BioSamples or assembly accessions.')
    return rows

def check_fasta(z, member, expect_bp):
    h = hashlib.sha256()
    bp = contigs = 0
    has_sequence = False
    with z.open(member) as f:
        for raw in f:
            h.update(raw)
            line = raw.strip()
            if not line:
                continue
            if line.startswith(b'>'):
                require(not contigs or has_sequence, 'Empty FASTA contig.')
                contigs += 1
                has_sequence = False
            else:
                require(contigs > 0 and DNA_RE.fullmatch(line),
                        'Non-DNA FASTA or absent header.')
                bp += len(line)
                has_sequence = True
    require(has_sequence and 3_000_000 <= bp <= 8_000_000,
            f'Assembly outside initial 3–8 Mb E. coli QC range: {bp} bp.')
    if expect_bp is not None:
        require(bp == int(expect_bp), 'FASTA length differs from assembly report.')
    return {'bases': bp, 'contigs': contigs, 'fasta_sha256': h.hexdigest()}

def verify_zip(path, rows, batch):
    """Return only the expected exact accessions; extra versions are never used."""
    records = []
    with zipfile.ZipFile(path) as z:
        require(z.testzip() is None, 'ZIP CRC integrity check failed.')
        reports = [p for p in z.namelist() if Path(p).name == 'assembly_data_report.jsonl']
        require(len(reports) == 1, 'No unique NCBI assembly data report.')
        meta = {}
        for line in z.read(reports[0]).decode('utf-8').splitlines():
            if line.strip():
                r = json.loads(line)
                a = r.get('accession')
                if a:
                    require(a not in meta, f'Duplicate report accession: {a}')
                    meta[a] = r
        files = {}
        for member in z.namelist():
            if (member.lower().endswith('_genomic.fna') and
                    not member.lower().endswith('_from_genomic.fna')):
                hits = [x for x in Path(member).parts if ACC_RE.fullmatch(x)]
                require(len(hits) == 1, f'Cannot identify a unique accession: {member}')
                a = hits[0]
                require(a not in files, f'Duplicate genomic FASTA: {a}')
                files[a] = member
        for r in rows:
            a = r['assembly_accession']
            require(a in meta and a in files,
                    f'Exact recorded assembly unavailable: {a}. No substitution permitted.')
            m = meta[a]
            info = m.get('assemblyInfo') or {}
            b = (info.get('biosample') or {}).get('accession')
            require(b == r['biosample'],
                    f'BioSample mismatch for {a}: expected {r["biosample"]}, received {b}')
            expected_bp = (m.get('assemblyStats') or {}).get('totalSequenceLength')
            try:
                q = check_fasta(z, files[a], expected_bp)
            except Exception as exc:
                raise RuntimeError(f'{a}: {exc}') from exc
            records.append({**r, 'batch': batch, 'zip_file': f'Batch_{batch:03d}.zip',
                            'zip_member': files[a], 'reported_biosample': b,
                            **q, 'status': 'verified'})
        extra = sorted(set(files) - {r['assembly_accession'] for r in rows})
    return records, extra

FIELDS = ['model_c_row_index', 'biosample', 'assembly_accession', 'batch',
          'zip_file', 'zip_member', 'reported_biosample', 'bases', 'contigs',
          'fasta_sha256', 'status']

def acquire(datasets, version, out, rows, batch, config):
    stem = f'Batch_{batch:03d}'
    archive = out / f'{stem}.zip'
    receipt = out / f'{stem}.json'
    fingerprint = hashlib.sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest()
    requested = [r['assembly_accession'] for r in rows]
    if receipt.exists():
        require(archive.is_file(), f'Archive is missing for existing receipt: {stem}')
        r = json.loads(receipt.read_text())
        require(r['inventory_sha256'] == config['inventory_sha256'] and
                r['batch_selection_sha256'] == fingerprint and r['requested'] == requested,
                f'Existing receipt differs from the original planned batch: {stem}')
        require(r['zip_sha256'] == sha256(archive),
                f'Archive checksum mismatch: {stem}. Stop and inspect, do not overwrite.')
        records = r['records']
        require(len(records) == len(rows) and
                all(q['status'] == 'verified' and
                    all(q[k] == a[k] for k in ('model_c_row_index', 'biosample', 'assembly_accession'))
                    for q, a in zip(records, rows)),
                f'Incomplete or changed receipt rows: {stem}')
        return r, 'reused'
    if archive.exists():
        # Recovery after interruption between validated ZIP and receipt.
        print(f'  Recovering unreceipted archive {stem} by complete revalidation.', flush=True)
        records, extra = verify_zip(archive, rows, batch)
        elapsed = None
        mode = 'validated existing'
    else:
        accfile = out / f'{stem}_accessions.txt'
        accfile.write_text('\n'.join(requested) + '\n')
        temp = out / f'{stem}.partial.zip'
        log = out / f'{stem}.log'
        cmd = [str(datasets), 'download', 'genome', 'accession', '--inputfile', str(accfile),
               '--include', 'genome', '--assembly-version', 'all', '--no-progressbar',
               '--filename', str(temp)]
        start = time.monotonic()
        for attempt in range(1, 9):
            temp.unlink(missing_ok=True) # temporary file only, never a verified ZIP
            with log.open('a', encoding='utf-8') as f:
                f.write(f'\nAttempt {attempt}, {time.strftime("%Y-%m-%d %H:%M:%S")}\n')
                f.flush()
                result = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT)
            if result.returncode == 0 and temp.is_file():
                break
            if attempt < 8:
                delay = min(30 * 2**(attempt - 1), 180)
                print(f'  NCBI download failed; retry {attempt + 1}/8 in {delay} seconds.', flush=True)
                time.sleep(delay)
        else:
            raise RuntimeError(f'NCBI download failed for {stem}. See {log.name}. Rerun to resume.')
        elapsed = time.monotonic() - start
        # Do not retry or substitute on an identity/QC failure.
        try:
            records, extra = verify_zip(temp, rows, batch)
        except Exception as exc:
            failed = out / f'{stem}.qc_failed_{time.time_ns()}.zip'
            os.replace(temp, failed)
            put_json(out / f'{stem}.qc_failure.json',
                     {'status': 'failed', 'reason': str(exc), 'requested': requested,
                      'failed_archive': failed.name})
            raise RuntimeError(f'{stem} verification failed: {exc}') from exc
        os.replace(temp, archive)
        mode = 'downloaded'
    pack = {'batch': batch, 'inventory_sha256': config['inventory_sha256'],
            'batch_selection_sha256': fingerprint, 'requested': requested,
            'zip_file': archive.name, 'zip_bytes': archive.stat().st_size,
            'zip_sha256': sha256(archive), 'records': records,
            'extra_versions_excluded_from_manifest': extra,
            'datasets_version': version, 'download_seconds': elapsed}
    put_json(receipt, pack)
    return pack, mode

def main():
    arg = argparse.ArgumentParser(description=__doc__)
    arg.add_argument('--root', type=Path, default=DEFAULT_ROOT)
    arg.add_argument('--datasets', type=Path, default=DEFAULT_DATASETS)
    args = arg.parse_args()
    root = args.root.expanduser().resolve()
    datasets = args.datasets.expanduser().resolve()
    require(root.is_dir(), 'Genome_Assemblies directory is not accessible. Check the external drive.')
    require(not (sys.platform == "darwin" and len(root.parts) >= 3 and root.parts[1] == "Volumes") or
            Path(*root.parts[:3]).is_mount(),
            'External drive is not mounted; refusing to write to the internal disk.')
    inventory = root / 'UMP_NB01_Assembly_Inventory.csv'
    require(inventory.is_file(), 'Place UMP_NB01_Assembly_Inventory.csv inside Genome_Assemblies.')
    require(datasets.is_file() and os.access(datasets, os.X_OK), 'NCBI datasets executable not found.')
    rows = inventory_rows(inventory)
    version = subprocess.check_output([str(datasets), '--version'], text=True).strip()
    helptext = subprocess.check_output([str(datasets), 'download','genome','accession','--help'],
                                       text=True, stderr=subprocess.STDOUT)
    for flag in ('--inputfile','--include','--assembly-version','--filename','--no-progressbar'):
        require(flag in helptext, f'NCBI tool lacks required option: {flag}')
    out = root / 'NCBI_ZIP_Archive'
    out.mkdir(exist_ok=True)
    config = {'inventory_sha256': sha256(inventory), 'expected_strains': N,
              'batch_size': BATCH_SIZE, 'include': 'genome', 'assembly_version': 'all'}
    cfg = out / 'UMP_Archive_Configuration.json'
    if cfg.exists():
        require(json.loads(cfg.read_text()) == config,
                'Existing archive uses a different inventory or batch configuration. Stop.')
    else:
        put_json(cfg, config)
    batches = (N + BATCH_SIZE - 1) // BATCH_SIZE
    all_qc = []
    zip_bytes = 0
    base_pairs = 0
    new_batches = 0
    start = time.monotonic()
    print(f'{version}\nArchive: {out}\n{N:,} exact MC accessions in {batches} batches. '
          f'Free storage: {shutil.disk_usage(out).free / 10**9:.1f} GB.', flush=True)
    summary = out / 'UMP_Genome_Download_Summary.csv'
    complete = out / 'UMP_Genome_Download_Complete.json'
    # A lock prevents two concurrent processes from writing the same archive.
    lock = out / 'UMP_Download.lock'
    require(not lock.exists(), 'Download lock exists. Ensure no other downloader is running before removing that lock.')
    fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    with os.fdopen(fd, 'w') as f:
        f.write(str(os.getpid()) + '\n')
    try:
        complete.unlink(missing_ok=True)
        for batch, start_index in enumerate(range(0, N, BATCH_SIZE), 1):
            require(shutil.disk_usage(out).free > 2*10**9,
                    'Less than 2 GB free on the archive filesystem; stopped safely.')
            selected = rows[start_index:start_index + BATCH_SIZE]
            r, mode = acquire(datasets, version, out, selected, batch, config)
            all_qc.extend(r['records'])
            zip_bytes += r['zip_bytes']
            base_pairs += sum(q['bases'] for q in r['records'])
            new_batches += mode == 'downloaded'
            put_csv(out / 'UMP_Genome_Assembly_QC.csv', all_qc, FIELDS)
            info = {'status': 'complete' if len(all_qc)==N else 'in_progress',
                    'verified_strains': len(all_qc), 'expected_strains': N,
                    'completed_batches': batch, 'total_batches': batches,
                    'new_batches_this_run': new_batches, 'total_zip_bytes': zip_bytes,
                    'total_bases': base_pairs, 'elapsed_minutes_this_run': (time.monotonic()-start)/60,
                    'datasets_version': version}
            put_csv(summary, [info], list(info))
            print(f'{batch:03d}/{batches:03d} | {len(all_qc):,}/{N:,} verified | {mode} | '
                  f'ZIP total {zip_bytes/10**9:.2f} GB | {info["elapsed_minutes_this_run"]:.1f} min',
                  flush=True)
        require(len(all_qc)==N, 'Internal completeness check failed.')
        put_json(complete, {'status': 'complete', 'configuration': config,
                            'qc_sha256': sha256(out / 'UMP_Genome_Assembly_QC.csv'),
                            'summary_sha256': sha256(summary)})
        print(f'COMPLETE: {N:,} verified exact assemblies.\nSummary: {summary}', flush=True)
    finally:
        lock.unlink(missing_ok=True)

if __name__ == '__main__':
    try:
        main()
    except KeyboardInterrupt:
        print('\nInterrupted. Verified ZIPs are retained. Rerun the same command to resume.', file=sys.stderr)
        sys.exit(130)
    except Exception as exc:
        print(f'\nSTOP: {exc}', file=sys.stderr)
        sys.exit(1)
