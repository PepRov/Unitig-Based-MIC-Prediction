#!/usr/bin/env python3
"""UMP NB04 — antibiotic-specific RMSE reductions and one overall bootstrap test.

Uses dimension-selected, held-out predictions at p=1024. Compares UMP with
the zero-unitig control at the same p. The test concerns whether absolute
RMSE reductions (log2 MIC units) differ across the 26 antibiotics. No model
is fitted, and no separate hypothesis tests for individual antibiotics are
performed. Per-antibiotic confidence intervals are pointwise and descriptive.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import sys

N = 9058
N_OBS = 50460
NA = 26
P = 1024
N_BOOT = 2000
SEED = 2126
BATCH = 50
DIMS = [64, 128, 256, 512, 1024]
PRED_FILE = "UMP_NB02_Dimension_Selection_Heldout_Predictions.csv"
PERF_FILE = "UMP_NB02_Dimension_Selection_Antibiotic_Performance.csv"
MARKER_FILE = "UMP_NB02_Dimension_Selection_Complete.json"


def require(ok, msg):
    if not ok:
        raise RuntimeError(msg)


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024*1024), b""):
            h.update(chunk)
    return h.hexdigest()


def read_json(path):
    require(path.is_file(), f"File not found: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def verified_file(path, expected):
    require(path.is_file(), f"File not found: {path}")
    digest = sha256(path)
    require(digest == expected, f"Frozen input checksum differs: {path}")
    return digest


def read_csv(path):
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path, rows):
    require(bool(rows), f"No rows for {path.name}.")
    tmp = path.with_name(path.name+".partial")
    with tmp.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    os.replace(tmp, path)


def write_json(path, result):
    tmp = path.with_name(path.name+".partial")
    tmp.write_text(json.dumps(result, indent=2, sort_keys=True, allow_nan=False)+"\n",
                   encoding="utf-8")
    os.replace(tmp, path)


def load_inputs(base, np):
    folder = base/"dimension_selection"
    marker_path = folder/MARKER_FILE
    marker = read_json(marker_path)
    binding = marker["binding"]
    require(marker["status"] == "complete" and binding["dimensions"] == DIMS
            and binding["strains"] == N and binding["observations"] == N_OBS
            and binding["bootstrap_replicates"] == N_BOOT and binding["bootstrap_seed"] == SEED,
            "The dimension-selection release does not match the frozen analysis.")
    hashes = {"dimension_selection": sha256(marker_path)}
    for name in (PRED_FILE, PERF_FILE):
        hashes[name] = verified_file(folder/name, marker["outputs"][name])
    sel = marker["selected_dimensions"]
    require(len(sel) == 5 and {int(r["outer_fold"]) for r in sel} == set(range(1,6))
            and all(int(r["UMP_p"]) == P and int(r["zero_unitig_p"]) == P and
                    float(r["UMP_lambda"]) == 0.1 and float(r["UMP_alpha"]) == 1.0
                    and float(r["zero_unitig_alpha"]) == 1.0
                    and float(r["zero_unitig_same_p_alpha"]) == 1.0 for r in sel),
            "The dimension-selected UMP and zero-unitig settings differ from the agreed release.")
    rows = read_csv(folder/PRED_FILE)
    rows.sort(key=lambda r: int(r["interaction_row"]))
    require(len(rows) == N_OBS and [int(r["interaction_row"]) for r in rows] == list(range(N_OBS)),
            "Missing or duplicated held-out interaction rows.")
    require(all(int(r["UMP_p"]) == P and int(r["zero_unitig_p"]) == P and
                float(r["UMP_lambda"]) == 0.1 and float(r["UMP_alpha"]) == 1.0 and
                float(r["zero_unitig_alpha"]) == 1.0 and
                float(r["zero_unitig_same_p_alpha"]) == 1.0 for r in rows),
            "Unexpected model setting in held-out prediction rows.")

    i = np.array([int(r["model_c_pathogen_row"]) for r in rows], dtype=np.int64)
    j = np.array([int(r["antibiotic_coordinate_row"]) for r in rows], dtype=np.int64)
    y = np.array([float(r["observed_log2_mic"]) for r in rows])
    pu = np.array([float(r["predicted_log2_mic_UMP"]) for r in rows])
    pz = np.array([float(r["predicted_log2_mic_zero_unitig_same_p"]) for r in rows])
    pz_independent = np.array([float(r["predicted_log2_mic_zero_unitig"]) for r in rows])
    pmc = np.array([float(r["predicted_log2_mic_MC"]) for r in rows])
    require(np.array_equal(pz,pz_independent), "The independently selected and same-p zero-unitig predictions differ.")
    require(all(np.isfinite(a).all() for a in (y,pu,pz,pmc)), "Nonfinite outcome or prediction.")
    require(set(i.tolist()) == set(range(N)) and set(j.tolist()) == set(range(NA)),
            "Incorrect isolate or antibiotic coordinate coverage.")
    isolates = {}
    names = {}
    for r, ii, jj in zip(rows,i,j):
        bio, ab, fold = r["biosample"], r["antibiotic"], int(r["outer_fold"])
        require(bio and ab and fold in range(1,6), "Invalid BioSample, antibiotic, or outer fold.")
        require(isolates.setdefault(int(ii),(bio,fold)) == (bio,fold),
                "An isolate has inconsistent BioSample or outer fold.")
        require(names.setdefault(int(jj),ab) == ab, "An antibiotic coordinate has inconsistent names.")
    require(len({v[0] for v in isolates.values()}) == N and len(set(names.values())) == NA
            and {v[1] for v in isolates.values()} == set(range(1,6)),
            "Incorrect BioSample, antibiotic or outer fold coverage.")

    # The p=1024 release must be the identical frozen release bound to the
    # dimension-selected result. Reproduce the predictions and MIC row identities.
    fixed_dir = base/f"predictions_p{P}"
    fixed_marker = fixed_dir/"UMP_NB02_MIC_Prediction_Complete.json"
    hashes["p1024_release"] = verified_file(fixed_marker, binding["prediction_releases_sha256"][str(P)])
    fixed = read_json(fixed_marker)
    require(fixed["status"] == "complete" and fixed["binding"]["p"] == P,
            "Invalid fixed-p release.")
    fixed_path = fixed_dir/"UMP_NB02_Heldout_Predictions.csv"
    hashes["p1024_predictions"] = verified_file(fixed_path, fixed["outputs"][fixed_path.name])
    fixed_rows = read_csv(fixed_path)
    fixed_rows.sort(key=lambda r: int(r["interaction_row"]))
    require(len(fixed_rows) == len(rows), "Fixed-p and dimension-selected row counts differ.")
    fields = ("interaction_row","biosample","antibiotic","outer_fold","model_c_pathogen_row",
              "antibiotic_coordinate_row")
    require(all(all(a[k] == b[k] for k in fields) for a,b in zip(rows,fixed_rows)),
            "Fixed-p and dimension-selected row identities differ.")
    for field, vec in (("observed_log2_mic",y),("predicted_log2_mic_UMP",pu),
                       ("predicted_log2_mic_zero_unitig",pz),("predicted_log2_mic_MC",pmc)):
        require(np.array_equal(np.array([float(r[field]) for r in fixed_rows]),vec),
                f"Fixed-p prediction or outcome mismatch: {field}.")

    expected = {}
    for row in read_csv(folder/PERF_FILE):
        d = expected.setdefault(row["antibiotic"],{})
        require(row["model"] not in d, "Duplicate antibiotic-model performance row.")
        d[row["model"]] = row
    require(set(expected) == set(names.values()), "Frozen performance table has different antibiotics.")
    for ab in expected.values():
        require(set(ab) == {"MC","UMP","zero_unitig","zero_unitig_same_p"},
                "Frozen table missing an expected prediction model.")

    # Validate the exact previously reported RMSEs from the unrounded predictions.
    for a in range(NA):
        idx = j == a
        ab = names[a]
        for model, pred in (("MC",pmc),("UMP",pu),("zero_unitig",pz),("zero_unitig_same_p",pz)):
            old = expected[ab][model]
            rmse = float(np.sqrt(np.mean((y[idx]-pred[idx])**2)))
            require(int(old["observations"]) == int(idx.sum()) and
                    abs(rmse-float(old["RMSE"])) <= 1e-10,
                    f"{ab}, {model}: frozen RMSE or observation count mismatch.")
    return y, i, j, pz, pu, names, hashes


def bootstrap(y, i, j, pz, pu, n, na, n_boot, seed, np):
    """Resample the whole cohort, retaining all MIC observations per drawn isolate."""
    # Sum observation counts and squared errors by isolate-antibiotic coordinate.
    cell = i*na+j
    c = np.bincount(cell, minlength=n*na).reshape(n,na)
    sz = np.bincount(cell, weights=(y-pz)**2, minlength=n*na).reshape(n,na)
    su = np.bincount(cell, weights=(y-pu)**2, minlength=n*na).reshape(n,na)
    require(np.all(c.sum(axis=0) > 0) and np.all(c.sum(axis=1) > 0), "Missing antibiotic or isolate.")
    total = c.sum(axis=0)
    rmse_z = np.sqrt(sz.sum(axis=0)/total)
    rmse_u = np.sqrt(su.sum(axis=0)/total)
    delta = rmse_z-rmse_u

    # Multiplicities are shared across all antibiotics and both models, including
    # multiple MIC observations for the same isolate-antibiotic pair.
    mat = np.ascontiguousarray(np.concatenate((c,sz,su),axis=1),dtype=np.float64)
    draws = np.empty((n_boot,na),dtype=np.float64)
    rng = np.random.default_rng(seed)
    for start in range(0,n_boot,BATCH):
        stop = min(start+BATCH,n_boot)
        multiplicities = np.empty((stop-start,n),dtype=np.float64)
        for k in range(stop-start):
            sample = rng.integers(0,n,size=n)
            multiplicities[k] = np.bincount(sample,minlength=n)
        b = multiplicities@mat
        count = b[:,:na]
        require(np.all(count > 0), "A bootstrap resample has no MIC observations for an antibiotic.")
        draws[start:stop] = np.sqrt(b[:,na:2*na]/count)-np.sqrt(b[:,2*na:]/count)
    return total, (c>0).sum(axis=0), rmse_z, rmse_u, delta, draws


def overall_test(delta, draws, np):
    """One centered-bootstrap test of equality of all antibiotic RMSE reductions.

    Contrast each reduction with their unweighted mean so there is no privileged
    reference antibiotic. Standardise contrasts by their joint bootstrap SDs;
    the maximum absolute contrast is the single test statistic. The null
    distribution uses centered bootstrap contrasts, retaining the dependence
    among antibiotics arising from shared isolates.
    """
    observed = delta-delta.mean()
    boot = draws-draws.mean(axis=1,keepdims=True)
    sd = boot.std(axis=0,ddof=1)
    require(np.all(np.isfinite(sd)) and np.all(sd>0),
            "A bootstrap contrast has zero or nonfinite variance; global test not released.")
    stat = float(np.max(np.abs(observed/sd)))
    stat_boot = np.max(np.abs((boot-observed)/sd),axis=1)
    exceed = int(np.count_nonzero(stat_boot>=stat))
    p = (1+exceed)/(len(stat_boot)+1)
    return {"null_hypothesis": "All 26 antibiotic-specific RMSE reductions are equal.",
            "statistic": "maximum absolute standardised deviation from the unweighted mean reduction",
            "observed_statistic":stat, "bootstrap_exceedances":exceed,
            "bootstrap_replicates":len(stat_boot), "bootstrap_p_value":float(p),
            "mean_antibiotic_RMSE_reduction":float(delta.mean()),
            "bootstrap_reference": "recentered contrasts using the same isolate resamples",
            "p_value_formula": "(1 + number of bootstrap statistics >= observed statistic)/(B+1)"}, stat_boot


def self_test(np):
    # Every isolate has both antibiotics; repeated observations remain distinct.
    i = np.array([0,0,0,1,1,2,2,2])
    j = np.array([0,0,1,0,1,0,1,1])
    y = np.array([.1,1.2,2.3,-1.1,2.,.5,-3.,4.])
    pz = y-np.array([.2,1.4,.5,.3,1.,2.,.2,1.9])
    pu = y-np.array([.5,.4,.3,.6,.4,1.6,.05,.5])
    total,niso,rz,ru,d,draws = bootstrap(y,i,j,pz,pu,3,2,100,SEED,np)
    require(np.array_equal(total,[4,4]) and np.array_equal(niso,[3,3]),
            "Self-test observation or isolate count mismatch.")
    rng=np.random.default_rng(SEED)
    reference=[]
    for _ in range(100):
        sample=rng.integers(0,3,size=3)
        rows=np.concatenate([np.flatnonzero(i==ix) for ix in sample])
        v=[]
        for a in range(2):
            q=rows[j[rows]==a]
            v.append(np.sqrt(np.mean((y[q]-pz[q])**2))-np.sqrt(np.mean((y[q]-pu[q])**2)))
        reference.append(v)
    require(np.allclose(draws,reference,rtol=0,atol=1e-12),
            "Self-test paired bootstrap differs from direct row resampling.")
    # Test invariance to permuting antibiotic columns, and to a common shift.
    r,t=overall_test(d,draws,np)
    r2,t2=overall_test(d[::-1]+2,draws[:,::-1]+2,np)
    require(abs(r["observed_statistic"]-r2["observed_statistic"])<1e-10 and
            np.allclose(t,t2,atol=1e-10,rtol=0),
            "Self-test global statistic changes with label order or common shift.")
    rr,_=overall_test(np.zeros(2),draws-d,np)
    require(rr["observed_statistic"]==0 and rr["bootstrap_p_value"]==1.0,
            "Self-test global null statistic incorrect.")
    print("SELF-TEST PASSED: joint isolate bootstrap agrees with direct MIC-row resampling; "
          "overall test is invariant to antibiotic ordering and common shifts.")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,default=Path(__file__).resolve().parent.parent)
    parser.add_argument("--self-test",action="store_true")
    args=parser.parse_args()
    # Keep BLAS memory and process usage modest on the Intel Mac.
    for key in ("OPENBLAS_NUM_THREADS","VECLIB_MAXIMUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS","BLIS_NUM_THREADS"):
        os.environ[key]="2"
    try:
        import numpy as np
    except ImportError as exc:
        raise RuntimeError("NumPy is required. Run: python3 -m pip install numpy") from exc
    self_test(np)
    if args.self_test:
        return
    root=args.root.expanduser().resolve()
    require(root.is_dir(),f"Project root not found: {root}")
    if (sys.platform == "darwin" and len(root.parts) >= 3 and root.parts[1] == "Volumes"):
        require(Path(*root.parts[:3]).is_mount(),"External drive is not mounted.")
    base=root/"02_Data/02_Analysis_Data/UMP_NB02_Local"
    print("Verifying frozen dimension-selected and p=1024 prediction releases...",flush=True)
    y,i,j,pz,pu,names,hashes=load_inputs(base,np)
    print(f"Verified {N:,} isolates, {N_OBS:,} MIC observations, {NA} antibiotics and 5 outer folds.")
    print("Verified all original antibiotic-specific RMSE values.")
    total,niso,rz,ru,delta,draws=bootstrap(y,i,j,pz,pu,N,NA,N_BOOT,SEED,np)
    low,high=np.quantile(draws,[.025,.975],axis=0)
    test,stats=overall_test(delta,draws,np)
    rows=[]
    idx=sorted(range(NA),key=lambda a:names[a].lower())
    for a in idx:
        rows.append({"antibiotic":names[a], "observations":int(total[a]), "isolates":int(niso[a]),
                     "zero_unitig_RMSE":float(rz[a]), "UMP_RMSE":float(ru[a]),
                     "RMSE_reduction":float(delta[a]), "CI95_lower":float(low[a]),
                     "CI95_upper":float(high[a])})
    work=root/"02_Data/02_Analysis_Data/UMP_NB04_Local/antibiotic_heterogeneity"
    work.mkdir(parents=True,exist_ok=True)
    table=work/"UMP_NB04_Antibiotic_RMSE_Reductions.csv"
    boot=work/"UMP_NB04_Antibiotic_Bootstrap.csv"
    final=work/"UMP_NB04_Antibiotic_Heterogeneity_Complete.json"
    write_csv(table,rows)
    write_csv(boot,[{"replicate":k+1,**{names[a]:float(draws[k,a]) for a in idx},
                     "centered_global_statistic":float(stats[k])} for k in range(N_BOOT)])
    result={"status":"complete","p":P,"isolates":N,"observations":N_OBS,"antibiotics":NA,
            "bootstrap_seed":SEED,"bootstrap_replicates":N_BOOT,
            "comparison":"RMSE of same-p zero-unitig control minus RMSE of UMP",
            "method":"paired isolate bootstrap, preserving all MIC records for each sampled isolate, both models and all antibiotics; observation-weighted RMSE within each antibiotic",
            "intervals":"pointwise percentile 95% CIs, descriptive; no individual antibiotic hypothesis tests or multiplicity-adjusted intervals",
            "limitation":"Inference conditional on frozen held-out predictions, not model refitting, independent cohorts, or biological mechanisms. The test concerns absolute RMSE reductions on the log2 MIC scale.",
            "overall_test":test,"antibiotic_results":rows,"input_sha256":hashes,
            "outputs":{table.name:sha256(table),boot.name:sha256(boot)}}
    write_json(final,result)
    print("\nAntibiotic-specific RMSE reduction relative to zero-unitig control (log2 MIC units)")
    print(f"{'Antibiotic':29s} {'N':>6s} {'Reduction':>11s} {'95% CI':>25s}")
    for r in rows:
        print(f"{r['antibiotic']:29s} {r['observations']:6d} {r['RMSE_reduction']:11.6f} "
              f"({r['CI95_lower']:.6f}, {r['CI95_upper']:.6f})")
    print(f"\nLower RMSE with UMP: {int(np.count_nonzero(delta>0))}/{NA} antibiotics (descriptive).")
    print("OVERALL BOOTSTRAP TEST OF DIFFERENCES AMONG ANTIBIOTICS")
    print(f"Observed statistic: {test['observed_statistic']:.6f}")
    print(f"Bootstrap exceedances: {test['bootstrap_exceedances']}/{N_BOOT}")
    print(f"Bootstrap p-value: {test['bootstrap_p_value']:.6f}")
    print("\nANTIBIOTIC HETEROGENEITY COMPLETE:",final)


if __name__=="__main__":
    try:
        main()
    except (RuntimeError, OSError, ValueError, KeyError) as exc:
        print(f"STOP: {exc}",file=sys.stderr)
        sys.exit(1)
