#!/usr/bin/env python3
"""UMP NB04 — descriptive outer-fold RMSE robustness check.

Recompute RMSE for MC, the same-p zero-unitig control, UMP, CCM-MC and
CCM-UMP from the frozen NB03 held-out predictions. Verify the exact saved
fold and overall results. No fitting, resampling, or hypothesis tests.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import sys

N_ISOLATES, N_OBS, N_ANTIBIOTICS = 9058, 50460, 26
FOLDS = (1, 2, 3, 4, 5)
MODELS = ("MC", "zero_unitig", "UMP", "CCM-MC", "CCM-UMP")
MARKER = "UMP_NB03_Calibration_Complete.json"
PRED = "UMP_NB03_Calibrated_Heldout_Predictions.csv"
PERF = "UMP_NB03_Outer_Fold_Performance.csv"
SEL_MARKER = "UMP_NB02_Dimension_Selection_Complete.json"
SEL_PRED = "UMP_NB02_Dimension_Selection_Heldout_Predictions.csv"
IDENTITY = ("interaction_row", "biosample", "antibiotic", "outer_fold",
            "model_c_pathogen_row", "antibiotic_coordinate_row")
COMPARISONS = (("UMP","MC"), ("UMP","zero_unitig"), ("CCM-MC","MC"),
               ("CCM-UMP","UMP"), ("CCM-UMP","CCM-MC"), ("CCM-UMP","MC"))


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


def read_csv(path):
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def verified_file(path, expect):
    require(path.is_file(), f"File not found: {path}")
    digest = sha256(path)
    require(digest == expect, f"Frozen input checksum differs: {path}")
    return digest


def write_csv(path, rows):
    tmp = path.with_name(path.name+".partial")
    with tmp.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    os.replace(tmp,path)


def write_json(path, obj):
    tmp = path.with_name(path.name+".partial")
    tmp.write_text(json.dumps(obj,indent=2,sort_keys=True,allow_nan=False)+"\n",encoding="utf-8")
    os.replace(tmp,path)


def rmse(errors):
    require(bool(errors), "Empty evaluation fold.")
    require(all(math.isfinite(e) for e in errors), "Nonfinite error.")
    return math.sqrt(math.fsum(e*e for e in errors)/len(errors))


def gains(rmse_values):
    return {f"{new}_vs_{ref}":rmse_values[ref]-rmse_values[new]
            for new,ref in COMPARISONS}


def self_test():
    # Two MIC observations from one isolate must both be retained.
    require(math.isclose(rmse([0.,2.,0.]), math.sqrt(4./3.), rel_tol=0, abs_tol=1e-15),
            "Self-test failed: observation-weighted RMSE.")
    values = {"MC":1., "zero_unitig":.9, "UMP":.8, "CCM-MC":.85, "CCM-UMP":.75}
    g = gains(values)
    require(math.isclose(g["UMP_vs_zero_unitig"],.1) and math.isclose(g["CCM-UMP_vs_MC"],.25),
            "Self-test failed: comparison sign.")
    print("SELF-TEST PASSED: observation-weighted RMSE and direction of RMSE reduction verified.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,default=Path(__file__).resolve().parent.parent)
    parser.add_argument("--self-test",action="store_true")
    args = parser.parse_args()
    self_test()
    if args.self_test:
        return
    root=args.root.expanduser().resolve()
    require(root.is_dir(),f"Project root not found: {root}")
    if (sys.platform == "darwin" and len(root.parts) >= 3 and root.parts[1] == "Volumes"):
        require(Path(*root.parts[:3]).is_mount(),"External drive is not mounted.")
    base=root/"02_Data/02_Analysis_Data"
    nb03=base/"UMP_NB03_Local/calibration"
    nb02=base/"UMP_NB02_Local/dimension_selection"
    marker_path=nb03/MARKER
    marker=read_json(marker_path)
    b=marker["binding"]
    require(marker["status"]=="complete" and b["strains"]==N_ISOLATES
            and b["observations"]==N_OBS and b["antibiotics"]==N_ANTIBIOTICS
            and b["outer_folds"]==list(FOLDS),"Unexpected NB03 calibration release.")
    hashes={"NB03_calibration_release":sha256(marker_path)}
    for name in (PRED,PERF):
        hashes[name]=verified_file(nb03/name,marker["outputs"][name])
    hashes[SEL_MARKER]=verified_file(nb02/SEL_MARKER,b["nb02_selection_sha256"])
    selection=read_json(nb02/SEL_MARKER)
    require(selection["status"]=="complete","NB02 dimension selection is incomplete.")
    hashes[SEL_PRED]=verified_file(nb02/SEL_PRED,selection["outputs"][SEL_PRED])
    require(hashes[SEL_PRED]==b["nb02_heldout_sha256"],"NB02 input differs from NB03 calibration binding.")
    chosen=selection["selected_dimensions"]
    require(len(chosen)==len(FOLDS) and {int(r["outer_fold"]) for r in chosen}==set(FOLDS)
            and all(int(r["UMP_p"])==1024 and int(r["zero_unitig_p"])==1024
                    and float(r["UMP_lambda"])==0.1 and float(r["UMP_alpha"])==1.
                    and float(r["zero_unitig_alpha"])==1. and
                    float(r["zero_unitig_same_p_alpha"])==1. for r in chosen),
            "Dimension-selected settings differ from the agreed p=1024 release.")
    rows=read_csv(nb03/PRED)
    ref=read_csv(nb02/SEL_PRED)
    rows.sort(key=lambda r:int(r["interaction_row"]))
    ref.sort(key=lambda r:int(r["interaction_row"]))
    require(len(rows)==len(ref)==N_OBS and [int(r["interaction_row"]) for r in rows]==list(range(N_OBS)),
            "Missing or duplicated held-out interactions.")
    counts={o:0 for o in FOLDS}
    isolates={}
    antibiotics={}
    errors={o:{m:[] for m in MODELS} for o in FOLDS}
    for r,s in zip(rows,ref):
        require(all(r[k]==s[k] for k in IDENTITY), "NB03 and NB02 interaction identities differ.")
        y=float(r["observed_log2_mic"])
        require(math.isfinite(y) and y==float(s["observed_log2_mic"]),"Observed MIC changed.")
        o=int(r["outer_fold"]);i=int(r["model_c_pathogen_row"]);j=int(r["antibiotic_coordinate_row"])
        bio,ab=r["biosample"],r["antibiotic"]
        require(o in FOLDS and bio and ab,"Invalid held-out identity.")
        require(isolates.setdefault(i,(bio,o))==(bio,o),"Inconsistent isolate identity or outer fold.")
        require(antibiotics.setdefault(j,ab)==ab,"Inconsistent antibiotic identity.")
        for model,old_name in (("MC","MC"),("zero_unitig","zero_unitig_same_p"),("UMP","UMP")):
            require(float(r[f"predicted_log2_mic_{model}"])==float(s[f"predicted_log2_mic_{old_name}"]),
                    f"Frozen {model} prediction changed.")
        require(float(s["predicted_log2_mic_zero_unitig"])==float(s["predicted_log2_mic_zero_unitig_same_p"]),
                "Independent and same-p zero-unitig predictions differ.")
        counts[o]+=1
        for model in MODELS:
            e=float(r[f"predicted_log2_mic_{model}"])-y
            require(math.isfinite(e),"Nonfinite model error.")
            errors[o][model].append(e)
    require(set(isolates)==set(range(N_ISOLATES)) and len({v[0] for v in isolates.values()})==N_ISOLATES
            and set(antibiotics)==set(range(N_ANTIBIOTICS)) and len(set(antibiotics.values()))==N_ANTIBIOTICS
            and sum(counts.values())==N_OBS and all(counts.values()),"Unexpected cohort coverage.")
    n_isolates={o:sum(f==o for _,f in isolates.values()) for o in FOLDS}
    require(sum(n_isolates.values())==N_ISOLATES and all(n_isolates.values()),"Incorrect fold isolate totals.")
    stored={}
    for r in read_csv(nb03/PERF):
        key=(int(r["outer_fold"]),r["model"])
        require(key not in stored,"Duplicate stored fold/model result.")
        stored[key]=r
    require(set(stored)=={(o,m) for o in FOLDS for m in MODELS},"Missing or unexpected fold performance records.")
    reports=[]
    for o in FOLDS:
        r={model:rmse(errors[o][model]) for model in MODELS}
        for model in MODELS:
            old=stored[(o,model)]
            require(int(old["observations"])==counts[o] and abs(float(old["RMSE"])-r[model])<1e-10,
                    f"Fold {o}, {model}: original fold RMSE does not reproduce.")
        reports.append({"outer_fold":o,"isolates":n_isolates[o],"observations":counts[o],
                        **{f"{m}_RMSE":v for m,v in r.items()},**gains(r)})
    pooled={r["model"]:r for r in marker["pooled_performance"]}
    require(set(pooled)==set(MODELS),"Frozen overall performance has missing models.")
    for model in MODELS:
        r=math.sqrt(math.fsum(counts[o]*reports[k][f"{model}_RMSE"]**2
                             for k,o in enumerate(FOLDS))/N_OBS)
        require(abs(r-float(pooled[model]["RMSE"]))<1e-10,
                f"Fold MSEs do not reproduce overall RMSE for {model}.")
    print(f"Verified {N_ISOLATES:,} isolates, {N_OBS:,} MIC observations, {N_ANTIBIOTICS} antibiotics and {len(FOLDS)} outer folds.")
    print("Verified all frozen fold-specific and overall RMSE values.")
    print("\nOuter-fold RMSE (log2 MIC units)")
    print("Fold  Isolates     MICs        MC   Zero-unitig        UMP      CCM-MC     CCM-UMP")
    for r in reports:
        print(f"{r['outer_fold']:4d} {r['isolates']:9d} {r['observations']:8d} "
              f"{r['MC_RMSE']:9.6f} {r['zero_unitig_RMSE']:13.6f} {r['UMP_RMSE']:10.6f} "
              f"{r['CCM-MC_RMSE']:11.6f} {r['CCM-UMP_RMSE']:11.6f}")
    print("\nOuter-fold RMSE reductions (positive = improvement)")
    print("Fold  UMP vs MC   UMP vs zero-unitig   CCM-UMP vs CCM-MC   CCM-UMP vs MC")
    for r in reports:
        print(f"{r['outer_fold']:4d} {r['UMP_vs_MC']:10.6f} {r['UMP_vs_zero_unitig']:20.6f} "
              f"{r['CCM-UMP_vs_CCM-MC']:20.6f} {r['CCM-UMP_vs_MC']:15.6f}")
    print("\nNumber of folds with lower RMSE (descriptive):")
    positives={}
    for new,ref_model in COMPARISONS:
        key=f"{new}_vs_{ref_model}"
        positives[key]=sum(r[key]>0 for r in reports)
        print(f"{new} vs {ref_model}: {positives[key]}/{len(FOLDS)}")
    dest=base/"UMP_NB04_Local/outer_fold_performance"
    dest.mkdir(parents=True,exist_ok=True)
    table=dest/"UMP_NB04_Outer_Fold_Performance.csv"
    final=dest/"UMP_NB04_Outer_Fold_Performance_Complete.json"
    write_csv(table,reports)
    write_json(final,{"status":"complete","isolates":N_ISOLATES,"observations":N_OBS,
                      "antibiotics":N_ANTIBIOTICS,"outer_folds":list(FOLDS),"p":1024,
                      "interpretation":"Descriptive held-out fold results; folds share training data and are not treated as independent statistical replicates. No additional hypothesis tests or fitting.",
                      "results":reports,"folds_with_RMSE_reduction":positives,
                      "input_sha256":hashes,"outputs":{table.name:sha256(table)}})
    print("\nOUTER FOLD PERFORMANCE COMPLETE:",final)


if __name__=="__main__":
    try:
        main()
    except (RuntimeError,OSError,ValueError,KeyError) as exc:
        print(f"STOP: {exc}",file=sys.stderr)
        sys.exit(1)
