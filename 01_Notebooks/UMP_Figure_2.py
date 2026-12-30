#!/usr/bin/env python3
"""Figure 2: antibiotic-specific RMSE reductions from frozen NB02 results.

Two aligned grayscale dot plots compare UMP with MC and the zero-unitig
control at the same selected p. No new statistical tests or model fitting.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import sys

N_OBS = 50460
N_AB = 26


def require(ok, msg):
    if not ok:
        raise RuntimeError(msg)


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(8 * 1024**2), b""):
            h.update(b)
    return h.hexdigest()


def load_data(root, np):
    base = root / "02_Data/02_Analysis_Data/UMP_NB02_Local/dimension_selection"
    marker_path = base / "UMP_NB02_Dimension_Selection_Complete.json"
    require(marker_path.is_file(), "Frozen NB02 dimension selection is missing.")
    marker = json.loads(marker_path.read_text(encoding="utf-8"))
    require(marker["status"] == "complete" and marker["binding"]["observations"] == N_OBS,
            "Unexpected NB02 completion marker.")
    path = base / "UMP_NB02_Dimension_Selection_Antibiotic_Performance.csv"
    require(path.is_file() and sha256(path) == marker["outputs"][path.name],
            "Antibiotic-specific performance checksum differs from frozen NB02.")
    by_ab = {}
    with path.open(encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            models = by_ab.setdefault(r["antibiotic"], {})
            require(r["model"] not in models, "Duplicate antibiotic/model entry.")
            models[r["model"]] = r
    require(len(by_ab) == N_AB, f"Expected {N_AB} antibiotics, found {len(by_ab)}.")

    rows = []
    for ab, r in sorted(by_ab.items()):
        require(set(r) == {"MC", "UMP", "zero_unitig", "zero_unitig_same_p"},
                f"{ab}: missing or unexpected model.")
        n = int(r["MC"]["observations"])
        require(n > 0 and all(int(x["observations"]) == n for x in r.values()),
                f"{ab}: model-specific observation counts do not match.")
        rmse = {k: float(x["RMSE"]) for k, x in r.items()}
        require(all(np.isfinite(v) and v >= 0 for v in rmse.values()),
                f"{ab}: invalid RMSE.")
        require(all(abs(float(x["MSE"]) - rmse[k]**2) <= 1e-10 for k, x in r.items()),
                f"{ab}: RMSE/MSE mismatch.")
        z = rmse["zero_unitig_same_p"]
        rows.append({
            "antibiotic": ab,
            "observations": n,
            "MC_RMSE": rmse["MC"],
            "zero_unitig_RMSE": z,
            "UMP_RMSE": rmse["UMP"],
            "RMSE_reduction_vs_MC": rmse["MC"] - rmse["UMP"],
            "RMSE_reduction_vs_zero_unitig": z - rmse["UMP"],
        })
    require(sum(r["observations"] for r in rows) == N_OBS,
            "Antibiotic-specific observation counts do not sum to the original cohort.")
    whole = {r["model"]: r for r in marker["pooled_performance"]}
    for key, model in (("MC_RMSE", "MC"), ("zero_unitig_RMSE", "zero_unitig_same_p"),
                       ("UMP_RMSE", "UMP")):
        mse = sum(r["observations"] * r[key]**2 for r in rows) / N_OBS
        require(abs(mse - float(whole[model]["MSE"])) <= 1e-10,
                f"{model}: antibiotic-specific data do not reproduce overall MSE.")
    return rows


def write_csv(path, rows):
    tmp = path.with_name(path.name + ".partial")
    with tmp.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    os.replace(tmp, path)


def draw(rows, dest, np, mpl, plt, ticker, font_manager):
    # Match the approved Figure 1 typography.
    font = "Times New Roman"
    try:
        font_manager.findfont(font, fallback_to_default=False)
    except ValueError:
        font = "Liberation Serif"
        try:
            font_manager.findfont(font, fallback_to_default=False)
        except ValueError:
            font = "DejaVu Serif"
    mpl.rcParams.update({
        "font.family": "serif", "font.serif": [font, "Times", "DejaVu Serif"],
        "mathtext.fontset": "stix", "font.size": 10,
        "axes.labelsize": 9, "xtick.labelsize": 8, "ytick.labelsize": 8,
        "legend.fontsize": 9, "axes.linewidth": 0.8,
        "pdf.fonttype": 42, "ps.fonttype": 42,
        "savefig.facecolor": "white", "axes.facecolor": "white",
        "figure.facecolor": "white", "axes.unicode_minus": False,
    })
    ab = [r["antibiotic"] for r in rows]
    y = np.arange(len(rows))
    dmc = np.array([r["RMSE_reduction_vs_MC"] for r in rows])
    dz = np.array([r["RMSE_reduction_vs_zero_unitig"] for r in rows])
    lo = min(0.0, float(dmc.min()), float(dz.min()))
    hi = max(0.0, float(dmc.max()), float(dz.max()))
    step = 0.01
    padding = max(0.001, (hi-lo)*0.04)
    xlo = np.floor((lo-padding)/step)*step
    xhi = np.ceil((hi+padding)/step)*step

    fig, (a, b) = plt.subplots(1, 2, figsize=(7.6, 7.2), sharex=True, sharey=True,
                              layout="constrained")
    for ax, tag, title in [(a, "A", "Relative to MC"),
                           (b, "B", "Relative to zero-unitig control")]:
        ax.set_title(title, fontsize=10, pad=12)
        ax.text(0.0, 1.025, tag, transform=ax.transAxes, fontsize=13,
                fontweight="bold", ha="left", va="bottom", clip_on=False)
        ax.axvline(0, linestyle="--", color="0.55", linewidth=1.0, zorder=1)
        ax.set_xlim(xlo, xhi)
        ax.set_ylim(len(y)-0.5, -0.5)
        ax.xaxis.set_major_locator(ticker.MultipleLocator(step))
        ax.xaxis.set_major_formatter(ticker.FormatStrFormatter("%.2f"))
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(axis="y", length=0)
        ax.tick_params(axis="x", direction="out", length=3.5, width=0.8)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="0.93", linewidth=0.5)
    a.set_yticks(y, labels=ab)
    a.tick_params(axis="y", pad=5)
    b.tick_params(axis="y", left=False, labelleft=False)
    a.scatter(dmc, y, s=23, marker="o", facecolors="white",
              edgecolors="black", linewidths=0.75, zorder=3)
    b.scatter(dz, y, s=22, marker="s", facecolors="0.55",
              edgecolors="black", linewidths=0.7, zorder=3)
    
    a.set_xlabel(r"RMSE reduction (log$_2$ MIC units)", fontsize=9)
    b.set_xlabel(r"RMSE reduction (log$_2$ MIC units)", fontsize=9)

    dest.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        path = dest / f"UMP_Figure_2.{ext}"
        tmp = path.with_name(path.name + ".partial")
        fig.savefig(tmp, format=ext, dpi=600 if ext == "png" else 300,
                    facecolor="white")
        os.replace(tmp, path)
    plt.close(fig)
    print("Font:", font)
    print("FIGURE 2 COMPLETE:", dest / "UMP_Figure_2.png")
    print("Vector PDF:", dest / "UMP_Figure_2.pdf")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parent.parent)
    args = parser.parse_args()
    try:
        import numpy as np
        import matplotlib as mpl
        mpl.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib import ticker, font_manager
    except ImportError as exc:
        raise RuntimeError("Matplotlib is required. Run: python3 -m pip install matplotlib") from exc
    root = args.root.expanduser().resolve()
    require(root.is_dir(), f"Project root not found: {root}")
    if (sys.platform == "darwin" and len(root.parts) >= 3 and root.parts[1] == "Volumes"):
        require(Path(*root.parts[:3]).is_mount(), "External drive is not mounted.")
    rows = load_data(root, np)
    dest = root / "04_Figures"
    draw(rows, dest, np, mpl, plt, ticker, font_manager)
    write_csv(dest / "UMP_Figure_2_Source_Data.csv", rows)
    print("Source data:", dest / "UMP_Figure_2_Source_Data.csv")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"STOP: {exc}", file=sys.stderr)
        sys.exit(1)
