#!/usr/bin/env python3
"""Figure 1: RMSE and the same-p unitig contribution across retained coordinates.

Read the frozen NB02 results. Create a grayscale PNG and vector PDF in
04_Figures, plus the exact source data CSV. No model fitting or modification
of the completed analyses is performed.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import os
import sys

DIMENSIONS = (64, 128, 256, 512, 1024)
N_OBS = 50460
N_ISOLATES = 9058


def require(ok, msg):
    if not ok:
        raise RuntimeError(msg)


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(8 * 1024**2), b""):
            h.update(b)
    return h.hexdigest()


def read_json(path):
    require(path.is_file(), f"File not found: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def load_data(root, np):
    base = root / "02_Data/02_Analysis_Data/UMP_NB02_Local"
    selected = read_json(base / "dimension_selection/UMP_NB02_Dimension_Selection_Complete.json")
    require(selected["status"] == "complete", "NB02 dimension selection is not complete.")
    binding = selected["binding"]
    require(binding["dimensions"] == list(DIMENSIONS) and binding["observations"] == N_OBS
            and binding["strains"] == N_ISOLATES,
            "Unexpected frozen NB02 dimensions or cohort.")
    rows = []
    for p in DIMENSIONS:
        path = base / f"predictions_p{p}/UMP_NB02_MIC_Prediction_Complete.json"
        require(path.is_file() and sha256(path) == binding["prediction_releases_sha256"][str(p)],
                f"p={p}: prediction release checksum differs from the frozen NB02 release.")
        record = read_json(path)
        require(record["status"] == "complete" and record["binding"]["p"] == p,
                f"p={p}: invalid prediction result.")
        scores = {r["model"]: r for r in record["pooled_performance"]}
        require(set(scores) == {"MC", "zero_unitig", "UMP"} and
                all(r["observations"] == N_OBS for r in scores.values()),
                f"p={p}: unexpected performance records.")
        comparison = [r for r in record["paired_bootstrap"]
                      if r["model"] == "UMP" and r["reference"] == "zero_unitig"]
        require(len(comparison) == 1, f"p={p}: paired comparison missing or duplicated.")
        c = comparison[0]
        require(c["bootstrap_strains"] == N_ISOLATES
                and c["bootstrap_replicates"] == binding["bootstrap_replicates"],
                f"p={p}: unexpected paired bootstrap configuration.")
        row = {
            "p": p,
            "MC_RMSE": float(scores["MC"]["RMSE"]),
            "zero_unitig_RMSE": float(scores["zero_unitig"]["RMSE"]),
            "UMP_RMSE": float(scores["UMP"]["RMSE"]),
            "RMSE_reduction_vs_zero_unitig": float(c["RMSE_gain"]),
            "CI95_lower": float(c["RMSE_gain_CI_lower"]),
            "CI95_upper": float(c["RMSE_gain_CI_upper"]),
        }
        require(all(np.isfinite(v) for v in row.values()), "Nonfinite figure data.")
        require(abs(row["zero_unitig_RMSE"] - row["UMP_RMSE"]
                    - row["RMSE_reduction_vs_zero_unitig"]) <= 1e-10,
                f"p={p}: RMSE reduction does not match the plotted RMSEs.")
        require(row["CI95_lower"] <= row["CI95_upper"], "Invalid confidence interval.")
        rows.append(row)
    require(np.allclose([r["MC_RMSE"] for r in rows], rows[0]["MC_RMSE"],
                        rtol=0, atol=1e-12),
            "Frozen MC RMSE varies across p.")
    return rows


def write_csv(path, rows):
    tmp = path.with_name(path.name + ".partial")
    with tmp.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    os.replace(tmp, path)


def draw(rows, dest, np, mpl, plt, ticker, font_manager):
    # Use Times New Roman when installed; a serif fallback is retained otherwise.
    try:
        font_manager.findfont("Times New Roman", fallback_to_default=False)
        font = "Times New Roman"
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
    p = np.array([r["p"] for r in rows])
    mc = rows[0]["MC_RMSE"]
    zero = np.array([r["zero_unitig_RMSE"] for r in rows])
    ump = np.array([r["UMP_RMSE"] for r in rows])
    delta = np.array([r["RMSE_reduction_vs_zero_unitig"] for r in rows])
    low = np.array([r["CI95_lower"] for r in rows])
    high = np.array([r["CI95_upper"] for r in rows])

    fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.65), layout="constrained",
                             gridspec_kw={"width_ratios": [1, 1]})
    ax, bx = axes
    for a in axes:
        a.set_xscale("log", base=2)
        a.set_xticks(p)
        a.set_xticklabels([str(int(v)) for v in p])
        a.xaxis.set_minor_locator(ticker.NullLocator())
        a.set_xlim(p[0] / 1.12, p[-1] * 1.12)
        a.spines[["top", "right"]].set_visible(False)
        a.tick_params(direction="out", length=3.5, width=0.8)
        a.grid(False)

    ax.axhline(mc, color="0.40", linestyle="--", linewidth=1.25,
               label="MC", zorder=1)
    ax.plot(p, zero, color="0.35", linewidth=1.35, marker="o", markersize=5,
            markerfacecolor="white", markeredgecolor="0.30",
            markeredgewidth=1.0, label="Zero-unitig control", zorder=3)
    ax.plot(p, ump, color="black", linewidth=1.4, marker="s", markersize=4.7,
            markerfacecolor="black", markeredgecolor="black",
            label="UMP", zorder=4)
    ax.set_ylabel(r"RMSE (log$_2$ MIC units)")
    lo = min(mc, float(zero.min()), float(ump.min()))
    hi = max(mc, float(zero.max()), float(ump.max()))
    padding = max(0.004, (hi-lo)*0.07)
    ax.set_ylim(np.floor((lo-padding)/0.02)*0.02, np.ceil((hi+padding)/0.02)*0.02)
    ax.yaxis.set_major_locator(ticker.MultipleLocator(0.02))
    ax.yaxis.set_major_formatter(ticker.FormatStrFormatter("%.2f"))
    ax.legend(loc="upper right", frameon=False, handlelength=2.5, borderpad=0.3)

    # Plot the percentile interval directly, not an assumed symmetric error bar.
    bx.axhline(0.0, color="0.50", linewidth=1.0, linestyle="--", zorder=1)
    bx.vlines(p, low, high, color="black", linewidth=1.0, zorder=2)
    # Horizontal caps are drawn by scatter markers so their length is invariant
    # on the logarithmic p-axis.
    bx.scatter(p, low, marker="_", color="black", s=28, linewidth=1.0, zorder=2)
    bx.scatter(p, high, marker="_", color="black", s=28, linewidth=1.0, zorder=2)
    bx.plot(p, delta, color="black", linewidth=1.25, marker="s", markersize=4.7,
            markerfacecolor="black", zorder=3)
    bx.set_ylabel("RMSE reduction relative to\n"
                  r"zero-unitig control (log$_2$ MIC units)")
    lo = min(0.0, float(low.min()), float(delta.min()))
    hi = max(0.0, float(high.max()), float(delta.max()))
    padding = max(0.0005, (hi-lo)*0.08)
    bx.set_ylim(lo-padding, hi+padding)
    bx.yaxis.set_major_locator(ticker.MaxNLocator(nbins=5))
    bx.yaxis.set_major_formatter(ticker.FormatStrFormatter("%.3f"))

    for tag, a in zip(("A", "B"), axes):
        a.text(0.0, 1.035, tag, transform=a.transAxes, fontsize=13, fontweight="bold",
               ha="left", va="bottom", clip_on=False)
   
    axes[0].set_xlabel(r"Number of retained genomic coordinates ($p$)", fontsize=9)
    axes[1].set_xlabel(r"Number of retained genomic coordinates ($p$)", fontsize=9)

    dest.mkdir(parents=True, exist_ok=True)
    for ext, fmt in (("png", "png"), ("pdf", "pdf")):
        path = dest / f"UMP_Figure_1.{ext}"
        temp = path.with_name(path.name + ".partial")
        fig.savefig(temp, format=fmt, dpi=600 if ext == "png" else 300,
                    facecolor="white")
        os.replace(temp, path)
    plt.close(fig)
    print("Font:", font)
    print("FIGURE 1 COMPLETE:", dest / "UMP_Figure_1.png")
    print("Vector PDF:", dest / "UMP_Figure_1.pdf")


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
    write_csv(dest / "UMP_Figure_1_Source_Data.csv", rows)
    print("Source data:", dest / "UMP_Figure_1_Source_Data.csv")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"STOP: {exc}", file=sys.stderr)
        sys.exit(1)
