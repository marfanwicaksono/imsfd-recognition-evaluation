#!/usr/bin/env python3
"""
Publication-quality figure generator for IMSFD face recognition evaluation.

Reads  results/raw_data.pkl  and  results/results.json  produced by evaluate.py
and generates all figures + LaTeX tables suitable for a journal submission.

All figures are saved at 300 DPI in  results/paper_figures/.

Figures generated:
  fig1_cmc_curves.pdf/png        – CMC rank-1…20 for all models
  fig2_det_curves.pdf/png        – DET (FMR vs FNMR) log-log
  fig3_roc_curves.pdf/png        – ROC linear + semi-log inset
  fig4_score_distributions.pdf/png – Genuine / impostor score histograms per model
  fig5_per_subset_heatmap.pdf/png  – Rank-1 accuracy heatmap (model × subset)
  fig6_speed_accuracy.pdf/png    – Speed–accuracy scatter
  fig7_embedding_norms.pdf/png   – Embedding norm violin plots (gallery + probe)
  fig8_per_identity.pdf/png      – Per-identity Rank-1 accuracy distribution
  fig9_dataset_stats.pdf/png     – Dataset overview bar chart

LaTeX tables:
  tab1_identification.tex        – CMC Rank-1/5/10/20 + 95% CI + EER + d' + AUC
  tab2_verification.tex          – AUC, EER, d', TAR@FAR table
  tab3_per_subset.tex            – Per-subset Rank-1 table

Usage:
    python paper_figures.py                      # all figures + tables
    python paper_figures.py --no-latex           # skip LaTeX tables
    python paper_figures.py --fmt png            # PNG only (no PDF)
"""

import argparse
import json
import pickle
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import seaborn as sns
from matplotlib.lines import Line2D
from scipy.ndimage import gaussian_filter1d

warnings.filterwarnings("ignore", category=UserWarning)

# ─── paths ────────────────────────────────────────────────────────────────────
RESULTS_DIR = Path(__file__).parent / "results"
OUT_DIR     = RESULTS_DIR / "paper_figures"

# ─── journal style ────────────────────────────────────────────────────────────
FONT_SIZE   = 9
LABEL_SIZE  = 10
TITLE_SIZE  = 11
LINE_WIDTH  = 1.4
DPI         = 300

# IEEE / Elsevier-compatible rcParams
RC = {
    "font.family":       "serif",
    "font.serif":        ["Times New Roman", "DejaVu Serif", "serif"],
    "font.size":         FONT_SIZE,
    "axes.titlesize":    TITLE_SIZE,
    "axes.labelsize":    LABEL_SIZE,
    "xtick.labelsize":   FONT_SIZE,
    "ytick.labelsize":   FONT_SIZE,
    "legend.fontsize":   FONT_SIZE - 1,
    "figure.dpi":        DPI,
    "savefig.dpi":       DPI,
    "savefig.bbox":      "tight",
    "pdf.fonttype":      42,   # TrueType in PDF (no Type 3 fonts)
    "ps.fonttype":       42,
    "axes.spines.top":   False,
    "axes.spines.right": False,
    "axes.grid":         True,
    "grid.alpha":        0.3,
    "grid.linewidth":    0.5,
    "lines.linewidth":   LINE_WIDTH,
    "axes.linewidth":    0.8,
}
plt.rcParams.update(RC)

# Color palette – print-safe, accessible
PALETTE = [
    "#1f77b4", "#ff7f0e", "#2ca02c", "#d62728",
    "#9467bd", "#8c564b", "#e377c2", "#7f7f7f",
    "#bcbd22", "#17becf",
]

# Short display name mapping
SHORT_NAME = {
    "FaceNet (vggface2)":          "FaceNet-VGG2",
    "FaceNet (casia-webface)":     "FaceNet-CASIA",
    "ArcFace (R50, MS1MV2)":       "ArcFace-R50",
    "ArcFace (R100, MS1MV2)":      "ArcFace-R100",
    "AdaFace (R100, WebFace4M)":   "AdaFace-R100",
    "AdaFace (R50, MS1MV2)":       "AdaFace-R50",
    "MagFace (R100, MS1MV2)":      "MagFace-R100",
    "ElasticFace-Arc (R100, MS1MV2)": "ElasticFace-R100",
}


def short(name):
    return SHORT_NAME.get(name, name)


def save_fig(fig, stem, fmt_list):
    for fmt in fmt_list:
        path = OUT_DIR / f"{stem}.{fmt}"
        fig.savefig(path, format=fmt)
    print(f"  Saved: {stem}")


# ══════════════════════════════════════════════════════════════════════════════
# Figure 1 – CMC curves
# ══════════════════════════════════════════════════════════════════════════════

def fig_cmc(raw, fmt_list):
    models = list(raw.keys())
    ranks  = range(1, 21)

    fig, ax = plt.subplots(figsize=(5, 4))
    for i, mn in enumerate(models):
        cmc  = raw[mn]["cmc"]
        ys   = [cmc.get(f"Rank-{k}", np.nan) * 100 for k in ranks]
        ax.plot(list(ranks), ys, color=PALETTE[i % len(PALETTE)],
                marker="o", markersize=3, markevery=4, label=short(mn))

    ax.set_xlabel("Rank")
    ax.set_ylabel("Identification Rate (%)")
    ax.set_title("CMC Curves — IMSFD (All Subsets)")
    ax.set_xlim(1, 20)
    ax.set_ylim(0, 102)
    ax.set_xticks([1, 5, 10, 15, 20])
    ax.legend(loc="lower right", ncol=2)
    save_fig(fig, "fig1_cmc_curves", fmt_list)
    plt.close(fig)


# ══════════════════════════════════════════════════════════════════════════════
# Figure 2 – DET curves
# ══════════════════════════════════════════════════════════════════════════════

def _det_axis_ticks():
    """Convenient FAR / FRR tick values for DET."""
    return [0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5]


def fig_det(raw, fmt_list):
    fig, ax = plt.subplots(figsize=(5, 4))
    has_data = False

    for i, mn in enumerate(raw.keys()):
        v = raw[mn].get("verification", {})
        if not v or "fpr" not in v:
            continue
        fpr   = np.asarray(v["fpr"])
        fnr   = 1.0 - np.asarray(v["tpr"])

        # log-scale DET
        fpr_s = np.clip(fpr, 1e-4, 1)
        fnr_s = np.clip(fnr, 1e-4, 1)

        # sort by FMR
        order = np.argsort(fpr_s)
        ax.plot(fpr_s[order], fnr_s[order],
                color=PALETTE[i % len(PALETTE)],
                label=short(mn))
        has_data = True

    if not has_data:
        plt.close(fig)
        print("  Skipping DET (no verification data)")
        return

    ticks = _det_axis_ticks()
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlim(1e-4, 1); ax.set_ylim(1e-4, 1)
    ax.set_xticks(ticks); ax.set_yticks(ticks)
    ax.xaxis.set_major_formatter(mticker.PercentFormatter(xmax=1, decimals=1))
    ax.yaxis.set_major_formatter(mticker.PercentFormatter(xmax=1, decimals=1))
    ax.set_xlabel("False Match Rate (FMR)")
    ax.set_ylabel("False Non-Match Rate (FNMR)")
    ax.set_title("DET Curves — IMSFD")
    ax.plot([1e-4, 1], [1e-4, 1], "k--", lw=0.7, alpha=0.5, label="Chance")
    ax.legend(loc="upper right", ncol=2)
    save_fig(fig, "fig2_det_curves", fmt_list)
    plt.close(fig)


# ══════════════════════════════════════════════════════════════════════════════
# Figure 3 – ROC curves
# ══════════════════════════════════════════════════════════════════════════════

def fig_roc(raw, fmt_list):
    fig, axes = plt.subplots(1, 2, figsize=(9, 4))
    has_data = False

    for i, mn in enumerate(raw.keys()):
        v = raw[mn].get("verification", {})
        if not v or "fpr" not in v:
            continue
        fpr = np.asarray(v["fpr"])
        tpr = np.asarray(v["tpr"])
        auc_val = float(np.trapz(tpr, fpr))

        c = PALETTE[i % len(PALETTE)]
        lbl = f"{short(mn)} (AUC={auc_val:.4f})"
        axes[0].plot(fpr, tpr, color=c, label=lbl)
        axes[1].plot(fpr, tpr, color=c, label=lbl)
        has_data = True

    if not has_data:
        plt.close(fig)
        print("  Skipping ROC (no verification data)")
        return

    for ax in axes:
        ax.plot([0, 1], [0, 1], "k--", lw=0.7, alpha=0.5)
        ax.set_xlabel("FPR"); ax.set_ylabel("TPR")

    axes[0].set_title("ROC Curves (Linear)")
    axes[0].set_xlim(0, 1); axes[0].set_ylim(0, 1)
    axes[0].legend(fontsize=7, loc="lower right")

    axes[1].set_title("ROC Curves (Semi-log)")
    axes[1].set_xscale("log")
    axes[1].set_xlim(1e-4, 1); axes[1].set_ylim(0, 1)
    axes[1].legend(fontsize=7, loc="lower right")
    axes[1].xaxis.set_major_formatter(
        mticker.FuncFormatter(lambda x, _: f"{x*100:.3g}%"))

    plt.tight_layout()
    save_fig(fig, "fig3_roc_curves", fmt_list)
    plt.close(fig)


# ══════════════════════════════════════════════════════════════════════════════
# Figure 4 – Score distributions
# ══════════════════════════════════════════════════════════════════════════════

def fig_score_dist(raw, fmt_list):
    models = [mn for mn in raw if raw[mn].get("verification") and
              "scores" in raw[mn]["verification"]]
    if not models:
        print("  Skipping score distributions (no data)")
        return

    ncols = min(4, len(models))
    nrows = (len(models) + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols,
                             figsize=(3.5 * ncols, 3 * nrows),
                             sharey=False)
    axes = np.array(axes).flatten()

    for i, mn in enumerate(models):
        v = raw[mn]["verification"]
        sc     = np.asarray(v["scores"])
        is_same = np.asarray(v["is_same"])
        genuine  = sc[is_same == 1]
        impostor = sc[is_same == 0]
        ax = axes[i]

        bins = np.linspace(sc.min() - 0.05, sc.max() + 0.05, 60)
        ax.hist(impostor, bins=bins, density=True, alpha=0.65,
                color="#d62728", label="Impostor")
        ax.hist(genuine, bins=bins, density=True, alpha=0.65,
                color="#1f77b4", label="Genuine")

        # EER line
        from sklearn.metrics import roc_curve
        fpr, tpr, thr = roc_curve(is_same, sc)
        fnr = 1 - tpr
        eer_idx = np.argmin(np.abs(fpr - fnr))
        eer_thr = thr[eer_idx]
        ax.axvline(eer_thr, color="k", lw=1, ls="--", alpha=0.8)

        ax.set_title(short(mn), fontsize=FONT_SIZE)
        ax.set_xlabel("Cosine similarity")
        ax.set_ylabel("Density")
        if i == 0:
            ax.legend(fontsize=7)

    # hide unused axes
    for j in range(len(models), len(axes)):
        axes[j].set_visible(False)

    fig.suptitle("Score Distributions (Genuine vs. Impostor)", fontsize=TITLE_SIZE)
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    save_fig(fig, "fig4_score_distributions", fmt_list)
    plt.close(fig)


# ══════════════════════════════════════════════════════════════════════════════
# Figure 5 – Per-subset heatmap
# ══════════════════════════════════════════════════════════════════════════════

def fig_per_subset_heatmap(raw, fmt_list):
    subsets = []
    for mn in raw:
        subsets.extend(raw[mn].get("per_subset_cmc", {}).keys())
    subsets = sorted(set(subsets))
    if not subsets:
        print("  Skipping per-subset heatmap (no data)")
        return

    models = list(raw.keys())
    data = np.zeros((len(models), len(subsets)))
    for i, mn in enumerate(models):
        psc = raw[mn].get("per_subset_cmc", {})
        for j, s in enumerate(subsets):
            data[i, j] = psc.get(s, {}).get("Rank-1", 0) * 100

    fig, ax = plt.subplots(figsize=(max(5, len(subsets) * 1.2),
                                    max(4, len(models) * 0.7)))
    im = ax.imshow(data, aspect="auto", cmap="RdYlGn", vmin=50, vmax=100)

    ax.set_xticks(range(len(subsets))); ax.set_xticklabels(subsets)
    ax.set_yticks(range(len(models)));
    ax.set_yticklabels([short(mn) for mn in models], fontsize=FONT_SIZE)
    ax.set_xlabel("Subset"); ax.set_title("Rank-1 Accuracy (%) per Subset")

    for i in range(len(models)):
        for j in range(len(subsets)):
            ax.text(j, i, f"{data[i,j]:.1f}", ha="center", va="center",
                    fontsize=FONT_SIZE - 1,
                    color="black" if 60 < data[i,j] < 90 else "white")

    cb = plt.colorbar(im, ax=ax, shrink=0.8)
    cb.set_label("Rank-1 (%)")
    plt.tight_layout()
    save_fig(fig, "fig5_per_subset_heatmap", fmt_list)
    plt.close(fig)


# ══════════════════════════════════════════════════════════════════════════════
# Figure 6 – Speed–accuracy scatter
# ══════════════════════════════════════════════════════════════════════════════

def fig_speed_accuracy(raw, fmt_list):
    pts = []
    for mn in raw:
        sp = raw[mn].get("speed", {})
        cmc = raw[mn].get("cmc", {})
        if sp and "images_per_sec" in sp and "Rank-1" in cmc:
            pts.append((sp["images_per_sec"], cmc["Rank-1"] * 100, short(mn)))

    if len(pts) < 2:
        print("  Skipping speed–accuracy plot (insufficient data)")
        return

    fig, ax = plt.subplots(figsize=(5.5, 4))
    for i, (x, y, lbl) in enumerate(pts):
        ax.scatter(x, y, s=80, color=PALETTE[i % len(PALETTE)], zorder=3)
        ax.annotate(lbl, (x, y), textcoords="offset points",
                    xytext=(5, 3), fontsize=7)

    ax.set_xlabel("Throughput (images / sec)")
    ax.set_ylabel("Rank-1 Accuracy (%)")
    ax.set_title("Speed–Accuracy Trade-off — IMSFD")
    ax.set_ylim(top=min(105, ax.get_ylim()[1] + 5))
    plt.tight_layout()
    save_fig(fig, "fig6_speed_accuracy", fmt_list)
    plt.close(fig)


# ══════════════════════════════════════════════════════════════════════════════
# Figure 7 – Embedding norm violin
# ══════════════════════════════════════════════════════════════════════════════

def fig_embedding_norms(raw, fmt_list):
    models = list(raw.keys())
    gal_norms_all = [raw[mn].get("gallery_norms", np.array([])) for mn in models]
    prb_norms_all = [raw[mn].get("probe_norms",   np.array([])) for mn in models]

    if all(len(n) == 0 for n in gal_norms_all):
        print("  Skipping norm violin (no data)")
        return

    fig, axes = plt.subplots(1, 2, figsize=(9, 4), sharey=False)
    xlabels = [short(mn) for mn in models]

    for ax, norms_list, split in zip(axes, [gal_norms_all, prb_norms_all],
                                     ["Gallery", "Probe"]):
        data   = [n for n in norms_list if len(n) > 0]
        labels = [xlabels[i] for i, n in enumerate(norms_list) if len(n) > 0]
        parts  = ax.violinplot(data, positions=range(len(data)),
                               showmedians=True, showextrema=True)
        for pc in parts["bodies"]:
            pc.set_alpha(0.6)
        ax.set_xticks(range(len(labels)))
        ax.set_xticklabels(labels, rotation=40, ha="right", fontsize=7)
        ax.set_ylabel("L2 Norm of Embedding")
        ax.set_title(f"Embedding Norms — {split} Set")

    plt.tight_layout()
    save_fig(fig, "fig7_embedding_norms", fmt_list)
    plt.close(fig)


# ══════════════════════════════════════════════════════════════════════════════
# Figure 8 – Per-identity accuracy distribution
# ══════════════════════════════════════════════════════════════════════════════

def fig_per_identity(raw, fmt_list):
    models = list(raw.keys())
    all_accs = {}
    for mn in models:
        pid = raw[mn].get("per_identity_acc", {})
        if pid:
            all_accs[short(mn)] = list(pid.values())

    if not all_accs:
        print("  Skipping per-identity (no data)")
        return

    # Box plot
    fig, ax = plt.subplots(figsize=(max(6, len(all_accs) * 1.0), 4))
    data   = [np.array(v) * 100 for v in all_accs.values()]
    labels = list(all_accs.keys())

    bp = ax.boxplot(data, patch_artist=True, notch=False,
                    medianprops=dict(color="black", lw=1.5))
    for patch, color in zip(bp["boxes"], PALETTE):
        patch.set_facecolor(color); patch.set_alpha(0.6)

    ax.set_xticks(range(1, len(labels)+1))
    ax.set_xticklabels(labels, rotation=35, ha="right", fontsize=FONT_SIZE)
    ax.set_ylabel("Per-Identity Rank-1 Accuracy (%)")
    ax.set_title("Per-Identity Accuracy Distribution")
    ax.set_ylim(-5, 108)
    plt.tight_layout()
    save_fig(fig, "fig8_per_identity_accuracy", fmt_list)
    plt.close(fig)


# ══════════════════════════════════════════════════════════════════════════════
# Figure 9 – Dataset statistics
# ══════════════════════════════════════════════════════════════════════════════

def fig_dataset_stats(raw, fmt_list):
    # Derive from gallery/probe labels in the first available model
    for mn in raw:
        gal_lbl = raw[mn].get("gallery_labels")
        prb_lbl = raw[mn].get("probe_labels")
        per_cmc = raw[mn].get("per_subset_cmc", {})
        if gal_lbl is not None:
            break
    else:
        print("  Skipping dataset stats (no label data)")
        return

    # We don't have subset info per-image in raw_data, so use per_subset_cmc keys
    subsets = sorted(per_cmc.keys()) if per_cmc else ["A1", "A2", "B1"]

    # Approximate: total IDs and images per subset from per_subset_cmc keys
    # (we only have exact split counts if dataset was loaded — estimate from labels)
    n_train_ids = len(np.unique(gal_lbl))
    n_test_ids  = len(np.unique(prb_lbl))
    n_train_imgs = len(gal_lbl)
    n_test_imgs  = len(prb_lbl)

    fig, axes = plt.subplots(1, 2, figsize=(8, 3.5))

    # Panel A – total images per split
    ax = axes[0]
    splits = ["Training", "Testing"]
    counts = [n_train_imgs, n_test_imgs]
    bars = ax.bar(splits, counts, color=["#1f77b4", "#ff7f0e"], width=0.4)
    for bar, n in zip(bars, counts):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 50,
                str(n), ha="center", va="bottom", fontsize=FONT_SIZE)
    ax.set_ylabel("Number of Images")
    ax.set_title("IMSFD: Images per Split")

    # Panel B – identities per split
    ax = axes[1]
    id_counts = [n_train_ids, n_test_ids]
    bars = ax.bar(splits, id_counts, color=["#2ca02c", "#d62728"], width=0.4)
    for bar, n in zip(bars, id_counts):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                str(n), ha="center", va="bottom", fontsize=FONT_SIZE)
    ax.set_ylabel("Number of Identities")
    ax.set_title("IMSFD: Identities per Split")

    plt.tight_layout()
    save_fig(fig, "fig9_dataset_stats", fmt_list)
    plt.close(fig)


# ══════════════════════════════════════════════════════════════════════════════
# Figure 10 – Computing usage (params vs accuracy, memory vs speed)
# ══════════════════════════════════════════════════════════════════════════════

def fig_compute_usage(raw, results_json, fmt_list):
    pts = []
    for mn in raw:
        cp  = raw[mn].get("compute", {})
        cmc = raw[mn].get("cmc", {})
        sp  = raw[mn].get("speed", {})
        if not cp or "total_params_M" not in cp or "Rank-1" not in cmc:
            continue
        pts.append({
            "name":     short(mn),
            "params_M": cp["total_params_M"],
            "flops_G":  cp.get("flops_G"),
            "mem_mb":   cp.get("peak_memory_mb"),
            "rank1":    cmc["Rank-1"] * 100,
            "speed":    sp.get("images_per_sec"),
        })

    if len(pts) < 2:
        # fallback: try results_json
        if results_json:
            for mn, data in results_json.items():
                cp  = data.get("compute", {})
                ident = data.get("identification", {})
                sp  = data.get("speed", {})
                if not cp or "total_params_M" not in cp:
                    continue
                pts.append({
                    "name":     short(mn),
                    "params_M": cp["total_params_M"],
                    "flops_G":  cp.get("flops_G"),
                    "mem_mb":   cp.get("peak_memory_mb"),
                    "rank1":    ident.get("Rank-1", 0) * 100,
                    "speed":    sp.get("images_per_sec") if sp else None,
                })

    if len(pts) < 2:
        print("  Skipping computing usage plot (insufficient data)")
        return

    has_flops = any(p["flops_G"] is not None for p in pts)
    has_mem   = any(p["mem_mb"] is not None for p in pts)
    ncols = 1 + (1 if has_flops else 0) + (1 if has_mem else 0)
    fig, axes = plt.subplots(1, ncols, figsize=(4.5 * ncols, 4))
    if ncols == 1:
        axes = [axes]

    col = 0

    # Panel A: Params vs Rank-1
    ax = axes[col]
    for i, p in enumerate(pts):
        ax.scatter(p["params_M"], p["rank1"], s=90,
                   color=PALETTE[i % len(PALETTE)], zorder=3)
        ax.annotate(p["name"], (p["params_M"], p["rank1"]),
                    textcoords="offset points", xytext=(5, 4), fontsize=7)
    ax.set_xlabel("Parameters (M)")
    ax.set_ylabel("Rank-1 Accuracy (%)")
    ax.set_title("Parameters vs. Accuracy")
    col += 1

    # Panel B: FLOPs vs Rank-1
    if has_flops:
        ax = axes[col]
        for i, p in enumerate(pts):
            if p["flops_G"] is not None:
                ax.scatter(p["flops_G"], p["rank1"], s=90,
                           color=PALETTE[i % len(PALETTE)], zorder=3)
                ax.annotate(p["name"], (p["flops_G"], p["rank1"]),
                            textcoords="offset points", xytext=(5, 4), fontsize=7)
        ax.set_xlabel("FLOPs (G)")
        ax.set_ylabel("Rank-1 Accuracy (%)")
        ax.set_title("FLOPs vs. Accuracy")
        col += 1

    # Panel C: GPU Memory vs Speed
    if has_mem:
        ax = axes[col]
        for i, p in enumerate(pts):
            if p["mem_mb"] is not None and p["speed"] is not None:
                ax.scatter(p["mem_mb"], p["speed"], s=90,
                           color=PALETTE[i % len(PALETTE)], zorder=3)
                ax.annotate(p["name"], (p["mem_mb"], p["speed"]),
                            textcoords="offset points", xytext=(5, 4), fontsize=7)
        ax.set_xlabel("GPU Peak Memory (MB)")
        ax.set_ylabel("Throughput (images/sec)")
        ax.set_title("Memory vs. Throughput")

    plt.tight_layout()
    save_fig(fig, "fig10_compute_usage", fmt_list)
    plt.close(fig)


# ══════════════════════════════════════════════════════════════════════════════
# LaTeX tables
# ══════════════════════════════════════════════════════════════════════════════

def _fmt_pct(v, dec=2):
    return f"{v*100:.{dec}f}"


def _fmt_f(v, dec=4):
    return f"{v:.{dec}f}"


def _escape(s):
    return s.replace("_", r"\_").replace("&", r"\&").replace("%", r"\%")


def _get_verif_scalars(mn, raw, results_json):
    """Return scalar verification metrics from results_json (preferred) or raw."""
    # raw["verification"] has numpy arrays (scores, fpr, tpr) not scalars
    rj = (results_json or {}).get(mn, {}).get("verification", {})
    if rj:
        return rj
    return {}


def latex_identification_table(raw, results_json, out_path):
    """CMC + verification metrics — one row per model."""
    lines = []
    lines.append(r"\begin{table}[!htbp]")
    lines.append(r"\centering")
    lines.append(r"\caption{Closed-Set Identification and Face Verification Results on IMSFD}")
    lines.append(r"\label{tab:main_results}")
    lines.append(r"\resizebox{\textwidth}{!}{%")
    lines.append(r"\begin{tabular}{lcccccccc}")
    lines.append(r"\toprule")
    lines.append(
        r"Model & Rank-1 (\%) & 95\% CI & Rank-5 (\%) & Rank-10 (\%) & "
        r"AUC & EER (\%) & $d'$ & TAR@FAR=0.1\% \\"
    )
    lines.append(r"\midrule")

    for mn in raw:
        cmc  = raw[mn].get("cmc", {})
        v    = _get_verif_scalars(mn, raw, results_json)
        r1   = cmc.get("Rank-1",  0)
        r5   = cmc.get("Rank-5",  0)
        r10  = cmc.get("Rank-10", 0)
        auc  = v.get("AUC", float("nan"))
        eer  = v.get("EER", float("nan"))
        dp   = v.get("d_prime", float("nan"))
        tar  = v.get("TAR@FAR=0.1000%", float("nan"))

        # CI from results.json if available
        ci_lo = ci_hi = r1
        if results_json and mn in results_json:
            ci = results_json[mn].get("ci_rank1", {})
            ci_lo = ci.get("ci_lo", r1)
            ci_hi = ci.get("ci_hi", r1)

        ci_str = f"[{_fmt_pct(ci_lo)}, {_fmt_pct(ci_hi)}]"

        row_vals = [
            _escape(short(mn)),
            _fmt_pct(r1),
            ci_str,
            _fmt_pct(r5),
            _fmt_pct(r10),
            _fmt_f(auc) if not np.isnan(auc) else "--",
            _fmt_pct(eer) if not np.isnan(eer) else "--",
            f"{dp:.3f}" if not np.isnan(dp) else "--",
            _fmt_pct(tar) if not np.isnan(tar) else "--",
        ]
        lines.append("  " + " & ".join(row_vals) + r" \\")

    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")
    lines.append(r"}")  # resizebox
    lines.append(r"\end{table}")

    out_path.write_text("\n".join(lines))
    print(f"  Saved: {out_path.name}")


def latex_verification_table(raw, out_path, results_json=None):
    """Full verification metrics."""
    far_keys_display = [
        ("TAR@FAR=0.0001%", "0.0001"),
        ("TAR@FAR=0.0010%", "0.001"),
        ("TAR@FAR=0.1000%", "0.1"),
        ("TAR@FAR=1.0000%", "1"),
        ("TAR@FAR=10.0000%", "10"),
    ]

    lines = []
    lines.append(r"\begin{table}[!htbp]")
    lines.append(r"\centering")
    lines.append(r"\caption{Face Verification Metrics on IMSFD}")
    lines.append(r"\label{tab:verification}")
    lines.append(r"\resizebox{\textwidth}{!}{%")

    ncols = 4 + len(far_keys_display)
    col_spec = "l" + "c" * (ncols - 1)
    lines.append(f"\\begin{{tabular}}{{{col_spec}}}")
    lines.append(r"\toprule")

    far_header = " & ".join(f"TAR@{d}\\%" for _, d in far_keys_display)
    lines.append(f"Model & AUC & EER (\\%) & $d'$ & {far_header} \\\\")
    lines.append(r"\midrule")

    for mn in raw:
        v = _get_verif_scalars(mn, raw, results_json)
        if not v:
            continue
        auc = v.get("AUC", float("nan"))
        eer = v.get("EER", float("nan"))
        dp  = v.get("d_prime", float("nan"))
        row_vals = [
            _escape(short(mn)),
            _fmt_f(auc) if not np.isnan(auc) else "--",
            _fmt_pct(eer, 2) if not np.isnan(eer) else "--",
            f"{dp:.3f}" if not np.isnan(dp) else "--",
        ]
        for key, _ in far_keys_display:
            tar = v.get(key, float("nan"))
            row_vals.append(_fmt_pct(tar, 2) if not np.isnan(tar) else "--")
        lines.append("  " + " & ".join(row_vals) + r" \\")

    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")
    lines.append(r"}")
    lines.append(r"\end{table}")
    out_path.write_text("\n".join(lines))
    print(f"  Saved: {out_path.name}")


def latex_compute_table(raw, results_json, out_path):
    """Computational cost table: params, FLOPs, GPU memory, speed."""
    lines = []
    lines.append(r"\begin{table}[!htbp]")
    lines.append(r"\centering")
    lines.append(r"\caption{Computational cost of evaluated models. Params = total learnable parameters; FLOPs = floating-point operations for a single $112^2$ or $160^2$ input; Memory = GPU peak memory during inference (batch size 64); Speed = inference throughput.}")
    lines.append(r"\label{tab:compute}")
    lines.append(r"\begin{tabular}{lcccc}")
    lines.append(r"\toprule")
    lines.append(r"Model & Params (M) & FLOPs (G) & Memory (MB) & Speed (img/s) \\")
    lines.append(r"\midrule")

    for mn in raw:
        cp = raw[mn].get("compute", {})
        sp = raw[mn].get("speed", {})
        # fallback to results_json
        if not cp and results_json and mn in results_json:
            cp = results_json[mn].get("compute", {})
        if not sp and results_json and mn in results_json:
            sp = results_json[mn].get("speed", {})

        params = f"{cp['total_params_M']:.2f}" if cp.get("total_params_M") else "--"
        flops  = f"{cp['flops_G']:.2f}" if cp.get("flops_G") else "--"
        mem    = f"{cp['peak_memory_mb']:.0f}" if cp.get("peak_memory_mb") else "--"
        speed  = f"{sp['images_per_sec']:.0f}" if sp.get("images_per_sec") else "--"

        lines.append(f"  {_escape(short(mn))} & {params} & {flops} & {mem} & {speed} \\\\")

    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")
    lines.append(r"\end{table}")
    out_path.write_text("\n".join(lines))
    print(f"  Saved: {out_path.name}")


def latex_per_subset_table(raw, out_path):
    subsets = sorted({s for mn in raw for s in raw[mn].get("per_subset_cmc", {})})
    if not subsets:
        print("  Skipping per-subset LaTeX (no data)")
        return

    lines = []
    lines.append(r"\begin{table}[!htbp]")
    lines.append(r"\centering")
    lines.append(r"\caption{Per-Subset Rank-1 Accuracy (\%) on IMSFD}")
    lines.append(r"\label{tab:per_subset}")
    col_spec = "l" + "c" * len(subsets)
    lines.append(f"\\begin{{tabular}}{{{col_spec}}}")
    lines.append(r"\toprule")
    lines.append("Model & " + " & ".join(subsets) + r" \\")
    lines.append(r"\midrule")

    for mn in raw:
        psc = raw[mn].get("per_subset_cmc", {})
        row_vals = [_escape(short(mn))]
        for s in subsets:
            r1 = psc.get(s, {}).get("Rank-1", float("nan"))
            row_vals.append(_fmt_pct(r1) if not np.isnan(r1) else "--")
        lines.append("  " + " & ".join(row_vals) + r" \\")

    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")
    lines.append(r"\end{table}")
    out_path.write_text("\n".join(lines))
    print(f"  Saved: {out_path.name}")


# ══════════════════════════════════════════════════════════════════════════════
# McNemar's test (supplemental)
# ══════════════════════════════════════════════════════════════════════════════

def compute_mcnemar(raw, out_path):
    """Pairwise McNemar's test on per-probe Rank-1 arrays."""
    from itertools import combinations
    from statsmodels.stats.contingency_tables import mcnemar

    models = [mn for mn in raw if "per_probe_rank1" in raw[mn]]
    if len(models) < 2:
        print("  Skipping McNemar (insufficient per-probe data)")
        return

    rows = []
    rows.append("McNemar's Test (pairwise Rank-1, α=0.05)\n")
    rows.append(f"{'Model A':<35} {'Model B':<35} {'chi2':>8} {'p-value':>10} {'sig':>5}")
    rows.append("-" * 95)

    for mnA, mnB in combinations(models, 2):
        aA = raw[mnA]["per_probe_rank1"].astype(bool)
        aB = raw[mnB]["per_probe_rank1"].astype(bool)
        if len(aA) != len(aB):
            rows.append(f"  {short(mnA)} vs {short(mnB)}: length mismatch, skip")
            continue
        # contingency table
        b = int(np.sum(aA & ~aB))   # A correct, B wrong
        c = int(np.sum(~aA & aB))   # A wrong, B correct
        table = [[int(np.sum(aA & aB)), c],
                 [b, int(np.sum(~aA & ~aB))]]
        try:
            result = mcnemar(table, exact=False, correction=True)
            sig = "*" if result.pvalue < 0.05 else " "
            rows.append(
                f"  {short(mnA):<33} {short(mnB):<33} "
                f"{result.statistic:>8.3f} {result.pvalue:>10.4f} {sig:>5}"
            )
        except Exception as e:
            rows.append(f"  {short(mnA)} vs {short(mnB)}: error {e}")

    out_path.write_text("\n".join(rows))
    print(f"  Saved: {out_path.name}")


# ══════════════════════════════════════════════════════════════════════════════
# Main
# ══════════════════════════════════════════════════════════════════════════════

def main():
    global OUT_DIR
    _default_out = str(OUT_DIR)
    parser = argparse.ArgumentParser(
        description="Generate publication-quality figures from evaluate.py outputs")
    parser.add_argument("--results-dir", default=str(RESULTS_DIR))
    parser.add_argument("--out-dir",     default=_default_out)
    parser.add_argument("--fmt",         default="both",
                        choices=["pdf", "png", "both"],
                        help="Output format (default: both PDF and PNG)")
    parser.add_argument("--no-latex",    action="store_true",
                        help="Skip LaTeX table generation")
    parser.add_argument("--no-mcnemar",  action="store_true",
                        help="Skip McNemar's test (requires statsmodels)")
    args = parser.parse_args()

    results_dir = Path(args.results_dir)
    out_dir     = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # update OUT_DIR used by save_fig
    OUT_DIR = out_dir

    fmt_list = (["pdf", "png"] if args.fmt == "both" else [args.fmt])

    # ── load data ─────────────────────────────────────────────────────────────
    pkl_path = results_dir / "raw_data.pkl"
    json_path = results_dir / "results.json"

    if not pkl_path.exists():
        print(f"ERROR: {pkl_path} not found. Run evaluate.py first.")
        return

    print(f"Loading {pkl_path} ...")
    with open(pkl_path, "rb") as f:
        raw = pickle.load(f)

    results_json = None
    if json_path.exists():
        with open(json_path) as f:
            results_json = json.load(f)

    print(f"Models in raw_data: {list(raw.keys())}")
    print(f"Output dir: {out_dir}\n")

    # ── figures ───────────────────────────────────────────────────────────────
    print("Generating figures...")
    fig_cmc(raw, fmt_list)
    fig_det(raw, fmt_list)
    fig_roc(raw, fmt_list)
    fig_score_dist(raw, fmt_list)
    fig_per_subset_heatmap(raw, fmt_list)
    fig_speed_accuracy(raw, fmt_list)
    fig_embedding_norms(raw, fmt_list)
    fig_per_identity(raw, fmt_list)
    fig_dataset_stats(raw, fmt_list)
    fig_compute_usage(raw, results_json, fmt_list)

    # ── LaTeX tables ──────────────────────────────────────────────────────────
    if not args.no_latex:
        print("\nGenerating LaTeX tables...")
        latex_identification_table(
            raw, results_json, out_dir / "tab1_identification.tex")
        latex_verification_table(raw, out_dir / "tab2_verification.tex", results_json)
        latex_per_subset_table(raw, out_dir / "tab3_per_subset.tex")
        latex_compute_table(raw, results_json, out_dir / "tab4_compute.tex")

    # ── McNemar's test ────────────────────────────────────────────────────────
    if not args.no_mcnemar:
        print("\nRunning McNemar's tests...")
        try:
            compute_mcnemar(raw, out_dir / "mcnemar_test.txt")
        except ImportError:
            print("  statsmodels not installed; skipping McNemar's test.")
            print("  Install with: pip install statsmodels")

    print(f"\nAll outputs saved to: {out_dir}")


if __name__ == "__main__":
    main()
