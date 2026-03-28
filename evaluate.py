#!/usr/bin/env python3
"""
Comprehensive evaluation of SOTA face recognition models on the IMSFD dataset.

Evaluation protocol:
  1. Closed-set identification   - Gallery = training set (mean centroid per identity)
                                 - Probe   = testing set
                                 - Metrics: CMC Rank-1…20, 95% CI via bootstrap

  2. Face verification           - 10 000 positive + 10 000 negative pairs
                                 - Metrics: AUC, EER, d-prime, TAR@FAR (0.001/0.01/0.1/1/10 %)
                                 - Full ROC / DET / score-distribution data saved

  3. Per-subset analysis         - A1, A2, B1 separately

  4. Inference speed benchmark

  5. t-SNE embedding visualization

Raw data is saved to  results/raw_data.pkl  so that paper_figures.py can
regenerate all publication-quality figures without re-running inference.

Usage:
    python evaluate.py                        # all available models
    python evaluate.py --models facenet_vgg2 adaface_r100
    python evaluate.py --no-tsne --no-speed   # faster run
    python evaluate.py --bootstrap-n 2000     # bootstrap iterations
"""

import argparse
import json
import os
import pickle
import sys
import time
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch
import torch.nn.functional as F
from scipy import stats as sp_stats
from sklearn.manifold import TSNE
from sklearn.metrics import auc, roc_curve
from torch.utils.data import DataLoader
from tqdm import tqdm

from dataset import IMSFDDataset, get_facenet_transform, get_iresnet_transform
from models import FaceModel, get_model, list_available_models


RESULTS_DIR = Path(__file__).parent / "results"
MAX_CMC_RANK = 20


# ──────────────────────────────────────────────────────────────────────────────
# Embedding extraction
# ──────────────────────────────────────────────────────────────────────────────

def extract_embeddings(model, dataset, device, batch_size=64, num_workers=4):
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False,
                        num_workers=num_workers, pin_memory=True, drop_last=False)
    all_emb, all_lbl = [], []
    for imgs, labels, _ in tqdm(loader, desc=f"  Extracting ({model.name})", leave=False):
        all_emb.append(model.get_embedding(imgs.to(device)).cpu().numpy())
        all_lbl.append(labels.numpy())
    return np.concatenate(all_emb), np.concatenate(all_lbl)


def compute_gallery_centroids(embeddings, labels):
    unique_labels = np.unique(labels)
    centroids, centroid_labels = [], []
    for lbl in unique_labels:
        m = embeddings[labels == lbl].mean(axis=0)
        m /= np.linalg.norm(m) + 1e-10
        centroids.append(m)
        centroid_labels.append(lbl)
    return np.array(centroids), np.array(centroid_labels)


# ──────────────────────────────────────────────────────────────────────────────
# Closed-set identification  (CMC + bootstrap CI)
# ──────────────────────────────────────────────────────────────────────────────

def closed_set_identification(gallery_centroids, gallery_labels,
                               probe_embeddings, probe_labels,
                               max_rank=MAX_CMC_RANK):
    """Return dict with Rank-k accuracy for k=1…max_rank, plus per-probe boolean."""
    sim = probe_embeddings @ gallery_centroids.T          # (P, G)
    sorted_idx = np.argsort(-sim, axis=1)                # (P, G) descending
    sorted_lbl = gallery_labels[sorted_idx]              # (P, G)

    correct_at = {}
    max_k = min(max_rank, sorted_lbl.shape[1])
    for k in range(1, max_k + 1):
        hit = np.any(sorted_lbl[:, :k] == probe_labels[:, None], axis=1)
        correct_at[k] = hit

    results = {f"Rank-{k}": float(v.mean()) for k, v in correct_at.items()}
    results["_per_probe_rank1"] = correct_at[1]  # bool array for bootstrap
    return results


def bootstrap_ci(correct_array, n_boot=1000, ci=95, seed=42):
    """Return (mean, lower, upper) bootstrap CI for mean of boolean array."""
    rng = np.random.RandomState(seed)
    n = len(correct_array)
    boot = np.array([
        rng.choice(correct_array, n, replace=True).mean()
        for _ in range(n_boot)
    ])
    lo = np.percentile(boot, (100 - ci) / 2)
    hi = np.percentile(boot, 100 - (100 - ci) / 2)
    return float(correct_array.mean()), float(lo), float(hi)


# ──────────────────────────────────────────────────────────────────────────────
# Face verification
# ──────────────────────────────────────────────────────────────────────────────

def generate_verification_pairs(embeddings, labels, num_positive=10000,
                                  num_negative=10000, seed=42):
    rng = np.random.RandomState(seed)
    unique_labels = np.unique(labels)
    lbl2idx = defaultdict(list)
    for i, lbl in enumerate(labels):
        lbl2idx[lbl].append(i)

    pos_pairs, neg_pairs = [], []
    attempts = 0
    while len(pos_pairs) < num_positive and attempts < num_positive * 20:
        lbl = rng.choice(unique_labels)
        idxs = lbl2idx[lbl]
        if len(idxs) >= 2:
            i, j = rng.choice(idxs, 2, replace=False)
            pos_pairs.append((i, j))
        attempts += 1

    attempts = 0
    while len(neg_pairs) < num_negative and attempts < num_negative * 20:
        l1, l2 = rng.choice(unique_labels, 2, replace=False)
        i = rng.choice(lbl2idx[l1])
        j = rng.choice(lbl2idx[l2])
        neg_pairs.append((i, j))
        attempts += 1

    all_pairs = pos_pairs + neg_pairs
    is_same = np.array([1] * len(pos_pairs) + [0] * len(neg_pairs), dtype=np.int32)
    scores = np.array([np.dot(embeddings[i], embeddings[j]) for i, j in all_pairs],
                       dtype=np.float32)
    return scores, is_same


def compute_verification_metrics(scores, is_same,
                                   far_targets=(0.1, 0.01, 0.001, 0.0001)):
    """Full verification metrics: AUC, EER, d-prime, TAR@FAR, full ROC."""
    fpr, tpr, thresholds = roc_curve(is_same, scores)
    roc_auc = float(auc(fpr, tpr))

    # EER  (point where FPR ≈ FNR = 1 − TPR)
    fnr = 1.0 - tpr
    eer_idx = np.argmin(np.abs(fpr - fnr))
    eer = float((fpr[eer_idx] + fnr[eer_idx]) / 2)

    # d-prime (decidability index)
    genuine = scores[is_same == 1]
    impostor = scores[is_same == 0]
    mu_g, mu_i = genuine.mean(), impostor.mean()
    std_g, std_i = genuine.std(), impostor.std()
    dprime = float(abs(mu_g - mu_i) / (np.sqrt(0.5 * (std_g**2 + std_i**2)) + 1e-10))

    results = {
        "AUC": roc_auc,
        "EER": eer,
        "d_prime": dprime,
        "genuine_mean": float(mu_g),
        "genuine_std": float(std_g),
        "impostor_mean": float(mu_i),
        "impostor_std": float(std_i),
        "fpr": fpr,
        "tpr": tpr,
        "thresholds": thresholds,
    }

    for far in far_targets:
        idx = np.where(fpr <= far)[0]
        tar = float(tpr[idx[-1]]) if len(idx) > 0 else 0.0
        results[f"TAR@FAR={far:.4%}"] = tar

    return results


def compute_per_identity_accuracy(sim_matrix, gallery_labels, probe_labels):
    """Rank-1 accuracy per identity (for analysis / variance)."""
    top1_pred = gallery_labels[np.argmax(sim_matrix, axis=1)]
    per_id = {}
    for lbl in np.unique(probe_labels):
        mask = probe_labels == lbl
        per_id[int(lbl)] = float((top1_pred[mask] == lbl).mean())
    return per_id


# ──────────────────────────────────────────────────────────────────────────────
# Speed benchmark
# ──────────────────────────────────────────────────────────────────────────────

def benchmark_compute(model, device, input_size, batch_size=64):
    """Measure parameter count, FLOPs, and GPU peak memory for a model."""
    net = model.get_net()

    # Parameter count
    total_params = sum(p.numel() for p in net.parameters())
    trainable_params = sum(p.numel() for p in net.parameters() if p.requires_grad)

    # FLOPs via torch (PyTorch ≥ 2.1)
    flops = None
    dummy = torch.randn(1, 3, input_size, input_size, device=device)
    try:
        from torch.utils.flop_counter import FlopCounterMode
        flop_counter = FlopCounterMode(display=False)
        with flop_counter:
            model.get_embedding(dummy)
        flops = flop_counter.get_total_flops()
    except ImportError:
        try:
            from thop import profile
            flops, _ = profile(net, inputs=(dummy,), verbose=False)
        except ImportError:
            pass

    # GPU peak memory
    peak_memory_mb = None
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize()
        model.get_embedding(torch.randn(batch_size, 3, input_size, input_size,
                                         device=device))
        torch.cuda.synchronize()
        peak_memory_mb = torch.cuda.max_memory_allocated(device) / (1024 ** 2)

    return {
        "total_params": total_params,
        "trainable_params": trainable_params,
        "total_params_M": total_params / 1e6,
        "flops": flops,
        "flops_G": flops / 1e9 if flops else None,
        "peak_memory_mb": peak_memory_mb,
    }


def benchmark_speed(model, device, input_size, batch_size=64,
                    num_batches=50, warmup=10):
    dummy = torch.randn(batch_size, 3, input_size, input_size, device=device)
    for _ in range(warmup):
        model.get_embedding(dummy)
    torch.cuda.synchronize()
    t0 = time.time()
    for _ in range(num_batches):
        model.get_embedding(dummy)
    torch.cuda.synchronize()
    elapsed = time.time() - t0
    total = batch_size * num_batches
    return {
        "images_per_sec": total / elapsed,
        "ms_per_image": elapsed / total * 1000,
        "batch_size": batch_size,
    }


# ──────────────────────────────────────────────────────────────────────────────
# t-SNE
# ──────────────────────────────────────────────────────────────────────────────

def plot_tsne(embeddings, labels, identity_ids, title, save_path,
              max_ids=20, max_per_id=50, seed=42):
    unique_lbl = np.unique(labels)
    rng = np.random.RandomState(seed)
    selected = (rng.choice(unique_lbl, max_ids, replace=False)
                if len(unique_lbl) > max_ids else unique_lbl)

    indices = []
    for lbl in selected:
        lbl_idx = np.where(labels == lbl)[0]
        if len(lbl_idx) > max_per_id:
            lbl_idx = rng.choice(lbl_idx, max_per_id, replace=False)
        indices.extend(lbl_idx)
    indices = np.array(indices)

    coords = TSNE(n_components=2, perplexity=min(30, len(indices) - 1),
                  random_state=seed, max_iter=1000).fit_transform(embeddings[indices])

    fig, ax = plt.subplots(figsize=(10, 8))
    palette = sns.color_palette("husl", len(selected))
    for i, lbl in enumerate(selected):
        mask = labels[indices] == lbl
        short = identity_ids[lbl].split("/")[-1][-4:]
        ax.scatter(coords[mask, 0], coords[mask, 1],
                   c=[palette[i]], label=short, s=14, alpha=0.75, linewidths=0)
    ax.set_title(title, fontsize=13)
    ax.legend(bbox_to_anchor=(1.03, 1), loc="upper left", fontsize=7, ncol=2,
              framealpha=0.8)
    ax.set_xlabel("t-SNE dim 1"); ax.set_ylabel("t-SNE dim 2")
    plt.tight_layout()
    plt.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close()
    print(f"  t-SNE → {save_path}")


# ──────────────────────────────────────────────────────────────────────────────
# Quick comparison plots (low-res, for preview)
# ──────────────────────────────────────────────────────────────────────────────

def _quick_roc(model_roc_data, save_path):
    fig, ax = plt.subplots(figsize=(8, 6))
    for mn, d in model_roc_data.items():
        ax.plot(d["fpr"], d["tpr"], lw=1.5,
                label=f'{mn} (AUC={d["AUC"]:.4f})')
    ax.plot([0, 1], [0, 1], "k--", lw=0.5, alpha=0.4)
    ax.set(xlabel="FPR", ylabel="TPR", title="ROC Curves")
    ax.legend(fontsize=8, loc="lower right"); ax.grid(alpha=0.3)
    plt.tight_layout(); plt.savefig(save_path, dpi=120, bbox_inches="tight")
    plt.close()


def _quick_bar(identification_results, ci_data, save_path):
    models = list(identification_results.keys())
    x = np.arange(len(models)); width = 0.28
    ranks = ["Rank-1", "Rank-5", "Rank-10"]
    fig, ax = plt.subplots(figsize=(max(9, len(models)*1.8), 5))
    for i, rank in enumerate(ranks):
        vals = [identification_results[m].get(rank, 0)*100 for m in models]
        bars = ax.bar(x + i*width, vals, width, label=rank)
        # Add error bars from CI if available (Rank-1 only)
        if rank == "Rank-1" and ci_data:
            yerr_lo = [vals[j]/100 - ci_data[m]["ci_lo"]
                       for j, m in enumerate(models)
                       if m in ci_data]
            yerr_hi = [ci_data[m]["ci_hi"] - vals[j]/100
                       for j, m in enumerate(models)
                       if m in ci_data]
            if len(yerr_lo) == len(models):
                ax.errorbar(x + i*width, vals,
                            yerr=[np.array(yerr_lo)*100, np.array(yerr_hi)*100],
                            fmt="none", color="black", capsize=3, lw=1)
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height()+0.3,
                    f"{v:.1f}", ha="center", va="bottom", fontsize=7)
    ax.set(ylabel="Accuracy (%)", title="Closed-Set Identification",
           ylim=(0, 108))
    ax.set_xticks(x + width); ax.set_xticklabels(models, rotation=28, ha="right", fontsize=8)
    ax.legend(fontsize=9); ax.grid(axis="y", alpha=0.3)
    plt.tight_layout(); plt.savefig(save_path, dpi=120, bbox_inches="tight")
    plt.close()


# ──────────────────────────────────────────────────────────────────────────────
# Summary table
# ──────────────────────────────────────────────────────────────────────────────

def print_summary(all_results):
    W = 100
    print("\n" + "=" * W)
    print("EVALUATION SUMMARY")
    print("=" * W)

    print("\n--- Closed-Set Identification ---")
    hdr = f"{'Model':<35} {'Rank-1':>9} {'CI-95%':>18} {'Rank-5':>9} {'Rank-10':>9}"
    print(hdr); print("-" * len(hdr))
    for mn, res in all_results.items():
        r1  = res["identification"].get("Rank-1", 0)*100
        r5  = res["identification"].get("Rank-5", 0)*100
        r10 = res["identification"].get("Rank-10", 0)*100
        lo  = res.get("ci_rank1", {}).get("ci_lo", r1/100)*100
        hi  = res.get("ci_rank1", {}).get("ci_hi", r1/100)*100
        print(f"{mn:<35} {r1:>8.2f}% [{lo:>5.2f}–{hi:>5.2f}]% {r5:>8.2f}% {r10:>8.2f}%")

    print("\n--- Per-Subset Rank-1 ---")
    subsets = sorted({s for r in all_results.values()
                      for s in r.get("per_subset_identification", {})})
    hdr = f"{'Model':<35}" + "".join(f" {s:>9}" for s in subsets)
    print(hdr); print("-" * len(hdr))
    for mn, res in all_results.items():
        vals = "".join(
            f" {res['per_subset_identification'].get(s, {}).get('Rank-1', 0)*100:>8.2f}%"
            for s in subsets)
        print(f"{mn:<35}{vals}")

    print("\n--- Face Verification ---")
    dp_col = "d'"
    hdr = f"{'Model':<35} {'AUC':>8} {'EER':>8} {dp_col:>7} {'TAR@0.1%':>10} {'TAR@1%':>9} {'TAR@10%':>9}"
    print(hdr); print("-" * len(hdr))
    for mn, res in all_results.items():
        v = res.get("verification", {})
        if v:
            print(f"{mn:<35} {v.get('AUC',0):>7.4f} {v.get('EER',0)*100:>7.2f}%"
                  f" {v.get('d_prime',0):>6.3f}"
                  f" {v.get('TAR@FAR=0.1000%',0)*100:>9.2f}%"
                  f" {v.get('TAR@FAR=1.0000%',0)*100:>8.2f}%"
                  f" {v.get('TAR@FAR=10.0000%',0)*100:>8.2f}%")

    print("\n--- Inference Speed ---")
    hdr = f"{'Model':<35} {'imgs/sec':>10} {'ms/img':>9}"
    print(hdr); print("-" * len(hdr))
    for mn, res in all_results.items():
        sp = res.get("speed", {})
        if sp:
            print(f"{mn:<35} {sp['images_per_sec']:>10.1f} {sp['ms_per_image']:>8.2f}")

    print("\n--- Computing Usage ---")
    hdr = f"{'Model':<35} {'Params(M)':>10} {'FLOPs(G)':>10} {'GPU Mem(MB)':>12}"
    print(hdr); print("-" * len(hdr))
    for mn, res in all_results.items():
        cp = res.get("compute", {})
        if cp:
            params = f"{cp['total_params_M']:>9.2f}" if cp.get("total_params_M") else "N/A"
            flops  = f"{cp['flops_G']:>9.2f}" if cp.get("flops_G") else "N/A"
            mem    = f"{cp['peak_memory_mb']:>11.1f}" if cp.get("peak_memory_mb") else "N/A"
            print(f"{mn:<35} {params:>10} {flops:>10} {mem:>12}")

    print("\n" + "=" * W)


# ──────────────────────────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Evaluate SOTA face recognition models on IMSFD")
    parser.add_argument("--dataset",      default="IMSFD")
    parser.add_argument("--models",       nargs="+", default=None)
    parser.add_argument("--subsets",      nargs="+", default=None)
    parser.add_argument("--batch-size",   type=int, default=64)
    parser.add_argument("--num-workers",  type=int, default=4)
    parser.add_argument("--num-pairs",    type=int, default=10000,
                        help="Positive=negative pairs for verification")
    parser.add_argument("--bootstrap-n",  type=int, default=2000,
                        help="Bootstrap iterations for CI")
    parser.add_argument("--no-tsne",      action="store_true")
    parser.add_argument("--no-verification", action="store_true")
    parser.add_argument("--no-speed",     action="store_true")
    parser.add_argument("--device",       default=None)
    args = parser.parse_args()

    device = (torch.device(args.device) if args.device else
              torch.device("cuda" if torch.cuda.is_available() else "cpu"))
    print(f"Device: {device}")
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"VRAM: {torch.cuda.get_device_properties(0).total_memory/1e9:.1f} GB")

    RESULTS_DIR.mkdir(exist_ok=True)

    available = list_available_models()
    model_keys = ([m for m in args.models if m in available]
                  if args.models else available)
    if not model_keys:
        print("No models available. Run: python download_weights.py"); sys.exit(1)

    print(f"\nModels: {model_keys}")
    subsets = args.subsets or ["A1", "A2", "B1"]
    print(f"Subsets: {subsets}\n")

    all_results  = {}
    raw_data     = {}           # saved to pickle for paper_figures.py
    roc_data_all = {}
    ident_all    = {}
    ci_data_all  = {}
    speed_all    = {}

    for model_key in model_keys:
        print(f"\n{'='*70}\n  MODEL: {model_key}\n{'='*70}")

        try:
            model = get_model(model_key)
        except Exception as e:
            print(f"  Failed to load: {e}"); continue

        model.to(device)
        mn         = model.name
        input_size = model.input_size
        transform  = (get_facenet_transform(input_size) if input_size == 160
                      else get_iresnet_transform(input_size))

        # ── datasets ─────────────────────────────────────────────────────
        print("\n  Loading datasets...")
        train_ds = IMSFDDataset(args.dataset, "training", subsets, transform)
        test_ds  = IMSFDDataset(args.dataset, "testing",  subsets, transform)

        # ── embeddings ───────────────────────────────────────────────────
        print("\n  Extracting gallery embeddings...")
        gal_emb, gal_lbl = extract_embeddings(model, train_ds, device,
                                               args.batch_size, args.num_workers)
        print(f"  Gallery: {gal_emb.shape[0]} imgs, {len(np.unique(gal_lbl))} ids")

        print("  Extracting probe embeddings...")
        prb_emb, prb_lbl = extract_embeddings(model, test_ds, device,
                                               args.batch_size, args.num_workers)
        print(f"  Probe:   {prb_emb.shape[0]} imgs, {len(np.unique(prb_lbl))} ids")

        # ── embedding norms ──────────────────────────────────────────────
        gal_norms = np.linalg.norm(gal_emb, axis=1)
        prb_norms = np.linalg.norm(prb_emb, axis=1)

        # ── closed-set identification ────────────────────────────────────
        print("\n  Closed-set identification...")
        centroids, cent_lbl = compute_gallery_centroids(gal_emb, gal_lbl)
        ident_res = closed_set_identification(centroids, cent_lbl,
                                              prb_emb, prb_lbl, MAX_CMC_RANK)
        per_probe_r1 = ident_res.pop("_per_probe_rank1")

        for k in [1, 5, 10]:
            print(f"    Rank-{k}: {ident_res.get(f'Rank-{k}',0)*100:.2f}%")

        # bootstrap CI for Rank-1
        r1_mean, ci_lo, ci_hi = bootstrap_ci(per_probe_r1, args.bootstrap_n)
        print(f"    Rank-1 95%CI: [{ci_lo*100:.2f}%, {ci_hi*100:.2f}%]")
        ci_data_all[mn] = {"mean": r1_mean, "ci_lo": ci_lo, "ci_hi": ci_hi}

        # per-identity Rank-1
        sim_matrix = prb_emb @ centroids.T
        per_id_acc = compute_per_identity_accuracy(sim_matrix, cent_lbl, prb_lbl)

        # per-subset
        per_subset_ident = {}
        for subset in subsets:
            sub_prb_idx = [i for i in range(len(test_ds))
                           if test_ds.get_subset(i) == subset]
            sub_gal_idx = [i for i in range(len(train_ds))
                           if train_ds.get_subset(i) == subset]
            if not sub_prb_idx or not sub_gal_idx:
                continue
            sp_emb = prb_emb[sub_prb_idx]; sp_lbl = prb_lbl[sub_prb_idx]
            sg_emb = gal_emb[sub_gal_idx]; sg_lbl = gal_lbl[sub_gal_idx]
            sc, sl = compute_gallery_centroids(sg_emb, sg_lbl)
            sub_r = closed_set_identification(sc, sl, sp_emb, sp_lbl, MAX_CMC_RANK)
            sub_r.pop("_per_probe_rank1", None)
            per_subset_ident[subset] = sub_r
            print(f"    {subset} Rank-1: {sub_r.get('Rank-1',0)*100:.2f}%")

        # ── verification ─────────────────────────────────────────────────
        verif_clean = {}
        verif_raw   = {}
        if not args.no_verification:
            print("\n  Face verification...")
            all_emb = np.concatenate([gal_emb, prb_emb])
            all_lbl = np.concatenate([gal_lbl, prb_lbl])
            scores, is_same = generate_verification_pairs(
                all_emb, all_lbl, args.num_pairs, args.num_pairs)
            vr = compute_verification_metrics(scores, is_same)

            print(f"    AUC={vr['AUC']:.4f}  EER={vr['EER']*100:.2f}%  d'={vr['d_prime']:.3f}")
            for k, v in vr.items():
                if k.startswith("TAR@"):
                    print(f"    {k}: {v*100:.2f}%")

            roc_data_all[mn] = {
                "fpr": vr["fpr"].tolist(), "tpr": vr["tpr"].tolist(),
                "AUC": vr["AUC"],
            }
            verif_raw = {
                "scores": scores, "is_same": is_same,
                "fpr": vr["fpr"], "tpr": vr["tpr"], "thresholds": vr["thresholds"],
            }
            verif_clean = {k: v for k, v in vr.items()
                           if k not in ("fpr", "tpr", "thresholds")}

        # ── speed ────────────────────────────────────────────────────────
        speed = {}
        if not args.no_speed and device.type == "cuda":
            print("\n  Speed benchmark...")
            speed = benchmark_speed(model, device, input_size, args.batch_size)
            print(f"    {speed['images_per_sec']:.1f} imgs/s  "
                  f"{speed['ms_per_image']:.2f} ms/img")
            speed_all[mn] = speed

        # ── computing usage ───────────────────────────────────────────────
        print("\n  Computing usage...")
        compute = benchmark_compute(model, device, input_size, args.batch_size)
        print(f"    Params: {compute['total_params_M']:.2f}M")
        if compute["flops_G"] is not None:
            print(f"    FLOPs:  {compute['flops_G']:.2f}G")
        if compute["peak_memory_mb"] is not None:
            print(f"    GPU peak memory: {compute['peak_memory_mb']:.1f} MB")

        # ── t-SNE ────────────────────────────────────────────────────────
        if not args.no_tsne:
            print("\n  t-SNE...")
            plot_tsne(prb_emb, prb_lbl, test_ds.identity_ids,
                      f"t-SNE: {mn}",
                      str(RESULTS_DIR / f"tsne_{model_key}.png"))

        # ── accumulate ───────────────────────────────────────────────────
        all_results[mn] = {
            "identification":          ident_res,
            "per_subset_identification": per_subset_ident,
            "verification":            verif_clean,
            "speed":                   speed,
            "compute":                 compute,
            "ci_rank1":                ci_data_all[mn],
            "embedding_dim":           gal_emb.shape[1],
            "input_size":              input_size,
            "per_identity_accuracy":   per_id_acc,
        }
        raw_data[mn] = {
            "gallery_embeddings":  gal_emb,
            "gallery_labels":      gal_lbl,
            "probe_embeddings":    prb_emb,
            "probe_labels":        prb_lbl,
            "gallery_norms":       gal_norms,
            "probe_norms":         prb_norms,
            "per_probe_rank1":     per_probe_r1,
            "cmc":                 ident_res,                 # Rank-1…20
            "per_subset_cmc":      per_subset_ident,
            "per_identity_acc":    per_id_acc,
            "verification":        verif_raw,
            "speed":               speed,
            "compute":             compute,
            "input_size":          input_size,
        }
        ident_all[mn]  = ident_res

        del model; torch.cuda.empty_cache()

    # ── comparison plots (quick preview) ─────────────────────────────────────
    print("\nGenerating preview plots...")
    if roc_data_all:
        _quick_roc(roc_data_all, str(RESULTS_DIR / "roc_comparison.png"))
    if ident_all:
        _quick_bar(ident_all, ci_data_all,
                   str(RESULTS_DIR / "identification_comparison.png"))

    # ── summary ──────────────────────────────────────────────────────────────
    print_summary(all_results)

    # ── save results ─────────────────────────────────────────────────────────
    with open(RESULTS_DIR / "results.json", "w") as f:
        json.dump(all_results, f, indent=2, default=str)
    with open(RESULTS_DIR / "raw_data.pkl", "wb") as f:
        pickle.dump(raw_data, f, protocol=4)
    with open(RESULTS_DIR / "dataset_info.json", "w") as f:
        json.dump({
            "subsets": subsets,
            "identity_ids": test_ds.identity_ids if 'test_ds' in dir() else [],
        }, f, indent=2)

    print(f"\nResults  → {RESULTS_DIR / 'results.json'}")
    print(f"Raw data → {RESULTS_DIR / 'raw_data.pkl'}  "
          f"(use paper_figures.py to regenerate all publication figures)")


if __name__ == "__main__":
    main()
