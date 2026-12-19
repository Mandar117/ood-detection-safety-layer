"""
eval.py
────────
Phase 4 Entry Point: Evaluate all OOD methods.

Produces:
  results/metrics/ood_report.json    — AUROC / AUPR / FPR95 / ECE table
  results/plots/roc_curves.png       — ROC curves per method
  results/plots/pr_curves.png        — PR curves per method
  results/plots/score_histograms.png — Score distributions (in vs OOD)

Usage:
    python eval.py \
        --config configs/config.yaml \
        --in_dist_cache data/in_distribution/features_val.pt \
        --ood_cache     data/synthetic_ood/features_ood.pt \
        [--category lighting]   # optional: evaluate one OOD type
"""

import argparse
import json
from pathlib import Path
from typing import Dict, List, Optional

import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml
from rich.console import Console
from rich.table import Table

from evaluation.metrics import (
    compute_auroc,
    compute_aupr,
    compute_fpr95,
    compute_roc_data,
    compute_pr_data,
    full_ood_report,
    measure_latency,
)
from models.ood_heads.entropy_ood import EntropyOOD
from models.ood_heads.mahalanobis_ood import MahalanobisOOD
from models.uncertainty.uncertainty_net import UncertaintyNet

console = Console()


# ── Helpers ─────────────────────────────────────────────────────────────

def load_config(path: str) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def load_cache(path: str, device: str):
    data = torch.load(path, map_location=device)
    return data["features"], data["logits"], data.get("labels")


def load_ood_methods(cfg: dict, device: str):
    """Instantiate and load all three OOD methods from saved checkpoints."""
    ood_cfg = cfg["ood"]
    save_dir = Path(cfg["train"]["save_dir"])

    methods = {}

    # Entropy (no checkpoint needed — threshold from calibration summary)
    cal_path = save_dir / "calibration_summary.json"
    thresh_e = ood_cfg["entropy"]["threshold"]
    if cal_path.exists():
        cal = json.load(open(cal_path))
        thresh_e = cal.get("entropy", {}).get("threshold", thresh_e)
    methods["entropy"] = EntropyOOD(
        threshold=thresh_e,
        temperature=ood_cfg["entropy"]["temperature"],
        num_classes=cfg["detector"]["num_classes"],
    ).to(device)

    # Mahalanobis (load fitted stats)
    mah = MahalanobisOOD(
        num_classes=cfg["detector"]["num_classes"],
        feature_dim=ood_cfg["mahalanobis"]["feature_dim"],
    ).to(device)
    mah_ckpt = save_dir / "mahalanobis_stats.pt"
    if mah_ckpt.exists():
        mah.load_state_dict(torch.load(mah_ckpt, map_location=device))
        mah._is_fitted = True
    else:
        console.print(f"[yellow]No Mahalanobis checkpoint at {mah_ckpt} — using uninitialised stats.")
    methods["mahalanobis"] = mah

    # UncertaintyNet
    unet_cfg = ood_cfg["uncertainty_net"]
    if unet_cfg.get("enabled", True):
        unet = UncertaintyNet(
            feature_dim=ood_cfg["mahalanobis"]["feature_dim"],
            num_classes=cfg["detector"]["num_classes"],
            hidden_dim=unet_cfg["hidden_dim"],
            dropout=unet_cfg["dropout"],
            threshold=unet_cfg["threshold"],
        ).to(device)
        unet_ckpt = save_dir / "uncertainty_net.pt"
        if unet_ckpt.exists():
            unet.load_state_dict(torch.load(unet_ckpt, map_location=device))
            unet.eval()
        methods["uncertainty_net"] = unet

    return methods


# ── Score computation ──────────────────────────────────────────────────

@torch.no_grad()
def compute_scores(methods: dict, features: torch.Tensor, logits: torch.Tensor):
    """Run all OOD methods and return score arrays."""
    scores = {}

    if "entropy" in methods:
        s, _, _ = methods["entropy"](logits)
        scores["entropy"] = s.cpu().numpy()

    if "mahalanobis" in methods:
        s, _ = methods["mahalanobis"](features)
        # Normalise to [0,1] for fair comparison
        lo, hi = s.min().item(), s.max().item()
        s_norm = (s - lo) / max(hi - lo, 1e-8)
        scores["mahalanobis"] = s_norm.cpu().numpy()

    if "uncertainty_net" in methods:
        conf, _ = methods["uncertainty_net"](features, logits)
        scores["uncertainty_net"] = (1 - conf).cpu().numpy()   # flip: high = OOD

    return scores


# ── Plotting ───────────────────────────────────────────────────────────

COLOURS = {
    "entropy": "#E74C3C",
    "mahalanobis": "#3498DB",
    "uncertainty_net": "#2ECC71",
    "ensemble": "#9B59B6",
}


def plot_roc_curves(in_scores_dict, ood_scores_dict, save_path: str) -> None:
    plt.figure(figsize=(7, 6))
    for name, in_s in in_scores_dict.items():
        ood_s = ood_scores_dict[name]
        fprs, tprs, _ = compute_roc_data(in_s, ood_s)
        auroc = compute_auroc(in_s, ood_s)
        plt.plot(fprs, tprs, label=f"{name} (AUROC={auroc:.3f})",
                 color=COLOURS.get(name, None), lw=2)
    plt.plot([0, 1], [0, 1], "k--", lw=1)
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("OOD Detection — ROC Curves")
    plt.legend()
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    console.print(f"[green]ROC curves → {save_path}")


def plot_pr_curves(in_scores_dict, ood_scores_dict, save_path: str) -> None:
    plt.figure(figsize=(7, 6))
    for name, in_s in in_scores_dict.items():
        ood_s = ood_scores_dict[name]
        prec, rec, _ = compute_pr_data(in_s, ood_s)
        aupr = compute_aupr(in_s, ood_s)
        plt.plot(rec, prec, label=f"{name} (AUPR={aupr:.3f})",
                 color=COLOURS.get(name, None), lw=2)
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("OOD Detection — Precision-Recall Curves")
    plt.legend()
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    console.print(f"[green]PR curves → {save_path}")


def plot_score_histograms(in_scores_dict, ood_scores_dict, save_path: str) -> None:
    n = len(in_scores_dict)
    fig, axes = plt.subplots(1, n, figsize=(5 * n, 4))
    if n == 1:
        axes = [axes]
    for ax, (name, in_s) in zip(axes, in_scores_dict.items()):
        ood_s = ood_scores_dict[name]
        ax.hist(in_s, bins=50, alpha=0.6, label="In-distribution", color="steelblue")
        ax.hist(ood_s, bins=50, alpha=0.6, label="OOD", color="tomato")
        ax.set_title(name)
        ax.set_xlabel("OOD Score")
        ax.legend()
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    console.print(f"[green]Histograms → {save_path}")


# ── Results table ──────────────────────────────────────────────────────

def print_results_table(reports: List[dict]) -> None:
    tbl = Table(title="OOD Detection Results", show_header=True)
    tbl.add_column("Method", style="bold cyan")
    tbl.add_column("AUROC ↑", justify="right")
    tbl.add_column("AUPR ↑", justify="right")
    tbl.add_column("FPR95 ↓", justify="right")

    for r in reports:
        tbl.add_row(
            str(r.get("method", "")),
            f"{r.get('auroc', 0):.4f}",
            f"{r.get('aupr', 0):.4f}",
            f"{r.get('fpr95', 1):.4f}",
        )
    console.print(tbl)


# ── Main ──────────────────────────────────────────────────────────────

def main(args) -> None:
    cfg    = load_config(args.config)
    device = cfg["project"]["device"] if torch.cuda.is_available() else "cpu"
    console.print(f"Device: [bold]{device}[/bold]")

    # Load features
    in_feats, in_logits, _ = load_cache(args.in_dist_cache, device)
    ood_feats, ood_logits, _ = load_cache(args.ood_cache, device)
    console.print(f"In-dist samples  : {len(in_feats)}")
    console.print(f"OOD samples      : {len(ood_feats)}")

    # Load methods
    methods = load_ood_methods(cfg, device)

    # Compute scores
    in_scores  = compute_scores(methods, in_feats, in_logits)
    ood_scores = compute_scores(methods, ood_feats, ood_logits)

    # Reports
    reports = []
    for name in in_scores:
        r = full_ood_report(name, in_scores[name], ood_scores[name])
        reports.append(r)

    print_results_table(reports)

    # Save JSON
    plots_dir = Path(cfg["eval"]["plots_dir"])
    metrics_dir = Path(cfg["eval"]["results_dir"])
    plots_dir.mkdir(parents=True, exist_ok=True)
    metrics_dir.mkdir(parents=True, exist_ok=True)

    report_path = metrics_dir / "ood_report.json"
    with open(report_path, "w") as f:
        json.dump(reports, f, indent=2)
    console.print(f"\n[green]Report saved → {report_path}")

    # Plots
    plot_roc_curves(in_scores, ood_scores, str(plots_dir / "roc_curves.png"))
    plot_pr_curves(in_scores, ood_scores, str(plots_dir / "pr_curves.png"))
    plot_score_histograms(in_scores, ood_scores, str(plots_dir / "score_histograms.png"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config",          default="configs/config.yaml")
    parser.add_argument("--in_dist_cache",   required=True)
    parser.add_argument("--ood_cache",       required=True)
    parser.add_argument("--category",        default=None,
                        help="If set, evaluate on one OOD category only.")
    args = parser.parse_args()
    main(args)
