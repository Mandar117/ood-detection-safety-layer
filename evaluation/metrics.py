"""
evaluation/metrics.py
──────────────────────
All OOD evaluation metrics in one place.

Metrics implemented:
  - AUROC  : Area Under the ROC Curve
  - AUPR   : Area Under the Precision-Recall Curve
  - FPR95  : False Positive Rate at 95 % True Positive Rate (industry std)
  - ECE    : Expected Calibration Error (calibration quality)
  - Latency: Inference time overhead of OOD module

Convention (follow Lee et al. 2018):
  - OOD samples are POSITIVE (label = 1)
  - In-distribution samples are NEGATIVE (label = 0)
  - OOD score: higher = more likely OOD
"""

import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from sklearn.metrics import (
    auc,
    average_precision_score,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)


# ── Core metric functions ──────────────────────────────────────────────

def compute_auroc(
    in_scores: np.ndarray,
    ood_scores: np.ndarray,
) -> float:
    """
    AUROC: probability that a random OOD sample scores higher than
    a random in-distribution sample.

    Args:
        in_scores  : OOD scores for in-distribution samples. Lower expected.
        ood_scores : OOD scores for OOD samples. Higher expected.
    Returns:
        auroc ∈ [0, 1].  0.5 = random; 1.0 = perfect.
    """
    labels = np.concatenate([
        np.zeros(len(in_scores)),   # in-dist = negative
        np.ones(len(ood_scores)),   # OOD     = positive
    ])
    scores = np.concatenate([in_scores, ood_scores])
    return float(roc_auc_score(labels, scores))


def compute_aupr(
    in_scores: np.ndarray,
    ood_scores: np.ndarray,
    positive_is_ood: bool = True,
) -> float:
    """
    AUPR: Area Under the Precision-Recall curve.
    Typically reported with OOD as the positive class.

    Args:
        positive_is_ood: If True, OOD is the positive class (standard).
                         If False, in-dist is positive (alternative view).
    """
    labels = np.concatenate([
        np.zeros(len(in_scores)),
        np.ones(len(ood_scores)),
    ])
    scores = np.concatenate([in_scores, ood_scores])
    if not positive_is_ood:
        labels = 1 - labels
        scores = -scores
    return float(average_precision_score(labels, scores))


def compute_fpr95(
    in_scores: np.ndarray,
    ood_scores: np.ndarray,
) -> float:
    """
    FPR95: False Positive Rate when True Positive Rate = 95 %.

    Lower is better.  Industry standard for OOD detection papers.

    Args:
        in_scores  : Scores for in-distribution (should be low).
        ood_scores : Scores for OOD (should be high).
    Returns:
        fpr95 ∈ [0, 1].
    """
    labels = np.concatenate([
        np.zeros(len(in_scores)),
        np.ones(len(ood_scores)),
    ])
    scores = np.concatenate([in_scores, ood_scores])
    fprs, tprs, _ = roc_curve(labels, scores)

    # Find FPR at first point where TPR ≥ 0.95
    for fpr, tpr in zip(fprs, tprs):
        if tpr >= 0.95:
            return float(fpr)

    return 1.0   # degenerate case


def compute_ece(
    confidences: np.ndarray,
    labels: np.ndarray,
    n_bins: int = 15,
) -> float:
    """
    Expected Calibration Error (ECE).

    Measures how well confidence scores match empirical accuracy.
    Lower = better calibrated.

    Args:
        confidences : (N,) predicted confidence values ∈ [0, 1].
        labels      : (N,) binary ground-truth (1 = in-dist, 0 = OOD).
        n_bins      : Number of equal-width confidence bins.
    Returns:
        ece ∈ [0, 1].
    """
    bin_boundaries = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0

    for lo, hi in zip(bin_boundaries[:-1], bin_boundaries[1:]):
        mask = (confidences > lo) & (confidences <= hi)
        if mask.sum() == 0:
            continue
        bin_conf = confidences[mask].mean()
        bin_acc = labels[mask].mean()
        bin_weight = mask.sum() / len(confidences)
        ece += bin_weight * abs(bin_acc - bin_conf)

    return float(ece)


# ── ROC / PR curve data (for plotting) ────────────────────────────────

def compute_roc_data(
    in_scores: np.ndarray,
    ood_scores: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Returns (fprs, tprs, thresholds) for ROC curve plotting."""
    labels = np.concatenate([np.zeros(len(in_scores)), np.ones(len(ood_scores))])
    scores = np.concatenate([in_scores, ood_scores])
    return roc_curve(labels, scores)


def compute_pr_data(
    in_scores: np.ndarray,
    ood_scores: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Returns (precisions, recalls, thresholds) for PR curve plotting."""
    labels = np.concatenate([np.zeros(len(in_scores)), np.ones(len(ood_scores))])
    scores = np.concatenate([in_scores, ood_scores])
    return precision_recall_curve(labels, scores)


# ── Latency measurement ────────────────────────────────────────────────

def measure_latency(
    fn,
    *args,
    n_warmup: int = 10,
    n_runs: int = 100,
    device: str = "cuda",
    **kwargs,
) -> Dict[str, float]:
    """
    Measure mean / std inference latency of a callable.

    Args:
        fn      : Callable to benchmark (e.g. ood_head.forward).
        *args   : Positional arguments passed to fn.
        n_warmup: Number of warm-up iterations (not measured).
        n_runs  : Number of timed iterations.
        device  : 'cuda' or 'cpu'.  CUDA events used for GPU timing.
    Returns:
        Dict with keys: mean_ms, std_ms, min_ms, max_ms.
    """
    # Warm-up
    for _ in range(n_warmup):
        fn(*args, **kwargs)

    times: List[float] = []

    if device == "cuda" and torch.cuda.is_available():
        for _ in range(n_runs):
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            fn(*args, **kwargs)
            end.record()
            torch.cuda.synchronize()
            times.append(start.elapsed_time(end))   # milliseconds
    else:
        for _ in range(n_runs):
            t0 = time.perf_counter()
            fn(*args, **kwargs)
            times.append((time.perf_counter() - t0) * 1000)

    arr = np.array(times)
    return {
        "mean_ms": float(arr.mean()),
        "std_ms": float(arr.std()),
        "min_ms": float(arr.min()),
        "max_ms": float(arr.max()),
    }


# ── Aggregated evaluation report ──────────────────────────────────────

def full_ood_report(
    method_name: str,
    in_scores: np.ndarray,
    ood_scores: np.ndarray,
    confidences: Optional[np.ndarray] = None,
    in_labels: Optional[np.ndarray] = None,
) -> Dict[str, float]:
    """
    Compute all metrics for one OOD method and return as a flat dict.

    Args:
        method_name  : String label for logging (e.g. "entropy").
        in_scores    : OOD scores for in-distribution samples.
        ood_scores   : OOD scores for OOD samples.
        confidences  : (N,) confidence values for ECE (optional).
        in_labels    : (N,) binary labels aligned with confidences (optional).
    """
    report: Dict[str, float] = {
        "method": method_name,    # type: ignore[assignment]
        "auroc": compute_auroc(in_scores, ood_scores),
        "aupr": compute_aupr(in_scores, ood_scores),
        "fpr95": compute_fpr95(in_scores, ood_scores),
    }
    if confidences is not None and in_labels is not None:
        report["ece"] = compute_ece(confidences, in_labels)
    return report
