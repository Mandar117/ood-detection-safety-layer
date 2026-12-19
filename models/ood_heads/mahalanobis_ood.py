"""
models/ood_heads/mahalanobis_ood.py
─────────────────────────────────────
Mahalanobis Distance OOD Detection (Method 2 of 4)

Intuition:
  In-distribution samples cluster in feature space per-class.
  Model each cluster as a Gaussian (mean + shared covariance).
  A new sample far from ALL class Gaussians is OOD.

Reference:
  Lee et al., "A Simple Unified Framework for Detecting Out-of-Distribution
  Samples and Adversarial Attacks", NeurIPS 2018.
"""

import torch
import torch.nn as nn
from typing import Dict, Optional, Tuple


class MahalanobisOOD(nn.Module):
    """
    Fits per-class Gaussians on in-distribution training features,
    then scores new detections by their minimum Mahalanobis distance
    to any class Gaussian.

    Workflow:
        1.  Call `fit(features, labels)` on the in-distribution val set.
        2.  Call `forward(features)` at inference to get OOD scores.

    Args:
        num_classes : Number of in-distribution object classes.
        feature_dim : Dimensionality of the feature vectors.
        threshold   : Mahalanobis distance above which a sample is OOD.
                      Set via `calibrate_threshold` or manually.
    """

    def __init__(
        self,
        num_classes: int = 10,
        feature_dim: int = 256,
        threshold: float = 50.0,
    ):
        super().__init__()
        self.num_classes = num_classes
        self.feature_dim = feature_dim
        self.threshold = threshold

        # Registered as buffers so they move with .to(device)
        self.register_buffer("class_means", torch.zeros(num_classes, feature_dim))
        self.register_buffer(
            "precision", torch.eye(feature_dim)   # inv covariance
        )
        self._is_fitted = False

    # ── Fitting ────────────────────────────────────────────────────────

    @torch.no_grad()
    def fit(
        self,
        features: torch.Tensor,
        labels: torch.Tensor,
        eps: float = 1e-6,
    ) -> None:
        """
        Compute class means and a shared precision matrix (tied covariance).

        Args:
            features : (N, D) feature vectors from in-distribution val set.
            labels   : (N,) integer class labels (0 … num_classes-1).
            eps      : Ridge term added to covariance for numerical stability.
        """
        device = features.device
        D = self.feature_dim

        # ── Per-class means ────────────────────────────────────────────
        means = torch.zeros(self.num_classes, D, device=device)
        counts = torch.zeros(self.num_classes, device=device)

        for c in range(self.num_classes):
            mask = labels == c
            if mask.sum() == 0:
                continue
            means[c] = features[mask].mean(dim=0)
            counts[c] = mask.sum().float()

        self.class_means = means

        # ── Shared (tied) covariance ───────────────────────────────────
        cov = torch.zeros(D, D, device=device)
        total = 0

        for c in range(self.num_classes):
            mask = labels == c
            if mask.sum() < 2:
                continue
            diff = features[mask] - means[c].unsqueeze(0)   # (n_c, D)
            cov += diff.T @ diff
            total += mask.sum().item()

        cov /= max(total - self.num_classes, 1)
        cov += eps * torch.eye(D, device=device)            # ridge

        self.precision = torch.linalg.inv(cov)
        self._is_fitted = True

    # ── Scoring ────────────────────────────────────────────────────────

    def mahalanobis_distance(
        self, features: torch.Tensor, class_idx: int
    ) -> torch.Tensor:
        """
        Mahalanobis distance from each feature to class `class_idx`.

        Args:
            features  : (N, D)
            class_idx : Which class mean to measure against.
        Returns:
            distances : (N,)
        """
        diff = features - self.class_means[class_idx].unsqueeze(0)  # (N, D)
        # d² = diff @ Σ⁻¹ @ diffᵀ  (row-wise)
        left = diff @ self.precision                                  # (N, D)
        dist_sq = (left * diff).sum(dim=-1)                          # (N,)
        return dist_sq.clamp(min=0).sqrt()

    # ── Forward ────────────────────────────────────────────────────────

    def forward(
        self, features: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            features : (N, D) feature vectors for N detections.

        Returns:
            ood_scores : (N,) OOD score = min-class Mahalanobis distance.
                         Higher = more OOD.
            ood_flags  : (N,) bool. True = flagged as OOD.
        """
        if not self._is_fitted:
            raise RuntimeError("Call fit() before forward().")

        # Distance to every class, take minimum
        dists = torch.stack(
            [self.mahalanobis_distance(features, c) for c in range(self.num_classes)],
            dim=1,
        )  # (N, num_classes)

        ood_scores = dists.min(dim=1).values    # (N,)
        ood_flags = ood_scores > self.threshold
        return ood_scores, ood_flags

    # ── Threshold calibration ─────────────────────────────────────────

    @torch.no_grad()
    def calibrate_threshold(
        self,
        in_dist_features: torch.Tensor,
        in_dist_labels: torch.Tensor,
        target_fpr: float = 0.05,
    ) -> float:
        """
        Compute threshold so that ≤ `target_fpr` of in-distribution
        samples are flagged.  Reuses already-fitted class stats.
        """
        if not self._is_fitted:
            self.fit(in_dist_features, in_dist_labels)

        ood_scores, _ = self.forward(in_dist_features)
        sorted_s = ood_scores.sort().values
        idx = int((1.0 - target_fpr) * len(sorted_s))
        optimal = sorted_s[min(idx, len(sorted_s) - 1)].item()
        self.threshold = optimal
        return optimal

    # ── Diagnostics ───────────────────────────────────────────────────

    def summary(self, features: torch.Tensor) -> Dict[str, float]:
        ood_scores, ood_flags = self.forward(features)
        return {
            "mean_mahal_dist": ood_scores.mean().item(),
            "std_mahal_dist": ood_scores.std().item(),
            "ood_rate": ood_flags.float().mean().item(),
            "threshold": self.threshold,
            "is_fitted": self._is_fitted,
        }
