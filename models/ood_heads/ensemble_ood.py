"""
models/ood_heads/ensemble_ood.py
──────────────────────────────────
Ensemble OOD Detector (Method 4 of 4)

Combines entropy, Mahalanobis, and uncertainty-net scores via
a weighted average.  Each method handles different OOD types best:
  - Entropy        → good for semantic distribution shift
  - Mahalanobis    → good for feature-space outliers
  - UncertaintyNet → good for structured / learned patterns

Weights are either set manually or fitted on a calibration set.
"""

import torch
import torch.nn as nn
from typing import Dict, List, Optional, Tuple

from .entropy_ood import EntropyOOD
from .mahalanobis_ood import MahalanobisOOD
from ..uncertainty.uncertainty_net import UncertaintyNet


class EnsembleOOD(nn.Module):
    """
    Weighted ensemble of OOD detectors.

    Args:
        entropy_ood     : Fitted EntropyOOD instance.
        mahalanobis_ood : Fitted MahalanobisOOD instance.
        uncertainty_net : Trained UncertaintyNet instance (optional).
        weights         : Relative weights for [entropy, mahal, unet].
                          Normalised internally.
        threshold       : Ensemble score above which sample is flagged OOD.
    """

    def __init__(
        self,
        entropy_ood: EntropyOOD,
        mahalanobis_ood: MahalanobisOOD,
        uncertainty_net: Optional[UncertaintyNet] = None,
        weights: Optional[List[float]] = None,
        threshold: float = 0.5,
    ):
        super().__init__()
        self.entropy_ood = entropy_ood
        self.mahalanobis_ood = mahalanobis_ood
        self.uncertainty_net = uncertainty_net
        self.threshold = threshold

        n = 3 if uncertainty_net is not None else 2
        if weights is None:
            weights = [1.0] * n
        assert len(weights) == n, f"Expected {n} weights, got {len(weights)}"

        w = torch.tensor(weights, dtype=torch.float32)
        self.register_buffer("weights", w / w.sum())

    # ── Score normalisation ────────────────────────────────────────────

    @staticmethod
    def _min_max_norm(scores: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
        """Normalise a score vector to [0, 1]."""
        lo, hi = scores.min(), scores.max()
        return (scores - lo) / (hi - lo + eps)

    # ── Forward ────────────────────────────────────────────────────────

    def forward(
        self,
        logits: torch.Tensor,
        features: torch.Tensor,
        box_scores: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
        """
        Args:
            logits     : (N, C) class logits.
            features   : (N, D) backbone features.
            box_scores : (N,)   detection confidence (for UncertaintyNet).

        Returns:
            ensemble_score : (N,) weighted OOD score ∈ [0, 1].
            ood_flags      : (N,) bool.
            individual     : dict of per-method scores (for ablation analysis).
        """
        individual: Dict[str, torch.Tensor] = {}

        # ── Entropy score ──────────────────────────────────────────────
        ent_scores, _, _ = self.entropy_ood(logits)            # (N,) ∈ [0,1]
        individual["entropy"] = ent_scores

        # ── Mahalanobis score ──────────────────────────────────────────
        mah_scores, _ = self.mahalanobis_ood(features)        # (N,) distance
        mah_norm = self._min_max_norm(mah_scores)
        individual["mahalanobis"] = mah_norm

        # ── Uncertainty-Net score ──────────────────────────────────────
        all_scores = [ent_scores, mah_norm]
        if self.uncertainty_net is not None:
            confidence, _ = self.uncertainty_net(features, logits, box_scores)
            unet_ood = self.uncertainty_net.ood_score(confidence)  # flipped
            individual["uncertainty_net"] = unet_ood
            all_scores.append(unet_ood)

        # ── Weighted combination ───────────────────────────────────────
        stacked = torch.stack(all_scores, dim=-1)              # (N, k)
        w = self.weights.to(stacked.device)
        ensemble_score = (stacked * w.unsqueeze(0)).sum(dim=-1)  # (N,)

        ood_flags = ensemble_score > self.threshold
        return ensemble_score, ood_flags, individual

    # ── Weight calibration ────────────────────────────────────────────

    @torch.no_grad()
    def calibrate_weights(
        self,
        ood_features: torch.Tensor,
        ood_logits: torch.Tensor,
        in_features: torch.Tensor,
        in_logits: torch.Tensor,
    ) -> List[float]:
        """
        Grid-search over simplex weights to maximise AUROC on a
        calibration set.  Sets self.weights to optimal found.

        Returns optimal weights as a list.
        """
        from itertools import product as iproduct
        from sklearn.metrics import roc_auc_score
        import numpy as np

        n_methods = len(self.weights)
        steps = [0.0, 0.25, 0.5, 0.75, 1.0]
        best_auroc, best_w = 0.0, None

        all_features = torch.cat([in_features, ood_features])
        all_logits = torch.cat([in_logits, ood_logits])
        labels = torch.cat([
            torch.zeros(len(in_features)),
            torch.ones(len(ood_features)),
        ]).numpy()

        for raw_w in iproduct(steps, repeat=n_methods):
            if sum(raw_w) == 0:
                continue
            w = torch.tensor(raw_w, dtype=torch.float32)
            w = w / w.sum()
            old_w = self.weights.clone()
            self.weights = w.to(next(self.parameters()).device)

            scores, _, _ = self.forward(all_logits, all_features)
            auroc = roc_auc_score(labels, scores.cpu().numpy())

            if auroc > best_auroc:
                best_auroc = auroc
                best_w = list(w.numpy())

            self.weights = old_w  # restore for next iteration

        if best_w is not None:
            self.weights = torch.tensor(best_w).to(self.weights.device)

        return best_w or list(self.weights.numpy())

    # ── Diagnostics ───────────────────────────────────────────────────

    def summary(
        self,
        logits: torch.Tensor,
        features: torch.Tensor,
    ) -> Dict[str, float]:
        ens_scores, ood_flags, individual = self.forward(logits, features)
        result = {
            "ensemble_ood_rate": ood_flags.float().mean().item(),
            "ensemble_mean_score": ens_scores.mean().item(),
        }
        for name, scores in individual.items():
            result[f"{name}_mean"] = scores.mean().item()
        return result
