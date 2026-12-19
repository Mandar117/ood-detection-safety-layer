"""
models/ood_heads/entropy_ood.py
────────────────────────────────
Softmax-Entropy OOD Detection (Method 1 of 4)

Intuition:
  A confident, in-distribution detection has a peaked softmax distribution
  (low entropy).  An OOD sample produces a flat distribution (high entropy).

Reference:
  Hendrycks & Gimpel, "A Baseline for Detecting Misclassified and
  Out-of-Distribution Examples in Neural Networks", ICLR 2017.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Tuple


class EntropyOOD(nn.Module):
    """
    Flags detections as OOD when prediction entropy exceeds a threshold.

    Args:
        threshold   : Entropy value above which a sample is flagged OOD.
                      Range [0, log(num_classes)].  Default 0.8 ≈ moderately uncertain.
        temperature : Temperature scaling applied to logits before softmax.
                      T > 1 softens distribution; useful for calibration.
        num_classes : Number of object classes. Used to normalise entropy.
    """

    def __init__(
        self,
        threshold: float = 0.8,
        temperature: float = 1.0,
        num_classes: int = 10,
    ):
        super().__init__()
        self.threshold = threshold
        self.temperature = temperature
        self.num_classes = num_classes
        # Maximum possible entropy for this number of classes
        self.max_entropy = torch.log(torch.tensor(float(num_classes)))

    # ── Core computation ───────────────────────────────────────────────

    def compute_entropy(self, logits: torch.Tensor) -> torch.Tensor:
        """
        Args:
            logits: (N, C) raw class logits from detector head.
        Returns:
            entropy: (N,) entropy score per detection.
                     Higher = more uncertain = more likely OOD.
        """
        scaled = logits / self.temperature
        probs = F.softmax(scaled, dim=-1)
        # Clamp to avoid log(0)
        log_probs = torch.log(probs.clamp(min=1e-10))
        entropy = -(probs * log_probs).sum(dim=-1)    # Shannon entropy
        return entropy

    def compute_normalised_entropy(self, logits: torch.Tensor) -> torch.Tensor:
        """Entropy normalised to [0, 1] for consistent thresholding."""
        entropy = self.compute_entropy(logits)
        max_h = self.max_entropy.to(logits.device)
        return entropy / max_h

    # ── Forward ────────────────────────────────────────────────────────

    def forward(
        self, logits: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Args:
            logits: (N, C) class logits for N detections.

        Returns:
            ood_scores  : (N,) OOD score ∈ [0, 1].  Higher = more OOD.
            ood_flags   : (N,) bool. True = flagged as OOD.
            entropy_raw : (N,) unnormalised entropy (for logging).
        """
        entropy_raw = self.compute_entropy(logits)
        ood_scores = self.compute_normalised_entropy(logits)
        ood_flags = ood_scores > (self.threshold / self.max_entropy.item())
        return ood_scores, ood_flags, entropy_raw

    # ── Threshold calibration ─────────────────────────────────────────

    @torch.no_grad()
    def calibrate_threshold(
        self,
        in_dist_logits: torch.Tensor,
        target_fpr: float = 0.05,
    ) -> float:
        """
        Find the entropy threshold that keeps the false-positive rate on
        in-distribution data below `target_fpr`.

        Args:
            in_dist_logits : (N, C) logits from in-distribution val set.
            target_fpr     : Desired max false-positive rate (default 5 %).

        Returns:
            Optimal threshold (also sets self.threshold).
        """
        entropies = self.compute_normalised_entropy(in_dist_logits)
        sorted_e = entropies.sort().values
        idx = int((1.0 - target_fpr) * len(sorted_e))
        optimal = sorted_e[min(idx, len(sorted_e) - 1)].item()
        self.threshold = optimal
        return optimal

    # ── Diagnostics ───────────────────────────────────────────────────

    def summary(self, logits: torch.Tensor) -> Dict[str, float]:
        """Return a dict of scalar stats useful for logging."""
        ood_scores, ood_flags, _ = self.forward(logits)
        return {
            "mean_ood_score": ood_scores.mean().item(),
            "std_ood_score": ood_scores.std().item(),
            "ood_rate": ood_flags.float().mean().item(),
            "threshold": self.threshold,
        }
