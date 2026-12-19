"""
models/uncertainty/uncertainty_net.py
──────────────────────────────────────
NOTE: this folder was previously misspelled "uncertainity/"; renamed to
match the imports in train.py / eval.py / ensemble_ood.py, which already
expected the correct spelling.
Learned Uncertainty Quantifier Network (Method 3 of 4)

Intuition:
  Instead of hand-crafted rules, train a small auxiliary network that
  predicts a scalar "trustworthiness" score from the detector's features
  + detection quality signals.

  Training signal: in-distribution samples → label 1 (trustworthy)
                   synthetic OOD samples   → label 0 (not trustworthy)

Architecture:
  features (D,)  ──┐
  detect_scores  ──┤→ MLP → sigmoid → confidence ∈ [0, 1]
  box_quality    ──┘

  Low confidence → likely OOD.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Optional, Tuple


class UncertaintyNet(nn.Module):
    """
    Lightweight MLP that predicts a confidence score for each detection.

    Args:
        feature_dim    : Dimension of backbone feature vector.
        num_classes    : Number of detector classes (for score vector input).
        hidden_dim     : Width of MLP hidden layer.
        dropout        : Dropout rate for regularisation.
        threshold      : Confidence below which detection is flagged OOD.
                         (In [0, 1]; lower threshold = more conservative).
    """

    def __init__(
        self,
        feature_dim: int = 256,
        num_classes: int = 10,
        hidden_dim: int = 128,
        dropout: float = 0.3,
        threshold: float = 0.4,
    ):
        super().__init__()
        self.feature_dim = feature_dim
        self.num_classes = num_classes
        self.threshold = threshold

        # Input = backbone features + softmax scores + 1 box quality scalar
        input_dim = feature_dim + num_classes + 1

        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 1),
            nn.Sigmoid(),
        )

        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    # ── Input construction ─────────────────────────────────────────────

    @staticmethod
    def build_input(
        features: torch.Tensor,     # (N, D)
        logits: torch.Tensor,       # (N, C)
        box_scores: Optional[torch.Tensor] = None,  # (N,) e.g. NMS score
    ) -> torch.Tensor:
        """
        Concatenate all signals into a single input vector.

        If box_scores are not available (camera-only), passes zeros.
        """
        probs = F.softmax(logits, dim=-1)               # (N, C)
        if box_scores is None:
            box_scores = probs.max(dim=-1).values       # use max-prob as proxy

        box_col = box_scores.unsqueeze(-1)              # (N, 1)
        return torch.cat([features, probs, box_col], dim=-1)  # (N, D+C+1)

    # ── Forward ────────────────────────────────────────────────────────

    def forward(
        self,
        features: torch.Tensor,
        logits: torch.Tensor,
        box_scores: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            features   : (N, D) backbone feature vectors.
            logits     : (N, C) class logits.
            box_scores : (N,)   detection confidence (optional).

        Returns:
            confidence : (N,) predicted trustworthiness ∈ [0, 1].
                         Lower = more uncertain = more likely OOD.
            ood_flags  : (N,) bool. True = confidence < threshold.
        """
        x = self.build_input(features, logits, box_scores)
        confidence = self.net(x).squeeze(-1)             # (N,)
        ood_flags = confidence < self.threshold
        return confidence, ood_flags

    # ── OOD score (positive = OOD, for AUROC convention) ───────────────

    def ood_score(self, confidence: torch.Tensor) -> torch.Tensor:
        """Flip confidence so that high score = high OOD-ness."""
        return 1.0 - confidence

    # ── Loss ──────────────────────────────────────────────────────────

    @staticmethod
    def loss(
        confidence: torch.Tensor,
        labels: torch.Tensor,
        pos_weight: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Binary cross-entropy.

        Args:
            confidence : (N,) model predictions ∈ [0, 1].
            labels     : (N,) float — 1.0 for in-dist, 0.0 for OOD.
            pos_weight : Optional class-imbalance weight tensor.
        """
        return F.binary_cross_entropy(
            confidence, labels.float(), weight=pos_weight
        )

    # ── Threshold calibration ─────────────────────────────────────────

    @torch.no_grad()
    def calibrate_threshold(
        self,
        in_dist_features: torch.Tensor,
        in_dist_logits: torch.Tensor,
        target_fpr: float = 0.05,
    ) -> float:
        """
        Find the confidence threshold that yields ≤ `target_fpr` false
        positives on in-distribution validation data.
        """
        confidence, _ = self.forward(in_dist_features, in_dist_logits)
        sorted_c = confidence.sort().values           # ascending
        idx = int(target_fpr * len(sorted_c))
        optimal = sorted_c[min(idx, len(sorted_c) - 1)].item()
        self.threshold = optimal
        return optimal

    # ── Diagnostics ───────────────────────────────────────────────────

    def summary(
        self,
        features: torch.Tensor,
        logits: torch.Tensor,
    ) -> Dict[str, float]:
        confidence, ood_flags = self.forward(features, logits)
        return {
            "mean_confidence": confidence.mean().item(),
            "std_confidence": confidence.std().item(),
            "ood_rate": ood_flags.float().mean().item(),
            "threshold": self.threshold,
        }


# ── Training helper ────────────────────────────────────────────────────

class UncertaintyNetTrainer:
    """
    Convenience class wrapping the training loop for UncertaintyNet.

    Usage:
        trainer = UncertaintyNetTrainer(model, device="cuda")
        trainer.train(train_loader, val_loader, epochs=30)
    """

    def __init__(
        self,
        model: UncertaintyNet,
        lr: float = 1e-4,
        weight_decay: float = 1e-5,
        device: str = "cuda",
    ):
        self.model = model.to(device)
        self.device = device
        self.opt = torch.optim.AdamW(
            model.parameters(), lr=lr, weight_decay=weight_decay
        )
        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.opt, T_max=30
        )

    def train_epoch(self, loader) -> float:
        self.model.train()
        total_loss = 0.0
        for batch in loader:
            features = batch["features"].to(self.device)
            logits = batch["logits"].to(self.device)
            labels = batch["labels"].to(self.device)   # 1=in-dist, 0=OOD

            self.opt.zero_grad()
            confidence, _ = self.model(features, logits)
            loss = UncertaintyNet.loss(confidence, labels)
            loss.backward()
            self.opt.step()
            total_loss += loss.item()

        self.scheduler.step()
        return total_loss / len(loader)

    @torch.no_grad()
    def val_epoch(self, loader) -> Dict[str, float]:
        self.model.eval()
        all_conf, all_labels = [], []
        for batch in loader:
            features = batch["features"].to(self.device)
            logits = batch["logits"].to(self.device)
            labels = batch["labels"].to(self.device)
            confidence, _ = self.model(features, logits)
            all_conf.append(confidence.cpu())
            all_labels.append(labels.cpu())

        conf = torch.cat(all_conf)
        lbl = torch.cat(all_labels)
        loss = UncertaintyNet.loss(conf, lbl).item()
        acc = ((conf > 0.5).float() == lbl).float().mean().item()
        return {"val_loss": loss, "val_acc": acc}

    def train(self, train_loader, val_loader, epochs: int = 30) -> None:
        from rich.console import Console
        console = Console()
        for epoch in range(1, epochs + 1):
            tr_loss = self.train_epoch(train_loader)
            val_stats = self.val_epoch(val_loader)
            console.log(
                f"Epoch {epoch:03d} | "
                f"train_loss={tr_loss:.4f} | "
                f"val_loss={val_stats['val_loss']:.4f} | "
                f"val_acc={val_stats['val_acc']:.3f}"
            )
