"""
models/backbones/feature_extractor.py
──────────────────────────────────────
Wraps a pre-trained 3D detector (PointPillars / any detector)
and exposes the intermediate feature vector used by every OOD method.

Design principle: OOD heads are DOWNSTREAM of this extractor, so
swapping the base detector requires changes only here.
"""

import torch
import torch.nn as nn
from typing import Dict, Tuple, Optional


class FeatureExtractor(nn.Module):
    """
    Hooks into a named layer of the base detector and returns:
      - The original model output (boxes, scores, labels)
      - Flattened per-detection feature vectors

    Args:
        detector    : Pre-trained 3D detector (nn.Module).
        feature_layer: Named sub-module to extract from (e.g. 'neck').
        feature_dim  : Expected channel dimension of that layer's output.
                       Will be validated at first forward pass.
        pool         : Spatial pooling strategy before flattening
                       ('avg' | 'max' | 'flatten' | 'none'). 'none' returns
                       the raw (B, C, H, W) map unpooled -- needed when a
                       detection_adapter will flatten per-anchor-cell
                       detections itself instead of per-frame.
    """

    def __init__(
        self,
        detector: nn.Module,
        feature_layer: str = "neck",
        feature_dim: int = 256,
        pool: str = "avg",
    ):
        super().__init__()
        self.detector = detector
        self.feature_layer = feature_layer
        self.feature_dim = feature_dim
        self.pool = pool

        self._features: Optional[torch.Tensor] = None
        self._hook_handle = None
        self._register_hook()

    # ── Hook management ────────────────────────────────────────────────

    def _register_hook(self) -> None:
        """Register a forward hook on the requested layer."""
        layer = dict(self.detector.named_modules()).get(self.feature_layer)
        if layer is None:
            available = [n for n, _ in self.detector.named_modules()]
            raise ValueError(
                f"Layer '{self.feature_layer}' not found in detector.\n"
                f"Available layers: {available[:20]} ..."
            )
        self._hook_handle = layer.register_forward_hook(self._hook_fn)

    def _hook_fn(self, module, input, output) -> None:
        """Cache the raw layer output for later retrieval."""
        # output may be a tensor or a tuple/list; take first tensor
        if isinstance(output, (list, tuple)):
            output = output[0]
        self._features = output.detach()

    def remove_hook(self) -> None:
        """Clean up hook when the extractor is no longer needed."""
        if self._hook_handle is not None:
            self._hook_handle.remove()

    # ── Pooling helper ─────────────────────────────────────────────────

    def _pool_features(self, feat: torch.Tensor) -> torch.Tensor:
        """
        Reduce spatial dims to a 1-D vector per sample.
        feat: (B, C, H, W)  or  (B, C, N)
        returns: (B, C) -- except pool="none", which returns feat unchanged
                 (B, C, H, W). Needed by models/backbones/detection_adapter.py,
                 which needs the per-cell spatial map (one vector per anchor
                 location), not a single globally-pooled vector per sample.
        """
        if self.pool == "none":
            return feat
        if feat.dim() == 2:          # already flat
            return feat
        if feat.dim() == 3:          # (B, C, N)
            return feat.mean(dim=-1) if self.pool == "avg" else feat.max(dim=-1).values
        # (B, C, H, W)
        if self.pool == "avg":
            return feat.mean(dim=[-2, -1])
        elif self.pool == "max":
            return feat.amax(dim=[-2, -1])
        else:  # flatten
            B, C = feat.shape[:2]
            return feat.reshape(B, -1)

    # ── Forward ────────────────────────────────────────────────────────

    def forward(self, batch: Dict) -> Tuple[Dict, torch.Tensor]:
        """
        Args:
            batch: Whatever dict your detector expects.
        Returns:
            detections : raw detector output dict
            features   : (B, feature_dim) pooled feature tensor
        """
        self._features = None
        detections = self.detector(batch)

        if self._features is None:
            raise RuntimeError(
                f"Hook for layer '{self.feature_layer}' was never triggered. "
                "Ensure the layer is actually used in the forward pass."
            )

        features = self._pool_features(self._features)   # (B, C), or (B, C, H, W) if pool="none"

        # Sanity-check dims on first call. pool="none" keeps the channel dim at
        # index 1 (B, C, H, W); every other pooling mode except "flatten"
        # collapses to (B, C), channel dim at -1. "flatten" changes the meaning
        # of the dim entirely (B, C*H*W), so there's nothing meaningful to check.
        if self.pool == "none":
            check_dim = features.shape[1]
        elif self.pool == "flatten":
            check_dim = None
        else:
            check_dim = features.shape[-1]
        if check_dim is not None and check_dim != self.feature_dim:
            raise ValueError(
                f"Expected feature_dim={self.feature_dim}, "
                f"got {check_dim}. Update config."
            )

        return detections, features

    def __del__(self):
        self.remove_hook()


# ── Stub detector for offline / testing use ────────────────────────────

class StubDetector(nn.Module):
    """
    Minimal detector used for unit tests and feature-dimension discovery
    without loading a full checkpoint.

    Mimics a PointPillars-style backbone + neck, outputting:
      - neck features: (B, feature_dim, H, W)
      - detection dict with 'boxes', 'scores', 'labels'
    """

    def __init__(self, feature_dim: int = 256, num_classes: int = 10):
        super().__init__()
        self.feature_dim = feature_dim
        self.num_classes = num_classes

        # Simulated neck layer (what the hook will attach to)
        self.neck = nn.Sequential(
            nn.Conv2d(128, feature_dim, 1),
            nn.BatchNorm2d(feature_dim),
            nn.ReLU(),
        )
        self.head = nn.Linear(feature_dim, num_classes)

    def forward(self, batch: Dict) -> Dict:
        # Accept either real voxel tensors or random placeholders
        x = batch.get("voxels", torch.randn(1, 128, 8, 8, device=next(self.parameters()).device))
        feat = self.neck(x)                       # (B, feature_dim, H, W)
        pooled = feat.mean(dim=[-2, -1])          # (B, feature_dim)
        logits = self.head(pooled)                # (B, num_classes)
        scores = torch.softmax(logits, dim=-1)
        return {
            "logits": logits,
            "scores": scores,
            "boxes": torch.zeros(1, 7),
            "labels": scores.argmax(dim=-1),
        }
