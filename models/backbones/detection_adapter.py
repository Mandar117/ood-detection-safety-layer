"""
models/backbones/detection_adapter.py
───────────────────────────────────────
Adapts the real PointPillars detector's dense anchor-grid output into the
flat per-detection shape every OOD head in this project expects -- the
same shape StubDetector already produces directly:
    logits : (N, C)
    scores : (N, C)
    labels : (N,)

Real PointPillars.head (AnchorHead) returns:
    cls_logits : (B, H, W, A, C)   -- one C-way vector per (cell, anchor)
    box_preds  : (B, H, W, A, 8)   -- unused here; box decoding/NMS is a
                                       downstream-planner concern, not an
                                       OOD-scoring one (see below)

Design choices, made explicit rather than silently assumed:

1. Score-threshold filtering instead of full NMS.
   OOD scoring doesn't need deduplicated boxes -- overlapping anchor
   candidates at the same real object are harmless extra samples for
   entropy / Mahalanobis / UncertaintyNet fitting and scoring (they just
   look like several similar in-distribution points, not an error). NMS
   only matters once you need distinct final 3D boxes, which is out of
   scope here. Thresholding on confidence keeps N per frame from
   exploding into every anchor at every BEV cell (tens of thousands of
   candidates per frame) down to a tractable count close to the true
   number of real objects.

2. cls_logits is sigmoid-trained, not softmax-trained -- and this
   adapter does NOT paper over that.
   AnchorHead's `_init_weights` biases cls_head toward negative the way
   focal-loss detectors do, and the sibling project's own eval code
   (scripts/common_train.py: `torch.sigmoid(preds['cls_logits'])`)
   confirms it: each class is an independent sigmoid/focal-loss output,
   not a softmax categorical distribution. `scores` below is computed
   with sigmoid to match how the model was actually trained and is what
   this adapter uses for the confidence threshold / `labels` argmax.
   `logits` is passed through unchanged for the OOD heads to consume --
   but EntropyOOD.forward() internally applies softmax to whatever
   logits it's given, regardless of how they were trained. Feeding it
   these sigmoid-trained logits runs without error, but the resulting
   "entropy" is not the calibrated confidence measure it would be for a
   genuinely softmax-trained classifier. Flagged here instead of
   quietly producing numbers that look fine but aren't -- exactly the
   kind of silent-failure bug this whole project exists to catch (see
   the sibling project's "metrics module silently faking NDS" bug in
   HANDOFF.md). Treat entropy scores computed this way as an
   approximation until EntropyOOD gains a sigmoid-aware mode, or until
   this is re-derived from a genuinely-softmax source.
"""

from typing import Dict, Optional, Tuple

import torch


def flatten_anchor_predictions(
    raw_output: Dict[str, torch.Tensor],
    backbone_features: torch.Tensor,
    score_threshold: float = 0.3,
    max_per_sample: Optional[int] = None,
) -> Tuple[Dict[str, torch.Tensor], torch.Tensor]:
    """
    Args:
        raw_output        : PointPillars.forward() output,
                             {'cls_logits': (B,H,W,A,C), 'box_preds': (B,H,W,A,8)}.
                             'box_preds' is accepted but unused (see module docstring).
        backbone_features : FeatureExtractor's hook output built with pool="none",
                             (B, D, H, W). AnchorHead uses only 1x1 convs, so its
                             (H, W) must match the backbone's exactly -- checked below.
        score_threshold    : keep only (cell, anchor) candidates whose max-class
                              sigmoid confidence exceeds this.
        max_per_sample     : optional cap, keeps the top-K candidates by confidence
                              per sample -- a safety valve against pathological
                              frames where thresholding alone still keeps too many.

    Returns:
        detections : {'logits': (N,C), 'scores': (N,C), 'labels': (N,), 'batch_idx': (N,)}
                     matching StubDetector's keys, plus 'batch_idx' so callers can
                     regroup rows back to their source frame.
        features   : (N, D) -- the backbone feature vector at each kept candidate's
                     cell (shared across all A anchors at that cell, since AnchorHead
                     doesn't vary by anchor spatially).
    """
    cls_logits = raw_output["cls_logits"]            # (B, H, W, A, C)
    B, H, W, A, C = cls_logits.shape

    if tuple(backbone_features.shape[-2:]) != (H, W):
        raise ValueError(
            f"backbone_features spatial size {tuple(backbone_features.shape[-2:])} "
            f"!= cls_logits spatial size {(H, W)}. Was FeatureExtractor built with "
            f"pool='none'? AnchorHead uses only 1x1 convs so these must match."
        )

    D = backbone_features.shape[1]
    feat = backbone_features.permute(0, 2, 3, 1)                 # (B, H, W, D)
    feat = feat.unsqueeze(3).expand(B, H, W, A, D)                # (B, H, W, A, D)

    logits_flat = cls_logits.reshape(B, H * W * A, C)
    feat_flat = feat.reshape(B, H * W * A, D)
    scores_flat = torch.sigmoid(logits_flat)                      # per-class confidence
    max_score, labels_flat = scores_flat.max(dim=-1)               # (B, H*W*A) each

    out_logits, out_scores, out_labels, out_features, out_batch = [], [], [], [], []
    for b in range(B):
        idx = (max_score[b] > score_threshold).nonzero(as_tuple=True)[0]
        if max_per_sample is not None and idx.numel() > max_per_sample:
            top = max_score[b, idx].topk(max_per_sample).indices
            idx = idx[top]

        out_logits.append(logits_flat[b, idx])
        out_scores.append(scores_flat[b, idx])
        out_labels.append(labels_flat[b, idx])
        out_features.append(feat_flat[b, idx])
        out_batch.append(torch.full((idx.numel(),), b, dtype=torch.long, device=idx.device))

    detections = {
        "logits": torch.cat(out_logits, dim=0) if out_logits else logits_flat.new_zeros(0, C),
        "scores": torch.cat(out_scores, dim=0) if out_scores else scores_flat.new_zeros(0, C),
        "labels": torch.cat(out_labels, dim=0) if out_labels else labels_flat.new_zeros(0, dtype=torch.long),
        "batch_idx": torch.cat(out_batch, dim=0) if out_batch else torch.zeros(0, dtype=torch.long),
    }
    features = torch.cat(out_features, dim=0) if out_features else feat_flat.new_zeros(0, D)

    return detections, features
