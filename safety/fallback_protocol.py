"""
safety/fallback_protocol.py
─────────────────────────────
Phase 5: Practical Safety Protocol

When OOD is detected, the robot must do something sensible.
This module implements a 4-tier fallback strategy:

  Tier 0 (score < soft_reject)   → full confidence, normal operation
  Tier 1 (score ≥ soft_reject)   → lower priority in tracking/control
  Tier 2 (score ≥ hard_reject)   → skip detection entirely
  Tier 3 (score ≥ alert_thresh)  → emit supervisor alert signal

Also implements speed reduction for OOD situations.
"""

from dataclasses import dataclass, field
from enum import IntEnum
from typing import Callable, Dict, List, Optional, Tuple

import torch


# ── Response level enum ────────────────────────────────────────────────

class FallbackLevel(IntEnum):
    NORMAL       = 0   # in-distribution, full trust
    SOFT_REJECT  = 1   # low-priority in downstream planning
    HARD_REJECT  = 2   # discard detection
    ALERT        = 3   # alert human supervisor


# ── Per-detection decision ──────────────────────────────────────────────

@dataclass
class DetectionDecision:
    """
    Outcome of the fallback protocol for a single detection.

    Attributes:
        detection_idx : Index into the original detection array.
        ood_score     : Raw OOD score from ensemble/single method.
        level         : FallbackLevel describing what to do.
        keep          : Whether this detection should be used downstream.
        priority      : Relative priority weight (1.0 = normal, 0.0 = skip).
        alert         : True if a human supervisor should be notified.
        speed_factor  : Multiply robot speed by this value (1.0 = no change).
    """
    detection_idx : int
    ood_score     : float
    level         : FallbackLevel
    keep          : bool
    priority      : float
    alert         : bool
    speed_factor  : float


# ── Main protocol class ─────────────────────────────────────────────────

class SafetyFallbackProtocol:
    """
    Translates OOD scores into actionable decisions for the robot.

    Args:
        soft_reject_threshold  : OOD score above which detection is deprioritised.
        hard_reject_threshold  : OOD score above which detection is discarded.
        alert_threshold        : OOD score above which human is alerted.
        speed_reduction_factor : Robot speed multiplied by this when OOD detected.
        alert_callback         : Optional function called with alert metadata.
                                 Signature: callback(idx: int, score: float) → None
    """

    def __init__(
        self,
        soft_reject_threshold: float  = 0.40,
        hard_reject_threshold: float  = 0.65,
        alert_threshold: float        = 0.85,
        speed_reduction_factor: float = 0.50,
        alert_callback: Optional[Callable[[int, float], None]] = None,
    ):
        assert soft_reject_threshold < hard_reject_threshold < alert_threshold, (
            "Thresholds must satisfy: soft < hard < alert"
        )
        self.soft_thresh   = soft_reject_threshold
        self.hard_thresh   = hard_reject_threshold
        self.alert_thresh  = alert_threshold
        self.speed_factor  = speed_reduction_factor
        self.alert_cb      = alert_callback

        # Running statistics
        self._decision_log: List[DetectionDecision] = []

    # ── Core decision logic ────────────────────────────────────────────

    def _decide_one(self, idx: int, score: float) -> DetectionDecision:
        """Map a single OOD score to a FallbackDecision."""
        if score >= self.alert_thresh:
            level  = FallbackLevel.ALERT
            keep   = False
            prio   = 0.0
            alert  = True
            speed  = self.speed_factor
        elif score >= self.hard_thresh:
            level  = FallbackLevel.HARD_REJECT
            keep   = False
            prio   = 0.0
            alert  = False
            speed  = self.speed_factor
        elif score >= self.soft_thresh:
            level  = FallbackLevel.SOFT_REJECT
            keep   = True
            # Priority scales down linearly in [soft, hard) range
            span   = self.hard_thresh - self.soft_thresh
            prio   = 1.0 - (score - self.soft_thresh) / max(span, 1e-6)
            alert  = False
            speed  = 1.0    # slow-down only on hard/alert
        else:
            level  = FallbackLevel.NORMAL
            keep   = True
            prio   = 1.0
            alert  = False
            speed  = 1.0

        return DetectionDecision(
            detection_idx=idx,
            ood_score=score,
            level=level,
            keep=keep,
            priority=prio,
            alert=alert,
            speed_factor=speed,
        )

    # ── Batch evaluation ───────────────────────────────────────────────

    def evaluate_batch(
        self, ood_scores: torch.Tensor
    ) -> Tuple[List[DetectionDecision], torch.Tensor]:
        """
        Apply the fallback protocol to a batch of detections.

        Args:
            ood_scores : (N,) OOD scores ∈ [0, 1] for N detections.

        Returns:
            decisions     : List[DetectionDecision], one per detection.
            speed_command : Scalar tensor — minimum speed factor over batch.
                            Apply to the robot's velocity command.
        """
        scores = ood_scores.detach().cpu().tolist()
        decisions: List[DetectionDecision] = []

        for i, s in enumerate(scores):
            dec = self._decide_one(i, float(s))
            decisions.append(dec)

            if dec.alert and self.alert_cb is not None:
                self.alert_cb(i, float(s))

        self._decision_log.extend(decisions)

        # Robot speed = minimum across all detections in this frame
        min_speed = min((d.speed_factor for d in decisions), default=1.0)
        speed_cmd = torch.tensor(min_speed, dtype=torch.float32)
        return decisions, speed_cmd

    # ── Filtering helpers ─────────────────────────────────────────────

    @staticmethod
    def filter_detections(
        detections: Dict,
        decisions: List[DetectionDecision],
    ) -> Dict:
        """
        Remove hard/alert-flagged detections from a detection dict.

        Assumes `detections` has tensor values indexed along dim 0.
        """
        keep_idxs = [d.detection_idx for d in decisions if d.keep]
        if not keep_idxs:
            return {k: v[:0] for k, v in detections.items()}  # empty
        idx_t = torch.tensor(keep_idxs, dtype=torch.long)
        return {k: v[idx_t] for k, v in detections.items()}

    @staticmethod
    def priority_weights(decisions: List[DetectionDecision]) -> torch.Tensor:
        """
        Return priority weights for kept detections (for weighted NMS / scoring).
        """
        weights = [d.priority for d in decisions if d.keep]
        return torch.tensor(weights, dtype=torch.float32)

    # ── Reporting ─────────────────────────────────────────────────────

    def session_stats(self) -> Dict[str, float]:
        """Aggregate statistics over all decisions made in this session."""
        if not self._decision_log:
            return {}
        total = len(self._decision_log)
        by_level: Dict[str, int] = {lvl.name: 0 for lvl in FallbackLevel}
        for d in self._decision_log:
            by_level[d.level.name] += 1
        stats = {f"pct_{k.lower()}": v / total for k, v in by_level.items()}
        stats["total_decisions"] = float(total)
        stats["alert_rate"] = by_level["ALERT"] / total
        return stats

    def reset_log(self) -> None:
        self._decision_log.clear()
