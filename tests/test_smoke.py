"""
tests/test_smoke.py
─────────────────────
Phase 0 smoke test — run this BEFORE spending any real GPU time.

Exercises every module against StubDetector / random tensors only:
no real checkpoint, no real data, CPU-only. Catches shape/device/API
mismatches cheaply, the same lesson learned on the sibling
nuscenes-3d-detection project (see HANDOFF.md).

Run with:
    python -m pytest tests/test_smoke.py -v
"""

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from models.backbones.feature_extractor import FeatureExtractor, StubDetector
from models.ood_heads.entropy_ood import EntropyOOD
from models.ood_heads.mahalanobis_ood import MahalanobisOOD
from models.ood_heads.ensemble_ood import EnsembleOOD
from models.uncertainty.uncertainty_net import UncertaintyNet, UncertaintyNetTrainer
from evaluation.metrics import (
    compute_auroc,
    compute_aupr,
    compute_fpr95,
    compute_ece,
    full_ood_report,
)
from safety.fallback_protocol import SafetyFallbackProtocol, FallbackLevel

N = 16            # fake "detections" per smoke batch
FEATURE_DIM = 256  # StubDetector's dim, NOT the real PointPillars backbone (384)
NUM_CLASSES = 10


# ── Shared fixtures (plain functions, no pytest fixture machinery needed) ──

def _make_batch(n: int = N, feature_dim: int = FEATURE_DIM, num_classes: int = NUM_CLASSES):
    """Run StubDetector through FeatureExtractor and return (detections, features)."""
    detector = StubDetector(feature_dim=feature_dim, num_classes=num_classes)
    extractor = FeatureExtractor(
        detector, feature_layer="neck", feature_dim=feature_dim, pool="avg"
    )
    batch = {"voxels": torch.randn(n, 128, 8, 8)}
    detections, features = extractor(batch)
    return detections, features


# ── FeatureExtractor / StubDetector ─────────────────────────────────────

def test_feature_extractor_shapes():
    detections, features = _make_batch()
    assert features.shape == (N, FEATURE_DIM)
    assert detections["logits"].shape == (N, NUM_CLASSES)
    assert detections["scores"].shape == (N, NUM_CLASSES)
    assert detections["labels"].shape == (N,)


def test_feature_extractor_wrong_layer_raises():
    detector = StubDetector(feature_dim=FEATURE_DIM, num_classes=NUM_CLASSES)
    try:
        FeatureExtractor(detector, feature_layer="does_not_exist")
        assert False, "expected ValueError for missing layer"
    except ValueError:
        pass


# ── Method 1: Entropy ────────────────────────────────────────────────────

def test_entropy_ood_runs():
    detections, _ = _make_batch()
    logits = detections["logits"]

    entropy_ood = EntropyOOD(threshold=0.8, temperature=1.0, num_classes=NUM_CLASSES)
    scores, flags, raw = entropy_ood(logits)

    assert scores.shape == (N,)
    assert flags.shape == (N,)
    assert flags.dtype == torch.bool
    assert (scores >= 0).all() and (scores <= 1.0 + 1e-6).all()

    thresh = entropy_ood.calibrate_threshold(logits, target_fpr=0.05)
    assert isinstance(thresh, float)


# ── Method 2: Mahalanobis ───────────────────────────────────────────────

def test_mahalanobis_ood_runs():
    _, features = _make_batch()
    labels = torch.randint(0, NUM_CLASSES, (N,))

    mah = MahalanobisOOD(num_classes=NUM_CLASSES, feature_dim=FEATURE_DIM)
    mah.fit(features, labels)
    scores, flags = mah(features)

    assert scores.shape == (N,)
    assert flags.shape == (N,)
    assert (scores >= 0).all()

    thresh = mah.calibrate_threshold(features, labels, target_fpr=0.05)
    assert isinstance(thresh, float)


def test_mahalanobis_forward_before_fit_raises():
    mah = MahalanobisOOD(num_classes=NUM_CLASSES, feature_dim=FEATURE_DIM)
    try:
        mah(torch.randn(N, FEATURE_DIM))
        assert False, "expected RuntimeError before fit()"
    except RuntimeError:
        pass


# ── Method 3: UncertaintyNet ────────────────────────────────────────────

def test_uncertainty_net_forward():
    detections, features = _make_batch()
    logits = detections["logits"]

    model = UncertaintyNet(
        feature_dim=FEATURE_DIM, num_classes=NUM_CLASSES, hidden_dim=32, dropout=0.1
    )
    confidence, ood_flags = model(features, logits)

    assert confidence.shape == (N,)
    assert ood_flags.shape == (N,)
    assert (confidence >= 0).all() and (confidence <= 1).all()

    ood_score = model.ood_score(confidence)
    assert torch.allclose(ood_score, 1.0 - confidence)


def test_uncertainty_net_trainer_one_epoch():
    """End-to-end forward+backward for one tiny epoch — catches device/shape
    bugs before any real training run (same lesson as the sibling project)."""
    from torch.utils.data import DataLoader, Dataset

    class DictDataset(Dataset):
        def __init__(self, feats, logits, labels):
            self.feats, self.logits, self.labels = feats, logits, labels

        def __len__(self):
            return len(self.feats)

        def __getitem__(self, i):
            return {
                "features": self.feats[i],
                "logits": self.logits[i],
                "labels": self.labels[i],
            }

    _, features = _make_batch(n=32)
    logits = torch.randn(32, NUM_CLASSES)
    labels = torch.cat([torch.ones(16), torch.zeros(16)])

    loader = DataLoader(DictDataset(features, logits, labels), batch_size=8)

    model = UncertaintyNet(feature_dim=FEATURE_DIM, num_classes=NUM_CLASSES, hidden_dim=32)
    trainer = UncertaintyNetTrainer(model, lr=1e-3, device="cpu")

    train_loss = trainer.train_epoch(loader)
    val_stats = trainer.val_epoch(loader)

    assert isinstance(train_loss, float)
    assert "val_loss" in val_stats and "val_acc" in val_stats


# ── Method 4: Ensemble ──────────────────────────────────────────────────

def test_ensemble_ood_runs():
    detections, features = _make_batch()
    logits = detections["logits"]
    box_scores = detections["scores"].max(dim=-1).values

    entropy_ood = EntropyOOD(num_classes=NUM_CLASSES)
    mah = MahalanobisOOD(num_classes=NUM_CLASSES, feature_dim=FEATURE_DIM)
    mah.fit(features, torch.randint(0, NUM_CLASSES, (N,)))
    unet = UncertaintyNet(feature_dim=FEATURE_DIM, num_classes=NUM_CLASSES, hidden_dim=32)

    ensemble = EnsembleOOD(entropy_ood, mah, unet)
    scores, flags, individual = ensemble(logits, features, box_scores)

    assert scores.shape == (N,)
    assert flags.shape == (N,)
    assert set(individual.keys()) == {"entropy", "mahalanobis", "uncertainty_net"}

    summary = ensemble.summary(logits, features)
    assert "ensemble_ood_rate" in summary


# ── evaluation/metrics.py ───────────────────────────────────────────────

def test_metrics_runs():
    in_scores = torch.rand(100).numpy()
    ood_scores = (torch.rand(100) + 0.5).numpy()  # shifted higher = more separable

    auroc = compute_auroc(in_scores, ood_scores)
    aupr = compute_aupr(in_scores, ood_scores)
    fpr95 = compute_fpr95(in_scores, ood_scores)
    assert 0.0 <= auroc <= 1.0
    assert 0.0 <= aupr <= 1.0
    assert 0.0 <= fpr95 <= 1.0

    report = full_ood_report("smoke_method", in_scores, ood_scores)
    assert report["method"] == "smoke_method"
    assert "auroc" in report and "aupr" in report and "fpr95" in report

    import numpy as np
    confidences = np.random.rand(100)
    labels = np.random.randint(0, 2, 100)
    ece = compute_ece(confidences, labels)
    assert 0.0 <= ece <= 1.0


# ── safety/fallback_protocol.py ─────────────────────────────────────────

def test_safety_fallback_protocol():
    protocol = SafetyFallbackProtocol(
        soft_reject_threshold=0.40, hard_reject_threshold=0.65, alert_threshold=0.85
    )
    scores = torch.tensor([0.10, 0.50, 0.70, 0.90])  # one per tier
    decisions, speed_cmd = protocol.evaluate_batch(scores)

    assert len(decisions) == 4
    assert [d.level for d in decisions] == [
        FallbackLevel.NORMAL,
        FallbackLevel.SOFT_REJECT,
        FallbackLevel.HARD_REJECT,
        FallbackLevel.ALERT,
    ]
    assert speed_cmd.item() == 0.5  # min across batch, hard/alert present

    detections = {"boxes": torch.randn(4, 7), "scores": torch.rand(4)}
    filtered = SafetyFallbackProtocol.filter_detections(detections, decisions)
    assert filtered["boxes"].shape[0] == 2  # only NORMAL + SOFT_REJECT kept

    weights = SafetyFallbackProtocol.priority_weights(decisions)
    assert weights.shape[0] == 2

    stats = protocol.session_stats()
    assert stats["total_decisions"] == 4.0
    assert stats["alert_rate"] == 0.25


def test_safety_thresholds_match_config():
    """Guards against the README/config inconsistency fixed on 2026-12-18."""
    import yaml

    cfg_path = Path(__file__).resolve().parents[1] / "configs" / "config.yaml"
    cfg = yaml.safe_load(cfg_path.read_text())["safety"]

    protocol = SafetyFallbackProtocol(
        soft_reject_threshold=cfg["soft_reject_threshold"],
        hard_reject_threshold=cfg["hard_reject_threshold"],
        alert_threshold=cfg["alert_threshold"],
    )
    # config must use the rising-score convention the code implements
    assert protocol.soft_thresh < protocol.hard_thresh < protocol.alert_thresh


if __name__ == "__main__":
    # Allow `python tests/test_smoke.py` without pytest installed.
    import inspect

    tests = [
        (name, fn) for name, fn in list(globals().items())
        if name.startswith("test_") and inspect.isfunction(fn)
    ]
    failures = []
    for name, fn in tests:
        try:
            fn()
            print(f"PASS  {name}")
        except Exception as e:
            failures.append((name, e))
            print(f"FAIL  {name}: {e}")

    print(f"\n{len(tests) - len(failures)}/{len(tests)} passed")
    if failures:
        sys.exit(1)
