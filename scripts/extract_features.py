"""
scripts/extract_features.py
──────────────────────────────
Phase 4 (real-integration): run the real trained PointPillars checkpoint
from the sibling nuscenes-3d-detection repo over real nuScenes LiDAR
samples, adapt its dense anchor-grid output into flat per-detection rows
(models/backbones/detection_adapter.py), and cache the result for
train.py / eval.py.

CPU-only by design (--device defaults to cpu and the CLI has no way to
request cuda): this project's GPU is shared with the sibling project's
own training, and per HANDOFF.md the two must not run on it at the same
time. Real feature extraction for a few dozen val samples is slow but
tractable on CPU; this is not meant for extracting the full val split.

Labels are PREDICTED (argmax of the adapter's sigmoid scores), not
ground truth. Mahalanobis.fit() and UncertaintyNet just need points
grouped into approximate per-class clusters to build per-class
Gaussians / a trustworthy-vs-not signal -- self-labels are a standard,
legitimate choice here since there's no cheap GT association for the
adapter's un-NMS'd, un-decoded anchor candidates (that would require
IoU-matching decoded boxes to GT boxes, which is exactly the box
decoding step this adapter deliberately skips -- see its docstring).
Treat these as pseudo-labels, not evaluation-grade annotations.

Usage:
    python scripts/extract_features.py \
        --config configs/config.yaml \
        --sibling_root ../nuscenes-3d-detection \
        --num_samples 32 \
        --output data/in_distribution/features_val.pt
"""

import argparse
import sys
import time
from pathlib import Path

import torch
import yaml
from rich.console import Console

# scripts/ isn't the project root, so Python's default sys.path[0] (the
# script's own directory) won't find the `models` package -- same fix as
# tests/test_smoke.py.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

console = Console()


def load_config(path: str) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def main(args) -> None:
    cfg = load_config(args.config)
    det_cfg = cfg["detector"]

    sibling_root = Path(args.sibling_root).resolve()
    if not sibling_root.exists():
        raise FileNotFoundError(f"sibling_root not found: {sibling_root}")
    sys.path.insert(0, str(sibling_root))

    from src.models.lidar.pointpillars import PointPillars
    from src.data.nuscenes_dataset import NuScenesDataset, collate_fn
    from torch.utils.data import DataLoader

    from models.backbones.feature_extractor import FeatureExtractor
    from models.backbones.detection_adapter import flatten_anchor_predictions

    device = "cpu"
    console.print(f"[bold]Device: {device}[/bold] (GPU intentionally left free -- see module docstring)")

    # ── Load real checkpoint ───────────────────────────────────────────
    checkpoint_path = Path(args.checkpoint)
    console.print(f"Loading checkpoint: {checkpoint_path}")
    ckpt = torch.load(checkpoint_path, map_location=device)

    model = PointPillars(num_classes=det_cfg["num_classes"])
    model.load_state_dict(ckpt["model"])
    model.to(device).eval()
    console.print(
        f"Checkpoint epoch={ckpt.get('epoch')} nds={ckpt.get('nds')} "
        f"({sum(p.numel() for p in model.parameters()):,} params)"
    )

    extractor = FeatureExtractor(
        model,
        feature_layer=det_cfg["feature_layer"],
        feature_dim=det_cfg["feature_dim"],
        pool="none",
    )

    # ── Load real data ───────────────────────────────────────────────
    data_root = args.data_root or str(sibling_root / "data" / "nuscenes")
    console.print(f"Loading {args.version} [{args.split}] from {data_root} ...")
    dataset = NuScenesDataset(
        data_root=data_root, version=args.version, split=args.split,
        use_camera=False, use_lidar=True,
    )
    n_samples = min(args.num_samples, len(dataset)) if args.num_samples else len(dataset)
    loader = DataLoader(
        torch.utils.data.Subset(dataset, range(n_samples)),
        batch_size=args.batch_size, shuffle=False, num_workers=0, collate_fn=collate_fn,
    )
    console.print(f"Extracting from {n_samples} / {len(dataset)} samples ...")

    # ── Run real forward passes ─────────────────────────────────────
    all_logits, all_features, all_labels = [], [], []
    t0 = time.time()

    with torch.no_grad():
        for i, batch in enumerate(loader):
            raw, feat = extractor(batch)
            detections, features = flatten_anchor_predictions(
                raw, feat,
                score_threshold=det_cfg["candidate_score_threshold"],
                max_per_sample=det_cfg["max_candidates_per_sample"],
            )
            all_logits.append(detections["logits"])
            all_features.append(features)
            all_labels.append(detections["labels"])
            console.print(
                f"  [{(i + 1) * args.batch_size}/{n_samples}] "
                f"+{detections['logits'].shape[0]} candidates "
                f"({time.time() - t0:.1f}s elapsed)"
            )

    logits = torch.cat(all_logits, dim=0)
    features = torch.cat(all_features, dim=0)
    labels = torch.cat(all_labels, dim=0)

    console.print(
        f"\n[green]Extracted {logits.shape[0]} candidate detections "
        f"from {n_samples} real frames in {time.time() - t0:.1f}s.[/green]"
    )
    console.print(f"Feature dim: {features.shape[1]}, classes represented: {labels.unique().tolist()}")

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"features": features, "logits": logits, "labels": labels}, output_path)
    console.print(f"[green]Saved -> {output_path}[/green]")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--sibling_root", default="../nuscenes-3d-detection",
                         help="Path to the nuscenes-3d-detection repo (for its model/data code).")
    parser.add_argument("--checkpoint", default=None,
                         help="Defaults to <sibling_root>/experiments/pointpillars/best_model.pth")
    parser.add_argument("--data_root", default=None,
                         help="Defaults to <sibling_root>/data/nuscenes")
    parser.add_argument("--version", default="v1.0-mini")
    parser.add_argument("--split", default="val")
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--num_samples", type=int, default=32,
                         help="Cap on samples processed (CPU-only; the full split is slow). 0 = all.")
    parser.add_argument("--output", default="data/in_distribution/features_val.pt")
    args = parser.parse_args()

    if args.checkpoint is None:
        args.checkpoint = str(Path(args.sibling_root) / "experiments" / "pointpillars" / "best_model.pth")

    main(args)
