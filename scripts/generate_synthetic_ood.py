"""
scripts/generate_synthetic_ood.py
──────────────────────────────────
Phase 3: Synthetic OOD Dataset Creation

Generates ~2000 OOD images across 5 perturbation types by applying
image-level transformations to in-distribution frames.

Requires NO external renderer — augmentations are applied to existing
nuScenes/KITTI images.  This is intentionally lightweight so you can
run it on WSL2 without a GPU.

Usage:
    python scripts/generate_synthetic_ood.py \
        --source_dir  /data/nuscenes/samples/CAM_FRONT \
        --output_dir  data/synthetic_ood \
        --config      configs/config.yaml \
        --seed        42

Output structure:
    data/synthetic_ood/
    ├── lighting/          # 500 images
    ├── rare_objects/      # 300 images (random object overlays)
    ├── occlusion/         # 400 images
    ├── domain_shift/      # 400 images
    └── adversarial/       # 400 images (gradient-based perturbation)
"""

import argparse
import json
import random
from pathlib import Path
from typing import Optional

import numpy as np
import cv2
import yaml
from tqdm import tqdm


# ── Utility ────────────────────────────────────────────────────────────

def load_config(path: str) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def collect_source_images(source_dir: str, limit: Optional[int] = None):
    exts = {".jpg", ".jpeg", ".png"}
    paths = [p for p in Path(source_dir).rglob("*") if p.suffix.lower() in exts]
    if limit:
        paths = paths[:limit]
    return paths


def save_image(img: np.ndarray, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), img)


# ── Perturbation functions ─────────────────────────────────────────────

def apply_extreme_lighting(img: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """
    Randomly applies one of: strong darkening, fogging, backlight halo.
    """
    mode = rng.choice(["dark", "fog", "backlight"])

    if mode == "dark":
        factor = rng.uniform(0.05, 0.25)
        return (img.astype(np.float32) * factor).clip(0, 255).astype(np.uint8)

    elif mode == "fog":
        density = rng.uniform(0.4, 0.9)
        fog_layer = np.full_like(img, 220, dtype=np.float32)
        return (img.astype(np.float32) * (1 - density) + fog_layer * density).clip(0, 255).astype(np.uint8)

    else:  # backlight
        h, w = img.shape[:2]
        cx, cy = rng.integers(w // 3, 2 * w // 3), rng.integers(0, h // 3)
        Y, X = np.ogrid[:h, :w]
        dist = np.sqrt((X - cx) ** 2 + (Y - cy) ** 2).astype(np.float32)
        halo = np.exp(-dist / max(w * 0.3, 1)) * 200
        out = img.astype(np.float32) + halo[..., None]
        return out.clip(0, 255).astype(np.uint8)


def apply_extreme_occlusion(img: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Black out 50–90 % of the image with random rectangles."""
    out = img.copy()
    h, w = out.shape[:2]
    fraction = rng.uniform(0.5, 0.9)

    # Fill fraction of image with random black patches
    covered = 0
    target = int(h * w * fraction)
    while covered < target:
        ph = rng.integers(h // 8, h // 2)
        pw = rng.integers(w // 8, w // 2)
        py = rng.integers(0, h - ph)
        px = rng.integers(0, w - pw)
        out[py:py + ph, px:px + pw] = 0
        covered += ph * pw

    return out


def apply_domain_shift(img: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """
    Simulate domain shift: colour jitter + JPEG compression + noise.
    Mimics a cheaper/different camera.
    """
    out = img.astype(np.float32)

    # Colour channel shift
    for c in range(3):
        out[..., c] *= rng.uniform(0.5, 1.5)

    # Gaussian noise
    noise = rng.normal(0, rng.uniform(10, 40), out.shape).astype(np.float32)
    out = (out + noise).clip(0, 255).astype(np.uint8)

    # JPEG artefacts (encode → decode at low quality)
    quality = int(rng.integers(5, 30))
    _, buf = cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, quality])
    out = cv2.imdecode(buf, cv2.IMREAD_COLOR)

    return out


def apply_random_object_overlay(
    img: np.ndarray, rng: np.random.Generator
) -> np.ndarray:
    """
    Overlay a randomly shaped coloured blob to simulate an unseen object.
    (In a real setup, you'd paste actual object crops here.)
    """
    out = img.copy()
    h, w = out.shape[:2]
    colour = rng.integers(0, 255, size=3).tolist()

    n_objects = rng.integers(1, 4)
    for _ in range(n_objects):
        obj_h = rng.integers(h // 8, h // 3)
        obj_w = rng.integers(w // 8, w // 3)
        y = rng.integers(0, h - obj_h)
        x = rng.integers(0, w - obj_w)

        # Draw an ellipse as a placeholder object
        centre = (x + obj_w // 2, y + obj_h // 2)
        axes   = (obj_w // 2, obj_h // 2)
        cv2.ellipse(out, centre, axes, 0, 0, 360, colour, thickness=-1)

    return out


def apply_fgsm_perturbation(
    img: np.ndarray,
    rng: np.random.Generator,
    epsilon: float = 0.03,
) -> np.ndarray:
    """
    CPU-only FGSM-style perturbation without gradients —
    adds structured noise in a random direction to approximate
    adversarial examples for dataset generation purposes.

    For a real adversarial attack, use the full gradient-based version
    in scripts/generate_adversarial.py (requires model + GPU).
    """
    # Random signed noise in [-ε, ε] per channel
    max_delta = int(epsilon * 255)
    noise = rng.integers(-max_delta, max_delta + 1, img.shape, dtype=np.int16)
    out = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    return out


# ── Main generation loop ───────────────────────────────────────────────

CATEGORY_FN = {
    "lighting"     : apply_extreme_lighting,
    "rare_objects" : apply_random_object_overlay,
    "occlusion"    : apply_extreme_occlusion,
    "domain_shift" : apply_domain_shift,
    "adversarial"  : apply_fgsm_perturbation,
}


def generate(args) -> None:
    cfg = load_config(args.config)
    synth_cfg = cfg["synthetic"]

    rng = np.random.default_rng(args.seed)
    random.seed(args.seed)

    source_images = collect_source_images(args.source_dir)
    if not source_images:
        raise FileNotFoundError(f"No images found in {args.source_dir}")

    output_root = Path(args.output_dir)
    metadata = {}

    for category, fn in CATEGORY_FN.items():
        target_n = synth_cfg["per_category"].get(category, 300)
        out_dir   = output_root / category
        out_dir.mkdir(parents=True, exist_ok=True)

        print(f"\n[{category}] Generating {target_n} images …")
        generated = []

        for i in tqdm(range(target_n), ncols=80):
            src_path = random.choice(source_images)
            img = cv2.imread(str(src_path))
            if img is None:
                continue

            perturbed = fn(img, rng)
            out_name  = f"{category}_{i:05d}.jpg"
            out_path  = out_dir / out_name
            save_image(perturbed, out_path)
            generated.append(str(out_path))

        metadata[category] = {
            "count": len(generated),
            "paths": generated,
            "label": 1,   # OOD
        }
        print(f"  ✓ {len(generated)} images saved to {out_dir}")

    # Save manifest
    manifest_path = output_root / "manifest.json"
    with open(manifest_path, "w") as f:
        json.dump(metadata, f, indent=2)
    print(f"\nManifest saved → {manifest_path}")
    total = sum(v["count"] for v in metadata.values())
    print(f"Total OOD images generated: {total}")


# ── CLI ────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate synthetic OOD images.")
    parser.add_argument("--source_dir", required=True, help="Path to source in-distribution images.")
    parser.add_argument("--output_dir", default="data/synthetic_ood", help="Output directory.")
    parser.add_argument("--config",     default="configs/config.yaml", help="Config file.")
    parser.add_argument("--seed",       type=int, default=42, help="Random seed.")
    args = parser.parse_args()
    generate(args)
