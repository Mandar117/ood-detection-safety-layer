#!/usr/bin/env bash
# =============================================================
# setup_ood_project.sh
# Scaffolds the full OOD Detection project directory structure.
# Usage:  bash setup_ood_project.sh [target_directory]
# =============================================================

set -e

BASE="${1:-ood_detection}"

echo ""
echo "  Creating OOD Detection project at: $BASE"
echo ""

# ── Directories ───────────────────────────────────────────────
dirs=(
  "$BASE/configs"
  "$BASE/models/backbones"
  "$BASE/models/ood_heads"
  "$BASE/models/uncertainty"
  "$BASE/data/in_distribution"
  "$BASE/data/synthetic_ood/lighting"
  "$BASE/data/synthetic_ood/rare_objects"
  "$BASE/data/synthetic_ood/occlusion"
  "$BASE/data/synthetic_ood/domain_shift"
  "$BASE/data/synthetic_ood/adversarial"
  "$BASE/scripts"
  "$BASE/evaluation"
  "$BASE/safety"
  "$BASE/results/checkpoints"
  "$BASE/results/metrics"
  "$BASE/results/plots"
  "$BASE/notebooks"
  "$BASE/tests"
)

for d in "${dirs[@]}"; do
  mkdir -p "$d"
done

# ── __init__.py files ─────────────────────────────────────────
init_dirs=(
  "$BASE"
  "$BASE/models"
  "$BASE/models/backbones"
  "$BASE/models/ood_heads"
  "$BASE/models/uncertainty"
  "$BASE/scripts"
  "$BASE/evaluation"
  "$BASE/safety"
  "$BASE/tests"
)

for d in "${init_dirs[@]}"; do
  touch "$d/__init__.py"
done

# ── Placeholder .py stubs ─────────────────────────────────────
# Format: "filepath|One-line description"
stubs=(
  "$BASE/models/backbones/pointpillars.py|Thin wrapper loading your nuScenes detector checkpoint"
  "$BASE/scripts/extract_features.py|Run detector on nuScenes val split → cache (features, logits, labels).pt"
  "$BASE/scripts/generate_adversarial.py|Full GPU gradient-based FGSM/PGD adversarial image generator"
  "$BASE/scripts/visualize_ood.py|Overlay OOD scores on detection images for qualitative analysis"
  "$BASE/evaluation/evaluator.py|Per-category eval loop — iterates OOD folders and builds comparison table"
  "$BASE/evaluation/ablation.py|Phase 6 — method/weight/ensemble ablation studies"
  "$BASE/safety/downstream_eval.py|Collision avoidance control stability test with/without OOD detection"
  "$BASE/notebooks/01_explore_features.ipynb|"
  "$BASE/notebooks/02_ood_analysis.ipynb|"
  "$BASE/tests/test_entropy_ood.py|Unit tests for EntropyOOD"
  "$BASE/tests/test_mahalanobis.py|Unit tests for MahalanobisOOD"
  "$BASE/tests/test_safety.py|Unit tests for SafetyFallbackProtocol"
)

for entry in "${stubs[@]}"; do
  filepath="${entry%%|*}"
  desc="${entry##*|}"
  ext="${filepath##*.}"

  # Skip if file already exists (won't overwrite built files)
  [ -f "$filepath" ] && continue

  if [ "$ext" = "py" ] && [ -n "$desc" ]; then
    printf '"""\n%s\n"""\n' "$desc" > "$filepath"
  elif [ "$ext" = "ipynb" ]; then
    # Minimal valid notebook skeleton
    cat > "$filepath" << 'NBEOF'
{
 "cells": [],
 "metadata": {
  "kernelspec": { "display_name": "Python 3", "language": "python", "name": "python3" },
  "language_info": { "name": "python", "version": "3.9.0" }
 },
 "nbformat": 4,
 "nbformat_minor": 5
}
NBEOF
  else
    touch "$filepath"
  fi
done

# ── .gitkeep for empty data/results dirs ─────────────────────
gitkeep_dirs=(
  "$BASE/data/in_distribution"
  "$BASE/data/synthetic_ood/lighting"
  "$BASE/data/synthetic_ood/rare_objects"
  "$BASE/data/synthetic_ood/occlusion"
  "$BASE/data/synthetic_ood/domain_shift"
  "$BASE/data/synthetic_ood/adversarial"
  "$BASE/results/checkpoints"
  "$BASE/results/metrics"
  "$BASE/results/plots"
)

for d in "${gitkeep_dirs[@]}"; do
  touch "$d/.gitkeep"
done

# ── .gitignore ────────────────────────────────────────────────
cat > "$BASE/.gitignore" << 'EOF'
# Data — too large for git; use git-lfs or external storage
data/in_distribution/
data/synthetic_ood/lighting/
data/synthetic_ood/rare_objects/
data/synthetic_ood/occlusion/
data/synthetic_ood/domain_shift/
data/synthetic_ood/adversarial/
!data/**/.gitkeep

# Model weights
results/checkpoints/*.pt
results/checkpoints/*.pth

# Python
__pycache__/
*.py[cod]
*.egg-info/
.eggs/
dist/
build/
*.so

# Jupyter
.ipynb_checkpoints/

# Env
.env
*.env
venv/
.venv/

# OS
.DS_Store
Thumbs.db

# Wandb
wandb/
EOF

# ── Summary ───────────────────────────────────────────────────
echo "  Directories created : ${#dirs[@]}"
echo "  __init__.py files   : ${#init_dirs[@]}"
echo "  Stub files          : ${#stubs[@]}"
echo ""
echo "  Structure:"
echo ""

find "$BASE" -not -path '*/.git*' -not -name '.gitkeep' \
  | sort \
  | sed "s|$BASE||" \
  | awk '
    {
      n = split($0, parts, "/")
      indent = ""
      for (i = 2; i < n; i++) indent = indent "  "
      if (n > 1) print indent "├── " parts[n]
    }
  '

echo ""
echo "  Done. Next step:"
echo "    cd $BASE"
echo "    pip install -r requirements.txt"
echo "    python scripts/extract_features.py --help"
echo ""
