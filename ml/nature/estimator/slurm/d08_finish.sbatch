#!/bin/bash
#SBATCH --job-name=d08-finish
#SBATCH --output=ml/nature/estimator/slurm/logs/d08_finish_%j.out
#SBATCH --error=ml/nature/estimator/slurm/logs/d08_finish_%j.out
#SBATCH --time=01:00:00             # Lab Model on 560 k Nature windows (GPU, minutes) + analysis of ~50 scored runs
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1           # one single-threaded process (CLAUDE.md rule 1)
#SBATCH --gres=gpu:1
#SBATCH --mem=24G                   # analysis holds both datasets' targets / estimates and every run's predictions
# D08 last step, after d08_score.sbatch: the Lab Model's (approximate) Nature score from its PyTorch weights (same model
# as the Jetson engine, deployment/check_lab_weights.py), then the selection, metrics and figures.
#   sbatch --account pslade_lab --partition gpu,gpu_requeue --dependency=afterok:<score job> ml/nature/estimator/slurm/d08_finish.sbatch
set -euo pipefail
source "${HIPEXO_REPO:-$HOME/Uncertainty-Aware-Hip-Exoskeleton}/ml/nature/awareness/slurm/env.sh"
export HIPEXO_LAB_REPO="${HIPEXO_LAB_REPO:-$HOME/HipExoGPUCode}"
LABNAT=data/replay/scirob/lab_model_nature.npz
[ -f "$LABNAT" ] || python deployment/lab_model_windows.py --streams data/replay/scirob/lab_model_nature_streams.npz \
    --config deployment/artifacts/lab_model/config.yaml --weights deployment/artifacts/lab_model/current_best_TCN.pt --out "$LABNAT" || echo "D08 LAB NATURE FAILED (analysis runs without it)"
python deployment/analyze_d08.py
python deployment/plot_d08.py || echo "D08 PLOTS FAILED (tables are written; plot on the laptop)"
echo "D08 FINISH OK"
