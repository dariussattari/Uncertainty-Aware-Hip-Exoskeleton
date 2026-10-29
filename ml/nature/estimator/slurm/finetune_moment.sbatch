#!/bin/bash
#SBATCH --job-name=b1-finetune
#SBATCH --output=ml/nature/estimator/slurm/logs/finetune_%A_%a.out
#SBATCH --error=ml/nature/estimator/slurm/logs/finetune_%A_%a.out
#SBATCH --array=0-20                # 0-17: finetune_moment.GRID cells; 18-20: B1 seeds 0-2 replayed on dev unchanged (D06)
#SBATCH --time=01:30:00             # estimate before jobstats: <= 100 short epochs + a 0.5 M-window Nature validation pass each
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1           # one single-threaded process; the GPU is the bottleneck (CLAUDE.md rule 1)
#SBATCH --gres=gpu:1
#SBATCH --mem=8G                    # Nature arrays as train_moment.sbatch (~4.5 GB load peak) + nine Sci-Rob replay streams
# B1 fine-tuned on AB10-AB14 (D06). Order (CLAUDE.md rule 4): one cell first, jobstats, then the rest:
#   sbatch --account pslade_lab --partition gpu --array=0 ml/nature/estimator/slurm/finetune_moment.sbatch
#   sbatch --account pslade_lab --partition gpu --array=1-20 ml/nature/estimator/slurm/finetune_moment.sbatch
# Each task then replays its model on the 4 dev participants (deployment/replay_reference.py, calibrated variant).
set -euo pipefail
source "$HIPEXO_REPO/ml/nature/awareness/slurm/env.sh"
export HIPEXO_NATURE_MOMENT_DATA="${HIPEXO_NATURE_MOMENT_DATA:-$HOME/hipexo_data/nature_moment}"
i="${SLURM_ARRAY_TASK_ID:?run as an array}"
if (( i < 18 )); then
  python ml/nature/estimator/finetune_moment.py --index "$i" --data-dir "$HIPEXO_NATURE_MOMENT_DATA" ${FT_ARGS:-}
  name="$(python ml/nature/estimator/finetune_moment.py --index "$i" --name-only)"
else
  name="hip_thigh_aug_s$(( i - 18 ))"
fi
python deployment/replay_reference.py "ml/nature/estimator/runs/$name" --subjects dev --out "$name" --variants calibrated --device cuda
echo "FINETUNE OK: task $i $name"
