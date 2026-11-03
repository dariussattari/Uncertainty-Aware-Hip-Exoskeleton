#!/bin/bash
#SBATCH --job-name=b1-finetune
#SBATCH --output=ml/nature/estimator/slurm/logs/finetune_%A_%a.out
#SBATCH --error=ml/nature/estimator/slurm/logs/finetune_%A_%a.out
#SBATCH --array=0-1                 # two packed tasks; task t runs cells CELLS with index % 2 == t, one after another
#SBATCH --time=03:00:00             # job 56195055 (MIG 3g.20gb, bf16): 12.1 ms per full step (A100: 7.1), implicit-GEMM convs, no FFT;
                                    # ~10 min per cell (load 2, train 3-8, replay 1) x 10 cells per task ~ 1.7 h
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1           # one single-threaded process; the GPU is the bottleneck (CLAUDE.md rule 1)
#SBATCH --gres=gpu:1
#SBATCH --mem=6G                    # jobstats on job 56191459: 4.2 GB peak of 8 GB; CPU 33% of 1 core
# B1 fine-tuned on AB10-AB14 (D06). Cells 0-17 are finetune_moment.GRID; 18-20 replay B1 seeds 0-2 on dev unchanged.
# Layout (CLAUDE.md rules 4 and 6): job 56191459 (cell 0 alone on a whole A100) used 9% of the GPU, so the cells run in
# sequence on two gpu_test MIG slices (gpu_test allows two jobs per user) instead of 20 whole A100s:
#   sbatch --account pslade_lab --partition gpu_test --export=ALL,CELLS="1 2 ... 20" ml/nature/estimator/slurm/finetune_moment.sbatch
# Each cell then replays its model on the 4 dev participants (deployment/replay_reference.py, calibrated variant).
set -euo pipefail
source "${HIPEXO_REPO:-$HOME/Uncertainty-Aware-Hip-Exoskeleton}/ml/nature/awareness/slurm/env.sh"
export HIPEXO_NATURE_MOMENT_DATA="${HIPEXO_NATURE_MOMENT_DATA:-$HOME/hipexo_data/nature_moment}"
t="${SLURM_ARRAY_TASK_ID:?run as an array}"
run_cell() {                        # one cell: fine-tune (or take B1 as is), then replay on dev
  local i="$1" name
  if (( i < 18 )); then
    python ml/nature/estimator/finetune_moment.py --index "$i" --data-dir "$HIPEXO_NATURE_MOMENT_DATA" ${FT_ARGS:-}
    name="$(python ml/nature/estimator/finetune_moment.py --index "$i" --name-only)"
  else
    name="hip_thigh_aug_s$(( i - 18 ))"
  fi
  python deployment/replay_reference.py "ml/nature/estimator/runs/$name" --subjects dev --out "$name" --variants calibrated --device cuda
  echo "FINETUNE OK: cell $i $name"
}
for i in ${CELLS:-$(seq 0 20)}; do
  if (( i % 2 == t )); then
    ( set -e; run_cell "$i" ) || echo "FINETUNE FAILED: cell $i"      # a failed cell does not stop the others
  fi
done
