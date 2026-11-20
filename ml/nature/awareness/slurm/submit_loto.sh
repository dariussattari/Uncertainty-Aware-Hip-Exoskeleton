#!/bin/bash
# Submit the leave-task-out sweep (loto.py, E43). Run on a LOGIN node.
#
#     bash ml/nature/awareness/slurm/submit_loto.sh --smoke     # two-epoch wiring check of line 0 on gpu_test
#     bash ml/nature/awareness/slurm/submit_loto.sh             # every encoder, then every fit once the encoders end
set -euo pipefail
cd "${HIPEXO_REPO:-$HOME/Uncertainty-Aware-Hip-Exoskeleton}"
export HIPEXO_ACCOUNT="${HIPEXO_ACCOUNT:-pslade_lab}" HIPEXO_REPO="${HIPEXO_REPO:-$PWD}"
mkdir -p ml/nature/awareness/slurm/logs
S=ml/nature/awareness/slurm
if [[ "${1:-}" == --smoke ]]; then
  sbatch --account "$HIPEXO_ACCOUNT" --partition gpu_test --array=0 --time=00:30:00 \
    --export="ALL,HIPEXO_REPO=$HIPEXO_REPO,AE_SMOKE=1" "$S/loto_train.sbatch"
  exit 0
fi
n_train=$(wc -l < "$S/loto_train_tasks.txt"); n_fit=$(wc -l < "$S/loto_fit_tasks.txt")
train=$(sbatch --parsable --account "$HIPEXO_ACCOUNT" --partition gpu --array="0-$((n_train - 1))" \
  --export="ALL,HIPEXO_REPO=$HIPEXO_REPO" "$S/loto_train.sbatch")
# afterany: a failed encoder fails only its own fits (loto.py fit checks its inputs), not the whole sweep
fit=$(sbatch --parsable --account "$HIPEXO_ACCOUNT" --partition sapphire,shared --array="0-$((n_fit - 1))" \
  --dependency="afterany:$train" --export="ALL,HIPEXO_REPO=$HIPEXO_REPO" "$S/loto_fit.sbatch")
echo "encoders: job $train ($n_train tasks); fits: job $fit ($n_fit tasks, after $train)"
