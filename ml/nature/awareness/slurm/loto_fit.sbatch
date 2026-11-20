#!/bin/bash
#SBATCH --job-name=nature-loto-fit
#SBATCH --output=ml/nature/awareness/slurm/logs/loto_fit_%A_%a.out
#SBATCH --error=ml/nature/awareness/slurm/logs/loto_fit_%A_%a.out
#SBATCH --array=0-95                # one line of loto_fit_tasks.txt per task (32 folds x 3 seeds)
#SBATCH --time=01:00:00             # one fit took ~15 s on 8 laptop cores; single-threaded here
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1           # HistGradientBoosting threads follow OMP_NUM_THREADS = 1 (env.sh)
#SBATCH --mem=6G                    # four fits peaked at 2.5 GB on the laptop; jobstats
# Leave-task-out sweep (loto.py, E43): one fold's awareness layer fitted without its tasks; test participants scored once.
set -euo pipefail
source "$HIPEXO_REPO/ml/nature/awareness/slurm/env.sh"
i="${SLURM_ARRAY_TASK_ID:?run as an array}"
TASK="$(sed -n "$((i + 1))p" "ml/nature/awareness/slurm/${TASK_FILE:-loto_fit_tasks.txt}")"   # loto_neighbour_tasks.txt: the k-NN view
[[ -n "$TASK" ]] || { echo "no line $((i + 1))" >&2; exit 1; }
# shellcheck disable=SC2086
python ml/nature/awareness/loto.py $TASK --data-dir "$HIPEXO_NATURE_AE_DATA"
echo "NATURE LOTO FIT OK: task $i: $TASK"
