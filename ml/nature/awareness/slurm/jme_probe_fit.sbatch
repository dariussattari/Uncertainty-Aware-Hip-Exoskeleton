#!/bin/bash
#SBATCH --job-name=e46-fit
#SBATCH --output=ml/nature/awareness/slurm/logs/jme_probe_fit_%A_%a.out
#SBATCH --error=ml/nature/awareness/slurm/logs/jme_probe_fit_%A_%a.out
#SBATCH --array=0-95                # one line of jme_probe_tasks.txt per task (32 folds x 3 seeds)
#SBATCH --time=02:00:00             # three boosted-tree fits (41, 201, 160 features) on 0.57 M windows, single-threaded
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1           # HistGradientBoosting threads follow OMP_NUM_THREADS = 1 (env.sh)
#SBATCH --mem=8G                    # loto's fit needed 6G at 41 features; + the 0.6 GB embedding and the 201-column copy
# E46 probe (jme_probe.py): one fold's three classifier arms, tasks held out of the classifier only.
set -euo pipefail
source "${HIPEXO_REPO:-$HOME/Uncertainty-Aware-Hip-Exoskeleton}/ml/nature/awareness/slurm/env.sh"
source ml/nature/awareness/slurm/jme_probe_env.sh
i="${SLURM_ARRAY_TASK_ID:?run as an array}"
TASK="$(sed -n "$((i + 1))p" "ml/nature/awareness/slurm/${TASK_FILE:-jme_probe_tasks.txt}")"   # e47_fit_tasks.txt: on the rerun sweep's encoders
[[ -n "$TASK" ]] || { echo "no line $((i + 1))" >&2; exit 1; }
# shellcheck disable=SC2086          # TASK is a list of arguments without spaces inside any of them
python ml/nature/awareness/jme_probe.py $TASK --data-dir "$HIPEXO_NATURE_AE_DATA"
echo "E46 FIT OK: task $i: $TASK"
