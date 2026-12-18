#!/bin/bash
#SBATCH --job-name=e48-fit
#SBATCH --output=ml/nature/awareness/slurm/logs/e48_fit_%A_%a.out
#SBATCH --error=ml/nature/awareness/slurm/logs/e48_fit_%A_%a.out
#SBATCH --array=0-95                # one line of the stage's task file per task (32 folds x 3 seeds)
#SBATCH --time=03:00:00             # estimate, not measured: shaped = two boosted trees (E46: three in under 2 h) + two SNGP heads (about 8 min each at 20 ms a step); set from the first task
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1           # one single-threaded process: trees follow OMP_NUM_THREADS, torch follows SLURM_CPUS_PER_TASK (CLAUDE.md rules 1-3)
#SBATCH --mem=10G                   # estimate: E46's fit needed 8G; + float32 copies of the features for the heads. Set to the first task's peak + 25% (jobstats)
# E48 (regime_heads.py): one fold's arms of one stage. TASK_FILE = e48_heads_tasks.txt or e48_shaped_tasks.txt.
set -euo pipefail
source "${HIPEXO_REPO:-$HOME/Uncertainty-Aware-Hip-Exoskeleton}/ml/nature/awareness/slurm/env.sh"
source ml/nature/awareness/slurm/jme_probe_env.sh
i="${SLURM_ARRAY_TASK_ID:?run as an array}"
TASK="$(sed -n "$((i + 1))p" "ml/nature/awareness/slurm/${TASK_FILE:?set TASK_FILE}")"
[[ -n "$TASK" ]] || { echo "no line $((i + 1))" >&2; exit 1; }
# shellcheck disable=SC2086          # TASK is a list of arguments without spaces inside any of them
python ml/nature/awareness/regime_heads.py $TASK --data-dir "$HIPEXO_NATURE_AE_DATA"
echo "E48 FIT OK: task $i: $TASK"
