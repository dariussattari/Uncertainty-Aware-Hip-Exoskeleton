#!/bin/bash
#SBATCH --job-name=nature-loto-train
#SBATCH --output=ml/nature/awareness/slurm/logs/loto_train_%A_%a.out
#SBATCH --error=ml/nature/awareness/slurm/logs/loto_train_%A_%a.out
#SBATCH --array=0-116               # one line of loto_train_tasks.txt per task (submit_loto.sh sizes it)
#SBATCH --time=01:30:00             # loto task 0 (TCN-VAE, 34 epochs + export): 35 min; headroom for longer runs
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1           # one single-threaded process (CLAUDE.md rule 1)
#SBATCH --gres=gpu:1
#SBATCH --mem=6G                    # 2.5G OOM-killed the train-split export (it reloads the arrays); jobstats sampling missed that peak
# Leave-task-out sweep (loto.py, E43): one fold's encoder, trained without the fold's tasks, then its train-split export.
set -euo pipefail
source "$HIPEXO_REPO/ml/nature/awareness/slurm/env.sh"
i="${SLURM_ARRAY_TASK_ID:?run as an array}"
TASK="$(sed -n "$((i + 1))p" "ml/nature/awareness/slurm/${TASK_FILE:-loto_train_tasks.txt}")"   # e47_train_tasks.txt: the E45-label rerun
[[ -n "$TASK" ]] || { echo "no line $((i + 1))" >&2; exit 1; }
# shellcheck disable=SC2086          # TASK is a list of arguments without spaces inside any of them
python ml/nature/awareness/loto.py $TASK --data-dir "$HIPEXO_NATURE_AE_DATA" ${AE_SMOKE:+--smoke}
echo "NATURE LOTO TRAIN OK: task $i: $TASK"
