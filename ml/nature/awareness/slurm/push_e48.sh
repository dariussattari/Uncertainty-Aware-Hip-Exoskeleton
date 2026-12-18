#!/bin/bash
# Stage E48 on the cluster: the awareness code (push.sh) and E48's three task lists, written from the relabelled arrays
# E47 used. Run on the LAPTOP. E47's sweep, its relabelled arrays and E46's embeddings are already on the cluster.
set -euo pipefail
HOST="${HIPEXO_HOST:-login.rc.fas.harvard.edu}"
REMOTE="${HIPEXO_REMOTE:-Uncertainty-Aware-Hip-Exoskeleton}"
JME=nature_bilateral_aug
cd "$(dirname "$0")/../../../.."
LOCAL="data/processed_nature/ae_e45_$JME"
S=ml/nature/awareness/slurm
[[ -f "$LOCAL/meta.json" ]] || .venv/bin/python ml/nature/awareness/relabel_data.py --jme "$JME" > /dev/null
bash "$S/push.sh"
.venv/bin/python ml/nature/awareness/regime_heads.py train-tasks --data-dir "$LOCAL" > "$S/e48_train_tasks.txt"
.venv/bin/python ml/nature/awareness/regime_heads.py tasks --stage heads --data-dir "$LOCAL" > "$S/e48_heads_tasks.txt"
.venv/bin/python ml/nature/awareness/regime_heads.py tasks --stage shaped --data-dir "$LOCAL" > "$S/e48_shaped_tasks.txt"
rsync -az --relative "$S/e48_train_tasks.txt" "$S/e48_heads_tasks.txt" "$S/e48_shaped_tasks.txt" \
  notebooks/nature/model_exploration/onboard/_loto_views.py ml/nature/estimator/results/e45_jme_regime_labels.csv "$HOST:~/$REMOTE/"
ssh "$HOST" "test -f ~/$REMOTE/ml/nature/awareness/runs_loto_e45/none/probe_s0.npz" || { echo "E47's sweep (runs_loto_e45) is not on the cluster" >&2; exit 1; }
echo "pushed E48 ($(wc -l < "$S/e48_train_tasks.txt" | tr -d ' ') encoder runs, $(wc -l < "$S/e48_heads_tasks.txt" | tr -d ' ') + $(wc -l < "$S/e48_shaped_tasks.txt" | tr -d ' ') fits)"
