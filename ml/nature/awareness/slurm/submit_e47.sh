#!/bin/bash
# Submit E47: the leave-task-out sweep (loto.py) rerun under E45's labels, scored by jme_probe.py --setup e47 (arms A, B, E,
# 8 people leave-one-participant-out). Run on a LOGIN node, after push_e47.sh on the laptop.
#
#     bash ml/nature/awareness/slurm/submit_e47.sh --first   # one TCN-VAE, one LSTM-VAE, then their fit: check all three with jobstats
#     bash ml/nature/awareness/slurm/submit_e47.sh --rest    # the other encoders, the fits after them, then the summary
set -euo pipefail
cd "${HIPEXO_REPO:-$HOME/Uncertainty-Aware-Hip-Exoskeleton}"
export HIPEXO_ACCOUNT="${HIPEXO_ACCOUNT:-pslade_lab}" HIPEXO_REPO="${HIPEXO_REPO:-$PWD}"
JME=nature_bilateral_aug                                       # jme_probe.JME: the labels' and the embedding's estimator
DATA="$HOME/hipexo_data/nature_ae_e45_$JME"                    # relabel_data.py's copy (push_e47.sh builds it)
RUNS="$HIPEXO_REPO/ml/nature/awareness/runs_loto_e45"
STORE="${HIPEXO_RUNS_STORE:-/n/holylabs/LABS/pslade_lab/Lab/$USER/hipexo_runs}"
S=ml/nature/awareness/slurm
[[ -f "$DATA/meta.json" ]] || { echo "$DATA is missing: run push_e47.sh on the laptop" >&2; exit 1; }
for f in embedding_s0.npz embedding_s1.npz embedding_s2.npz; do
  [[ -f "ml/nature/awareness/runs_jme_probe/$f" ]] || { echo "runs_jme_probe/$f is missing (E46's embeddings)" >&2; exit 1; }
done
# about 40 GB of encoder exports (E43's sweep is 30 GB): on lab storage from the start, not in the home quota
[[ -e "$RUNS" ]] || { mkdir -p "$STORE/runs_loto_e45"; ln -s "$STORE/runs_loto_e45" "$RUNS"; }
mkdir -p "$S/logs"
n_train=$(wc -l < "$S/e47_train_tasks.txt"); n_fit=$(wc -l < "$S/e47_fit_tasks.txt")
lstm0=$(( $(grep -n -m1 -- '--fold none --arch lstm --seed 0' "$S/e47_train_tasks.txt" | cut -d: -f1) - 1 ))
[[ "$(sed -n 1p "$S/e47_train_tasks.txt")" == "train --fold none --arch tcn --seed 0" && "$lstm0" -gt 0 ]] || { echo "unexpected e47_train_tasks.txt" >&2; exit 1; }
common=(--parsable --account "$HIPEXO_ACCOUNT")
env="ALL,HIPEXO_REPO=$HIPEXO_REPO,HIPEXO_NATURE_AE_DATA=$DATA,HIPEXO_LOTO_RUNS=$RUNS"
case "${1:-}" in
  --first)
    train=$(sbatch "${common[@]}" --partition gpu --array="0,$lstm0" --export="$env,TASK_FILE=e47_train_tasks.txt" "$S/loto_train.sbatch")
    fit=$(sbatch "${common[@]}" --partition sapphire,shared --array=0 --dependency="afterok:$train" \
      --export="$env,TASK_FILE=e47_fit_tasks.txt" "$S/jme_probe_fit.sbatch")
    echo "encoders: job $train (tasks 0 and $lstm0); first fit: job $fit. Then: jobstats ${train}_0; jobstats ${train}_$lstm0; jobstats ${fit}_0" ;;
  --rest)
    rest=$(seq 1 $((n_train - 1)) | grep -vx "$lstm0" | paste -sd, -)
    train=$(sbatch "${common[@]}" --partition gpu --array="$rest" --export="$env,TASK_FILE=e47_train_tasks.txt" "$S/loto_train.sbatch")
    # afterany: a failed encoder fails only its own fits (jme_probe.py checks its inputs), not the whole sweep
    fit=$(sbatch "${common[@]}" --partition sapphire,shared --array="1-$((n_fit - 1))" --dependency="afterany:$train" \
      --export="$env,TASK_FILE=e47_fit_tasks.txt" "$S/jme_probe_fit.sbatch")
    summary=$(sbatch "${common[@]}" --partition sapphire,shared --dependency="afterany:$fit" \
      --export="$env,PROBE_SETUP=e47" "$S/jme_probe_summary.sbatch")
    echo "encoders: job $train ($((n_train - 2)) tasks); fits: job $fit ($((n_fit - 1)) tasks); summary: job $summary" ;;
  *) echo "usage: $0 --first | --rest" >&2; exit 2 ;;
esac
