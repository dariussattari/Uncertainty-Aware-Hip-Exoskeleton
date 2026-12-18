#!/bin/bash
# Submit E48 (regime_heads.py): smooth heads and a regime-shaped TCN-VAE against the boosted tree, on E47's sweep.
# Run on a LOGIN node, after push_e48.sh on the laptop. E47's runs (runs_loto_e45) and E46's embeddings must be there.
#
#   Stage 1, CPU only (heads on E47's encoder exports):
#     bash ml/nature/awareness/slurm/submit_e48.sh --heads-first        # fit task 0: check it with jobstats
#     bash ml/nature/awareness/slurm/submit_e48.sh --heads              # the other fits, then the summary
#   Stage 2, GPU (the shaped encoder):
#     bash ml/nature/awareness/slurm/submit_e48.sh --pilot              # 'none' fold, seed 0: weight 0 and each pilot weight
#     HIPEXO_LOTO_RUNS=$PWD/ml/nature/awareness/runs_loto_e45 python ml/nature/awareness/regime_heads.py pilot   # (after env.sh) the weight the pilot rule picks
#     SUPCON=<weight> bash ml/nature/awareness/slurm/submit_e48.sh --shaped-first   # that weight's first encoder (trained by the pilot) and its fit: jobstats
#     SUPCON=<weight> bash ml/nature/awareness/slurm/submit_e48.sh --shaped         # the other encoders, their fits, the summary
set -euo pipefail
cd "${HIPEXO_REPO:-$HOME/Uncertainty-Aware-Hip-Exoskeleton}"
export HIPEXO_ACCOUNT="${HIPEXO_ACCOUNT:-pslade_lab}" HIPEXO_REPO="${HIPEXO_REPO:-$PWD}"
JME=nature_bilateral_aug                                       # jme_probe.JME: the labels' and the embedding's estimator
DATA="$HOME/hipexo_data/nature_ae_e45_$JME"                    # relabel_data.py's copy (push_e47.sh built it)
RUNS="$HIPEXO_REPO/ml/nature/awareness/runs_loto_e45"          # E47's sweep: its encoders and probe_s*.npz are read, E48's files are added
S=ml/nature/awareness/slurm
PILOT_WEIGHTS=(10 100 1000 10000)                              # regime_heads.PILOT_WEIGHTS
[[ -f "$DATA/meta.json" ]] || { echo "$DATA is missing: run push_e47.sh on the laptop" >&2; exit 1; }
[[ -f "$RUNS/none/probe_s0.npz" ]] || { echo "$RUNS/none/probe_s0.npz is missing: E47's sweep must be in place" >&2; exit 1; }
mkdir -p "$S/logs"
n=$(wc -l < "$S/e48_train_tasks.txt")
[[ "$(sed -n 1p "$S/e48_train_tasks.txt")" == "train --fold none --arch tcn_sup --seed 0" && "$n" == "$(wc -l < "$S/e48_shaped_tasks.txt")" ]] \
  || { echo "unexpected e48 task files: run push_e48.sh" >&2; exit 1; }
common=(--parsable --account "$HIPEXO_ACCOUNT")
env="ALL,HIPEXO_REPO=$HIPEXO_REPO,HIPEXO_NATURE_AE_DATA=$DATA,HIPEXO_LOTO_RUNS=$RUNS"
cpu=(--partition sapphire,shared)
case "${1:-}" in
  --heads-first)
    fit=$(sbatch "${common[@]}" "${cpu[@]}" --array=0 --export="$env,TASK_FILE=e48_heads_tasks.txt" "$S/e48_fit.sbatch")
    echo "first heads fit: job $fit. Then: jobstats ${fit}_0" ;;
  --heads)
    fit=$(sbatch "${common[@]}" "${cpu[@]}" --array="1-$((n - 1))" --export="$env,TASK_FILE=e48_heads_tasks.txt" "$S/e48_fit.sbatch")
    # afterany: a failed fit is missing from the summary's counts (e48_meta.json 'fits_per_arm'), it does not block the rest
    summary=$(sbatch "${common[@]}" "${cpu[@]}" --dependency="afterany:$fit" --export="$env" "$S/e48_summary.sbatch")
    echo "heads fits: job $fit ($((n - 1)) tasks); summary: job $summary" ;;
  --pilot)
    ref=$(sbatch "${common[@]}" --partition gpu --export="$env" "$S/e48_pilot.sbatch")
    jobs="weight 0: job $ref"
    for w in "${PILOT_WEIGHTS[@]}"; do
      job=$(sbatch "${common[@]}" --partition gpu --array=0 --export="$env,TASK_FILE=e48_train_tasks.txt,HIPEXO_SUPCON=$w" "$S/loto_train.sbatch")
      jobs="$jobs; weight $w: job $job"
    done
    echo "$jobs. Then: jobstats on one of them, and regime_heads.py pilot" ;;
  --shaped-first|--shaped)
    : "${SUPCON:?set SUPCON to the weight that regime_heads.py pilot printed}"
    env="$env,HIPEXO_SUPCON=$SUPCON"
    if [[ "$1" == --shaped-first ]]; then
      train=$(sbatch "${common[@]}" --partition gpu --array=0 --export="$env,TASK_FILE=e48_train_tasks.txt" "$S/loto_train.sbatch")
      fit=$(sbatch "${common[@]}" "${cpu[@]}" --array=0 --dependency="afterok:$train" --export="$env,TASK_FILE=e48_shaped_tasks.txt" "$S/e48_fit.sbatch")
      echo "encoder: job $train (skips at once if the pilot trained it); first shaped fit: job $fit. Then: jobstats ${fit}_0"
    else
      train=$(sbatch "${common[@]}" --partition gpu --array="1-$((n - 1))" --export="$env,TASK_FILE=e48_train_tasks.txt" "$S/loto_train.sbatch")
      # afterany: a failed encoder fails only its own fit (regime_heads.py checks its inputs), not the whole sweep
      fit=$(sbatch "${common[@]}" "${cpu[@]}" --array="1-$((n - 1))" --dependency="afterany:$train" \
        --export="$env,TASK_FILE=e48_shaped_tasks.txt" "$S/e48_fit.sbatch")
      summary=$(sbatch "${common[@]}" "${cpu[@]}" --dependency="afterany:$fit" --export="$env" "$S/e48_summary.sbatch")
      echo "encoders at SupCon weight $SUPCON: job $train ($((n - 1)) tasks); shaped fits: job $fit; summary: job $summary"
    fi ;;
  *) echo "usage: $0 --heads-first | --heads | --pilot | --shaped-first | --shaped   (SUPCON=<weight> for the shaped steps)" >&2; exit 2 ;;
esac
