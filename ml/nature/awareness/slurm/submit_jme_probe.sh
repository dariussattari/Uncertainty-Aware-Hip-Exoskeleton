#!/bin/bash
# Submit the E46 probe (jme_probe.py). Run on a LOGIN node, after push_jme_probe.sh on the laptop.
#
#     bash ml/nature/awareness/slurm/submit_jme_probe.sh --first   # the embeddings, then fit task 0 alone: check it with jobstats
#     bash ml/nature/awareness/slurm/submit_jme_probe.sh --rest    # fit tasks 1.., then the summary
set -euo pipefail
cd "${HIPEXO_REPO:-$HOME/Uncertainty-Aware-Hip-Exoskeleton}"
export HIPEXO_ACCOUNT="${HIPEXO_ACCOUNT:-pslade_lab}" HIPEXO_REPO="${HIPEXO_REPO:-$PWD}"
mkdir -p ml/nature/awareness/slurm/logs
S=ml/nature/awareness/slurm
n=$(wc -l < "$S/jme_probe_tasks.txt")
common=(--parsable --account "$HIPEXO_ACCOUNT" --export="ALL,HIPEXO_REPO=$HIPEXO_REPO")
case "${1:-}" in
  --first)
    embed=$(sbatch "${common[@]}" --partition gpu_test "$S/jme_probe_embed.sbatch")
    fit=$(sbatch "${common[@]}" --partition sapphire,shared --array=0 --dependency="afterok:$embed" "$S/jme_probe_fit.sbatch")
    echo "embeddings: job $embed; first fit: job $fit (after $embed). Then: jobstats $embed; jobstats ${fit}_0" ;;
  --rest)
    fit=$(sbatch "${common[@]}" --partition sapphire,shared --array="1-$((n - 1))" "$S/jme_probe_fit.sbatch")
    # afterany: a failed fit is missing from the summary's count (e46_meta.json 'fits'), it does not block the rest
    summary=$(sbatch "${common[@]}" --partition sapphire,shared --dependency="afterany:$fit" "$S/jme_probe_summary.sbatch")
    echo "fits: job $fit ($((n - 1)) tasks); summary: job $summary (after $fit)" ;;
  *) echo "usage: $0 --first | --rest" >&2; exit 2 ;;
esac
