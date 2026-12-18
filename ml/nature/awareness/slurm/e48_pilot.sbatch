#!/bin/bash
#SBATCH --job-name=e48-pilot
#SBATCH --output=ml/nature/awareness/slurm/logs/e48_pilot_%j.out
#SBATCH --error=ml/nature/awareness/slurm/logs/e48_pilot_%j.out
#SBATCH --time=01:30:00             # as loto_train.sbatch: E47's TCN-VAE took 35 min; this one also trains on the three dangerous tasks
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1           # one single-threaded process (CLAUDE.md rule 1)
#SBATCH --gres=gpu:1
#SBATCH --mem=6G                    # as loto_train.sbatch (the same arrays and model)
# E48 pilot reference (regime_heads.py pilot-reference): the three-regime TCN-VAE without the SupCon term, 'none' fold, seed 0.
set -euo pipefail
source "${HIPEXO_REPO:-$HOME/Uncertainty-Aware-Hip-Exoskeleton}/ml/nature/awareness/slurm/env.sh"
python ml/nature/awareness/regime_heads.py pilot-reference --data-dir "$HIPEXO_NATURE_AE_DATA"
echo "E48 PILOT REFERENCE OK"
