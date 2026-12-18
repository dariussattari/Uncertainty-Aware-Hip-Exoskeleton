#!/bin/bash
#SBATCH --job-name=e48-summary
#SBATCH --output=ml/nature/awareness/slurm/logs/e48_summary_%j.out
#SBATCH --error=ml/nature/awareness/slurm/logs/e48_summary_%j.out
#SBATCH --time=03:00:00             # estimate: 96 fits x 10 arms x 2 (fallback) x 8 leave-one-participant-out cutoff searches, about 7 times E46's summary
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1           # one single-threaded process (CLAUDE.md rule 1)
#SBATCH --mem=8G                    # one arm's scored windows at a time (5.6 M rows with its fallback twin); E46's summary held 8.4 M in 8G
# E48 (regime_heads.py): score every fit that exists, write results/e48_*.csv and e48_meta.json.
set -euo pipefail
source "${HIPEXO_REPO:-$HOME/Uncertainty-Aware-Hip-Exoskeleton}/ml/nature/awareness/slurm/env.sh"
source ml/nature/awareness/slurm/jme_probe_env.sh
python ml/nature/awareness/regime_heads.py summary --data-dir "$HIPEXO_NATURE_AE_DATA"
echo "E48 SUMMARY OK"
