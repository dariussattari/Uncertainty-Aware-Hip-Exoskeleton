#!/bin/bash
#SBATCH --job-name=e46-summary
#SBATCH --output=ml/nature/awareness/slurm/logs/jme_probe_summary_%j.out
#SBATCH --error=ml/nature/awareness/slurm/logs/jme_probe_summary_%j.out
#SBATCH --time=01:00:00             # 96 fits x 3 arms x 8 leave-one-participant-out cutoff searches
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1           # one single-threaded process (CLAUDE.md rule 1)
#SBATCH --mem=8G                    # 8.4 M scored-window rows in one frame
# E46 probe (jme_probe.py): score every fit, write results/e46_*.csv and e46_meta.json.
set -euo pipefail
source "${HIPEXO_REPO:-$HOME/Uncertainty-Aware-Hip-Exoskeleton}/ml/nature/awareness/slurm/env.sh"
source ml/nature/awareness/slurm/jme_probe_env.sh
python ml/nature/awareness/jme_probe.py summary --setup "${PROBE_SETUP:-e46}" --data-dir "$HIPEXO_NATURE_AE_DATA"
echo "E46 SUMMARY OK"
