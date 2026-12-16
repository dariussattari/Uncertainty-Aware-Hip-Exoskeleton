#!/bin/bash
#SBATCH --job-name=e46-embed
#SBATCH --output=ml/nature/awareness/slurm/logs/jme_probe_embed_%j.out
#SBATCH --error=ml/nature/awareness/slurm/logs/jme_probe_embed_%j.out
#SBATCH --time=00:30:00             # inference only: 0.9 M windows x 2 legs x 3 seeds (36 k windows x 2 took 3 s on the laptop's MPS)
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1           # one single-threaded process (CLAUDE.md rule 1)
#SBATCH --gres=gpu:1
#SBATCH --mem=12G                   # inputs.npy (3.3 GB) is read whole, then moved to the GPU; three 0.6 GB embeddings in turn
# E46 probe (jme_probe.py): the checks, then the frozen JME's features for every in-task 3 s window, one file per seed.
set -euo pipefail
source "${HIPEXO_REPO:-$HOME/Uncertainty-Aware-Hip-Exoskeleton}/ml/nature/awareness/slurm/env.sh"
source ml/nature/awareness/slurm/jme_probe_env.sh
python ml/nature/awareness/jme_probe.py check --data-dir "$HIPEXO_NATURE_AE_DATA"
for seed in 0 1 2; do
  python ml/nature/awareness/jme_probe.py embed --seed "$seed" --data-dir "$HIPEXO_NATURE_AE_DATA"
done
echo "E46 EMBED OK"
