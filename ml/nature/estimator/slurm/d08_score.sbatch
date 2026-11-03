#!/bin/bash
#SBATCH --job-name=d08-score
#SBATCH --output=ml/nature/estimator/slurm/logs/d08_score_%j.out
#SBATCH --error=ml/nature/estimator/slurm/logs/d08_score_%j.out
#SBATCH --time=01:00:00             # inference only: ~1.1 M Nature + 0.9 M Sci-Rob windows per run, ~45 runs
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1           # one single-threaded process (CLAUDE.md rule 1)
#SBATCH --gres=gpu:1
#SBATCH --mem=8G                    # each dataset's inputs.npy (3.3 / 1.0 GB) is read whole, then moved to the GPU
# D08 cross-dataset scoring (score_jme.py) of every finished run; after the training arrays:
#   sbatch --account pslade_lab --partition gpu,gpu_requeue --dependency=afterany:<A>:<B> ml/nature/estimator/slurm/d08_score.sbatch
set -euo pipefail
source "${HIPEXO_REPO:-$HOME/Uncertainty-Aware-Hip-Exoskeleton}/ml/nature/awareness/slurm/env.sh"
export HIPEXO_JME_NATURE="${HIPEXO_JME_NATURE:-$HOME/hipexo_data/jme22_nature}"
export HIPEXO_JME_SCIROB="${HIPEXO_JME_SCIROB:-$HOME/hipexo_data/jme22_scirob}"
R=ml/nature/estimator/runs
python ml/nature/estimator/score_jme.py $R/hip_thigh_s? $R/hip_thigh_aug_s? $R/ft_full_all_s? $R/d08/*_s?
echo "D08 SCORE OK"
