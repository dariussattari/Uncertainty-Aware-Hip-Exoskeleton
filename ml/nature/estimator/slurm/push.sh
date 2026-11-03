#!/bin/bash
# Stage the moment estimator code and its arrays to the cluster. Run on the LAPTOP from anywhere in the repo.
# The sbatch sources ml/nature/awareness/slurm/env.sh, so that folder goes too. D06 (finetune_moment) also needs the
# Sci-Rob replay streams and the replay tools (deployment/, ml/nature/nature_data.py).
set -euo pipefail
HOST="${HIPEXO_HOST:-login.rc.fas.harvard.edu}"
REMOTE="${HIPEXO_REMOTE:-Uncertainty-Aware-Hip-Exoskeleton}"
cd "$(dirname "$0")/../../../.."
git describe --always --dirty --abbrev=7 > ml/nature/estimator/GIT_SHA          # the code version every run logs
ssh "$HOST" "mkdir -p ~/$REMOTE/ml/nature/estimator/slurm/logs ~/hipexo_data/nature_moment"
rsync -az --relative --exclude '__pycache__' --exclude 'runs/' --exclude 'logs/' \
  ml/common ml/nature/estimator ml/nature/awareness/slurm/env.sh ml/nature/nature_data.py deployment/*.py "$HOST:~/$REMOTE/" --stats | { grep -E "Number of (regular )?files transferred" || true; }
rsync -az --stats data/processed_nature/moment/ "$HOST:~/hipexo_data/nature_moment/" | { grep -E "Number of (regular )?files transferred|Total transferred" || true; }
rsync -az --relative data/replay/scirob/AB*.npz data/replay/scirob_ft/AB*.npz "$HOST:~/$REMOTE/" --stats \
  | { grep -E "Number of (regular )?files transferred|Total transferred" || true; }
ssh "$HOST" "mkdir -p ~/hipexo_data/jme22_nature ~/hipexo_data/jme22_scirob"                  # D08: jme_data.py arrays
rsync -az --stats data/processed_nature/jme22/ "$HOST:~/hipexo_data/jme22_nature/" | { grep -E "Total transferred" || true; }
rsync -az --stats data/processed_scirob/jme22/ "$HOST:~/hipexo_data/jme22_scirob/" | { grep -E "Total transferred" || true; }
echo "pushed code ($(cat ml/nature/estimator/GIT_SHA)) and arrays to $HOST"
