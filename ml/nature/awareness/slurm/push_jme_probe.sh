#!/bin/bash
# Stage the E46 probe on the cluster: the awareness code and arrays (push.sh), then what the probe reads beside them:
# E45's labels, the frozen JME runs, and E42's encoder exports (latents*.npz, 1.5 GB). Run on the LAPTOP.
set -euo pipefail
HOST="${HIPEXO_HOST:-login.rc.fas.harvard.edu}"
REMOTE="${HIPEXO_REMOTE:-Uncertainty-Aware-Hip-Exoskeleton}"
cd "$(dirname "$0")/../../../.."
bash ml/nature/awareness/slurm/push.sh
.venv/bin/python ml/nature/awareness/jme_probe.py tasks > ml/nature/awareness/slurm/jme_probe_tasks.txt
E=notebooks/nature/model_exploration
ssh "$HOST" "mkdir -p ~/hipexo_data/jme_probe/tcn ~/hipexo_data/jme_probe/lstm"
rsync -az --relative ml/nature/awareness/slurm/jme_probe_tasks.txt notebooks/nature/model_exploration/onboard/_loto_views.py \
  ml/nature/estimator/results/e45_jme_regime_labels.csv "$HOST:~/$REMOTE/"
rsync -az --relative --include '*/' --include 'best.pt' --include 'd08_nature.npz' --exclude '*' \
  ml/nature/estimator/runs/d08/nature_bilateral_aug_s? "$HOST:~/$REMOTE/"
rsync -az --stats --include '*/' --include 'latents*.npz' --exclude '*' \
  "$E"/runs_train_class/id_ood_safe/vae/tcn_vae_raw_3s_spectral_b128_fixed_s? "$HOST:~/hipexo_data/jme_probe/tcn/" | { grep -E "Total transferred" || true; }
rsync -az --stats --include '*/' --include 'latents*.npz' --exclude '*' \
  "$E"/runs/vae/lstm_vae_raw_3s_b1_fixed_s? "$HOST:~/hipexo_data/jme_probe/lstm/" | { grep -E "Total transferred" || true; }
ssh "$HOST" "test -f ~/hipexo_data/jme22_nature/inputs.npy" || { echo "~/hipexo_data/jme22_nature/inputs.npy is missing on the cluster (D08's arrays)" >&2; exit 1; }
echo "pushed the E46 probe ($(wc -l < ml/nature/awareness/slurm/jme_probe_tasks.txt | tr -d ' ') fit tasks)"
