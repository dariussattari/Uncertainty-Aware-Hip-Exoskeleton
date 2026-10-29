#!/usr/bin/env bash
# Send the awareness layer to the Jetson, build its TCN-VAE engines there and check the whole layer on real windows.
#   1. bundle.sh, then rsync the bundle (no --delete: ~/hip-exo also holds what was made on the Jetson)
#   2. checksums on the Jetson
#   3. encoder_engine.py per seed on the Jetson: TCN-VAE -> ONNX -> TensorRT engine, checked against PyTorch
#   4. export_awareness_check.py here (validation windows + fp32 reference; needs the local Nature arrays), then
#      check_awareness_real.py on the Jetson: fails unless the device reproduces the reference (see that file)
# Usage:  deployment/send_awareness.sh [extra encoder_engine.py args, e.g. --fp16]
# Env:    JETSON (ssh host, default "jetson"), REMOTE (repo copy on the Jetson, default hip-exo), VENV (default venvs/hipexo)
set -euo pipefail
cd "$(dirname "$0")/.."

JETSON=${JETSON:-jetson}
REMOTE=${REMOTE:-hip-exo}
VENV=${VENV:-venvs/hipexo}
TCN=notebooks/nature/model_exploration/runs_train_class/id_ood_safe/vae/tcn_vae_raw_3s_spectral_b128_fixed_s
ENGINE=encoder.engine
case " $* " in *" --fp16 "*) ENGINE=encoder_fp16.engine ;; esac

deployment/bundle.sh
rsync -a deployment/bundle/ "$JETSON:$REMOTE/"
ssh "$JETSON" "cd $REMOTE && sha256sum -c --quiet SHA256SUMS && echo 'checksums ok'"
for s in 0 1 2; do
    ssh "$JETSON" "cd $REMOTE && . ~/$VENV/bin/activate && python deployment/encoder_engine.py $TCN$s $*"
done
if [ ! -f deployment/artifacts/awareness_check.npz ] || [ deployment/artifacts/awareness_check.npz -ot deployment/artifacts/awareness_s0.npz ]; then
    .venv/bin/python deployment/export_awareness_check.py
fi
rsync -a deployment/artifacts/awareness_check.npz "$JETSON:$REMOTE/deployment/artifacts/"
ssh "$JETSON" "cd $REMOTE && . ~/$VENV/bin/activate && python deployment/check_awareness_real.py --engine $ENGINE"
rsync -a "$JETSON:$REMOTE/deployment/artifacts/awareness_check_${ENGINE%.engine}.json" deployment/artifacts/
