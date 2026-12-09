#!/usr/bin/env bash
# Send the live runtime (live_runtime.py and what it loads beyond bundle.sh / send_moment.sh) to the Jetson.
# The JME engines and awareness encoders are already there (send_moment.sh, send_awareness.sh); the Lab Model's code is
# the lab's own models.py, copied as lab/models.py. With --replay, also the replay files for check_live_replay.py.
# Usage:  deployment/send_live.sh [--replay]
# Env:    JETSON (ssh host, default "jetson"), REMOTE (repo copy on the Jetson, default hip-exo)
set -euo pipefail
cd "$(dirname "$0")/.."
JETSON=${JETSON:-jetson}
REMOTE=${REMOTE:-hip-exo}

rsync -aR deployment/live_runtime.py deployment/control_law.py deployment/awareness.py deployment/live_inputs.py deployment/live_lab_model.py deployment/ble_protocol.py \
    deployment/ble_peripheral.py deployment/check_live_replay.py deployment/lab_engine.py deployment/tcp_link.py deployment/live_config.json \
    deployment/artifacts/nature_thigh_frames.npz deployment/artifacts/imu_mount_reference.json deployment/artifacts/lab_model/current_best_TCN.pt \
    deployment/artifacts/lab_model/fixed_scaler.npz "$JETSON:$REMOTE/"
ssh "$JETSON" "mkdir -p $REMOTE/lab"
rsync -a ../HipExoGPUCode/models.py "$JETSON:$REMOTE/lab/models.py"
if [ "${1:-}" = "--replay" ]; then
    rsync -aR data/replay/live/ "$JETSON:$REMOTE/"
fi
echo "sent; run on the Jetson: cd ~/$REMOTE && ~/venvs/hipexo/bin/python deployment/live_runtime.py"
