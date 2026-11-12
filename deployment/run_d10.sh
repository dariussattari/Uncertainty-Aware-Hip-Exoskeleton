#!/usr/bin/env bash
# D10 pipeline, one experiment (D10, D11, ...) per session: one lab-exo treadmill recording -> the four runnable D08
# short-list models (3 seeds each) on the laptop and the Jetson, and with --lab the Lab Model on the laptop -> stride
# metrics against the Sci-Rob reference, hypothesis verdicts and figures (see deployment/docs/D10_lab_exo_treadmill_replay.md).
#   0. the newest raw/*.bin in the session, made read-only
#   1. SD log checks (read_sd_log.py)
#   2. no annotations.json yet: write annotations.template.json from the detected bouts, take the next free D number
#      and create its doc (docs/D<NN>_lab_exo_<session>.md + EXPERIMENTS.md row), and stop (exit 2). Check the bouts
#      and speeds, save it as annotations.json, run again.
#   3. convert (exo_sd_replay.py convert): angle zero and thigh-IMU gravity on the still bout, the rotation about
#      gravity on the calibration walk. With --lab, then the Lab Model on the laptop, as deployed and with the hip-angle
#      sign flipped, on the recorded pelvis IMU (exo_sd_replay.py lab --require-pelvis: fails fast on the 39-float
#      firmware, which does not log it)
#   4. laptop predictions, PyTorch fp32 (exo_sd_replay.py predict)
#   5. Jetson: build any missing TensorRT engine (send_moment.sh), stream the recording at 100 Hz (replay_runner.py),
#      pull the outputs back (exo_sd_replay.py collect). Skipped with --no-jetson or when the Jetson does not answer.
#   6. analysis (analyze_d10.py analyze [--lab]): deployment/results/d<nn>_*.csv, docs/figures/D<NN>_*.png, verdicts H1-H5
# Usage:  deployment/run_d10.sh data/exo_walk/<date> [--no-jetson] [--lab]
# Env:    JETSON (ssh host, default "jetson"), REMOTE (repo copy on the Jetson, default hip-exo), VENV (default venvs/hipexo)
set -euo pipefail
cd "$(dirname "$0")/.."

SESSION=${1:?usage: deployment/run_d10.sh data/exo_walk/<date> [--no-jetson] [--lab]}
SESSION=${SESSION%/}
USE_JETSON=1
LAB=""
for flag in "${@:2}"; do
    case "$flag" in
        --no-jetson) USE_JETSON=0 ;;
        --lab) LAB="--lab" ;;
        *) echo "unknown flag $flag (use --no-jetson, --lab)" >&2; exit 1 ;;
    esac
done
PY=.venv/bin/python
JETSON=${JETSON:-jetson}
REMOTE=${REMOTE:-hip-exo}
VENV=${VENV:-venvs/hipexo}
RUNS=(ml/nature/estimator/runs/d08/{ft_nature_bilateral_aug,scirob_bilateral,scirob_hip_thigh,nature_bilateral_aug}_s{0,1,2})

echo "== 0. raw recording"
RAW=$(ls -t "$SESSION"/raw/*.bin 2>/dev/null | head -1 || true)
[ -n "$RAW" ] || { echo "no recording: copy the SD file into $SESSION/raw/" >&2; exit 1; }
chmod a-w "$RAW"
echo "$RAW"
for r in "${RUNS[@]}"; do
    [ -f "$r/best.pt" ] || { echo "missing $r/best.pt" >&2; exit 1; }
done

echo "== 1. SD log checks"
$PY deployment/read_sd_log.py "$RAW"

if [ ! -f "$SESSION/annotations.json" ]; then
    echo "== 2. annotations"
    $PY deployment/analyze_d10.py template "$SESSION"
    echo "stopping: check $SESSION/annotations.template.json, save it as annotations.json, then run again" >&2
    exit 2
fi

echo "== 3. convert"
$PY deployment/exo_sd_replay.py convert "$SESSION"
if [ -n "$LAB" ]; then                                    # before the long step: fails fast without a pelvis IMU
    echo "-- Lab Model on the laptop (recorded pelvis IMU)"
    $PY deployment/exo_sd_replay.py lab "$SESSION" --require-pelvis
fi

echo "== 4. laptop predictions (${#RUNS[@]} runs)"
$PY deployment/exo_sd_replay.py predict "$SESSION" "${RUNS[@]}"

echo "== 5. Jetson"
if [ "$USE_JETSON" = 0 ]; then
    echo "skipped (--no-jetson)"
elif ! ssh -o ConnectTimeout=5 -o BatchMode=yes "$JETSON" true 2>/dev/null; then
    echo "skipped: $JETSON does not answer (plug it in and run again; steps 3-4 are repeated, nothing is lost)"
else
    for r in "${RUNS[@]}"; do
        if ! ssh "$JETSON" "test -f $REMOTE/$r/moment.engine"; then
            echo "-- building the engine for $r"
            deployment/send_moment.sh "$r"
        fi
    done
    STEMS=$(cd "$SESSION/converted" && ls *.npz | sed 's/\.npz$//' | paste -sd, -)
    ssh "$JETSON" "rm -rf $REMOTE/$SESSION/converted/predictions"                 # replay_runner skips existing outputs
    rm -rf "$SESSION/converted/predictions"
    rsync -aR deployment/replay_runner.py deployment/moment_engine.py deployment/moment_model.py \
        "$SESSION"/converted/*.npz "$JETSON:$REMOTE/"
    ssh "$JETSON" "cd $REMOTE && . ~/$VENV/bin/activate && for r in ${RUNS[*]}; do echo \$(basename \$r):; \
        python deployment/replay_runner.py \$r --data $SESSION/converted --subjects $STEMS --variants calibrated \
        --out jetson_\$(basename \$r) 2>&1 | tail -1; done"
    rsync -a "$JETSON:$REMOTE/$SESSION/converted/predictions/" "$SESSION/converted/predictions/"
    $PY deployment/exo_sd_replay.py collect "$SESSION"
fi

echo "== 6. analysis"
$PY deployment/analyze_d10.py analyze "$SESSION" $LAB
