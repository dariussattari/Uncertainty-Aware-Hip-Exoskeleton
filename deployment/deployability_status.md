# Deployability status (as of 2026-10-29)

Deployment experiments (D01–D07) are logged in [`docs/EXPERIMENTS.md`](docs/EXPERIMENTS.md), with a summary of where
things stand and the consolidated next steps.

**Where we are.** Both models run on the Jetson as the trained models: the JME (B1, a TensorRT engine; D02) and the
awareness layer (LSTM-VAE in PyTorch, TCN-VAE engine, no-LOF classifier; D07). Each has a one-command deploy with a
real-data check (`send_moment.sh`, `send_awareness.sh`). A JME fine-tuned on Sci-Rob exo data (D06; the Science Robotics study's custom exo, similar to the lab's, which has no recorded data yet; `ft_full_all_s2`:
R² 0.78 on 16 held-out Sci-Rob people vs B1's 0.68) is on the Jetson as a TensorRT engine beside B1's (real-data check passed, D06). **Nothing turns an estimate into exo torque yet:** the torque law,
the firmware mode that applies a Jetson command, the live CAN input pipeline and the two-loop runtime are all still to
be written (see "From estimate to torque" and the plan below).

Split: 14 train / 4 validation / 4 test participants. The test participants are held out from every fit.

| Component | Fitted on | Saved? |
|---|---|---|
| LSTM-VAE (novelty encoder, 3 s raw, β 1; E31) | 14 train, 3 seeds | Yes, checkpoints in `notebooks/nature/model_exploration/runs/vae/`. On the device: keep in PyTorch (3.4 ms; TensorRT is 4× slower, D05) |
| TCN-VAE (regime latent, ID + OOD-safe, 3 s + spectral, β 128; E33) | 14 train, 3 seeds | Yes, checkpoints in `notebooks/nature/model_exploration/runs_train_class/`. On the device: TensorRT engines of all three seeds, true fp32 (`--noTF32`), built and checked on the Jetson (2.0 ms vs PyTorch 10.3 ms; D07) |
| Mahalanobis / posterior variance on the LSTM-VAE latent (LOF dropped, E42) | 15,000-window sample of train | Yes, `deployment/artifacts/awareness_s{0,1,2}.npz` (`deployment/export_awareness.py`), as plain arrays |
| Boosted-tree regime classifier (HistGradientBoosting, 41 features without LOF; E34, E39, E42) | 14 train (E39). E34's original fit used the 4 validation participants | Yes, the 14-train fit without LOF, in the same `awareness_s*.npz` as tree arrays; reproduces notebook 14's test scores exactly |
| *u* cutoffs (0.17 / 0.86; E35, E39, E42) | 4 validation | Yes, in the same `awareness_s*.npz` (per seed: 0.15 / 0.86, 0.195 / 0.86, 0.155 / 0.86) |
| Joint-moment estimator, OOD-safe controller: **B1** (hip encoder + thigh IMU, trained across IMU rotation and lever-arm perturbations; E41) | 14 train, 3 seeds | Yes, checkpoints in `ml/nature/estimator/runs/hip_thigh_aug_s{0,1,2}/` (Model A reference: `paper_s*`, E40). `hip_thigh_aug_s2` is on the Jetson as a TensorRT engine, checked on real validation windows (D02). Cross-device: R² 0.70 on this lab's exo data vs the Sci Robotics Estimator's 0.84 (D03) |
| Per-person IMU orientation calibration (gravity while standing + sagittal axis from gyro against hip encoder velocity; E41 design) | No fit; computed per wearer | Simulated only (E41 moved-fit test); no implementation for the device yet |
| Hip-angle forecaster (reliability signal) | Not trained on Nature | No |

E39 also fitted the classifier on train + val (18 people), but only as a comparison. The recommended fit is train only
with the *u* cutoffs set on validation.

## The Jetson

| | |
|---|---|
| Board | Jetson Orin Nano Developer Kit Super, JetPack 6.2.1 (L4T R36.4.7), Ubuntu 22.04, 7.4 GB RAM, 58 GB SD card |
| Access | USB-C to the Mac: the Jetson is `192.168.55.1`. `ssh jetson` (alias in `~/.ssh/config`, user `uncertainty_aware`, key login); VS Code: Remote-SSH → `jetson` |
| Python | venv `~/venvs/hipexo` (Python 3.10, `--system-site-packages` so the system TensorRT imports). Activate: `. ~/venvs/hipexo/bin/activate` |
| GPU stack | CUDA 12.6, cuDNN 9.3, TensorRT 10.3 (system), torch 2.8.0 (NVIDIA's Jetson build, `pypi.jetson-ai-lab.io/jp6/cu126`), pycuda 2024.1 (built on the board) |
| Pinned packages | The lab's `new_env` versions: numpy 1.26.4, scipy 1.14.0, pandas 2.2.2, scikit-learn 1.5.1, python-can 4.4.2, pyyaml 6.0.1, matplotlib 3.9.1; plus onnx 1.17.0 |
| Lab code | `~/HipExoGPUCode`, branch `uncertainty-aware-hip-exo` (the lab's `dev/lucien` plus your commits) (git clone of a bundle, origin set to GitHub). Its modules import; its `online_deployed/model/current_best_tcn_new.trt` is built for TensorRT 10.7.0.23 on an Orin (`sm87`, fp16), not the system 10.3. It **runs** under TensorRT 10.7 installed beside 10.3 (`~/trt10.7`, `. ~/venvs/lab107/env.sh`; 0.40 ms per call; D08). The system venv is untouched |
| This repo | `~/hip-exo` (filled by `bundle.sh` or `send_moment.sh`; code only so far) |
| No internet | Wheels are downloaded on the Mac (`pip download --platform manylinux2014_aarch64 --python-version 3.10 ...`) and installed with `pip install --no-index --find-links ~/wheels`; the cached wheels are in `~/wheels` |
| Clock | Not synced (no internet): it reads 1969 after every boot. Set it until it has internet: `ssh -t jetson "sudo date -s '$(date -u +%Y-%m-%dT%H:%M:%SZ)'"` |
| CAN | `can0` is up at 1 Mbit/s but with **sample point 0.740**; the lab's STM32 needs **0.857** (`online_deployed/README.md`), or the Jetson corrupts frames when it transmits. Fix before the real bus: `sudo ip link set can0 down && sudo ip link set can0 up type can bitrate 1000000 sample-point 0.857 berr-reporting on` |
| Shutdown rule | `/etc/sudoers.d/uncertainty-aware-shutdown` lets `uncertainty_aware` run only `/usr/sbin/shutdown` without a password (used by `overnight.sh`). Remove with `sudo rm` on that file. After a shutdown, replug the barrel jack to boot |

Nothing here installs services or touches CAN.

**Editing the exo code.** `~/HipExoGPUCode` on the Jetson and `../HipExoGPUCode` on the Mac are both on branch
`uncertainty-aware-hip-exo` (the lab's `dev/lucien` plus your commits), linked by git over SSH: the Mac repo has a
`jetson` remote, and the Jetson repo accepts pushes into its checkout (`receive.denyCurrentBranch updateInstead`). Edit
on the Jetson (VS Code Remote-SSH → `jetson`, open `~/HipExoGPUCode`), then from the Mac:

```bash
deployment/sync_exo_code.sh "What I changed"
```

It commits the Jetson's changes there (as you, dated by the Mac's clock; files over 20 MB are refused), fast-forwards the
Mac's branch, or pushes the Mac's commits to the Jetson if the Mac is ahead, and stops if the two have diverged. It never
pushes to GitHub (the lab's `Harvard-Slade-Lab/HipExoGPUCode`): `git -C ../HipExoGPUCode push origin uncertainty-aware-hip-exo`
when you choose to.

## Sending the joint-moment estimator

B1's best seed on validation is `hip_thigh_aug_s2` (hip R² 0.807, RMSE 0.190 N m/kg; seeds 0 and 1: 0.805, 0.806). One
command from the Mac sends that run's `best.pt` + `config.json` and the code that loads it, then builds and checks the
engine on the Jetson:

```bash
deployment/send_moment.sh                                   # hip_thigh_aug_s2; or: deployment/send_moment.sh <run_dir> [--fp16]
```

On the Jetson, `deployment/moment_engine.py` folds the input standardization into the network (raw units in, N m/kg
out), exports ONNX (static batch 2: left, right leg), builds the engine with `trtexec`, and fails unless it matches
PyTorch on the GPU (fp32: 5e-3 N m/kg, fp16: 3e-2). It writes `moment.onnx`, `moment.engine` and `moment.json` (the
input contract: channel order, units, 249 samples at 200 Hz, left-leg mirroring, 50 ms output delay) into the run
folder. Tested with a randomly initialized stand-in (not a trained model): fp32 engine error 1e-7 N m/kg, 1.85 ms per
two-leg call (p99 2.1 ms) against 5.9 ms for PyTorch. fp32 is the default; on real streams fp16 is 7% faster at equal
accuracy (D04), so either works.

`send_moment.sh` then runs the **real-data check**: `export_check_windows.py` samples 2048 validation windows (all 26
tasks; test participants untouched) with the training run's saved predictions, and `check_moment_real.py` runs the engine
on them on the Jetson, failing unless it matches PyTorch fp32 there and reproduces the run's R². Sent and checked
2026-10-27 for `hip_thigh_aug_s2` (`check_real.json` on the Jetson):

| On 2048 validation windows | Value |
|---|---|
| engine vs PyTorch fp32 on the Jetson, max abs | 7.6e-5 N m/kg |
| engine vs the cluster's saved predictions (bf16), RMS / max | 0.0013 / 0.0078 N m/kg |
| hip R², engine / cluster | 0.7530 / 0.7529 (all 26 tasks; 0.807 is the paper-task subset the run summary reports) |
| Phase 3 windows (738), hip R²: engine / the Nature Estimator | 0.725 / 0.671 |

The live inputs still have to be produced in the Nature conventions the engine expects: hip angle (deg) and its causal
derivative (`features.get_causal_velocity`, deg/s), thigh IMU accel (m/s²) and gyro (deg/s) rotated into the Nature thigh
frame (step 7's calibration), left leg mirrored. The lab's `online_deployed` pipeline uses a different model and input
layout (14 features, 186 samples), so wiring B1 into its CAN loop is a separate change to that repo.

**The retrained JME** (D06: `ft_full_all_s2`) deploys with the same command: `deployment/send_moment.sh
ml/nature/estimator/runs/ft_full_all_s2`. Fine-tuned runs (`finetune_moment.py`) save the same `best.pt` and `preds_val.npz`, and
`export_check_windows.py` reads their channels from the checkpoint (checked 2026-10-29 with a fine-tune-style copy of
`hip_thigh_aug_s2`, D07).

## Sending the awareness layer

```bash
deployment/send_awareness.sh                # bundle + rsync, TCN-VAE engines for seeds 0-2, real-data check on the Jetson
```

It runs `bundle.sh` and the rsync below, builds each seed's TCN-VAE engine on the Jetson (`encoder_engine.py`: ONNX with
the standardization folded in, true-fp32 engine via `trtexec --noTF32`, checked against PyTorch: 2e-6), then sends 1,024
real validation windows with the Mac's fp32 reference (`export_awareness_check.py`) and runs the whole layer on them
(`check_awareness_real.py`). Done 2026-10-29 (D07): all three seeds give the reference's regime on 100% of windows. On
the device, per window:

```python
import awareness_runtime as ar
runtime = ar.load_runtime(Path('~/hip-exo').expanduser(), seed = 0)   # once: LSTM-VAE (PyTorch), TCN-VAE engine, bundle
decision = runtime.step(signals, features, end_sample)    # (1, 16, 600) and (1, 7) raw units, sample index at 200 Hz
decision.regime, decision.u                               # ID-safe (JME at 1.0) / OOD-safe (JME ramped down) / OOD-dangerous (off)
```

12.7 ms per window for seed 0 (p99 13.6), 17.6 and 14.9 ms for seeds 1 and 2 (more trees). Inputs follow
`encoder_model.py`'s contract: the 16 Nature signals over the last 600 samples (left leg first, not mirrored) and the 7
rhythm features of the window.

## What goes on the Jetson

`deployment/bundle.sh` copies the runtime files into `deployment/bundle/` (gitignored, about 25 MB) with their repo paths
kept, so the `ml/` imports work unchanged, and writes `VERSION` (git SHA) and `SHA256SUMS`. It stops and lists any
checkpoint missing locally. Edit its file list and this table together. No `--delete`: `~/hip-exo` also holds what was
built or recorded on the Jetson (engines, `data/replay/` with the D03 replays and D05 encoder engines, `logs/` from the
D04 soak), and the rsync only adds or overwrites bundle files. Last sent 2026-10-29 (`VERSION` 0349433, the no-LOF
awareness bundles; all three pass `test_awareness.py` on the device).

```bash
deployment/bundle.sh
rsync -a deployment/bundle/ jetson:~/hip-exo/
ssh jetson 'cd ~/hip-exo && sha256sum -c --quiet SHA256SUMS'
```

| In the bundle | Role | Source |
|---|---|---|
| `ml/common/models/moment_tcn.py` + `hip_thigh_aug_s{0,1,2}/best.pt` | B1 joint-moment estimator, 8 channels per leg | E41 |
| `deployment/moment_engine.py` | Builds and checks B1's TensorRT engine on the Jetson (see above) | |
| `ml/common/models/seq_vae.py` + `lstm_vae_raw_3s_b1_fixed_s{0,1,2}/best.pt` | Novelty encoder, 16 channels, 3 s | E31 |
| `seq_vae.py` + `tcn_vae_raw_3s_spectral_b128_fixed_s{0,1,2}/best.pt` | Regime latent, 23 channels (16 raw + spectral), 3 s | E33 |
| `ml/common/features.py` | Causal spectral features for the TCN-VAE input | E21 |
| `ml/common/signals.py`, `ml/nature/estimator/imu_fit.py` | IMU frame solver and rotation / lever-arm model, for per-wearer calibration | E41 |
| `deployment/awareness.py` + `deployment/artifacts/awareness_s{0,1,2}.npz` | Novelty scores (Mahalanobis, posterior variance), boosted-tree regime classifier, 0.5 s causal median, *u* and its cutoffs | E39, E42 |
| `deployment/test_awareness.py` | Data-free check, run on the device: `python deployment/test_awareness.py deployment/artifacts/awareness_s0.npz` | |
| `deployment/encoder_model.py` | Both encoders with their standardization folded in: raw units in, latent out (PyTorch) | D07 |
| `deployment/encoder_engine.py` | Builds and checks the TCN-VAE's TensorRT engine on the Jetson (`encoder.engine`, `encoder.json` in the run folder) | D07 |
| `deployment/awareness_runtime.py` | The whole awareness layer per window on the device: `load_runtime(repo, seed).step(signals, features, end_sample)` | D07 |
| `deployment/check_awareness_real.py`, `deployment/latency_budget.py` | Real-data check and timing of the layer on the Jetson (reads `artifacts/awareness_check.npz`, sent separately) | D04, D07 |

Each `best.pt` holds the weights, the input standardization (`mean`, `std`) and the training config, so no dataset
files go on the device. Device dependencies: `torch`, `numpy`, `scipy`, `pandas` (for `features.py`), TensorRT. The
awareness bundles need **no scikit-learn**.

**Awareness bundles.** `deployment/export_awareness.py` (on the Mac with scikit-learn 1.9.0, needs the local data) refits
the novelty scores, classifier and *u* cutoffs exactly as notebook 14 did for the 14-person training fit without LOF
(E42), converts the boosted trees (183, 900 and 426 trees for seeds 0, 1, 2) to plain arrays, and saves
`deployment/artifacts/awareness_s{seed}.npz` (gitignored, 0.5–2.3 MB, no pickles) only if: the novelty scores match the
notebook's cache (1e-6), the numpy tree walk matches scikit-learn's probabilities (1e-12), and the result, run window by
window as on the device, reproduces the notebook's test results (`14_test_scores.csv`) to 1e-9. Without LOF, novelty
scoring is two small matrix products: 0.13 ms per window on the Jetson (p99 0.16), against 5.6 ms with LOF (D04). The
classifier takes 0.50 / 1.30 / 0.85 ms for seeds 0 / 1 / 2 (183 / 900 / 426 trees).

Why array form: scikit-learn 1.9.0 needs Python ≥ 3.11, and the Jetson's GPU PyTorch is built for 3.10. Refitting under
scikit-learn 1.7.2 (the newest for 3.10) gives a slightly different classifier, within seed noise of the validated one
(test macro F1 on *u* 0.874 ± 0.006 against 0.875 ± 0.006; dangerous recall 0.823 against 0.817; 0.006% of dangerous
windows to JME 1.0 against 0%), so the validated fit is kept and shipped as arrays. Per window on the device:

```python
import awareness as aw
bundle = aw.load_bundle(path)                          # once
smoother = aw.CausalMedian()                           # once per stream
novelty = aw.score_novelty(bundle.novelty, lstm_z, lstm_logvar)                # (1, 32) x 2 -> (1, 2)
x = aw.get_features(tcn_z, novelty, rhythm)                                     # (1, 32), (1, 2), (1, 7) -> (1, 41)
p = smoother.push(end_sample, aw.get_proba(bundle.trees, x)[0])                # (3,)
regime = aw.get_regime(aw.get_uncertainty(p), bundle.cutoffs)                  # JME 1.0 / JME ramped down / exo off
```

**Not in the bundle yet**, so the full uncertainty-aware controller cannot run on the device until they exist:

- the seven rhythm features computed live (the classifier's last 7 inputs; offline they come from `features.py` via the window table);
- the window-building code for live data: the training arrays come from `ml/nature/awareness/ae_data.py` and
  `ml/nature/estimator/moment_data.py`, which read the Nature Parquet caches. The device needs a streaming version
  that produces the same channels, order and units from a ring buffer;
- the torque ramp (step 5), per-wearer calibration (step 7) and switching logic (step 8);
- the two-loop runtime that schedules the JME and `AwarenessRuntime.step` (step 11);
- the torque law and the firmware mode that applies it (steps 13, 14).

## From estimate to torque (not written yet)

**The paper's control law** (Molinaro, Scherpereel et al., *Nature* 2024, Methods, "Real-time joint moment
estimation"). The Jetson only estimates; the main controller turns the estimate into torque every loop:

1. The network gives the **total** hip moment (N·m/kg), trained 50 ms behind its input window (B1 does the same).
2. Biological moment = total estimate − the actuator torque measured in the previous loop.
3. Scale to **20%** of the biological moment (15% at the knee), times body mass for N·m.
4. Delay to **100 ms** in total at the hip (50 ms of system delay plus 50 ms on purpose, for more positive exo work).
5. 2nd-order **10 Hz Butterworth** low-pass (about 25 ms more: 125 ms in total).
6. **Clamp** to the peak actuator torque (15 N·m on their AK80-9) and send it as an open-loop current command.

This project multiplies the result by the awareness gain: 1.0 on ID-safe, ramped down across the OOD-safe band
(`get_assistance`, step 5), 0 on OOD-dangerous.

**What exists** (checked 2026-10-29):

| Where | What it does now |
|---|---|
| Lab Jetson code (`HipExoGPUCode/online_deployed/main.py`) | Runs the Lab Model (14 features, 186 samples), low-pass filters its output and sends the raw estimate on CAN 0x615 / 0x616. No subtraction, scale, delay, body mass or clamp |
| STM32 firmware (`HipExoController`) | Stores 0x615 / 0x616 in `momentPredicted` (`can_rx_callback.c:56`), but **no mode reads it**. `torqueDesired` (joint N·m) comes from the gait-phase spline, step, continuous, static or swing modes; `motor_current_control` turns it into current, `τ/(k_t·G)` plus a correction loop on the load-cell torque. Safety cut-offs exist: zero current when the measured torque leaves its limits or a motor overheats, and nothing applied unless the control mode is on. Its torque smoothing is computed but not applied (`main.c:504`, commented out) |
| This repo | `AwarenessRuntime.step` gives the regime and *u*; the gain against *u* (`get_assistance`) exists only in the notebook helpers, with a placeholder floor |

**What is missing:**

- **Jetson:** the torque law above times the awareness gain, sending joint torque in N·m on 0x615 / 0x616; our models in
  place of the Lab Model, fed by the live input pipeline (step 12); the two loops (step 11).
- **Firmware:** a mode that applies the Jetson's command (`torqueDesired = clamp(momentPredicted)`, current control);
  a timeout to zero if the Jetson goes quiet; and, for step 2 of the law, the load-cell torque sent to the Jetson.
  Today the Jetson receives only encoder speed and position plus the pelvis IMU (`servo_sending.c:205`); without that
  frame it can only subtract its own last command, an approximation.
- **Open values:** the lab exo's peak torque, and whether the paper's 20% and 100 ms carry over to this hardware.

The intended split is that the Jetson computes everything up to a torque in N·m and the firmware only applies, clamps and
times it out: every tunable stays in Python, and the firmware change stays small enough to review before flashing.

## Deployment plan

Order matters. Items 2–4 change the labels or the inputs, so the classifier and cutoffs are refitted once at the end of
them, then saved (item 6).

| # | Step | Status | Source |
|---|---|---|---|
| 1 | Fit the regime classifier on the training participants | **Done.** Train fit + *u* cutoffs on validation: macro F1 0.875 ± 0.006, 0% dangerous at JME 1.0, 2.7% of safe windows switched off, unseen dangerous tasks 41% switched off. Encoder features only mildly in-sample, so no cross-fitting | E39 |
| 2 | Build the OOD-safe fallback estimator on the project's sensors | **Done on Nature data; not yet good enough on the Sci-Rob exo.** B1 reaches Phase 3 hip R² 0.70 (E41) and beats the Nature Estimator (D02), but on Sci-Rob exo data it reaches 0.70 against the Sci Robotics Estimator's 0.84 (D03). See step 10. Also open: a random hip-encoder zero offset (up to about 15° between sessions, E40) in B1's training randomization | E40, E41, D02, D03 |
| 3 | Re-derive the OOD-safe / OOD-dangerous labels from B1's per-task error (E27 rule) | **Open, now unblocked.** The current labels follow the JME paper's full-sensor estimator (E18). Thigh-only sensing fails on foot-loaded unfamiliar tasks (stair ascent, squats, lunges, step-ups, ball toss), so squats and lunges may move to dangerous. Decide step-ups here too: unseen, they are switched off only 3% of the time (E39). A label change means retraining the TCN-VAE on the new ID + OOD-safe set and refitting the classifier | E27, E39, E41 |
| 4 | Test a classifier without LOF | **Done; LOF dropped.** Test macro F1 0.877 ± 0.007 (0.875 with LOF), 0% dangerous at JME 1.0, 2.4% of safe windows switched off (2.7%); more stair walking goes to the ramped JME (41% vs 29%). Unseen dangerous tasks 40% switched off (41%). The device skips the 20-nearest-neighbour search (most of novelty scoring's 5.6 ms, D04). Bundles re-exported | E38, E42, D04 |
| 5 | Fit the torque ramp to B1's measured error against p<sub>dangerous</sub> | **Open, now unblocked.** `JME_FLOOR` and the linear ramp are placeholders | E35 |
| 6 | Save a deployable bundle | **Done for the 14-person fit** (plain arrays, no scikit-learn on the device, D01). `deployment/export_awareness.py` saves the classifier, novelty fits and cutoffs per seed with seed, git SHA and data version, and checks they reproduce the test scores; `deployment/bundle.sh` adds B1 and the encoders. Still to decide: refit on all 22 with the cutoffs frozen. Re-exported without LOF (step 4); step 3 changes the fit, so rerun the export after it | E39, E42 |
| 7 | Per-wearer calibration at donning | **Open.** One short bout: about 5 s standing, then a few strides of normal walking. It gives the IMU orientation (E41) and the per-wearer alarm threshold, since false-alarm rates differ by about 2× between people (E25). The classifier's F1 spread across test wearers (0.85–0.87) did not shrink with more people (E39) | E25, E39, E41 |
| 8 | Switching logic | **Open.** Dwell time and hysteresis between regimes, the false-alarm target (a controller decision), and a per-movement view of the decisions | E25, E30, E34 |
| 9 | Validation gaps | **Partly closed.** Real exo data: B1 replayed on the Jetson over 20 Sci-Rob participants (the Science Robotics study's custom exo, similar to the lab's; D03). No data from the lab's exo exists yet. Still open: stair-descent leave-one-task-out holdout; genuinely non-cyclic OOD data; data recorded on this project's own exo | E12, E41, D03 |
| 10 | Close B1's cross-device gap | **Mostly done (D06):** B1 fine-tuned on AB10-AB14 (all weights, Nature rehearsal; chosen on dev) reaches R² 0.776 on the 16 final participants (B1 0.678, Sci Robotics Estimator 0.843), stair ascent at the Sci Robotics Estimator's level; Nature test 0.652 (Nature Estimator 0.596). Its engine is on the Jetson (1.2e-4 N·m/kg vs PyTorch on real windows, 1.25 ms per call). Open: stream it at 100 Hz on the device; standing and transitions stay weak. The alternative, the Lab Model, now runs as built under TensorRT 10.7 beside the system 10.3 (D08); its weights `current_best_TCN.pt` are confirmed the deployed model (D08: fp16-rounding agreement), so it can be rebuilt for 10.3 or run in PyTorch anywhere. D08 confirms its undershoot offline (Sci-Rob test level-walking gain 0.81, RMSE 0.177) and short-lists `scirob_bilateral` (equal to the Sci Robotics Estimator on Sci-Rob test: RMSE 0.147 vs 0.148) and `ft_nature_bilateral_aug` (best on both datasets) for the lab-exo replay | D03, D06, D07, D08 |
| 11 | Real-time runtime on the Jetson | **Open; design settled, awareness side built** (`awareness_runtime.py`, D07). Two loops: the JME every 10 ms tick (2.2–2.4 ms), awareness every 50 ms in its own thread (11.6–14.0 ms per window as deployed; run together for 60 s, 1 of 18,000 JME ticks started > 10 ms late; D04 update). `sudo jetson_clocks` untested (the GPU idles at 306–408 MHz of 918). No file writes in the control loop; hold the last command on a late tick; try `chrt` priority and an isolated core (needs sudo). Fix the CAN sample point first | D04, D05, D07 |
| 12 | Live input pipeline | **Open.** Streaming conversion of the exo's CAN data to B1's input contract (`moment.json`) and the awareness inputs, per-wearer calibration at donning (step 7), live rhythm features. `deployment/scirob_replay.py` is the offline version for Sci-Rob data | D02, D03 |
| 13 | Torque law on the Jetson | **Open.** The paper's law (biological moment = total estimate − exo torque; 20%; 100 ms; 10 Hz low-pass; clamp) times the awareness gain, sending joint torque in N·m on 0x615 / 0x616; with a check against the paper's numbers. Needs the lab exo's peak torque and a decision on the 20% / 100 ms | Nature 2024 Methods |
| 14 | Firmware mode for the Jetson command | **Open; firmware (`HipExoController`).** A mode that applies the Jetson's torque with a clamp and a timeout to zero, and a CAN frame carrying the load-cell torque to the Jetson. Drafted for the lab to review and flash, not flashed from here | |
| 15 | First powered test | **Open.** After 11–14: bench test with the exo off the body (command path, timeout, e-stop), then standing and walking at low gain, logging off the control path | D04 |
