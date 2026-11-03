# D08: Which joint-moment estimator should the exo run? Dataset, sensor and perturbation ablation

| Field | Value |
|---|---|
| ID | D08 |
| Date | 2026-11-03 (plan and hypotheses written before any result) |
| Dataset | Nature 2024 (14 / 4 / 4 participants) and Sci-Rob custom hip exo AB10–AB34 (GEMS AB01–AB09 left out): train 11, validation AB12 / AB15 / AB19 / AB22, test AB25–AB34 |
| Status | Offline stage done (2026-11-03): 33 new runs + 9 existing scored on both datasets; short list chosen; hardware stage (goals 2–3) next |
| Sources | Live_Update.docx "OCT 23 – 30" Future Work and "OCT 31 – NOV 6" goals 1 and 3; D03, D06; E40, E41; `HipExoTraining` (the Lab Model's training code and split) |
| Code | `ml/nature/estimator/jme_data.py` (both datasets in one 22-channel contract), `train_moment.py` (`--inputs hip_thigh_pelvis / bilateral`, `--prefix`, every IMU augmented), `finetune_moment.py`, `score_jme.py`; `deployment/analyze_d08.py`, `plot_d08.py` (results in `deployment/results/d08_*.csv`); Lab Model: `HipExoGPUCode/online_deployed/model/current_best_tcn_new.trt` under TensorRT 10.7 on the Jetson (`~/venvs/lab107/env.sh`), or its PyTorch weights `deployment/artifacts/lab_model/current_best_TCN.pt` anywhere (`lab_model_windows.py --weights`; same model, `check_lab_weights.py`) |
| Data versions | Nature `data/processed_nature/jme22` 5d2aedbd25d263e2 (from moment 099eabcbd8356846); Sci-Rob `data/processed_scirob/jme22` be3dcd9dd906e9d0 |

## Goal

Choose offline, by RMSE, a short list of joint-moment estimators (JMEs) for this lab's exo. Record walking on the lab exo
(goal 2), replay it through the short list at the real-time rate, and pick the one whose torque is higher than the Lab
Model's (the dev/lucien TCN, which undershoots) (goal 3). We assume the offline RMSE ranking carries over to the lab exo,
which has no recorded data yet. Every model is scored on both datasets (cross-dataset RMSE).

## Hypotheses (before results)

- **H1, dataset.** On Sci-Rob, models trained on Sci-Rob beat models trained on Nature, and on Nature it is the other
  way round. Nature pre-training plus Sci-Rob fine-tuning holds both: lowest Sci-Rob RMSE among models still within
  10% of the best Nature RMSE.
- **H2, pelvis.** Adding the pelvis IMU (the Science Robotics model's sensors) lowers Sci-Rob RMSE, most on stairs and
  ramps. On Nature-trained models trained with Nature's virtual pelvis, the pelvis gains less across datasets.
- **H3, both legs.** The other leg's hip and thigh (it tells stance from swing) lowers RMSE on stairs and ramps more
  than on level walking.
- **H4, perturbation (Nature-trained only).** IMU-fit randomization lowers the cross-dataset RMSE on Sci-Rob for every
  sensor set. After fine-tuning on Sci-Rob, the gap between perturbed and unperturbed parents shrinks to within seed
  noise.
- **H5, torque level.** The Lab Model's gain (slope of estimate against inverse dynamics) on level walking is below 1:
  the offline signature of its undershoot. The selected models have a gain closer to 1.

## Method

**One input contract** (`jme_data.py`): Nature conventions (B1's). Per estimated leg, 22 channels:

| Block | Channels |
|---|---|
| Own leg | hip angle (deg), its causal derivative, thigh accel (m/s²) and gyro (deg/s) |
| Pelvis | pelvis accel and gyro |
| Other leg | hip angle, derivative, thigh accel and gyro |

- For the left leg the whole body is mirrored (accel z, gyro x and y of every IMU), so one unilateral model serves both
  legs.
- **Sci-Rob IMU calibration** is per person, on the slowest level-walking trial, into the average Nature frame:
  - Thighs: E41's calibration (gravity + sagittal axis from gyro against encoder velocity). The result is identical to
    D03's replay arrays.
  - Pelvis: gravity for "up". The mediolateral axis comes from the pelvis gyro direction that best reproduces the
    thigh's sagittal rate minus the hip encoder's rate. It is defined the same way on Nature's virtual pelvis.
  - Pelvis axis quality: r 0.44–0.86 for all 25 Sci-Rob participants (no fallback); 0.14–0.77 on Nature.
- **Target:** total hip moment 50 ms behind the window's end (N·m/kg, flexion-positive). The study estimators are
  shifted the same way, so each is scored at its own time.

**Sensor sets** (`train_moment.py --inputs`):

| Name | Channels | Sensors |
|---|---|---|
| `hip_thigh` | 8 | own hip encoder + thigh IMU (B0 / B1) |
| `hip_thigh_pelvis` | 14 | + pelvis IMU (the Science Robotics model's sensors, "original, untouched") |
| `bilateral` | 16 | both legs' hip + thigh, no pelvis |

**Models** (MomentTCN, Nature paper hyperparameters; 3 seeds each):

| Family | Training data | Perturbation | Sensor sets | Runs |
|---|---|---|---|---|
| Nature | Nature 14 train, paper's 19 tasks; early stop on Nature val | none / IMU fit randomization (≤ 15°, lever arm ±0.10 / ±0.05 m, every IMU independently) | all three (`hip_thigh` = B0 / B1, already trained) | 12 new + 6 existing |
| Sci-Rob | Sci-Rob 11 train, every mode with inverse dynamics; early stop on Sci-Rob val | none (no frame transformation to cover) | all three | 9 |
| Fine-tuned | Nature parent → Sci-Rob 11 train (D06's chosen arm: all weights, lr 1e-5, half of each batch Nature rehearsal, accelerometer gain ±10%, encoder zero ±15°); early stop on Sci-Rob val | perturbed parent + perturbation; and `hip_thigh` from B0 without any perturbation (H4) | all three + B0 | 12 |
| Lab Model | dev/lucien TCN, as deployed (14 features: hip + thigh + pelvis, unmirrored, 186 samples; trained by the lab on AB01–AB24 except AB05) | — | — | fixed |
| References | Sci Robotics Estimator (`trq_est`), Nature Estimator (`*_torque_estimated`) | — | — | recorded |

**Metrics** (pooled over windows, per participant and per mode/task, mean ± SD over seeds):

- Hip RMSE (N·m/kg), the primary metric.
- R².
- Gain: least-squares slope of estimate on inverse dynamics. Below 1 means undershoot.
- Per-stride peak flexion and extension ratio on level walking (estimate / inverse dynamics).

**Selection rule (fixed now):**

1. Rank every model by **Sci-Rob validation RMSE on level walking (LG)**, mean over seeds. That matches the planned lab
   recording: linear, cyclic walking.
2. The short list is the best model of each family plus any model within 10% of the overall best.
3. Only the short list, the Lab Model and the two references are scored on the **test sets, once**:
   - Sci-Rob AB25–AB34 (all modes and LG);
   - Nature test BT07 / BT15 / BT19 / BT22 (all 26 tasks and normal walking).
4. Cross-dataset RMSE is reported for every model in both directions.
5. The Lab Model is scored on Sci-Rob test only. It was trained on the validation people, so it is not ranked on
   validation. On Nature it gets an approximate score through the Sci-Rob cohort's average mounting rotation, flagged as
   approximate.

**Hardware stage (goals 2–3, after the offline choice):**

1. Record linear cyclic walking on the lab exo: first a collection with nobody wearing it, then worn and unpowered.
   Log raw CAN at the live rate with the lab runtime's own logger (`online_deployed/data_logger.py`, `data_log` in its
   config). Every 100 Hz tick it writes the 22 raw readings (`hw_*`) and their remap into the Sci-Rob dataset's frames
   and units (`enc_angle_left`, `thigh_accel_x_left`, …: `can_rx._remap_buffer`). So the recording enters D08's Sci-Rob
   conversion unchanged:
   - per-person calibration on a steady walking bout;
   - 2× upsampling to the 200 Hz all models were trained at, as `main.py` does for the Lab Model.
2. Replay the recording on the Jetson at 100 Hz through the short list (TensorRT engines) and the Lab Model (TensorRT
   10.7).
3. Torque command = assistance × estimate, as the Jetson will send it.
4. Compare per-stride peak flexion and extension torque and positive work against the Lab Model.
5. **Pick the lowest-RMSE short-listed model whose torque exceeds the Lab Model's.**
6. Goal 4 rides on the same replay: the awareness layer should hold gain 1.0 (ID-safe) on cyclic walking.

**Compute** (docs/CLAUDE.md):

- 1 core per job; one smoke cell checked with `jobstats` before the array.
- The model is about 9% of an A100, so runs go in sequence on `gpu_test` MIG slices (D06: 4–13 min per run).

## Caveats known before results

- AB25–AB34 were scored in D03 and D06 (B1 and `ft_full_all` only), and D06 chose its cell partly on AB25 / AB29.
  This is their third look. No D08 choice uses them.
- Sci-Rob training holds no transitions (TR exists only in phase 4 = test) and no standing.
- Nature's IMUs are virtual (from motion capture); Sci-Rob's are real. The pelvis gap may be larger than the thigh's.
- The Lab Model engine runs in fp16 (its build); ours are fp32. Its Sci-Rob test predictions come from the engine; its
  Nature predictions from the PyTorch weights (fp32), which match the engine to fp16 rounding (see Run log).
- "RMSE carries to the lab exo" is an assumption; the hardware stage checks torque level, not accuracy.

## Run log

**2026-11-03, Lab Model moved off the Jetson.** The engine (`current_best_tcn_new.trt`) is compiled for the Orin
(sm87, TensorRT 10.7), so it cannot run on the cluster's A100s or the Mac. Its source weights are
`current_best_TCN.pt` (holylabs `ppalanivelurajmohan/results/model`; the file `export_onnx.py` exports, hyperparameters
14 inputs, channels [186, 50, 50, 50, 50], kernel 4). Checked against the engine's own predictions
(`deployment/check_lab_weights.py`, 24 random Sci-Rob test trials, 27,172 windows):

| | Value |
|---|---|
| \|PyTorch − engine\| median / p99 / max (N·m/kg) | 2.3e-4 / 2.0e-3 / 2.1e-2 |
| Correlation | 0.999999 |
| R² against inverse dynamics, engine / PyTorch | 0.7924 / 0.7923 |

The difference is the engine's fp16 rounding, so the weights are the deployed model. Weights and the deployed config
are copied to `deployment/artifacts/lab_model/`. The Lab Model's Sci-Rob test predictions (833 trials, 705,765 windows,
12.3 min on the Jetson, engine) were already complete; its Nature cross-dataset run on the Jetson was too slow (200 k of
560 k windows in 24 min) and was abandoned for the PyTorch weights on a cluster GPU.

**Cluster pipeline** (code and data pushed 2026-11-03; each step starts when the previous ends):

1. `d08_jme.sbatch` cells 0–26 (Nature / Sci-Rob from scratch, fine-tunes of B1 / B0): 24 of 27 done, none failed, at
   hand-off; then cells 27–32 (fine-tunes of the new Nature parents, array 57460202).
2. `d08_score.sbatch` (57461819, `afterany` on the training arrays): every run on both datasets (`d08_<dataset>.npz`).
3. `d08_finish.sbatch` (57488344, `afterok` on 2): the Lab Model on the Nature test streams (PyTorch, GPU), then
   `analyze_d08.py` (selection rule, test scoring once, `deployment/results/d08_metrics.csv`, `d08_selection.csv`) and
   `plot_d08.py` (`deployment/docs/figures/D08_*`). A failed Lab Model or plot step is logged (`D08 LAB NATURE FAILED`,
   `D08 PLOTS FAILED`) and does not stop the tables; success ends the log with `D08 FINISH OK`.

Cluster set-up for step 3: `data/processed_{nature,scirob}/jme22` link to `~/hipexo_data/jme22_*`; the Lab Model's
`models.py`, `offline_validation/dataset.py` and `fixed_scaler.pkl` are in `~/HipExoGPUCode`; `pyyaml` added to the venv.

What each hypothesis reads: H1 the three families on both datasets; H2 `hip_thigh_pelvis` vs `hip_thigh`; H3
`bilateral` on stairs and ramps vs LG; H4 perturbed vs unperturbed parents and their fine-tunes (B1 vs B0 for
`hip_thigh`); H5 the Lab Model's LG gain against the short list.

## Result

**Pipeline outcome.** Every cell finished (`D08 OK` 0–32, `D08 SCORE OK`, `D08 FINISH OK`). Rerunning
`analyze_d08.py` on the Mac from the pulled runs reproduced the cluster's tables to 7e-15. The Lab Model's Nature run
took 0.3 min on a cluster GPU (Jetson: 24 min for 36%).

**Two scoring fixes made before reading any result:**

- **Nature Estimator sign.** `jme22/estimate.npy` keeps the Nature estimate as published, hip extension-positive. The
  first cluster tables scored it unflipped: correlation −0.90, gain −0.79, R² −3.25. `analyze_d08.py` now flips it
  with E40's `score_moment.DEPLOYED_SIGN` (−1 at the hip). After the flip: R² 0.79, gain 0.79. No model or Sci-Rob
  number changed.
- **Same windows.** The references cover only part of the windows: the Nature Estimator exists on 365 k of 558 k
  Nature test windows (Phase 3 only); the Lab Model and the Sci Robotics Estimator cover all 706 k Sci-Rob test
  windows. Comparisons against a reference therefore use `d08_same_windows.csv`: every model on exactly that
  reference's windows.

### Selection (Sci-Rob validation, level walking; rule fixed in advance)

![Validation ranking](figures/D08_val_ranking.png)

| Model | Family | Val LG RMSE (N·m/kg, mean ± SD, 3 seeds) | Val LG gain | Short list |
|---|---|---|---|---|
| `ft_nature_bilateral_aug` | fine-tuned | **0.135 ± 0.003** | 0.96 | best overall |
| `scirob_bilateral` | Sci-Rob | 0.140 ± 0.002 | 0.96 | best Sci-Rob, within 10% |
| `scirob_hip_thigh` | Sci-Rob | 0.142 ± 0.004 | 0.96 | within 10% |
| `scirob_hip_thigh_pelvis` | Sci-Rob | 0.143 ± 0.001 | 0.94 | within 10% |
| `ft_nature_hip_thigh_pelvis_aug` | fine-tuned | 0.149 ± 0.005 | 0.91 | no (10.4% over) |
| `ft_hip_thigh` (from B0) / `ft_hip_thigh_aug` (from B1) | fine-tuned | 0.149 / 0.152 | 0.94 | no |
| `nature_bilateral_aug` | Nature | 0.180 ± 0.002 | 0.80 | best Nature |
| B1 / B0 | Nature | 0.220 / 0.274 | 0.70 / 0.67 | no |

### Test, short list (scored once)

Sci-Rob AB25–AB34, 705,765 windows (277,106 LG); every row on the same windows:

| Model | All modes RMSE | All R² | LG RMSE | LG R² | LG gain | LG peak flexion / extension ratio |
|---|---|---|---|---|---|---|
| `scirob_bilateral` | **0.147 ± 0.003** | **0.866** | **0.154 ± 0.004** | **0.878** | 0.97 | 1.12 / 1.01 |
| `ft_nature_bilateral_aug` | 0.154 ± 0.002 | 0.852 | 0.162 ± 0.001 | 0.865 | 1.01 | 1.15 / 1.04 |
| `scirob_hip_thigh_pelvis` | 0.158 ± 0.003 | 0.845 | 0.162 ± 0.004 | 0.866 | 0.93 | 1.13 / 0.96 |
| `scirob_hip_thigh` | 0.164 ± 0.002 | 0.832 | 0.172 ± 0.003 | 0.847 | 0.97 | 1.18 / 0.99 |
| `nature_bilateral_aug` | 0.197 ± 0.002 | 0.759 | 0.191 ± 0.004 | 0.813 | 0.87 | 0.86 / 1.08 |
| Sci Robotics Estimator | 0.148 | 0.864 | 0.154 | 0.877 | 0.89 | 1.04 / 0.94 |
| **Lab Model** | 0.180 | 0.799 | 0.177 | 0.838 | **0.81** | **0.88 / 0.91** |

Nature test (BT07 / BT15 / BT19 / BT22), all 558,169 windows; then on the 365,313 windows where the Nature Estimator
exists:

| Model | All RMSE | All R² | Walk RMSE | On the Nature Estimator's windows: all / walk RMSE |
|---|---|---|---|---|
| `ft_nature_bilateral_aug` | **0.212 ± 0.001** | **0.725** | **0.158** | 0.204 / 0.157 |
| `nature_bilateral_aug` | 0.224 ± 0.004 | 0.693 | 0.185 | 0.199 / 0.147 |
| `scirob_bilateral` | 0.310 ± 0.004 | 0.411 | 0.292 | 0.302 / 0.256 |
| `scirob_hip_thigh_pelvis` | 0.346 ± 0.001 | 0.266 | 0.317 | 0.357 / 0.303 |
| `scirob_hip_thigh` | 0.384 ± 0.010 | 0.097 | 0.368 | 0.383 / 0.333 |
| Nature Estimator | — | — | — | 0.184 / 0.167 |
| Lab Model (approximate mounting) | 0.396 | 0.040 | 0.365 | — |

![Cross-dataset RMSE, test](figures/D08_cross_dataset.png)

The Nature Estimator line in this figure is its walking RMSE on its own windows (0.167), not on all of them.

![Sci-Rob test RMSE per mode](figures/D08_scirob_modes.png)

![Torque level on Sci-Rob test level walking](figures/D08_gain.png)

### Hypotheses (judged on validation, every model; mean over 3 seeds, seed SD ≤ 0.005 unless noted)

Sci-Rob validation RMSE per mode (N·m/kg):

| Model | All | LG | RA | RD | SA | SD |
|---|---|---|---|---|---|---|
| `scirob_hip_thigh` | 0.146 | 0.142 | 0.150 | 0.155 | 0.148 | 0.131 |
| `scirob_hip_thigh_pelvis` | 0.153 | 0.143 | 0.174 | 0.138 | 0.166 | 0.126 |
| `scirob_bilateral` | 0.145 | 0.140 | 0.157 | 0.146 | 0.145 | 0.128 |
| `ft_hip_thigh_aug` | 0.154 | 0.152 | 0.155 | 0.174 | 0.140 | 0.133 |
| `ft_nature_hip_thigh_pelvis_aug` | 0.156 | 0.149 | 0.164 | 0.167 | 0.160 | 0.137 |
| `ft_nature_bilateral_aug` | 0.147 | 0.135 | 0.157 | 0.164 | 0.147 | 0.128 |
| B0 / B1 | 0.292 / 0.245 | 0.274 / 0.220 | 0.315 / 0.269 | 0.297 / 0.254 | 0.289 / 0.236 | 0.291 / 0.254 |
| `nature_hip_thigh_pelvis` / `_aug` | 0.273 / 0.238 | 0.263 / 0.218 | 0.279 / 0.245 | 0.285 / 0.260 | 0.282 / 0.234 | 0.271 / 0.255 |
| `nature_bilateral` / `_aug` | 0.273 / 0.210 | 0.247 / 0.180 | 0.319 / 0.229 | 0.246 / 0.222 | 0.288 / 0.232 | 0.243 / 0.204 |

- **H1, dataset: supported.**
  - On Sci-Rob validation, Sci-Rob-trained models (0.145–0.153) beat Nature-trained ones (0.210–0.292).
  - On Nature validation it is the other way round: Nature-trained 0.214–0.236, Sci-Rob-trained 0.344–0.436.
  - Fine-tuning holds both. `ft_nature_bilateral_aug` has the lowest Sci-Rob validation LG RMSE (0.135), and its
    Nature validation RMSE (0.233) is within 10% of the best (0.213, `ft_nature_hip_thigh_pelvis_aug`).
  - Over all Sci-Rob modes it ties `scirob_bilateral` (0.147 vs 0.145).
- **H2, pelvis: not supported.**
  - Sci-Rob-trained: the pelvis leaves LG unchanged (0.142 → 0.143) and worsens ascent (RA 0.150 → 0.174, SA
    0.148 → 0.166). It helps descent (RD 0.155 → 0.138, SD 0.131 → 0.126).
  - Fine-tuned: no gain (0.154 → 0.156).
  - Nature-trained, across datasets: a small gain (B1 0.245 → 0.238; unperturbed 0.292 → 0.273).
  - On Nature validation itself the pelvis helps slightly (0.222 → 0.214).
- **H3, both legs: direction supported, location not.**
  - The other leg lowers RMSE, but the gain sits on level walking rather than stairs and ramps.
  - Fine-tuned: LG 0.152 → 0.135 (the largest single effect in the ablation); SA 0.140 → 0.147 (worse); RD
    0.174 → 0.164.
  - Sci-Rob-trained: LG 0.142 → 0.140, RD 0.155 → 0.146, RA 0.150 → 0.157.
  - Nature-trained, across datasets: the largest gain, 0.245 → 0.210 (perturbed parents).
- **H4, perturbation: supported (second part tested on `hip_thigh` only).**
  - IMU-fit randomization lowers the cross-dataset Sci-Rob RMSE for every sensor set:
    - `hip_thigh` 0.292 → 0.245;
    - `hip_thigh_pelvis` 0.273 → 0.238;
    - `bilateral` 0.273 → 0.210.
  - After fine-tuning, the gap between perturbed and unperturbed parents vanishes: 0.154 (from B1) vs 0.154 (from
    B0) over all modes, and LG 0.152 vs 0.149. Both are within seed SD.
- **H5, torque level: supported.**
  - The Lab Model's level-walking gain on Sci-Rob test is 0.81: it undershoots inverse dynamics by about 19%. Its
    per-stride flexion and extension peaks reach 0.88 and 0.91 of inverse dynamics.
  - Every Sci-Rob-trained or fine-tuned short-listed model has gain 0.93–1.01 and flexion peaks 1.12–1.18.
  - The Sci Robotics Estimator has gain 0.89 and peaks 1.04 / 0.94.
  - The Nature-trained `nature_bilateral_aug` also undershoots (0.87, flexion peak 0.86).

### Why our hip + thigh + pelvis model beats the Lab Model (noted after results; not tested)

`scirob_hip_thigh_pelvis` and the Lab Model read the same sensors, but they are not the same model. On Sci-Rob test,
ours scores 0.158 on all modes and 0.162 on level walking, against the Lab Model's 0.180 and 0.177. The two differ in:

| | `scirob_hip_thigh_pelvis` (ours) | Lab Model |
|---|---|---|
| What it estimates | Hip moment **50 ms in the past** (`HIP_DELAY` = 10 samples, the Nature paper's design): it sees 10 samples after its target | The moment **now**, at the window's last sample |
| Training people | 11 Sci-Rob custom-exo people (AB10–AB34 train split) | AB01–AB24 except AB05: includes the 9 GEMS people (a different exo), and D08's validation people |
| IMU handling | Per-person calibration into one common frame; left leg mirrored (one model, both legs) | Raw sensor frames, fixed scaler; left leg unmirrored |
| Network | MomentTCN, kernel 5, 249-sample (1.25 s) window, weight norm | TCN [186, 50, 50, 50, 50], kernel 4, 186-sample window |
| Precision | fp32 | fp16 engine (ruled out: it matches its fp32 weights to 2e-4 N·m/kg) |

Which difference matters most was not isolated. In order of likely size:

1. **The 50 ms delay is a head start for our models.** Every model is scored at its own time, which is fair for an
   estimate. But the Lab Model must estimate the present with no lookahead, and in deployment our torque is 50 ms late
   unless the controller compensates. This also holds for "matches the Sci Robotics Estimator": that estimator is
   scored at the present too.
2. **GEMS people in its training data.** They come from a different exo. This may also explain its low gain (0.81),
   if GEMS moments or sensor scaling differ.
3. **Per-person IMU calibration** removes strap-mounting differences that the Lab Model must absorb.
4. **Network and window:** probably minor.

**Consequence.** The accuracy margin over the Lab Model (0.162 vs 0.177 on level walking) is not a like-for-like
real-time comparison. The torque-level finding (gain about 1 vs 0.81) is less likely to depend on the delay, but it
is not proven independent of it either. A test that settles both: retrain `scirob_hip_thigh_pelvis` and
`scirob_bilateral` with zero delay (6 cells, validation only). The user decided not to run it now (2026-11-03).

## Conclusion

- **Training data dominates everything else.**
  - Matching the target device's data is worth about 0.07–0.13 N·m/kg of Sci-Rob RMSE. That is several times any
    sensor or perturbation effect.
  - The best Nature-only model (0.180 on validation LG) does not reach the worst Sci-Rob-trained one (0.143).
- **On Sci-Rob test, `scirob_bilateral` matches the Sci Robotics Estimator:**
  - all modes 0.147 vs 0.148 (R² 0.866 vs 0.864); level walking 0.154 vs 0.154;
  - it uses only the two hip encoders and two thigh IMUs, no pelvis IMU;
  - its gain is higher (0.97 vs 0.89).
- **The validation winner, `ft_nature_bilateral_aug`, slipped on test.**
  - On level walking it dropped from first on validation (0.135) to 0.162 on test, behind `scirob_bilateral` (0.154).
  - It stays the only model good on both datasets: Nature test 0.212, against 0.310 for `scirob_bilateral`.
  - The selection rule's ranking held only within seed noise. The validation gap was 0.005 N·m/kg, against a seed SD
    of 0.003.
- **The Lab Model's undershoot is visible offline.**
  - Gain 0.81 and peaks around 0.9 on held-out Sci-Rob people, while every short-listed Sci-Rob-trained or fine-tuned
    model sits at 0.93–1.01.
  - So a replacement should raise the delivered torque at equal assistance without retuning.
  - Its RMSE (0.177 on LG) is also above every short-listed device-data model (0.154–0.172).
- **The pelvis IMU is not worth adding.** It does not improve Sci-Rob or fine-tuned models, and it hurts ascent. Both
  legs is the sensor set to carry forward.
- **IMU-fit randomization matters only without target-device data.** It helps Nature-only models transfer across
  datasets (0.03–0.06 N·m/kg). After fine-tuning, the difference disappears.

**Short list for the hardware stage:** `scirob_bilateral` (lowest Sci-Rob test RMSE) and `ft_nature_bilateral_aug`
(best on both datasets, gain 1.01). Both use both legs' hip and thigh: 16 channels, no pelvis.

## Next steps

1. **Build TensorRT engines** for `scirob_bilateral` and `ft_nature_bilateral_aug` (`send_moment.sh`). Check that the
   runtime supports the 16-channel both-legs input: B1's path is 8-channel, one leg.
2. **Record linear cyclic walking on the lab exo** (goal 2): first with nobody wearing it, then worn and unpowered,
   with `data_logger.py`. Convert it through D08's Sci-Rob path (per-person calibration, 2× upsampling).
3. **Replay it on the Jetson at 100 Hz** through both engines and the Lab Model. Compare per-stride peak flexion and
   extension torque and positive work, and pick the lowest-RMSE model whose torque exceeds the Lab Model's (goal 3).
4. **Awareness layer on the same replay** (goal 4): it should hold ID-safe gain 1.0 on cyclic walking.
5. **Fix `jme_data.py`'s Nature estimate sign at the source** on the next data rebuild. `analyze_d08.py` flips it for
   now.
6. **Account for the 50 ms estimation delay in the replay** (see "Why our hip + thigh + pelvis model beats the Lab Model"):
   our torque lags by 50 ms and the Lab Model's does not. Compare peak timing as well as peak level, or retrain zero-delay
   versions before choosing.
7. **AB25–AB34 are spent:** D08 was their third look (D03, D06, D08). Do not tune further on them; a new choice needs
   new people or the lab exo recording.
