# D11: Is the awareness layer robust to the lab exo's IMU fit, or does it need a B1-style perturbed retrain?

| Field | Value |
|---|---|
| ID | D11 |
| Date | 2026-11-17 |
| Dataset | Nature validation windows (`deployment/artifacts/awareness_check.npz`, the 1,024 labelled windows of D07: 199 ID-safe, 695 OOD-safe, 130 OOD-dangerous); lab-exo recordings already run through the awareness layer (`data/model_output/<stem>/<stem>_outputs.npz`, git-ignored); Nature training arrays (`data/processed_nature/ae/`, data version a1af7bf8ab64f99d) |
| Status | Done (offline, laptop, PyTorch fp32) |
| Sources | E41 / D08 (B1's IMU-fit randomization, `ml/nature/estimator/imu_fit.py`); E42 / D07 (deployed awareness bundles `awareness_s{0,1,2}.npz`); `data_processing/python/nature_frame.py` (the lab → Nature-frame calibration) |
| Code | `deployment/analyze_d11.py` (run: `python deployment/analyze_d11.py`, ~5 min) |
| Results | `deployment/results/d11_sensitivity.csv` (condition × seed), `deployment/results/d11_lab_regimes.csv` (recording × angle convention × seed); git b7f0736-dirty |
| Runs | LSTM-VAE (novelty) `notebooks/nature/model_exploration/runs/vae/lstm_vae_raw_3s_b1_fixed_s{0,1,2}`; TCN-VAE (regime latent) `notebooks/nature/model_exploration/runs_train_class/id_ood_safe/vae/tcn_vae_raw_3s_spectral_b128_fixed_s{0,1,2}` |

## Goal

Every JME on the short list trained with B1's thigh-IMU fit randomization. The awareness encoders did not: they have
only seen Nature-frame inputs from the 14 Nature training people. On the exo, the lab IMUs are rotated into the
average Nature thigh frame by a per-session calibration (`nature_frame.calibrate`), and the residual fit error is
unknown. The question is whether the LSTM-VAE and TCN-VAE need retraining with the same perturbations, or whether
the calibrated transform is enough.

## Hypotheses

Written after a scratch run of the same sensitivity grid on 2026-11-17, so not blind.

- **H1, fit error.** Within B1's range (rotation ≤ 15°, lever arm ±0.10 m along / ±0.05 m across), ≥ 95% of
  per-window regimes are unchanged, and no OOD-dangerous window is moved onto the JME at 1.0.
- **H2, upsampling.** The 100 → 200 Hz linear upsampling of the lab logs changes nothing (the encoders see gait
  content well below 50 Hz).
- **H3, angle offset.** A constant hip-angle offset is the sensitive input. Random per-window offsets are tolerated
  better than a constant one.
- **H4, lab gap.** Fit error alone does not explain the lab walks that leave ID-safe.

## Method

1. **Sensitivity grid.** Each condition perturbs all 1,024 windows (per window and per thigh, own generator, seed
   100 + awareness seed). Windows then go through the deployed layer: LSTM-VAE → Mahalanobis + posterior variance;
   TCN-VAE → 32-d latent; E42 trees → u → regime. Windows are scored **without** the 0.5 s causal median, since they
   are independent windows.
   - IMU fit: `imu_fit.sample_fits` / `perturb_imu`, exactly B1's model (rotation about a uniform random axis, angle
     uniform in [0, max]; lever arm uniform in its bounds; accel gains α × r + ω × (ω × r)).
   - Upsampling: every 2nd sample replaced by the mean of its neighbours (`nature_frame.upsample` on a 100 Hz log).
   - Hip angle: uniform ±5 / ±10° per window and leg, or one constant on both legs (−15, +15, +30°).
   - The 7 rhythm features stay at their unperturbed values. Six come from the hip angle's spectrum and stride
     autocorrelation; the seventh (step regularity) is a correlation of the two thighs' long-axis accel.
   - Metrics per seed, then mean ± SD over 3 seeds: regime unchanged; ID-safe windows pushed off the JME at 1.0;
     OOD-dangerous windows left on the JME at 1.0; OOD-dangerous switched off; median ID-safe Mahalanobis vs unperturbed.
   - Check in the script (`check_perturb`): the empty condition is the identity (axis remap round-trips), and a pure
     rotation leaves |gyro| unchanged.
2. **Lab recordings.** Regime shares from the smoothed, as-deployed outputs already written by
   `plot_model_output.py --models awareness` (angle as recorded and `--zero-angle`).
3. **Nature standing angle.** Median hip angle per training person over still rest windows (out of task,
   |hip velocity| < 5 deg/s). Rest includes sitting and poses, so this is only a loose bound on standing.

## Result

**Sensitivity on Nature validation windows** (mean ± SD over 3 seeds; `d11_sensitivity.csv`):

| Condition | Regime unchanged | ID-safe off JME 1.0 | Dangerous on JME 1.0 | Dangerous off | ID novelty × |
|---|---|---|---|---|---|
| none | 1.000 | 0.10 ± 0.02 | 0.000 | 0.77 ± 0.01 | 1.00 |
| rotation ≤ 5° | 0.985 | 0.10 ± 0.03 | 0.003 | 0.77 ± 0.02 | 1.01 |
| rotation ≤ 10° | 0.974 | 0.10 ± 0.02 | 0.000 | 0.78 ± 0.02 | 1.03 |
| rotation ≤ 15° | 0.963 | 0.12 ± 0.02 | 0.000 | 0.77 ± 0.03 | 1.08 |
| lever arm only | 0.985 | 0.10 ± 0.02 | 0.003 | 0.77 ± 0.02 | 1.01 |
| **rotation 15° + lever (B1)** | **0.961** | **0.11 ± 0.02** | **0.000** | **0.77 ± 0.02** | 1.10 |
| 100 Hz upsampled | 0.998 | 0.10 ± 0.02 | 0.000 | 0.77 ± 0.02 | 1.00 |
| angle ±5° random | 0.982 | 0.10 ± 0.02 | 0.000 | 0.76 ± 0.03 | 1.02 |
| angle ±10° random | 0.968 | 0.11 ± 0.02 | 0.000 | 0.76 ± 0.02 | 1.07 |
| angle −15° fixed | 0.920 | 0.18 ± 0.05 | 0.003 | 0.82 ± 0.02 | 1.30 |
| angle +15° fixed | 0.932 | 0.15 ± 0.06 | 0.000 | 0.66 ± 0.02 | 1.13 |
| **angle +30° fixed** | **0.883** | **0.27 ± 0.12** | 0.003 | **0.52 ± 0.05** | 1.51 |
| B1 + 100 Hz + angle ±5° | 0.960 | 0.12 ± 0.03 | 0.003 | 0.77 ± 0.02 | 1.11 |

0.003 = 1 of 390 dangerous windows (130 × 3 seeds), on one seed.

**Lab recordings** (smoothed, as deployed; mean over 3 seeds; `d11_lab_regimes.csv`):

| Recording | Angle | ID-safe | OOD-safe | Exo off | Refused |
|---|---|---|---|---|---|
| HIP001 (Jae) | as recorded / zeroed | 52% / 75% | 48% / 25% | 0 | 0 |
| HIP002 (Jae) | both | 96% | 4% | 0 | 0 |
| HIP006 (Jae) | both | 100% | 0% | 0 | 0 |
| HIP007 (Jae) | as recorded / zeroed | 82% / 77% | 18% / 23% | 0 | 0 |
| HIP010 (Jae) | as recorded / zeroed | 37% / 34% | 63% / 66% | 0 | 0 |
| HIP011 (Jae) | both | 96% | 4% | 0 | 0 |
| HIP012 (D10 treadmill) | as recorded | 99% | 1% | 0 | 0 |
| Squat_Test (D09) | as recorded / zeroed | 1% / 1% | 86% / 75% | 13% / 25% | 2% |
| HIP008, HIP009 (Jae), HIP014 | — | — | — | — | 100% |

HIP001 reads 23° and 39° standing (all others ≤ 5°), and its seeds disagree (SD 0.42 as recorded). HIP008, HIP009 and
HIP014 get no u at all. HIP014's right motor is dead; HIP008 and HIP009 were not investigated. What Jae's recordings
contain beyond the detected walk span was not checked.

**Nature standing angle:** median −7.2° over training people (−11.5° to −1.7°), flexion-negative, so slightly flexed.

## Conclusion

- **H1 holds.** B1's whole fit range keeps 96% of regimes and moves no dangerous window onto the JME at 1.0. ID-safe
  windows pushed off rise from 10% to 11–12%, inside the seed spread. The layer is already robust to IMU fit: the
  14 people's natural cuff placements plus the calibration cover it.
- **H2 holds.** Upsampling changes 0.2% of regimes.
- **H3 holds.** A constant angle offset is the one sensitive input. +30° pushes 27% of ID-safe windows off and switches
  off only 52% of dangerous windows (77% unperturbed). Random ±10° is harmless, so this sensitivity is to a
  **systematic** offset, which a calibration fixes upstream. HIP001 is the lab case: zeroing takes it from 52% to 75% ID-safe.
- **H4 holds.** HIP010 (63% OOD-safe) and HIP007 (18–23%) are not explained by fit error: the worst simulated fit
  moves ID-safe by ~2 points. Zeroing doesn't help them either. It looks like a wearer / gait / device shift (or
  non-walking content in the span), which perturbation augmentation does not address.
- **Decision: no awareness retrain.** A B1-style retrain could win at most ~2 points, and it would mean refitting both
  VAEs, the E42 classifier and the u cutoffs, and rebuilding the TCN-VAE engines before repeating the D07 checks.
  Keep the calibrated transform and zero the hip angle.

**Caveats.** The rhythm features were held fixed: six of the seven are hip-angle-only (untouched by IMU fit; the
spectrum ignores a constant offset), but step regularity was not re-derived under rotation. Windows were scored
unsmoothed, while the deployed median would absorb isolated flips. Lab results rest on 11 recordings from two wearers
with no task labels.

## Next steps

1. Make `--zero-angle` the default for the awareness path. Nature still rest reads −7° (−12° to −2°), so check whether
   subtracting the standing angle and adding ~−7° beats plain zeroing on HIP001 / HIP012.
2. HIP010 / HIP007: confirm what the span contains. If it is plain walking, compare its Mahalanobis level against
   Nature walking per wearer. A per-wearer score level was already the fix for test-person drift (E-series step 1).
3. Find out why HIP008 / HIP009 give no rhythm features (span too short for 3 s + 0.5 s history?).
4. Only if 1–2 fail: retrain with a constant hip-angle offset augmentation (cheap). Not the full B1 IMU perturbation.
