# D12: Can a fixed IMU → Nature transform replace the per-wearer standing calibration, and does the hip-angle zero bias the JME?

| Field | Value |
|---|---|
| ID | D12 |
| Date | 2026-12-10 |
| Dataset | Lab-exo recordings with model outputs (`data/model_output/<stem>`: HIP001–HIP012 from Jae, HIP012 treadmill, HIP014, HIP389, Squat_Test; sources in each `<stem>_outputs.npz`); held out: **HIP006** (`data/offline_from_jae/HIP006.csv`). Nature JME arrays `data/processed_nature/jme22` (data version 5d2aedbd25d263e2): val (BT09, BT12, BT13, BT21) and test (BT07, BT15, BT19, BT22) people, the models' training people only for the population reference |
| Status | Done (offline, laptop, PyTorch fp32 on the Apple GPU (MPS); checked against the CPU: ≤ 6e-7 N·m/kg on 256 real Nature windows, 1.3e-7 on HIP006) |
| Sources | D11 (Nature still hip angle −7.2°; a constant angle offset is the sensitive input); `deployment/live_inputs.py` (`build_standing_calibration`, `convert_legs`); `artifacts/imu_mount_reference.json` (HIP014 walking solve); D08 short list (`ml/nature/estimator/runs/d08/<model>_s{0,1,2}`) |
| Code | `deployment/analyze_d12_loo.py` (lab exo, leave one recording out); `deployment/analyze_d12_nature.py` (Nature ground truth) |
| Results | `deployment/results/d12_loo_HIP006.{json,log}`, `deployment/results/d12_nature.{csv,log}`; git 6b447bc-dirty; jme22 data version 5d2aedbd25d263e2 |

## Goal

On the exo the Jetson's Calibrate rotates each thigh IMU into the average Nature thigh frame from a 4 s still stand
(up from gravity, heading from the mount reference) and zeroes the hip angle at the standing posture. Two questions
from the last on-person session, where the predicted torque looked shifted down after calibrating:

1. Could one fixed transform, built from the still bouts already recorded on this exo, replace the per-wearer stand?
   Trials would then only need the board's power-on zero (wearer standing upright at power-on) and no Calibrate.
2. Is the hip-angle zero itself a bias? The runtime makes the standing angle read 0°; Nature's people stand at about
   −7° (D11), so every sample is shifted about +7° against what the models were trained on.

## Hypotheses

Written before either experiment's results, but after a survey of the recordings' still bouts (2026-12-10): in upright
still bouts each thigh IMU's up is 2–9° from the mount reference's up (Squat_Test 18–64°, not upright), and the as-
recorded standing angle at the power-on origin is −8° to +3° for every recording but HIP001 (23°, 39°) and HIP008 left
(13°).

- **H1, fixed transform.** A fixed rotation from the other recordings' upright still bouts is within 10° of HIP006's
  own standing calibration on both legs.
- **H2, HIP006 equivalence.** Swapping HIP006's per-wearer rotation for the leave-one-out fixed one changes each JME's
  walking mean by less than 0.02 N·m/kg and its 2nd / 98th percentiles by less than 0.05 N·m/kg (same angle zero).
- **H3, the angle zero biases down.** On held-out Nature people, making the standing angle read 0° shifts the walking
  bias (prediction − ground truth) by more than 0.02 N·m/kg, negative; making it read the training people's median
  standing angle instead keeps the bias within 0.01 of the native inputs.
- **H4, tilt is harmless.** Normalizing each person's standing tilt to the population mean (what the per-wearer
  calibration does) changes walking RMSE by less than 0.005 and bias by less than 0.01 N·m/kg: the JMEs trained with
  ±15° IMU-fit randomization (B1).

## Method

1. **Fixed transform, leave one out** (`analyze_d12_loo.py HIP006`). For every recording except the held-out one:
   still bouts from `exo_log.get_bouts` (1 s trimmed at the start, 0.5 s at the end), kept per leg when upright:
   |g| within 5% of 9.81, up within 20° of the mount's, standing angle in the live range [−20°, +5°], motor not dead.
   Per recording the mean up direction per leg; then the mean over recordings (equal weight). Heading from the mount
   reference, made orthogonal to that up; R = Nᵀ F as in `get_standing_rotation`. Pelvis: the mount reference's.
2. **HIP006 replay.** Four calibrations through `live_inputs.convert_legs` and the D08 short list (3 seeds, CPU):
   per-wearer R with the standing angle → 0° (as deployed) or → the Nature standing angle; fixed R with the power-on
   origin read as 0° or as the Nature standing angle (no per-wearer zero). **Changed before the HIP006 results were
   seen:** the Nature standing angle was planned as D11's −7.2°; step 3's strict standing filter (training people,
   computed first) gave −1.9° (left) / −2.6° (right), so those are used. D11's −7.2° included sitting and poses. The per-wearer stand is the runtime's own choice (`get_calibration_windows`: 1.0–
   3.5 s); scored on walking 100–200 s and on the later still bouts (never the calibration bout). No ground truth: the
   comparison is between variants.
3. **Nature ground truth** (`analyze_d12_nature.py`). Per person and leg: quiet upright standing = window ends where
   both hip velocities stay under 5°/s (5 probes across the window), both angles in [−20°, +5°] and |accel| within
   0.5 m/s² of g; the median standing angle and the mean standing up of each thigh IMU. Population reference: the 14
   training people. Up to 3,000 `normal_walk` windows per person and leg (rng seed 0) and up to 500 standing windows,
   through `nature_bilateral_aug` and `ft_nature_bilateral_aug` (3 seeds), under: native; angle → 0; angle → training
   median; tilt (minimal rotation of each thigh IMU's standing up onto the population's); tilt + angle → 0; tilt +
   angle → median. Bias and RMSE against the inverse-dynamics hip moment, mean over seeds per person and leg, then mean
   ± SD over the 8 people (val and test pooled; the test people are otherwise untouched by D12).

## Result

**1. Fixed transform, leave HIP006 out.** Pool: left leg 9 recordings (HIP002, 007–012, 014, 389), right leg 6
(HIP008, 009 and 014 have a dead right motor; HIP001 was powered on seated, 23° / 39°). Each recording's standing up
is 1.2–7.0° (left) and 0.9–3.4° (right) from the pooled one. HIP006's own per-wearer rotation is **4.9° (left) and 2.6°
(right)** from the fixed one, and 3.6° / 6.9° from the mount reference alone.

**2. HIP006, fixed vs per-wearer rotation** (walking 100–200 s; standing 11.9–15.0 and 399.0–409.1 s; N·m/kg, mean
over 3 seeds, left / right). HIP006 was powered on standing (standing angle 0.0° / −0.1°), so "power-on origin = 0"
and "standing → 0" differ only in the rotation.

| Model | Walking mean, per-wearer → fixed | Largest change in walking p2 / p98 | Standing mean, per-wearer → fixed |
|---|---|---|---|
| ft_nature_bilateral_aug | −0.150 / −0.130 → −0.147 / −0.129 | 0.006 | −0.081 / −0.085 → −0.089 / −0.098 |
| nature_bilateral_aug | −0.110 / −0.106 → −0.107 / −0.105 | 0.018 | −0.093 / −0.092 → −0.099 / −0.099 |
| scirob_bilateral | −0.115 / −0.110 → −0.111 / −0.102 | 0.021 | +0.026 / +0.062 → +0.078 / +0.099 (seed SD up to 0.067) |
| scirob_hip_thigh | −0.115 / −0.117 → −0.111 / −0.111 | 0.021 | −0.046 / −0.052 → +0.028 / −0.031 |
| scirob_hip_thigh_pelvis | −0.079 / −0.065 → −0.100 / −0.102 | 0.086 | −0.077 / −0.070 → −0.155 / +0.043 |

Seed SD of the walking means is 0.002–0.016. The pelvis model's fixed pelvis rotation is the mount reference's
(HIP014 alone), not pooled. Shifting the hip angle so standing reads the Nature standing angle (2–2.5° more flexion)
lowers every walking mean by 0.003–0.015 under either rotation.

**3. Nature ground truth** (8 held-out people × 2 legs; paired change against the native inputs, same person, leg and
seed; mean ± SD over the 16 person-legs, N·m/kg). Strict quiet standing of the 14 training people: hip angle −1.9°
(left) / −2.6° (right), not D11's −7.2°. Held-out people stood at −7.4° to +3.5°; their thigh IMUs' standing up was
1.1–6.6° from the training mean.

| Model | Variant | Walking Δ bias | Walking Δ RMSE | Standing Δ bias |
|---|---|---|---|---|
| nature_bilateral_aug | angle → 0 | **+0.012 ± 0.019** | −0.004 ± 0.013 | +0.015 ± 0.027 |
| | angle → training median | +0.000 ± 0.019 | −0.005 ± 0.011 | −0.002 ± 0.025 |
| | tilt | +0.000 ± 0.002 | −0.000 ± 0.002 | +0.002 ± 0.003 |
| | tilt + angle → 0 (the deployed calibration) | +0.012 ± 0.018 | −0.004 ± 0.014 | +0.016 ± 0.026 |
| ft_nature_bilateral_aug | angle → 0 | +0.004 ± 0.005 | +0.000 ± 0.004 | +0.005 ± 0.007 |
| | angle → training median | +0.000 ± 0.005 | −0.001 ± 0.003 | +0.002 ± 0.005 |
| | tilt | −0.001 ± 0.003 | −0.001 ± 0.002 | +0.001 ± 0.006 |
| | tilt + angle → 0 | +0.002 ± 0.005 | −0.000 ± 0.005 | +0.006 ± 0.007 |

Native bias, walking: −0.017 ± 0.056 (`nature_bilateral_aug`), +0.008 ± 0.037 (`ft_`); RMSE 0.167 and 0.163. The
**ground-truth hip moment is itself negative on average**: walking −0.092 ± 0.042 N·m/kg (per person-leg, −0.159 to
−0.022), quiet standing −0.068 ± 0.060.

## Conclusion

- **H1 holds.** The leave-one-out fixed rotation is 4.9° / 2.6° from HIP006's own calibration, inside the 15° the
  JMEs were trained to tolerate. The thigh IMUs sit on the cuffs the same way to within a few degrees across wearers
  and both actuator generations.
- **H2 holds for the four thigh-only models, fails for the pelvis model.** Walking means move ≤ 0.008 N·m/kg and
  percentiles ≤ 0.021, within seed spread. `scirob_hip_thigh_pelvis` moves 0.02–0.04 (peaks up to 0.09) because its
  pelvis rotation came from HIP014 alone. Standing predictions are more sensitive (up to +0.07, `scirob_hip_thigh`
  left; `scirob_bilateral`'s seeds disagree by as much while standing).
- **H3 fails.** Zeroing the standing angle to 0° shifts the predicted moment **up**, not down: +0.012 (`nature_`),
  +0.004 (`ft_`), below the 0.02 threshold. Its second half holds: reading the training median standing angle
  instead puts the bias back on the native one (±0.000). On HIP006 the same 2–2.5° shift moves the walking mean
  0.003–0.015. The angle zero does not explain a downward shift.
- **H4 holds.** Normalizing each person's standing tilt changes walking bias and RMSE by ≤ 0.0014 N·m/kg: the per-
  wearer rotation buys nothing measurable on Nature people.
- **The negative level is the biology.** Nature's own inverse dynamics average −0.09 N·m/kg (extension) over level
  walking and −0.07 standing; HIP006's thigh-only models predict −0.10 to −0.15 walking and −0.08 to −0.10 standing
  (Nature-family). A negative mean is expected, not a calibration artifact. What was seen on the wearer on 9 Dec was
  not checked here: the live session traces (`data/replay/live_sessions/gui_20261209_*`) are the place to look.
- **Decision: a fixed thigh transform is good enough for the thigh-only JMEs.** Take the rotation from the pooled
  still bouts of every recording (heading from the mount reference) and the hip angle from the board's power-on origin,
  offset so it reads the Nature standing angle (−1.9° / −2.6°). Requirements: the wearer stands upright and still at
  board power-on (already implied by the [−20°, +5°] standing range), and the IMUs stay on their cuffs. The pelvis
  model needs a pooled pelvis rotation first, or stays out of fixed mode.

**Caveats.** One held-out lab recording with no ground truth on the exo; the lab pool is mostly Jae's recordings
(old actuators). The Nature tilt variant is the per-wearer step's best case (people's native frames, minimal
rotation), not a re-run of the exo calibration. Val people were used for D08 model selection, test people were not.

## Next steps

1. Fixed-transform mode in the runtime (`live_config.json`: a fixed calibration file built from all recordings; the
   gate's "a standing calibration exists" satisfied by it), with the Nature standing offset; Calibrate kept as an
   override. Rebuild the pooled rotation with HIP006 included.
2. Leave-one-out over every recording, not just HIP006, before relying on it.
3. The 9 Dec on-person traces: compare their JME standing and walking levels with the −0.07 / −0.09 reference above.

## Runtime (implemented 2026-12-10, after the results above)

`live_inputs.resolve_calibration` picks the calibration per selected model; the trace carries it as `calib_kind` and
the last Calibrate's outcome as `calib_result` (the GUI's banner).

| Model | Thigh IMUs | Hip angle | GUI status |
|---|---|---|---|
| no pelvis IMU, no Calibrate yet | fixed transform (`artifacts/fixed_thigh_transform.json`) | power-on zero reads -1.9 / -2.6 deg | Power-on zero |
| no pelvis IMU, after Calibrate | fixed transform | standing reads -1.9 / -2.6 deg | Standing |
| pelvis model | per-person rotations of Calibrate | standing reads -1.9 / -2.6 deg | Standing + per-person IMU; NONE (no output) before a full Calibrate |

- Calibrate is refused only when a hip moved more than 10 deg or too few samples arrived. The [-20, 5] deg standing
  range is no longer checked live. A failed IMU part (gravity, tilt) still saves the standing angle and blocks only the
  pelvis models.
- The fixed transform is pooled over all 10 recordings, HIP006 included (`export_fixed_transform.py`), so the HIP006
  sim is not a held-out test of it; the held-out numbers are the ones above.
- Not tested: the awareness layer (u, regimes) on the fixed transform beyond the HIP006 sim, and the power-on zero on a
  person.
- Check: `deployment/check_calibration_kinds.py` (HIP006 through `on_tick`: every kind, both refusals' paths).
