# D09: First lab-exo recording, replayed through the D08 short list on the laptop and the Jetson

| Field | Value |
|---|---|
| ID | D09 |
| Date | 2026-11-05 (hypotheses written after the recording, before any model was run on it) |
| Dataset | One lab-exo session, worn by Darius, zero torque: `data/exo_walk/2026-11-05/` (git-ignored; raw `raw/HIP011_recovered.bin` read-only, segments in `annotations.json`) |
| Status | Done: converted, 6 runs (2 models × 3 seeds) on the laptop (PyTorch fp32) and the Jetson (TensorRT fp32, 100 Hz streaming). Added 2026-11-05: every runnable D08 short-list model (12 runs) and the Lab Model, compared on the laptop |
| Sources | D08 hardware stage (goals 2–3); HipExoController firmware 61d53e8..7b6d329 (what the board runs: 39-float SD layout, no pelvis IMU); `HipExoGPUCode/online_deployed/can_rx.py` `_remap_buffer` |
| Code | `deployment/read_sd_log.py` (SD reader + checks, both firmware layouts), `exo_sd_replay.py` (`convert`, `predict`, `lab`, `lab-check`), `replay_runner.py --data` (Jetson), `plot_exo_walk.py` (`--compare`) Moved (2026-11-12): these scripts are at commit c8f0999; their successor is `data_processing/python/plot_model_output.py` and its helper modules. |
| Runs | `ml/nature/estimator/runs/d08/{scirob_bilateral,ft_nature_bilateral_aug}_s{0,1,2}` (engines in each run folder on the Jetson) |

## Goal

Record the lab exo for the first time and run the D08 short list on it, on the laptop and on the device, before any
torque is applied: do the inputs convert into the models' contract, does the device reproduce the laptop, and do the
estimates make physical sense? There is no ground truth (no force plates), so nothing here is an accuracy number.

## Hypotheses

- H1: the Jetson engines reproduce laptop PyTorch on real lab-exo inputs to the D03 level (≤ 2e-3 N·m/kg).
- H2: during squats both models estimate a sustained hip extension moment (negative, flexion-positive convention).
- H3: during quiet standing both estimate near zero.

## Method

1. **Recording.** Board power on, control mode (top-right switch) off: zero torque, confirmed by a zero torque command
   and motor current in the log. Logging switch (bottom middle) on; protocol: walk back and forth in a line, stand ~8 s,
   squats, take the exo off. Power was cut with logging on, so `HIP011.BIN` closed at 0 bytes.
2. **Recovery.** From a raw image of the card: FatFs had written the data into free clusters but never updated the
   directory entry. Clusters were chained by each cluster's record phase (+32 bytes per 32 KiB cluster, since
   32768 mod 160 = 128) and time continuity (`raw/HIP011_recovery.json`). Recovered 41.97–176.77 s after power-on
   (134.8 s, 13,316 records); about the first 6 s of logging (3 clusters) and 165 samples in 10 small gaps (1.2%) are
   lost. Gaps are linearly interpolated and flagged (`filled`).
3. **Conversion** (`exo_sd_replay.py convert`), every choice checked on this recording:
   - The SD fields are the values the lab's Jetson code receives: the old firmware parses the IMU frames identically
     and the encoder frame carries motor position and speed.
   - Hip angle = motor position in degrees, **flexion-negative as the contract** (Sci-Rob encoders are
     extension-positive; squats reach −38°). The lab's `_remap_buffer` negates it; see Caveats.
   - Angle zeroed on quiet standing (60–68 s; the encoder had drifted 2.0° / 4.8° from its power-on zero). Sci-Rob reads
     ~0° standing (ST medians −2.2 to +1.4°).
   - IMU units: accel m/s² (|g| 9.5 at rest), gyro rad/s (gyro fitted to encoder velocity: 51–59 deg per unit).
   - Thigh IMUs rotated into the Nature frame per leg on the walking bout (42–57 s; `scirob_replay.get_frame`, as D08's
     Sci-Rob path). `check_converted` passes; warning: left gravity 9.31 m/s² (5% low, possible accelerometer scale).
   - 100 → 200 Hz by linear interpolation; bilateral 16 channels (own leg, then other leg), left leg mirrored at
     prediction time.
4. **Prediction** at 100 Hz (every second 200 Hz sample, 249-sample windows): laptop PyTorch fp32 on the CPU
   (`exo_sd_replay.py predict`); Jetson TensorRT fp32 engines (`moment_engine.py`, each checked against PyTorch on
   random inputs) streamed sample by sample with `replay_runner.py --data`.

## Result

| Run | Engine vs PyTorch, random inputs (max) | Jetson vs laptop on this recording: median / p99 / max (N·m/kg) | Jetson step p99 (ms) |
|---|---|---|---|
| scirob_bilateral_s0 | 2.0e-5 | 2.0e-5 / 8.6e-5 / 1.7e-4 | 2.96 |
| scirob_bilateral_s1 | 3.3e-5 | 1.9e-5 / 1.0e-4 / 2.0e-4 | 2.92 |
| scirob_bilateral_s2 | 2.5e-5 | 2.1e-5 / 9.7e-5 / 1.5e-4 | 3.19 |
| ft_nature_bilateral_aug_s0 | 5.0e-5 | 2.5e-5 / 2.0e-4 / 4.4e-4 | 2.33 |
| ft_nature_bilateral_aug_s1 | 8.8e-5 | 2.5e-5 / 1.3e-4 / 2.9e-4 | 2.89 |
| ft_nature_bilateral_aug_s2 | 2.3e-5 | 2.2e-5 / 1.3e-4 / 3.3e-4 | 3.16 |

Same 13,357 ticks per leg on both machines. Engine alone 1.8–2.0 ms per two-leg call.

Right-leg estimate, 2nd / 98th percentile per segment (N·m/kg, flexion-positive; mean over seeds' percentiles):

| Segment | scirob_bilateral | ft_nature_bilateral_aug |
|---|---|---|
| walk (42–57 s) | −0.27 / +0.24 | −0.33 / +0.16 |
| stand (58–71 s) | −0.07 / +0.13 | −0.21 / +0.02 |
| squat (71–101 s) | seeds disagree: −0.10 / +0.13, −0.49 / +0.09, −0.21 / +0.18 | −0.46 / −0.03 |
| stand (101–112 s) | −0.03 / +0.04 | −0.07 / −0.05 |

![Lab exo replay on the Jetson](figures/D09_exo_walk_jetson.png)

The walking is small next to the training data: hip angle 2–98% range 23° (Sci-Rob level walking 56°), angular rates
about a third, and a large rotation about the thigh's long axis from the turns.

## Conclusion

- **H1 holds:** the device reproduces the laptop to at most 4.4e-4 N·m/kg (D03's bound was 1.6e-3), every tick, at
  2.3–3.2 ms p99 per step. The 16-channel bilateral input runs through `moment_engine.py` and `replay_runner.py` unchanged.
- **H2 holds only for `ft_nature_bilateral_aug`:** a sustained extension moment through all six squats (to about
  −0.5 N·m/kg), the three seeds agreeing. `scirob_bilateral` has no squats in its training data and its seeds disagree
  (one tracks the squats, two hover near zero).
- **H3 roughly holds:** both sit near zero standing; `ft_nature_bilateral_aug` carries a constant −0.05 offset after
  the squats.
- Both estimates carry high-frequency noise during slow movement, probably from the encoder's 0.1° steps fed to the
  angle-derivative channel.
- Without ground truth or the Lab Model, this does not pick between the two models. It points to
  `ft_nature_bilateral_aug` for anything beyond walking.

## Comparison with the Lab Model and between models (added after the results above)

The D08 short list rule (★ in D08's validation ranking) also named `scirob_hip_thigh`, `scirob_hip_thigh_pelvis` and
`nature_bilateral_aug`. Everything this firmware can feed runs here: the four models without a pelvis IMU (3 seeds
each) and the Lab Model. `scirob_hip_thigh_pelvis` needs the pelvis IMU and is left out.

**The Lab Model, through main.py's deployed pipeline** (`exo_sd_replay.py lab`, PyTorch weights, which match the
engine to 2e-4 N·m/kg per D08):
- `_remap_buffer` on the SD fields: hip angle `-motor_pos` in rad, no zero offset; velocity `±motor_speed × ERPM_TO_RAD_S`
  (left +, right −); thigh IMU axes `[-y, x, z]`; left leg unmirrored.
- 10 Hz encoder-velocity low-pass at 100 Hz, the fixed scaler, 2× upsampling by midpoints, and the **interleaved**
  window (`window_mode: interleaved` in `online_deployed/config.yaml`: 186 rows of L, R, L, R = 93 samples per leg).
- **No pelvis IMU in this firmware: the pelvis inputs are held at the scaler's mean.** On Sci-Rob test level walking
  (AB25–AB34, 129 LG trials, every 40th sample, `exo_sd_replay.py lab-check`) this raises the Lab Model's RMSE from
  0.155 to 0.183 N·m/kg. So the Lab Model here is handicapped by about 0.03 N·m/kg.
- Output in Sci-Rob's extension-positive sign, flipped to flexion-positive.
- A second variant with the hip-angle sign flipped (`+motor_pos`), everything else the same.

All models, ours included, go through main.py's 6 Hz output filter before comparison, as the motors would receive them.
Times are command times: our estimates refer to 50 ms earlier (`HIP_DELAY`), the Lab Model's to the present.

![Model comparison](figures/D09_model_comparison.png)

Walking: median over 11 strides (both legs, strides from peak hip flexion) of each stride's peak; squats and standing:
mean moment over the segment. Mean over seeds, seed range in brackets (N·m/kg, flexion-positive):

| Model | Walk peak flexion | Walk peak extension | Squats (71–101 s) | Standing | RMS difference to Lab Model (deployed / angle flipped) |
|---|---|---|---|---|---|
| Nature → Sci-Rob: both legs, perturbed (`ft_nature_bilateral_aug`) | +0.15 (0.01) | −0.29 (0.04) | −0.20 (−0.21 to −0.19) | −0.06 | 0.50 / 0.23 |
| Sci-Rob: both legs (`scirob_bilateral`) | +0.21 (0.07) | −0.24 (0.02) | −0.03 (−0.12 to +0.02) | +0.01 | 0.36 / 0.17 |
| Sci-Rob: hip + thigh (`scirob_hip_thigh`) | +0.23 (0.07) | −0.23 (0.12) | −0.05 (−0.07 to −0.03) | −0.04 | 0.36 / 0.21 |
| Nature: both legs, perturbed (`nature_bilateral_aug`) | +0.19 (0.05) | −0.24 (0.02) | −0.18 (−0.20 to −0.16) | −0.06 | 0.48 / 0.22 |
| Lab Model, as deployed (pelvis held) | +0.32 | −0.29 | **+0.32** | **+0.24** | — |
| Lab Model, hip angle sign flipped (pelvis held) | +0.27 | −0.37 | +0.01 | +0.14 | 0.39 / — |

The RMS differences are over walk and squats, both legs, mean over seeds. Between our models: 0.04 (the two
Nature-parent models) to 0.19 N·m/kg.

**What it shows:**
- **The Lab Model as deployed estimates a hip flexion moment of about +0.45 N·m/kg through every squat**, and +0.24
  standing. A squat's descent and hold need an extension moment. With the hip angle sign flipped, it estimates
  extension (−0.3 to −0.4) in step with our models' squats, and its walking traces move closer to ours (RMS 0.17–0.23
  instead of 0.36–0.50). This is the sign question in the Caveats, now with evidence:
  - as deployed, the velocity input equals +d(motor_pos)/dt on both legs (fit slope +0.98 left, +0.92 right after
    the remap's signs), while the angle input is −motor_pos, so angle and velocity disagree in sign;
  - the scaler's mean hip angle is −0.31 rad, which fits flexion-negative training data, as `motor_pos` is.
  So the angle negation in `_remap_buffer` is the likely bug, not the velocity. Not yet confirmed with the lab.
- **Update 2026-11-12: not a bug on the current firmware.** The firmware changed the hip-angle sign between layouts.
  The 39-float firmware this recording used logs it flexion-negative (walking −52 to +9°, HIP011 and HIP012). The
  51-float firmware, which adds the pelvis IMU the Lab Model needs, logs it flexion-positive (−4 to +55° on our
  HIP014, −17 to +64° on Jae's HIP010 and HIP011). The motor speed flips with it: as deployed, both angle and velocity
  inputs come out flexion-negative on the 51-float firmware, and they agree in sign. On HIP010 (138–158 s, recorded
  pelvis) the Lab Model as deployed tracks our JMEs (r 0.84 against their mean, right leg; peaks +0.38 / −0.45 vs
  +0.41 / −0.49 N·m/kg), and the angle-flipped variant does not (r −0.21). The squat result above holds for the old
  firmware only, where the lab's remap was never meant to run. The flipped variant is dropped from the pipeline
  (`data_processing/python/estimators.py`), and the pipeline now corrects our models' angle sign per firmware
  (`nature_frame.get_angle_sign`), checked on every walk (`check_angle_sign`).
- **Walking peaks are of similar size across all models** (flexion +0.15 to +0.32, extension −0.23 to −0.37). This
  slow, turning walk does not separate them, and the Lab Model's numbers carry the pelvis handicap.
- **Our models fall into two groups by training data:**
  - the two Nature-parent models (`ft_nature_bilateral_aug`, `nature_bilateral_aug`) agree with each other to 0.04 and
    estimate a sustained extension moment in squats (Nature has squat-like tasks);
  - the two Sci-Rob-only models agree with each other to 0.10, and stay near zero in squats with seeds that disagree
    (Sci-Rob training holds no squats).
- **Standing:** our models sit within ±0.06 of zero; the Lab Model sits at +0.14 to +0.24. The held pelvis and the
  missing angle zero (the lab runtime has no standing zero, and the encoder drifted 2–5° here) are both candidates.

**Side finding: D08 scored the Lab Model with the wrong window.** D08 ran it with the single-leg window (`run`,
`window_mode` single_leg), but the lab deploys the interleaved one. With the interleaved window and the real pelvis,
the Lab Model scores 0.155 N·m/kg on Sci-Rob test level walking (this check, every 40th sample), against D08's 0.177.
That is level with `scirob_bilateral` (0.154). The lab's own note reports the same change (0.184 → 0.152 over 268
trials). D08's accuracy margin over the Lab Model probably does not hold; its gain (0.81) needs rescoring too.

## Caveats

- **Hip-angle sign versus the lab's remap.** The lab's `_remap_buffer` maps `enc_angle = −hw_enc_angle`, which on this
  recording's 39-float firmware gives flexion-positive, so here the Lab Model received a flipped hip angle. Resolved
  2026-11-12: the 51-float firmware logs the opposite sign, and there the remap is right (see the update under
  "What it shows").
- The Lab Model runs without its pelvis IMU (held at the scaler mean, +0.03 N·m/kg RMSE on Sci-Rob level walking), and
  through PyTorch on the laptop, not its fp16 engine.
- Only 15 s of walking survived, and it was slow, with turns: one short calibration bout and few strides.
- The thigh calibration and the angle zero come from this recording itself (as the per-wearer donning calibration
  would), not from a separate bout.
- One wearer, one session.

## Next steps

1. **Record again**, with logging turned off before power-down: at least 2 min of steady straight walking for
   calibration and comparison, then the other tasks.
2. ~~Ask the lab about the hip-angle sign in `_remap_buffer`~~ Resolved 2026-11-12: the sign changed with the
   firmware, and the remap matches the current (51-float) one. Still worth confirming the encoder scale on the
   51-float firmware: the encoder-to-thigh-gyro ratio is 1.10–1.24 on the 39-float recordings and 1.33–1.63 on
   51-float ones, not yet separated from wearer and activity.
3. **Rescore the Lab Model in D08 with the interleaved window** on D08's exact windows (RMSE, gain, peaks): this check
   gives 0.155 on level walking against D08's 0.177.
4. **Lab Model with its real pelvis IMU** (D08 hardware stage, step 2): this firmware does not log it. Use the newer
   firmware or the Jetson's CAN logger.
5. **Torque command** = assistance × estimate, per D08 step 3, then the per-stride peak and work comparison against
   the Lab Model.
6. **Awareness layer on the same replay** (D08 goal 4): walking should hold ID-safe (JME 1.0).
7. **Encoder quantization:** test a low-pass on the angle before the derivative, or check how the Sci-Rob encoder's
   resolution compares.
