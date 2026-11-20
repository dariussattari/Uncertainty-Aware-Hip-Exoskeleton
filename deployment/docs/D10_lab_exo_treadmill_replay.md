# D10: Cyclic treadmill walking on the lab exo, replayed through the runnable D08 short list on the laptop and the Jetson

| Field | Value |
|---|---|
| ID | D10 |
| Date | 2026-11-05 (set up; hypotheses and metrics written before the recording) |
| Dataset | One lab-exo session on the treadmill, worn by Darius, zero torque: `data/exo_walk/<date>/` (git-ignored; raw `raw/HIPNNN.bin` read-only, segments in `annotations.json`) |
| Status | Set up: protocol, hypotheses and metrics fixed; recording pending |
| Sources | D09 (pipeline, converter, sign checks); D08 short list (★ in `figures/D08_val_ranking.png`); Sci-Rob (Molinaro) treadmill level walking AB15–AB24 as the reference curve |
| Code | `deployment/read_sd_log.py`, `exo_sd_replay.py` (`convert`, `predict`), `replay_runner.py --data` (Jetson), `moment_engine.py` / `send_moment.sh` (engines), `plot_exo_walk.py` Moved (2026-11-12): these scripts are at commit c8f0999; their successor is `data_processing/python/plot_model_output.py` and its helper modules. |
| Runs | `ml/nature/estimator/runs/d08/{ft_nature_bilateral_aug,scirob_bilateral,scirob_hip_thigh,nature_bilateral_aug}_s{0,1,2}` |

## Goal

Repeat D09 on what D08 chose the models for: steady, cyclic, straight walking. D09's walk was 15 s of slow walking with
turns, too short and too irregular to tell the models apart. On a treadmill at fixed speeds, every stride is
comparable. That allows stride-averaged curves, a reference curve from Sci-Rob inverse dynamics at the same speed, and
a check that the estimates scale with speed. There is still no ground truth on this exo, so the reference is a
population average, not this wearer's moment.

**Models:** every D08 short-listed model (★) that runs without a pelvis IMU, 3 seeds each:

| Model | Inputs |
|---|---|
| Nature → Sci-Rob: both legs, perturbed (`ft_nature_bilateral_aug`) | 16: both hips + both thigh IMUs |
| Sci-Rob: both legs (`scirob_bilateral`) | 16 |
| Sci-Rob: hip + thigh (`scirob_hip_thigh`) | 8: own hip + thigh IMU |
| Nature: both legs, perturbed (`nature_bilateral_aug`) | 16 |

Left out: `scirob_hip_thigh_pelvis` and the Lab Model, because the board's firmware does not log the pelvis IMU.

## Hypotheses

- **H1, device = laptop.** The Jetson's TensorRT engines reproduce laptop PyTorch on every tick to the D03 level
  (≤ 2e-3 N·m/kg) for all four models, at ≤ 10 ms p99 per step.
- **H2, gait-shaped estimates.** At 1.0 m/s, each model's stride-averaged curve has the level-walking shape: an
  extension moment in early stance and a flexion moment around push-off and into swing. Correlation with the Sci-Rob
  reference curve r ≥ 0.8 for every model.
- **H3, speed scaling.** Peak flexion and peak extension (stride medians) grow from 0.8 to 1.0 to 1.2 m/s for every
  model, as in the Sci-Rob reference.
- **H4, magnitude.** The device-data models (`scirob_bilateral`, `scirob_hip_thigh`, `ft_nature_bilateral_aug`) give
  peaks within ±30% of the Sci-Rob reference at the same speed. `nature_bilateral_aug` undershoots more (D08 gain 0.87
  against 0.96–1.01).
- **H5, agreement.** At steady walking the models agree more closely than in D09. The pairwise RMS difference of the
  stride-averaged curves is below D09's walking-and-squat values (0.04–0.19 N·m/kg).

## Method

1. **Recording** (same settings as D09):
   - board power on (top-middle switch);
   - control mode off (top-right switch): zero torque;
   - logging on (bottom-middle switch, by the SD card).

   Protocol, with times noted by hand (or called out) for `annotations.json`:
   1. stand still on the treadmill, 15 s (angle zero);
   2. walk at 1.0 m/s, 3 min (the first 60 s calibrate the thigh IMUs; the rest is the comparison);
   3. walk at 0.8 m/s, 1.5 min;
   4. walk at 1.2 m/s, 1.5 min;
   5. stand still, 15 s;
   6. **logging switch off, then power off.** D09's file was lost to a power cut with logging on.
2. **Conversion** as D09 (`exo_sd_replay.py convert`):
   - hip angle zeroed on the first standing bout (the recording's first 5 s are still; use about 1–4.5 s, away from
     the edges);
   - thigh IMUs calibrated on the first 60 s at 1.0 m/s. Standing fixes only the gravity direction; the rotation about
     gravity needs walking (`get_frame` fits the thigh's swing axis to the encoder velocity);
   - 100 → 200 Hz; `check_converted` must pass.
3. **Prediction:**
   - Laptop: PyTorch fp32, all 12 runs (`exo_sd_replay.py predict`).
   - Jetson: TensorRT fp32 engines for all 12 runs (`moment_engine.py`). The 6 for `scirob_hip_thigh` and
     `nature_bilateral_aug` are new; `scirob_hip_thigh` is the 8-channel one-leg input. Streamed at 100 Hz with
     `replay_runner.py --data`.
4. **Strides:** from one peak hip flexion to the next, per leg (as D09). Strides with a recording gap, or longer than
   1.5× the bout's median stride, are dropped. Each stride is time-normalized to 101 points.
5. **Reference:** Sci-Rob inverse dynamics, treadmill level walking at 0.8, 1.0 and 1.2 m/s.
   - People: AB15–AB24, the training and validation people. AB25–AB34 are spent (D08).
   - Strides are segmented the same way, from the hip encoder's peak flexion, and averaged per person, then across
     people.
   - Sign: Sci-Rob moments are extension-positive and are flipped to flexion-positive.

**Metrics (fixed now)**, per model and seed at each speed, then mean ± SD over the 3 seeds:

- correlation r and RMS difference of the stride-averaged curve against the reference;
- median per-stride peak flexion and peak extension, and their ratio to the reference;
- stride-to-stride SD of the normalized curve (mean over the 101 points);
- pairwise RMS difference between models' stride-averaged curves;
- Jetson vs laptop: max, p99 and median absolute difference per tick, and step latency p99.

All estimates go through the lab's 6 Hz output filter before the stride metrics, as in D09.

## Caveats known before results

- **No ground truth.** The reference is a population average at the same speed. It tests shape and scale, not this
  wearer's moment, and treadmill walking with an unpowered exo may differ from the Sci-Rob people's walking.
- **One wearer, one session.**
- **Strides from peak hip flexion, not heel strike.** No foot sensors; the reference is segmented the same way so the
  phases line up.
- **The 50 ms estimation delay.** Our estimates refer to 50 ms earlier (`HIP_DELAY`). The curves are shifted back by
  50 ms before comparison with the reference.

## Result

Pending the recording.

## Conclusion

Pending.

## Next steps

Pending.
