# D06: Does fine-tuning B1 on Sci-Rob exo data close its cross-device gap?

| Field | Value |
|---|---|
| ID | D06 |
| Date | 2026-10-29 |
| Dataset | Sci-Rob custom hip exo (Molinaro, Kang & Young 2024): AB10–AB14 (phase 2, never used before) to fine-tune; dev AB15, AB19, AB25, AB29 (D03's) to choose; the 16 final participants for a second and last look. Nature 2024 validation and Phase 3 test participants to measure forgetting |
| Status | Complete |
| Sources | D03 (B1 0.698 vs the Sci Robotics Estimator 0.843 on the final 16; the gap is largest on stairs); E41 (B1, `hip_thigh_aug_s*`); deployment plan task 10 |
| Code / notebooks | `ml/nature/estimator/finetune_moment.py`, `slurm/finetune_moment.sbatch`; `deployment/scirob_replay.py --pool ft`, `replay_reference.py` (`--out`, `--device`), `analyze_finetune.py`, `plot_finetune.py`; runs `ml/nature/estimator/runs/ft_*`; scores `data/replay/scirob/predictions/finetune_{dev,final}_scores.csv`; Sci-Rob replay data version `bc092e3911cfbd0d`, Nature arrays `099eabcbd8356846`, code `d418fc7` (+ uncommitted sbatch layout; `ft_head_all_s0` at `ca80b8c`) |

## Hypothesis

B1 trails the Sci Robotics Estimator on the Sci-Rob exo (D03) because it has never seen this device: its IMU mounting and
scale, its encoder, and Sci-Rob's moment timing. Written before training:

- (a) fine-tuning on unseen participants of the same exo raises B1's dev R² well above its 0.69, most on stairs;
- (b) adapting the sensor-facing first block beats adapting only the head, because the shift is on the input side;
- (c) without rehearsal, fine-tuning forgets Nature; mixing Nature batches in keeps it;
- (d) level walking alone (what a short session on a new exo could record) carries most of the device adaptation.

## Method

- **Fine-tuning pool: AB10–AB14**, phase 2 of the Sci-Rob study: the same custom exo and sensors as D03's 20, outside
  that pool and never used in this project. Converted with D03's pipeline (`scirob_replay.py --pool ft`: calibrated
  variant, per-person IMU rotation into the Nature frame), into their own folder so no D03 scoring can read them.
  About 15 min of recording per person, but inverse dynamics exists only on the force plates: ~5 labelled min per person
  (level walking only ~0.5 min). Four accelerometers read gravity at 10.3–10.8 m/s² (scale error).
- **Start: B1, each seed** (`hip_thigh_aug_s{0,1,2}`, E41), its standardization unchanged, left leg mirrored as on the
  device. Target: Sci-Rob's moment 10 samples behind the window (B1's convention), sign flipped to OpenSim (D03); checked
  on the pool before training (B1 correlates r 0.74–0.89 with the signed target).
- **Randomization in every arm:** B1's thigh-IMU fits (rotation ≤ 15°, lever arm ±0.10 / ±0.05 m), plus two new ones
  per window: accelerometer gain 1 ± 0.10 and hip-encoder zero ±15° (E40). The 25–50 ms timing offset of D03 was not
  randomized: the model learns Sci-Rob's own timing from its labels.
- **Grid (3 arms × 2 task sets × 3 seeds = 18 runs):**

  | Arm | Trains | Learning rate | Batch |
  |---|---|---|---|
  | head | output layer (81 weights) | 5e-5 | 256 Sci-Rob windows |
  | first | first residual block + head (36,321) | 5e-5 | 256 Sci-Rob windows |
  | full | every weight (293,601) | 1e-5 | 128 Sci-Rob + 128 Nature training windows (rehearsal) |

  Task sets: **all** modes with inverse dynamics (LG, RA, RD, SA, SD, ST; 121,085 training windows) or **LG** only
  (12,123). Adam, early stopping at patience 10 on the dev MSE (234,694 dev windows); Nature validation logged every epoch.
- **Rules fixed before scoring:** D03's scoring (calibrated variant, model at t − 10, Sci Robotics Estimator at t, only
  samples where every estimator exists, Ground Truth sign from dev). A cell's score is the mean over its three seeds of
  pooled dev R²; B1 is scored the same way over its three seeds. The cell with the highest mean is chosen on dev, then
  it and B1 are replayed once on the 16 final participants. These 16 were scored once in D03, so this is the **second and
  last look**. Nature: E41's protocol (`score_moment.py`, Phase 3 test participants, mean over tasks of per-person R²).
- **Cluster** (docs/CLAUDE.md rules 4 and 6): one cell alone on an A100 first (`jobstats`: 4.2 GB of 8, CPU 33%, GPU
  9%), then a one-step profile on a MIG slice (12.1 ms per step, bf16 implicit-GEMM convolutions, no FFT path). The model
  is too small for a whole GPU, so the other 20 cells ran in sequence as two tasks on `gpu_test` MIG slices
  (68–73 min each, CPU 61–70% of 1 core, 3.8 GB of 6). Each run takes 4–13 min.

## Result

### Dev: choosing the cell (4 participants, 583,018 leg-samples)

| Cell | Dev hip R² (mean ± SD, 3 seeds) | RMSE (N·m/kg) | Nature val hip R² |
|---|---|---|---|
| B1 (no fine-tuning) | 0.687 ± 0.018 | 0.226 | 0.806 |
| head, all modes | 0.757 ± 0.015 | 0.199 | 0.65 (0.51–0.74) |
| first, all modes | 0.791 ± 0.003 | 0.184 | 0.41 (0.35–0.45) |
| **full + rehearsal, all modes** | **0.808 ± 0.004** | **0.177** | **0.80** (0.79–0.81) |
| head, LG only | 0.687 ± 0.024 | 0.226 | 0.75 |
| first, LG only | 0.662 ± 0.030 | 0.235 | 0.74 |
| full + rehearsal, LG only | 0.703 ± 0.013 | 0.220 | 0.78 |
| Sci Robotics Estimator | 0.838 | 0.163 | — |

![Dev R² on the Sci-Rob exo against Nature validation R², per cell](figures/D06_dev_tradeoff.png)

Per mode on dev (mean over seeds): the chosen cell lifts stair descent from −0.05 to 0.41 and stair ascent from 0.24
to 0.46; the LG-only cells raise level walking (0.81–0.85) but make stair ascent worse (−0.15 to −0.20).

**Chosen on dev: full + rehearsal, all modes (`ft_full_all`).**

### Final participants (16, second look; 2,666,586 leg-samples)

| | B1 | Fine-tuned B1 | Sci Robotics Estimator |
|---|---|---|---|
| Pooled R² (mean ± SD, 3 seeds) | 0.678 ± 0.017 | **0.776 ± 0.003** | 0.843 |
| Pooled RMSE (N·m/kg) | 0.234 | 0.195 | 0.164 |
| LG / RA / RD | 0.74 / 0.69 / 0.57 | 0.79 / 0.83 / 0.65 | 0.86 / 0.87 / 0.76 |
| SA / SD | 0.35 / −0.03 | **0.68 / 0.41** | 0.70 / 0.53 |
| ST / TR | −1.14 / 0.52 | −0.52 / 0.49 | 0.25 / 0.72 |
| Per participant, range | 0.56–0.79 | 0.54–0.87 | 0.73–0.94 |

![Hip R² per mode on the 16 final participants](figures/D06_final_r2_per_mode.png)

![Example traces, final participant AB16, seed 2](figures/D06_final_example_traces.png)

- B1 seed 2 reproduces D03's 0.698 exactly (the Jetson result), so this replay and D03's agree.
- Fine-tuned B1 beats B1 for 15 of 16 people (not AB33: 0.54 vs 0.59) and matches or beats the Sci Robotics Estimator
  for 4 (AB17, AB21, AB23, AB24).
- Stair ascent now equals the Sci Robotics Estimator (0.68 vs 0.70). Transitions do not improve (0.49 vs 0.52): no
  transition trials were in the fine-tuning pool.

### Nature (forgetting check, E41's protocol)

| Phase 3 test, hip R² | All tasks | Trained tasks | Unseen tasks |
|---|---|---|---|
| B1 | **0.698** ± 0.007 | 0.752 | 0.602 |
| Fine-tuned B1 | 0.652 ± 0.016 | 0.693 | 0.580 |
| Nature Estimator | 0.596 | 0.561 | 0.659 |
| first block, all modes (no rehearsal), for contrast | 0.076 | 0.093 | 0.044 |

![Nature Phase 3 test tasks: B1, fine-tuned B1 and the Nature Estimator](figures/D06_nature_r2_per_task.png)

The largest Nature losses are tasks that the Sci-Rob protocol does not have: weighted walk (0.71 → 0.44), obstacle
walk, walking backward.

- **(a) holds.** Dev 0.687 → 0.808, final 0.678 → 0.776; the gap to the Sci Robotics Estimator shrinks from 0.165 to
  0.067, most on stairs (SA +0.33, SD +0.44).
- **(b) holds, with (c):** the first block beats the head (0.791 vs 0.757) but forgets Nature most. All weights with
  rehearsal beats both.
- **(c) holds.** Without rehearsal Nature validation drops to 0.35–0.77; with it, 0.79–0.81. On the Nature test
  participants rehearsal still costs 0.05, more than validation showed, yet stays above the Nature Estimator.
- **(d) does not hold.** Level walking alone gives at most +0.02 on dev and makes stairs worse. The device adaptation
  comes from the stair and ramp trials, so a short walking-only session on a new exo would not replace task-rich data.

### On the Jetson (`send_moment.sh ml/nature/estimator/runs/ft_full_all_s2`)

The final 16 held up, so the chosen seed was sent as a TensorRT engine (fp32), beside B1's (not replacing it):
engine vs PyTorch 5.1e-5 N·m/kg on random windows and 1.2e-4 on 2,048 real Nature validation windows (26 tasks;
tolerance 5e-3); R² on those windows 0.7414 engine = 0.7414 PyTorch (0.7416 cluster bf16); 1.25 ms per two-leg call
(p99 4.94), PyTorch 6.01 ms. Where the Nature study's deployed estimate exists (738 windows): 0.718 vs its 0.671.

## Conclusion

- **Fine-tuned B1 (`ft_full_all`) is the OOD-safe estimator candidate for the Sci-Rob exo, and our best proxy for the lab's exo, which has no recorded data yet.** On 16 people it has never seen,
  on the custom Sci-Rob exo, it reaches R² 0.78 (B1 0.68, Sci Robotics Estimator 0.84) and still beats the Nature
  Estimator on Nature data (0.65 vs 0.60). For the device: seed 2 (best on dev, 0.813; the seed already on the Jetson).
- **How good is good enough.** The Nature paper's assistance is 20% of the estimate, delayed 100 ms and low-passed at
  10 Hz. It reduced metabolic cost 8–20% against zero torque with an estimator averaging hip R² about 0.80, and on
  extreme unseen tasks (R² 0.24–0.92) gave "directionally correct" assistance. The paper does not test how benefit
  depends on accuracy, so this is not a threshold. Fine-tuned B1 is now in that range on the Sci-Rob exo; B1 was not, and failed
  on stair descent.
- **Recipe, not just weights:** all weights at a low learning rate with Nature rehearsal. The cheaper variants either
  forget Nature (head, first block) or barely adapt (level walking only).
- **The final 16 are now spent twice.** Any later JME variant needs new held-out data (or cross-validation over
  AB10–AB34).

## Next steps

- **Engine built and checked** (above). Next on the device: stream the Sci-Rob replay through it at 100 Hz as D03/D04
  did for B1, then make it the default run in `send_moment.sh` / the runtime.
- **Standing and transitions** stay weak (ST −0.52, TR 0.49): the fine-tuning pool had no transition trials. If they
  matter for the controller, add Sci-Rob phase 4 trials of those modes through cross-validation rather than the spent
  final set.
- **Re-derive the OOD-safe / dangerous labels** from the fine-tuned JME's per-task error (plan step 3, E27 rule):
  stairs improved and Nature's weighted walk got worse.
- **Cheap post-processing** (D03's open item): the paper's 10 Hz low-pass on the output; the fine-tuned output is still
  noisier than the Sci Robotics Estimator's (AB16 traces).
