# Deployment experiment log: Uncertainty-Aware Hip Exoskeleton

Experiments about getting the controller onto the exo's Jetson (Orin Nano, JetPack 6.2.1), in chronological order, each
with a one-line result. Same format as the research log (`docs/EXPERIMENTS.md`, E01–E41): each `D##_*.md` stands alone
with a header table (date, dataset, sources, code paths) and **Hypothesis, Method, Result, Conclusion**; hypotheses are
written before results are seen. The current deployment state and plan live in
[`../deployability_status.md`](../deployability_status.md).

| ID | Date | Question | Result |
|---|---|---|---|
| [D01](D01_awareness_portability_to_jetson.md) | Oct 27 | Can the validated awareness layer (E39) run on the Jetson's Python 3.10 without changing it? | Refit under scikit-learn 1.7.2 is within seed noise but a different model (0.006% dangerous to JME 1.0). Shipped instead as plain arrays: reproduces E39 to 1e-9, no scikit-learn on the device |
| [D02](D02_b1_tensorrt_engine_on_jetson.md) | Oct 27 | Does B1 survive conversion to TensorRT on the Jetson, and how fast is it? | Engine vs PyTorch 7.6e-5 N·m/kg on real validation windows; R² 0.7530 vs the run's 0.7529; 1.98 ms per two-leg call. Beats the Nature Estimator on Phase 3 (0.725 vs 0.671) |
| [D03](D03_scirob_replay_stage_a.md) | Oct 27 | Stage A replay: B1 streamed on the Jetson over Sci-Rob exo recordings, vs Ground Truth and the Sci Robotics Estimator | Dev (4 people): Jetson = reference to 1.6e-3 N·m/kg; 2.36 ms per step (p99 2.83). B1 calibrated R² 0.707 vs the Sci Robotics Estimator 0.838; calibration +0.06 on the rolled left IMU; B1 fails on stair descent. **Final 16 (scored once): B1 0.698 vs Sci Robotics Estimator 0.843**, below it for every person and mode |
| [D04](D04_device_timing_and_stability.md) | Oct 27 | Does the device keep time? Latency budget of the whole controller, jitter sources, fp16, 12 h soak at 100 Hz | 12 h at 100 Hz: no drift (p99 2.7 ms every hour, +3% memory, ≤ 45 °C, 3.4 W); device misses 1.4e-5 (96% of misses were the test harness's own file writes). GC freezing / core pinning don't change jitter. Awareness layer 20 ms per window: needs its own 50 ms loop. fp16 7% faster, same accuracy. **Update Oct 29, as deployed** (TensorRT TCN-VAE, no LOF, one GPU wait): 11.6–14.0 ms; both loops together for 60 s: 1 of 18,000 JME ticks started > 10 ms late, every awareness step in its 50 ms |
| [D05](D05_encoder_tensorrt.md) | Oct 29 | Do the awareness encoders get faster as TensorRT engines? | TCN-VAE 10.97 → 2.09 ms (5.2×); LSTM-VAE 3.46 → 14.09 ms (4× slower: TensorRT loops the 600-step recurrence, PyTorch uses fused cuDNN). Mix them: awareness ≈ 11.7 ms per window |
| [D06](D06_b1_finetune_on_scirob_exo.md) | Oct 29 | Does fine-tuning B1 on Sci-Rob exo data (AB10–AB14, never used) close its cross-device gap? | Chosen on dev: all weights + Nature rehearsal, all modes (dev 0.808 ± 0.004 vs B1 0.687). **Final 16 (second look): 0.776 ± 0.003 vs B1 0.678, Sci Robotics Estimator 0.843**; stairs SA 0.35 → 0.68, SD −0.03 → 0.41; better than B1 for 15 of 16 people. Nature test 0.698 → 0.652 (still above the Nature Estimator's 0.596). Without rehearsal it forgets Nature; level walking alone barely adapts |
| [D07](D07_awareness_layer_on_jetson.md) | Oct 29 | Does the trained awareness layer (TCN-VAE engine, LSTM-VAE PyTorch, E42 bundle) run on the Jetson as the trained models? | Yes: **100% of per-window regimes match fp32 PyTorch** on 1,024 real validation windows, all 3 seeds; engines built `--noTF32` (TF32 made engine and PyTorch differ by 1e-3; without it 2e-6, no slower). Whole step 12.7–17.6 ms per window (not the estimated 6–7), fits the 50 ms cadence. The retrained JME deploys through `send_moment.sh` unchanged |
| [D08](D08_jme_dataset_ablation.md) | Nov 3 | Which JME should the exo run? Training data (Nature / Sci-Rob / fine-tuned), sensors (hip + thigh, + pelvis, both legs), IMU-fit perturbation; every model scored on both datasets; the Lab Model (dev/lucien) as the undershooting baseline | **Done (offline):** device data dominates (Sci-Rob-trained 0.145 vs Nature-trained ≥ 0.210 val RMSE on Sci-Rob). `scirob_bilateral` equals the Sci Robotics Estimator on Sci-Rob test (0.147 vs 0.148, R² 0.866); `ft_nature_bilateral_aug` is best on both datasets. Pelvis IMU: no gain; both legs: gain mostly on level walking; IMU-fit randomization helps only without device data. Lab Model undershoots (LG gain 0.81 vs 0.93–1.01). Short list: both bilateral models; hardware stage next |
| [D09](D09_lab_exo_walk_replay.md) | Nov 5 | First lab-exo recording (zero torque: walk, stand, squats) through the D08 short list, laptop vs Jetson | Recovered from the SD card after a power cut (135 s). Jetson TensorRT = laptop PyTorch to ≤ 4.4e-4 N·m/kg, 2.3–3.2 ms p99 per step. Only `ft_nature_bilateral_aug` gives the expected sustained extension moment in squats (to −0.5 N·m/kg, seeds agree); `scirob_bilateral`'s seeds disagree there. No ground truth. Against the Lab Model (deployed pipeline, pelvis held at the scaler mean): as deployed it estimates flexion (+0.45) through every squat, and extension once the hip-angle sign is flipped, so the lab's remap likely flips the angle. Side finding: with its deployed interleaved window the Lab Model scores 0.155 on Sci-Rob test LG, not D08's 0.177 |
| [D10](D10_lab_exo_treadmill_replay.md) | Nov 5 | Treadmill walking at 0.8 / 1.0 / 1.2 m/s on the lab exo (zero torque) through the four D08 short-list models without a pelvis IMU, laptop vs Jetson, against a Sci-Rob inverse-dynamics reference curve | Set up: protocol, hypotheses and metrics fixed; recording pending |
| [D11](D11_awareness_robustness_to_imu_fit.md) | Nov 17 | Does the awareness layer (LSTM-VAE + TCN-VAE, E42) need a B1-style IMU-fit perturbed retrain for the lab exo, or is the calibrated Nature-frame transform enough? | **No retrain.** On 1,024 Nature val windows, B1's whole fit range (≤ 15°, ±10 cm) keeps 96% of regimes, ID-safe pushed off 10% → 11%, no dangerous window onto JME 1.0; 100 Hz upsampling no effect. A constant hip-angle offset is the weak spot (+30°: 27% ID off, dangerous off 77% → 52%): zero the angle (HIP001 52% → 75% ID). HIP010 / HIP007 leaving ID is not fit error |
| [D12](D12_fixed_imu_transform.md) | Dec 10 | Can a fixed IMU → Nature transform (from the exo's recorded still bouts, leave one recording out) replace the per-wearer standing calibration, and does zeroing the standing hip angle to 0° bias the JME? | **Fixed transform works for the thigh-only JMEs.** Leave-HIP006-out rotation is 4.9° / 2.6° from HIP006's own; walking means move ≤ 0.008 N·m/kg (pelvis model 0.02–0.04: its pelvis rotation is HIP014's alone). On 8 held-out Nature people, per-person tilt normalization changes bias ≤ 0.0014; zeroing the angle to 0° shifts predictions **up** 0.004–0.012 (reading the Nature standing −1.9° / −2.6° instead removes it). Ground truth itself averages −0.09 walking / −0.07 standing, so negative predictions are expected |
| [D13](D13_lstm_vae_window_and_sae.md) | Dec 16 | Where in its 3 s window does the LSTM-VAE find a dangerous movement, and can the window be shorter? The same weights on 1.0–3.0 s windows; a sparse autoencoder on the encoder's hidden state, with exact attribution of the Mahalanobis score, knockouts, and timing on spliced ID-safe → dangerous transitions. Extended Dec 20: the LSTM's state carried instead of reset, the whole layer timed stage by stage (novelty scores, trees, 0.5 s median, cutoffs), the trees refitted per window length; Dec 21: the same on the TCN-VAE and rhythm features, and every task's response time split into its sources | Out of walking, exo off comes 2 to 3 s after a short dangerous movement begins (sit to stand 1.98 s, step ups 3.14, ball toss 3.22), after the movement is over; the wait is the trees' evidence, mostly the TCN-VAE latent, and shorter windows barely move it (TCN-VAE at 1 s: sit to stand 1.39 s) because no training window has walking before a dangerous movement. Refitting the trees with spliced transitions: sit to stand 0.87 s, ball toss 0.93 s, step ups 2.84 s, for 0.011 macro F1. Tug of war: 7 s or never (setup phase scored OOD-safe; 50% recognized on new people). Inside a recording 0.4 to 0.5 s, half of it the median. The LSTM-VAE's window is not a source (2 s keeps AUROC 0.999; trees score 0.88 at 1 to 3 s); no fast path in its hidden state; SAE features do not recur (5%) |
| [D14](D14_heads_on_transitions.md) | Dec 21 | Is the head the wait? Boosted trees, E48's SNGP head and a convolutional head on the TCN-VAE encoder's outputs, each without and with D13's transitions in training | The data is the large part, the head a small one. No head is fast without transitions (all over 1.5 s). With them: trees 0.87 / 0.93 / 2.84 s (sit to stand / ball toss / step ups), SNGP 0.80 / 0.89 / 2.49 s and 0.017 macro F1 worse, conv 0.62 / 0.64 / 1.93 s for 0.008 macro F1. Conv switches more OOD-safe movement off after walking (19% against 13%; squats, lunges). Follow-up: those switch-offs fall inside the first repetition and are not a steady-state confusion (steady windows in exo off: squats 18 to 20%, lunges 2%, lift weight 5%, same with and without transitions). Tug of war unmoved |
| [D15](D15_onset_gate.md) | Dec 21 | Exo off decided at the start of the movement: an onset head trained only on transition windows, read for 1.5 s after the layer leaves JME 1.0 and held for 3 s; recent-signal (0.5 s) inputs | The inputs, not the gate. Trees with transitions plus 64 summaries of the last 0.5 s of raw signal, no gate: exo off at 0.55 / 0.67 / 0.64 s (sit to stand / ball toss / step ups), 90 to 96% within 1 s, OOD-safe bouts switched off 8.8% (13.0%), macro F1 0.898 (0.870; deployed 0.881). The gate adds 0.1 s and holds OOD-safe movement off 2 to 5 times longer; on layer features it fires on 27% of walking-to-walking cuts. Follow-up: not the splice. Movement-only inputs (no posture) keep it (0.62 / 0.76 / 0.79 s, F1 0.894), and on recorded onsets with no splice the response is 0.27 to 0.35 s (0.38 to 0.45 s) with every step up caught inside the repetition (82%). Tug of war unmoved |
| [D16](D16_bundle_with_recent_signal.md) | Dec 21 | D15's candidate built as an awareness bundle (`awareness_recent_s{0,1,2}.npz`: trees on every training window plus transitions, 41 features + 64 recent-signal inputs, cutoffs on validation) and scored once on the test participants | Better than the deployed bundle on the test participants: macro F1 0.900 ± 0.003 against 0.877, safe windows switched off 1.4% against 2.4%; exo off 0.61 s after walking is cut onto sit to stand and 0.70 s onto step ups (deployed 2.15, 2.84 s), for every participant; control 0%. Ball toss fails the pre-set bar: 0.88 s pooled but fast for one participant of four. Transitions alone do not survive the full training set (4% of windows). Tug of war unmoved |

**Names used in these experiments.** *B1*: this project's joint-moment estimator (E41). *Sci Robotics Estimator*: the
estimate recorded live on the exo during the Science Robotics study, provided in that dataset (`trq_est`). *Nature
Estimator*: the same for the Nature study (`*_torque_estimated`). *Ground Truth*: inverse dynamics provided in each
dataset. *Lab Model*: the lab's TCN in `HipExoGPUCode` (not run yet).

## Where things stand (as of 2026-10-29)

- **The device works.** B1 runs on the Jetson as a TensorRT engine that is the trained model (D02), streams at 100 Hz at
  2.2–2.4 ms per tick, and held steady for 12 h at ≤ 45 °C and 3–4 W (D04). The trained awareness layer (no LOF, E42)
  runs end to end on the device as the trained models, with the TCN-VAE as a TensorRT engine (D07).
- **The controller must be two loops.** The awareness layer takes 11.6–14.0 ms per window as deployed (D04 update;
  seed 0 fastest; set by the GPU's dynamic clock): it fits its 50 ms cadence, not a 10 ms tick. Run together, the
  awareness thread costs each JME call 0.3–0.7 ms; 1 of 18,000 ticks started more than 10 ms late (D04).
- **B1's accuracy depends on the device it was trained for.** On the Nature data it beats the Nature Estimator (R² 0.81
  vs 0.72, D02); on the Sci-Rob exo data (a device similar to the lab's; no lab-exo data exists yet) it trails the Sci Robotics Estimator (0.70 vs 0.84 on 16 held-out people,
  D03), most on stairs. Per-person IMU calibration recovers 0.06 on a badly rolled IMU.
- **Fine-tuning closes most of that gap (D06).** B1 fine-tuned on five other people of the same exo (all weights, Nature
  rehearsal) reaches 0.78 on the 16 (Sci Robotics Estimator 0.84), stairs most, and still beats the Nature Estimator on
  Nature (0.65 vs 0.60). `ft_full_all_s2` is the JME candidate (fitted on Sci-Rob data); its TensorRT engine is on the Jetson and passes the real-data check (1.2e-4 N·m/kg vs PyTorch, 1.25 ms per call).
- **Real-time hygiene:** no file writes inside the control loop (they caused 96% of missed ticks in the soak); the
  residual jitter (about 1 tick in 70,000) is not Python GC or core migration (D04).

## Next steps

In rough priority; each links to the experiment that motivates it.

1. **Cheap B1 checks on the dev participants** (D03): how much of the gap the 25-50 ms timing offset explains (the
   output low-pass is in the runtime now; `delay_ticks` is still marked unresolved in `live_config.json`).
2. **`sudo jetson_clocks`** (D04): GPU pinned at 918 MHz (it runs at 306-408 MHz by default); re-time the two-loop
   runtime with it. Untested.
3. **Real-time scheduling** (D04): with sudo, `chrt` priority and an isolated core; hold the last command on a late tick.
4. **CAN sample point** (D04): the item asked for the STM32's 0.857; the Jetson's gs_usb `can1` was set to 87.5% on
   2026-12-05 and the bus runs clean (17 IDs, 0 late ticks). Confirm which value the STM32 actually uses.
5. **Bench sign session before mode 2 on a person**: the control law, firmware torque passthrough (mode 2) and torque
   feedback frames exist; `signs_verified` in `live_config.json` is still null.
6. **Pelvis IMU on the bus** (added 2026-12-11): the pelvis models need it live and calibrated. It is a CAN node
   (PIC18F25K80), so its four wires are power, ground, CANH and CANL, not TX/RX. To tell CANH from CANL: follow each
   wire to the 8-pin transceiver (pin 7 CANH, pin 6 CANL on MCP2551/2561/2562 and TJA105x); or on a scope while it
   sends, CANH pulses up to about 3.5 V and CANL down to about 1.5 V; or try it on a bench USB-CAN adapter (120 Ohm
   across H-L) and swap if no frames arrive. Swapping does no damage, but don't try it on the live exo bus.
7. **Faster OOD-dangerous response** (added 2026-12-11): the deployed LSTM-VAE reads a **3 s** window (600 samples at
   200 Hz, `encoder_model.WINDOW`), not 1 s, followed by a 0.5 s causal median on the class probabilities
   (`awareness.FILTER_S`), so a dangerous movement has to fill much of 3 s before the regime flips. E30: the 1 s VAE
   flags every dangerous bout within 0.9 s (half within 0.17 s) and alarms on fewer familiar bouts (5-6% vs 11-20%),
   but the 3 s LSTM-VAE was the best detector per window (E31, 0.963). Options: a 1 s
   encoder (the raw_1s inputs already exist in `ae_data.py`), or a 1 s fast path for OOD-dangerous only beside the
   3 s model. Measure onset latency on the lab exo replays (D09/D10) before and after. **D13 (Dec 20–21)**: neither
   option is the fix. The LSTM-VAE's window is not a source of delay and the 3 s weights on 1 s beat the 1 s model.
   Out of walking the trees wait 2 to 3 s for evidence because no training window holds a transition; refitting them
   with spliced transitions brings sit to stand and ball toss under 1 s (0.011 macro F1); build that bundle. No window needs shortening. Tug of war needs its
   first phase relabelled. Record marked walking-to-dangerous transitions on the lab exo.
8. **Asymmetric filter on the applied u / gain** (added 2026-12-11): a Kalman-style filter on u, as for detections
   feeding a track in aerial tracking: fast to turn assistance off (low measurement noise, or no smoothing, when u
   rises toward OOD-dangerous), slow to turn it back on (high noise or a confirmation count when u falls). It would
   replace or follow the 0.5 s median. Check that it never delays a cut-off beyond what the median does today.
