# D13: Where in its 3 s window does the LSTM-VAE find a dangerous movement, and can the window be shorter?

| Field | Value |
|---|---|
| ID | D13 |
| Date | 2026-12-16 (set up; hypotheses and metrics written before the first run on the data). Extended 2026-12-20, also before it: parts D and E, the carried-state arm, H6 to H8 |
| Dataset | Nature 2024: training participants (SAE fit, feature choice, alarm calibration) and the 4 validation participants (everything reported). Test participants untouched |
| Status | Set up: code checked on synthetic data (`test_d13.py`); run on the data pending. On 2026-12-20 both scripts were started once on the real files with a few hundred windows, to a scratch folder, only to see that they run; no number from it was read or kept |
| Sources | Next step 7 in `EXPERIMENTS.md` (faster OOD-dangerous response); E31 (LSTM-VAE at 1 s and 3 s; rest-to-task latency 0.0 s); E38 (the tree leans on the LSTM-VAE's two novelty scores for ID-safe and on the TCN-VAE latent for OOD-dangerous); E42 (the deployed bundle); D05, D07 (LSTM-VAE encoder 4.0 ms in PyTorch, 14 ms as a TensorRT engine) |
| Code | `deployment/analyze_d13.py` (parts A to C), `analyze_d13_layer.py` (parts D and E, the lab-exo check), `sae_model.py`, `test_d13.py`; results `deployment/results/d13_*.csv`, `d13_summary.json`, `d13_layer_summary.json`; SAE weights `deployment/artifacts/d13/` (git-ignored) |
| Runs | `notebooks/nature/model_exploration/runs/vae/lstm_vae_raw_3s_b1_fixed_s{0,1,2}` (deployed), `lstm_vae_b1_fixed_s{0,1,2}` (trained at 1 s, E31); for parts D and E the bundles `deployment/artifacts/awareness_s{0,1,2}.npz` and the TCN-VAE runs they name |

## Goal

The deployed novelty model reads 3 s of signal. Its compute is not the cost: the encoder takes 4.0 ms of a 50 ms cadence
(D07). The cost is response time. A dangerous movement has to fill enough of the window to move the scores, and the
0.5 s median on the class probabilities comes after that. E31 trained the same model at 1 s and lost accuracy (0.859
against 0.963 on unfamiliar windows, 0.924 against 0.993 on dangerous ones). Nothing between 1 s and 3 s has been tried,
and nothing has shown which part of the 3 s the scores actually depend on.

D13 asks three things of the weights as they are, before anything is retrained:

1. How short can the window be made with the same weights, and what does each length cost and gain?
2. Which directions in the encoder's hidden state carry the evidence for a dangerous movement? A sparse autoencoder
   (SAE) on the hidden state gives candidate directions; knockouts test them.
3. How soon after a transition do those directions respond, compared with the window-level score?

The answers choose between next step 7's options: a shorter window with the same weights, a fast path read from the
existing encoder, or a retrained encoder at an intermediate length.

Added 2026-12-20, because the exo acts on the regime and not on the novelty scores. The regime comes out of the boosted
trees (TCN-VAE latent, the two novelty scores, the rhythm features), a 0.5 s median and two cutoffs, and E38 found the
trees read OOD-dangerous from the TCN-VAE latent, which is a 3 s window too. A faster LSTM-VAE need not give a faster
regime, so:

4. Where does the time go in the whole layer: the LSTM-VAE's scores, the trees' p(dangerous), the median, the cutoffs?
5. Does the regime decision survive a shorter LSTM-VAE window once the trees are refitted on the shorter scores?
6. Does the LSTM need a window at all? As deployed it starts at rest every 50 ms and reads 600 samples again. If its
   state forgets within a second (H1), a recurrence that is never reset gives the same end state from 10 new samples
   per tick, with a hidden state for every sample.

## What makes this tractable

- **The encoder does not depend on the window length.** It is a 2-layer LSTM (hidden 64) followed by the mean over 8
  equal segments and 1x1 heads (`seq_vae.LSTMVAE`). The same weights encode any window that divides by 8; only the
  segment length changes (375 ms per latent step at 3 s, 125 ms at 1 s).
- **The encoder is causal within the window.** The hidden state at sample *t* has seen samples 0 to *t* only, so it can
  be read as a per-sample signal.
- **The path from the hidden state to the latent mean is linear,** and the squared Mahalanobis distance is a quadratic
  form of that mean. Any direction's contribution to the distance is therefore exact: what the distance loses when the
  direction is removed from the hidden state. `test_d13.py` checks this against editing the hidden state and encoding
  again.

## Hypotheses

Thresholds are fixed here, before the data is seen.

- **H1, short memory.** The hidden state at the window's end is set by the newest second: encoding only the newest
  1.0 s gives an end state within 10% (relative RMS) of the one from 3 s.
- **H2, the window can shrink to 2 s, not to 1 s.** With the same weights and refitted novelty scores, a 2.0 s window
  keeps the Mahalanobis AUROC (OOD-dangerous against ID-safe) within 0.01 of 3 s and alarms sooner on spliced
  transitions (lower median). At 1.0 s the AUROC falls by more than 0.02, as the retrained 1 s model's did in E31.
- **H3, the SAE is a usable basis.** With 256 features and 8 active per sample: at most 10% of the hidden state's
  variance left unexplained on the validation participants, and less than PCA leaves with 8 components; at least 60% of
  features recur across the three SAE seeds (decoder cosine ≥ 0.9); and with the SAE's reconstruction in place of the
  hidden state, the Mahalanobis AUROC stays within 0.01.
- **H4, few features carry the evidence.** The 10 features with the largest attribution gap between dangerous and
  ID-safe windows (chosen on the training participants) carry at least half of that gap on the validation
  participants. Knocking them out lowers the Mahalanobis AUROC by at least 0.05 and by more than any of 20 random sets
  of 10 features.
- **H5, they respond early.** On spliced ID-safe to dangerous transitions, the summed activation of those 10 features
  raises an alarm within 0.5 s for at least 80% of transitions, with a lower median than the 3 s window-level
  Mahalanobis score at the same false-alarm rate. A plain Mahalanobis distance on the hidden state is the baseline:
  if it does as well, the SAE is not needed for the fast path, only for explaining it.

Added 2026-12-20, before the run. The thresholds are proposals to confirm before it.

- **H6, the state can be carried.** With the LSTM run on from 3 s before the window, the hidden state at the window's
  end is within 10% (relative RMS) of the deployed one, and the 3 s Mahalanobis AUROC (OOD-dangerous against ID-safe)
  with refitted novelty scores stays within 0.01 of the deployed one.
- **H7, the dangerous call is not the LSTM-VAE's.** On spliced ID-safe to dangerous transitions, at the same
  false-alarm rate: holding the TCN-VAE latent at its value before the transition lowers the share of transitions on
  which the trees' p(dangerous) alarms by at least 20 points, and holding the two novelty scores lowers it by less
  than 10. The 0.5 s median delays that alarm by 0.15 to 0.35 s (median over transitions).
- **H8, the regime survives a 2 s LSTM-VAE window.** With the trees refitted, a 2.0 s window keeps the macro F1 within
  0.01 of the 3 s refit and sends no more than 0.5 points more dangerous windows to JME 1.0. Trees without the two
  novelty scores lose less than 0.02 macro F1.

## Method

One command per seed: `.venv/bin/python deployment/analyze_d13.py --seeds 0 1 2`. It reads
`data/processed_nature/ae` and each run's `best.pt` and `latents.npz`.

**Data.**

- *Novelty fits:* the deployed fit windows (75% of each run's exported ID-safe training windows, as notebook 05 and the
  E42 bundle), re-encoded at each window length.
- *Evaluation sample:* 1,000 in-task windows per controller class from the validation participants.
- *SAE fit:* 2,000 in-task windows per class from the training participants, every 5th hidden state (about 720,000
  vectors of 64). All three classes are included: the LSTM-VAE was trained on ID-safe only, and the question is what its
  hidden state does on the rest.
- *Feature choice:* a second sample of 1,000 per class from the training participants.

**Transitions.** Two kinds, both on the validation participants.

- *Rest to task:* the bout's own onset, kept only where the window one stride earlier ended outside the task, so the
  onset is known to 50 ms. Every recording holds one task, so this is the only real transition in the dataset. E31
  found it saturated (median 0.0 s): the rest before a task is itself unfamiliar to a model trained on walking.
- *ID-safe to task (spliced):* 6 s of a person's steady ID-safe movement followed by the first 3 s of one of their
  dangerous bouts. This is the transition the exo has to catch. The step at the cut is removed by shifting what follows
  by the difference, fading out over 100 ms, and the hip velocity after the cut is recomputed from the spliced angle
  with the filter's state carried across it (on unspliced windows the recomputed channel matches the recorded one to
  4e-5 deg/s; the largest difference before each cut is in `d13_summary.json`). The first 3 s are context for the
  carried state and the median; the timed spans start with the 3 s before the cut. The same cut onto another ID-safe
  bout is the control for what the cut alone does. Up to 60 bouts per class, 3 splices each.

Every evaluated window has 3 s of valid signal of the same recording before it (98% of in-task windows do), so the
deployed and the carried-state arm read the same windows.

**Alarm calibration.** Every timed detector gets its threshold the same way: 5% of 2 s spans of steady ID-safe
movement (training participants, at least 3 s into a bout) may raise an alarm. Latency is the time from the transition
to the first value above the threshold within 2 s. Window-level scores are read every 50 ms without the 0.5 s median,
which belongs to the classifier and adds the same delay to every option (part D measures it). The hypotheses are read
at 5%. Every latency is also reported at 1% and 10% (`d13_onset.csv`, `d13_latency.csv`), since the order of two
detectors can change with the threshold; with 300 calibration spans the 1% level rests on three of them.

**Spread across participants.** `d13_per_person.csv` holds each AUROC of part A per validation participant, and
`d13_latency.csv` the smallest and largest per-participant median latency beside the pooled one. A margin of 0.01 is
read against that spread, not against the pooled number alone.

**Part A, window length** (`d13_truncation.csv`). The deployed weights on the newest 1.0, 1.6, 2.0, 2.4 and 3.0 s of
each window, and the E31 1 s model on 1.0 s. Per length: AUROC of Mahalanobis and posterior variance (dangerous against
ID-safe, and all unfamiliar against ID-safe), latency on both kinds of transition, the end state's distance from the
3 s one, and the encode time on the laptop.

*State carried* (encoder `deployed weights, state carried`): the same weights and lengths, but the LSTM has run on from
3 s before the 3 s window and only the newest 1.0 to 3.0 s of hidden states are pooled, with the novelty scores
refitted the same way. A short pooled window with a carried state separates two things a truncated window mixes: the
LSTM starting at rest, and less signal in the latent. Its encode time is one 50 ms tick of a never-reset recurrence
(10 new samples), not a whole window.

**Part B, the SAE** (`d13_sae_quality.csv`). TopK SAEs (`sae_model.py`: the 8 largest pre-activations kept, decoder
columns at unit norm, an auxiliary loss for dead features) with 128, 256 and 512 features, 3 seeds each, on the layer-2
hidden state. The measures are those of H3.

**Part C, the features** (256 features, SAE seed 0).

- *Attribution* (`d13_features.csv`): each feature's exact share of the squared Mahalanobis distance per window; the
  gap between dangerous and ID-safe windows; how often it is active per class; its top task; where in the window it is
  active; its best match in the other seeds.
- *Latent steps* (`d13_attribution_steps.csv`): each of the 8 latent steps' share of the distance, per class, and at
  0.0 to 2.0 s into each kind of transition.
- *Knockout* (`d13_knockout.csv`): the top 10 features removed, against 20 random sets of 10 and the 10 most active
  features.
- *Timing* (`d13_onset.csv`): per transition and detector. The per-sample detectors are the summed activation of the
  top 10 features and the hidden state's own Mahalanobis distance, each as a 100 ms causal mean, read from the window
  that ends 2 s after the transition (1 s of context before it).
- *Supervised probe:* a third per-sample detector, the hidden state's projection on Fisher's linear discriminant
  between dangerous and ID-safe hidden states of the training participants. The SAE's features are found without
  labels; this is what one labelled direction does with the same hidden state. If the top 10 features fall well short
  of it, the SAE is missing evidence that is in the hidden state.

**Part D, the layer stage by stage** (`analyze_d13_layer.py`; `d13_layer_onset.csv`, `d13_layer_latency.csv`). The
deployed bundle and both encoders on the same transitions and calibration spans as part A, with the rhythm features
computed from each window as on the device (they match the stored ones to 6e-8; the run fails if they do not). Timed
per transition: the two novelty scores, the trees' p(dangerous), the same after the 0.5 s median, and *u* before and
after the median, each calibrated on the steady ID-safe spans as above. The deployed decisions (*u* reaching cutoff 1:
the JME leaves 1.0; cutoff 2: exo off) are timed at the bundle's own cutoffs, with the share of calibration spans that
reach them in place of a chosen false-alarm rate. Three counterfactuals: p(dangerous) with the TCN-VAE latent, the
novelty scores or the rhythm features held at their value in the window that ends at the transition.

**Part E, the trees per LSTM-VAE window** (`d13_refit.csv`). Per window length, for the deployed and the carried-state
arm: the novelty fit and the trees (the deployed settings) refitted on every 10th window of the training participants
(0.5 s apart, without the novelty fit's own windows) and scored on every 10th window of the validation participants.
Each validation participant's two *u* cutoffs are chosen on the other three. No median (it is the same for every
length), so the reference is the 3 s row of this table, not the bundle's published scores. One more row: trees without
the two novelty scores.

**Lab exo, without labels** (`--lab`; `d13_lab_lags.csv`). The lab recordings have no onsets known to the precision
latency needs, so nothing is timed against an onset. Per rise of the unsmoothed *u* through a deployed cutoff after
0.5 s below it: how long until the median-smoothed *u* follows, and for how long the Mahalanobis score had already been
above its Nature-calibrated threshold. This is the median's delay and the stage order on real transitions. Run on
`data/offline_from_jae/HIP006.csv` (D12's recording; still bout 1.0 to 3.5 s). D09's recording is refused by the
present calibration (standing hip angle and thigh tilt outside the limits set since), so it is not used.

## Result

Pending the run on the data.

## Conclusion

Pending. What each outcome would mean:

- **H2 holds:** shorten the deployed window to the shortest length that keeps the AUROC. The novelty fits and the
  boosted trees were fitted on 3 s scores, so the bundle is refitted at that length (`export_awareness.py`) and D07's
  real-window check repeated. The LSTM's cost should fall with the window too, most as a TensorRT engine, where D05
  found the recurrence unrolled step by step; to be timed on the Jetson.
- **H2 fails but H5 holds:** keep the 3 s window for accuracy and add a fast path for OOD-dangerous read from the
  hidden states the encoder already computes, at no extra encoder cost. If the plain hidden-state distance matches the
  SAE features, use it.
- **Neither holds:** the evidence needs the long window with these weights. Train the LSTM-VAE at 1.5 s and 2 s, the
  lengths E31 skipped.
- **H6 holds:** the window stops being the question. A runtime that keeps the LSTM's state costs 10 samples per tick
  and has a hidden state at every sample, so the fast path of H5 comes for free; the device needs a state-carrying
  encoder and D07's check repeated.
- **H7 holds:** none of the above speeds up the regime by itself. The delay sits in the TCN-VAE path and the median, so
  the next experiment is the same truncation on the TCN-VAE and the asymmetric filter on *u* (next step 8).
- **H8 fails:** a shorter LSTM-VAE window costs the regime decision even where the novelty scores keep their AUROC;
  keep 3 s for the trees and use the short path only as an early cut-off.

## Caveats

- The spliced transitions are constructed. The cut is smoothed and the hip velocity recomputed across it, but the IMU
  channels still change within 100 ms and a real change of movement is not instantaneous. The ID-safe control measures
  the cut's own effect. The lab-exo check has real transitions but no labels, so it gives stage lags, not latencies.
- The carried state has 3 s of context, not an endless stream. If H1 fails, 3 s may not be enough to stand in for one.
- Part E scores every 10th window without the median, on four validation participants with cutoffs chosen on three.
  Its rows compare with each other, not with E42's test scores.
- The trees are the deployed head. E48 (set up, not run) tests a smooth head and a regime-shaped TCN-VAE in their
  place; parts D and E would be repeated on whichever head E48 keeps.
- A shorter window with the same weights puts fewer samples in each latent step than the heads were trained on. A
  retrained model at that length may do better or worse than the truncated one.
- SAE features depend on the dictionary size and the seed. Only features that recur across seeds and survive the
  knockout against random sets should be read as findings.
- Labels are the task-based controller classes the deployed bundle was fitted on, not the per-JME regime labels of E45.
- Few dangerous bouts: with four validation participants, per-bout shares move in coarse steps. The counts are in
  `d13_summary.json`.
- Encode times are the laptop's. The Jetson's come from `latency_budget.py` once a length is chosen.
