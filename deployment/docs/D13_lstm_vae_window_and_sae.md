# D13: Where in its 3 s window does the LSTM-VAE find a dangerous movement, and can the window be shorter?

| Field | Value |
|---|---|
| ID | D13 |
| Date | 2026-12-16 (set up; hypotheses and metrics written before the first run on the data) |
| Dataset | Nature 2024: training participants (SAE fit, feature choice, alarm calibration) and the 4 validation participants (everything reported). Test participants untouched |
| Status | Set up: code checked on synthetic data (`test_d13.py`); run on the data pending |
| Sources | Next step 7 in `EXPERIMENTS.md` (faster OOD-dangerous response); E31 (LSTM-VAE at 1 s and 3 s; rest-to-task latency 0.0 s); E38 (the tree leans on the LSTM-VAE's two novelty scores for ID-safe); D05, D07 (LSTM-VAE encoder 4.0 ms in PyTorch, 14 ms as a TensorRT engine) |
| Code | `deployment/analyze_d13.py`, `sae_model.py`, `test_d13.py`; results `deployment/results/d13_*.csv`, `d13_summary.json`; SAE weights `deployment/artifacts/d13/` (git-ignored) |
| Runs | `notebooks/nature/model_exploration/runs/vae/lstm_vae_raw_3s_b1_fixed_s{0,1,2}` (deployed), `lstm_vae_b1_fixed_s{0,1,2}` (trained at 1 s, E31) |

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
- *ID-safe to task (spliced):* 3 s of a person's steady ID-safe movement followed by the first 3 s of one of their
  dangerous bouts. This is the transition the exo has to catch. The step at the cut is removed by shifting what follows
  by the difference, fading out over 100 ms. The same cut onto another ID-safe bout is the control for what the cut
  alone does. Up to 60 bouts per class, 3 splices each.

**Alarm calibration.** Every timed detector gets its threshold the same way: 5% of 2 s spans of steady ID-safe
movement (training participants, at least 3 s into a bout) may raise an alarm. Latency is the time from the transition
to the first value above the threshold within 2 s. Window-level scores are read every 50 ms without the 0.5 s median,
which belongs to the classifier and adds the same delay to every option.

**Part A, window length** (`d13_truncation.csv`). The deployed weights on the newest 1.0, 1.6, 2.0, 2.4 and 3.0 s of
each window, and the E31 1 s model on 1.0 s. Per length: AUROC of Mahalanobis and posterior variance (dangerous against
ID-safe, and all unfamiliar against ID-safe), latency on both kinds of transition, the end state's distance from the
3 s one, and the encode time on the laptop.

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

## Caveats

- The spliced transitions are constructed. The cut is smoothed, but the hip velocity channel is not recomputed across
  it, and a real change of movement is not instantaneous. The ID-safe control measures the cut's own effect; real
  transitions need the lab exo replays (next step 7).
- A shorter window with the same weights puts fewer samples in each latent step than the heads were trained on. A
  retrained model at that length may do better or worse than the truncated one.
- SAE features depend on the dictionary size and the seed. Only features that recur across seeds and survive the
  knockout against random sets should be read as findings.
- Labels are the task-based controller classes the deployed bundle was fitted on, not the per-JME regime labels of E45.
- Few dangerous bouts: with four validation participants, per-bout shares move in coarse steps. The counts are in
  `d13_summary.json`.
- Encode times are the laptop's. The Jetson's come from `latency_budget.py` once a length is chosen.
