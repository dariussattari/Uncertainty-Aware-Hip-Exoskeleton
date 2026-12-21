# D13: Where in its 3 s window does the LSTM-VAE find a dangerous movement, and can the window be shorter?

| Field | Value |
|---|---|
| ID | D13 |
| Date | 2026-12-16 (set up; hypotheses and metrics written before the first run on the data). Extended 2026-12-20, also before it: parts D and E, the carried-state arm, H6 to H8 |
| Dataset | Nature 2024: training participants (SAE fit, feature choice, alarm calibration) and the 4 validation participants (everything reported). Test participants untouched |
| Status | Run 2026-12-20 on the laptop, seeds 0 to 2 (code at git 30e8529; the results say 30e8529-dirty because this write-up was being edited while it ran; data version a1af7bf8ab64f99d, MPS; three complete runs gave identical tables). Before it: On 2026-12-20 both scripts were started once on the real files with a few hundred windows, to a scratch folder, only to see that they run; no number from it was read or kept |
| Sources | Next step 7 in `EXPERIMENTS.md` (faster OOD-dangerous response); E31 (LSTM-VAE at 1 s and 3 s; rest-to-task latency 0.0 s); E38 (the tree leans on the LSTM-VAE's two novelty scores for ID-safe and on the TCN-VAE latent for OOD-dangerous); E42 (the deployed bundle); D05, D07 (LSTM-VAE encoder 4.0 ms in PyTorch, 14 ms as a TensorRT engine) |
| Code | `deployment/analyze_d13.py` (parts A to C), `analyze_d13_layer.py` (parts D and E, the lab-exo check), `analyze_d13_tcn.py` (part F), `sae_model.py`, `test_d13.py`; results `deployment/results/d13_*.csv`, `d13_summary.json`, `d13_layer_summary.json`; SAE weights `deployment/artifacts/d13/` (git-ignored) |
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

Added 2026-12-20 for part F, after parts A to E were read and before part F ran on the data.

- **H9, the TCN-VAE's window can shrink to 2 s, not to 1 s.** With the trees refitted on the TCN-VAE latent of the
  newest 2.0 s (rhythm features and LSTM-VAE at 3 s), the macro F1 stays within 0.01 of the 3 s refit and no more than
  0.5 points more dangerous windows go to JME 1.0. At 1.0 s the macro F1 falls by more than 0.02.
- **H10, the rhythm features are the part that needs the time.** Rhythm features from 2.0 s (TCN-VAE at 3 s) cost
  more macro F1 than the TCN-VAE at 2.0 s does (rhythm features at 3 s).
- **H11, a 2 s layer switches off sooner.** With every part at 2.0 s, the smoothed *u* reaches the exo-off cutoff
  within 3 s of the cut on at least 50% of spliced dangerous transitions (13% with the deployed bundle), on no more
  than 5% of the control splices, and the macro F1 stays within 0.02 of the 3 s refit.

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

**Part F, the regime path shortened** (`analyze_d13_tcn.py`; `d13_tcn_refit.csv`, `d13_tcn_onset.csv`,
`d13_tcn_latency.csv`). Added after parts D and E showed that the exo-off decision waits on the TCN-VAE latent and
the rhythm features. The TCN-VAE's encoder is causal convolutions with left zero padding and the same mean over 8
segments, so the deployed weights encode the newest 1.0 to 3.0 s as the LSTM-VAE's do. *Carried*: the convolutions
run on from 3 s before the window, real history in place of the padding a deployed window starts on (the receptive
field is 1,021 samples, longer than the window). The rhythm features are computed from the newest 2.0 or 2.4 s; not
shorter, since the stride search runs to lags of 1.6 s. They feed the trees and the TCN-VAE's 7 held channels. Arms:
the TCN-VAE alone shorter, carried, the rhythm features alone shorter, both, and the whole layer (LSTM-VAE too) at
2.4 and 2.0 s. Per arm the trees are refitted and scored as in part E, and the refitted layer is run over the spliced
transitions to 3 s after the cut, with the cutoffs chosen without the transition's participant. The carried arms are
scored and not timed (a splice has no history before its context).

**Lab exo, without labels** (`--lab`; `d13_lab_lags.csv`). The lab recordings have no onsets known to the precision
latency needs, so nothing is timed against an onset. Per rise of the unsmoothed *u* through a deployed cutoff after
0.5 s below it: how long until the median-smoothed *u* follows, and for how long the Mahalanobis score had already been
above its Nature-calibrated threshold. This is the median's delay and the stage order on real transitions. Run on
`data/offline_from_jae/HIP006.csv` (D12's recording; still bout 1.0 to 3.5 s). D09's recording is refused by the
present calibration (standing hip angle and thigh tilt outside the limits set since), so it is not used.

## Result

Three seeds (the three deployed candidates), mean ± std across them; validation participants BT09, BT12, BT13, BT21.
Two things were added after the first complete run and before this one, because of what it showed: the deployed
decisions on spliced transitions are also timed to 3 s after the cut (within 2 s the smoothed *u* never reached the
exo-off cutoff), and each splice records its source task (the control splices alarmed as often as the dangerous ones).
The numbers that both runs share are identical.

**What the transitions can and cannot show.** Read this before any latency below.

- Only tug of war has dangerous bouts long enough to splice: 7 bouts of 4 people, 21 spliced transitions. Rest to task
  has 14 dangerous bouts, and every detector alarms on them at 0.0 s because the rest before a task is itself
  unfamiliar (as E31 found).
- The cut alarms by itself. On the control (ID-safe cut onto ID-safe) the 3 s Mahalanobis score alarms on 67 ± 4% of
  splices at a threshold that 5% of unspliced spans reach, and the deployed *u* leaves JME 1.0 on 92 to 98%. The same
  task on both sides of the cut alarms as often as two different ones (66% against 68%), so it is the cut (a jump in
  gait phase), not a change of task.
- So a spliced latency says how soon a window with a discontinuity in it scores as unfamiliar. It is evidence about a
  dangerous movement only where the dangerous splices differ from the control: the Mahalanobis alarm share (100%
  against 67%), the trees' p(dangerous) (92% against 44%), and the exo-off decision.

**Part A, window length.**

| LSTM-VAE on | AUROC dangerous, Mahalanobis | AUROC unfamiliar | End state vs 3 s (rel. RMS) | Spliced dangerous: alarm, median | Control: alarm | Encode here (ms) |
|---|---|---|---|---|---|---|
| 3.0 s (deployed) | 1.000 ± 0.000 | 0.966 ± 0.006 | 0 | 100%, 0.55 s | 67% | 12.7 |
| 2.4 s | 1.000 ± 0.000 | 0.965 ± 0.004 | 0.11 ± 0.07 | 100%, 0.43 s | 71% | 10.2 |
| 2.0 s | 0.999 ± 0.001 | 0.963 ± 0.004 | 0.15 ± 0.06 | 100%, 0.40 s | 69% | 8.6 |
| 1.6 s | 0.998 ± 0.001 | 0.959 ± 0.002 | 0.18 ± 0.08 | 100%, 0.33 s | 71% | 7.0 |
| 1.0 s | 0.986 ± 0.014 | 0.942 ± 0.007 | 0.25 ± 0.10 | 97%, 0.30 s | 67% | 4.7 |
| state carried, 3.0 s pooled | 1.000 ± 0.000 | 0.966 ± 0.007 | 0.14 ± 0.07 | 100%, 0.50 s | 71% | 0.8 per tick |
| state carried, 1.0 s pooled | 0.991 ± 0.008 | 0.945 ± 0.005 | 0.14 ± 0.07 | 97%, 0.27 s | 68% | 0.8 per tick |
| trained at 1 s (E31) | 0.795 ± 0.050 | 0.720 ± 0.051 | | 2% | 11% | 4.7 |

- **H1 fails.** The newest second leaves the end state 16%, 24% and 36% (by seed) from the 3 s one, not within 10%.
  The LSTM remembers more than a second.
- **H2 holds for 2 s and fails for 1 s, in the good direction.** At 2.0 s the AUROC is within 0.001 and the spliced
  median falls from 0.55 to 0.40 s. At 1.0 s the AUROC falls by 0.030, 0.005 and 0.007 (by seed), more than 0.02 in one
  seed of three. Across participants the 1.0 s AUROC is 0.982 to 0.988, the 2.0 s one 0.999 to 1.000. The control
  alarms equally at every length, so the faster alarm is a faster response to the cut as well.
- **The 1 s model of E31 is far worse than the 3 s weights on 1 s** (0.795 against 0.986) on this score. Its encoding
  here matches the latents its run stored (to 0.004), and Mahalanobis on those gives the same. E31's 0.924 was the best
  score chosen on validation (mostly LOF), so it is not the number to compare with. Truncating beats retraining.
- **H6 holds on the scores and fails on the state.** With the state carried the AUROC is unchanged at every length,
  but the end state is 9%, 11% and 21% from the reset one: 3 s after a reset the LSTM has not forgotten how it
  started. One tick of a never-reset recurrence costs 0.8 ms here against 12.7 ms for a 3 s window.

**Parts B and C, the sparse autoencoder** (256 features, 8 active).

- **H3 fails on stability.** The SAE leaves 3.4% of the hidden state's variance unexplained on the validation
  participants (PCA with 8 components: 20%), and the Mahalanobis AUROC through its reconstruction is 0.9998. But 5% of
  features recur across the three SAE seeds (128 features: 6%; 512: 3%); the bar was 60%. The dictionary reconstructs
  the state and is not a fixed set of directions, so single features should not be named.
- **H4 fails.** The 10 features chosen on the training participants carry 48%, 51% and 43% of the attribution gap
  (bar: half). Knocking them out lowers the AUROC by 0.008, 0.003 and 0.015 (bar: 0.05), which is more than any of
  20 random sets (at most 0.002). The evidence is spread over many features.
- **H5 fails.** On spliced dangerous transitions the 10 features alarm within 0.5 s on 2% (bar: 80%) and within 2 s
  on 33%. The hidden state's own per-sample distance: 33% within 0.5 s, 78% within 2 s. The supervised probe: 43% and
  90%. The 3 s window score: 52% and 100%. No per-sample read of the hidden state is
  faster than the window score, a labelled direction included, so there is no fast path in this encoder.
- Attribution over the 8 latent steps behaves as it should: 0.5 s after a splice the newest step carries 58 to 64% of
  the distance, and the share moves back through the window as the movement fills it.

**Part D, the layer stage by stage** (spliced transitions; latency medians over the transitions that alarm).

| Stage | Dangerous: alarm within 2 s, median | Control: alarm |
|---|---|---|
| LSTM-VAE Mahalanobis, 5% | 100%, 0.55 s | 67% |
| p(dangerous), trees, 5% | 92%, 1.47 s | 44% |
| p(dangerous) after the median, 5% | 78%, 1.56 s | 42% |
| p(dangerous), TCN latent held | 32% | 10% |
| p(dangerous), novelty scores held | 44% | 30% |
| p(dangerous), rhythm features held | 46% | 14% |
| JME leaves 1.0, raw *u*, deployed cutoff | 100%, 0.35 to 0.40 s | 97% |
| JME leaves 1.0, smoothed *u*, deployed cutoff | 100%, 0.55 to 0.60 s | 94% |
| Exo off, raw *u*, deployed cutoff 0.86 | 2% (within 3 s: 19%, 2.65 s) | 0.4% |
| Exo off, smoothed *u*, deployed cutoff 0.86 | 0% (within 3 s: 13%, 2.9 s) | 0% |

- **The exo-off decision needs about the whole window.** Three seconds after a cut onto tug of war, when every sample
  in the window is dangerous, the smoothed *u* has reached the exo-off cutoff on 13% of transitions and the raw *u* on
  19%. The first response (JME leaves 1.0) comes at 0.55 to 0.60 s, but the control shows that the cut does that.
- **H7 fails as written.** Holding the TCN-VAE latent lowers the p(dangerous) alarm share by 60 points (bar: at least
  20), but holding the novelty scores lowers it by 48 (bar: under 10) and holding the rhythm features by 46. The
  dangerous call needs all three inputs to move, not the TCN-VAE alone. The trees' p(dangerous) follows the LSTM-VAE's
  alarm by 0.85 to 1.05 s (paired, by seed).
- **The median costs 0.20 s** on the JME-leaves decision (paired median, every seed), inside the predicted 0.15 to
  0.35 s, and 0.05 to 0.15 s on the calibrated p(dangerous) alarm. Of steady ID-safe 2 s spans, 4 to 12% leave JME 1.0
  at the deployed cutoff after the median and 9 to 17% before it.
- **Lab exo** (`HIP006.csv`, 5 to 11 rises of the raw *u* through cutoff 1 per seed, none through cutoff 2): the
  smoothed *u* follows 0.25 s later (median, every seed) and on 1, 1 and 5 rises not within 2 s, which are rises the
  median removes. The Mahalanobis score was not above its Nature-calibrated threshold at any of them (median 0 s).

**Part E, the trees refitted per LSTM-VAE window** (17,066 validation windows, no median).

| LSTM-VAE window | Macro F1 | Recall, dangerous | Dangerous sent to JME 1.0 | Safe switched off | Macro F1, worst participant |
|---|---|---|---|---|---|
| 3.0 s | 0.881 ± 0.003 | 0.819 | 0.05% | 1.73% | 0.847 |
| 2.0 s | 0.881 ± 0.005 | 0.821 | 0.05% | 1.73% | 0.846 |
| 1.0 s | 0.880 ± 0.003 | 0.815 | 0.02% | 1.61% | 0.847 |
| state carried, 3.0 s | 0.878 ± 0.010 | 0.812 | 0.08% | 1.73% | 0.846 |
| state carried, 1.0 s | 0.882 ± 0.005 | 0.833 | 0.00% | 1.80% | 0.855 |
| no novelty scores | 0.864 ± 0.003 | 0.816 | 0.02% | 1.66% | 0.842 |

- **H8 holds, down to 1 s.** With the trees refitted, the regime decision does not depend on the LSTM-VAE's window
  between 1 and 3 s, reset or carried: every row is within the seed-to-seed spread of the 3 s one. Dropping the two
  novelty scores costs 0.016 macro F1 (bar: under 0.02), all of it in the ID-safe and OOD-safe recalls.

## Conclusion

1. **The LSTM-VAE's window is not what makes the layer slow.** Its novelty scores survive a 2 s window untouched and a
   1 s window nearly so, the trees do not care which (H8), and it can run as a carried recurrence at a sixteenth of
   the cost. But the decision that protects the wearer, exo off, arrives about 3 s after a dangerous movement starts,
   and that time is set by the trees waiting for the TCN-VAE latent and the rhythm features, both 3 s, to fill.
2. **No fast path in the hidden state.** Neither the SAE's features, nor the state's own distance, nor a supervised
   probe beats the window score. The SAE reconstructs the state well but its features do not recur across seeds, so it
   is of no use for naming what the encoder detects either. This closes the SAE line for this encoder.
3. **Do not retrain the LSTM-VAE at a shorter window.** The 3 s weights on the newest 1 s beat the model trained at
   1 s by 0.19 AUROC.
4. **The dataset cannot time a real transition.** One spliceable dangerous task, and a cut that alarms by itself.
   Latency needs recordings on the lab exo that go from walking into a dangerous movement with the onset marked.

Next, in order: (a) the same truncation and carried-state test on the TCN-VAE and the rhythm features, since they hold
the exo-off decision; (b) the asymmetric filter on *u* (next step 8), worth at most the median's 0.20 to 0.25 s;
(c) marked walking-to-dangerous transitions on the lab exo; (d) E48's head, with parts D and E repeated on it. A
2 s or carried-state LSTM-VAE is a compute saving to take when the bundle is next refitted, not a response-time fix.

What each outcome was to mean, as written before the run:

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
