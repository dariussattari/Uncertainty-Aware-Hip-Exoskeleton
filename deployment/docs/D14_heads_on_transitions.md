# D14: Is the head the wait? Trees, an SNGP head and a convolutional head on D13's transitions

| Field | Value |
|---|---|
| ID | D14 |
| Date | 2026-12-21 (set up; hypotheses written before the run) |
| Dataset | Nature 2024, `data/processed_nature/ae`; validation participants BT09, BT12, BT13, BT21 |
| Status | **Set up, not run** |
| Sources | Conversation of 2026-12-21, after D13 part H: "could it be that using a tree is the reason", and the proposal of a convolutional classifier at the end; E48's SNGP head (`ml/common/models/regime_head.py`, brought over from the E48 branch unchanged) |
| Code | `deployment/analyze_d14_heads.py`; its check is in `deployment/test_d13.py` |
| Results | `deployment/results/d14_refit.csv`, `d14_delay.csv`, `d14_summary.csv`, `d14.json`, `d14_run.log` |

## Question

[D13](D13_lstm_vae_window_and_sae.md) part G found that out of walking, exo off comes 2 to 3 s after a short dangerous
movement begins, and part H that refitting the boosted trees with spliced transitions in their training set brings sit
to stand to 0.87 s and ball toss to 0.93 s, for 0.011 macro F1. Step ups stayed at 2.84 s: the class is named in 0.5 s
but *u* does not hold above the exo-off cutoff. Is any of what is left the head's?

## Method

Everything not listed is D13 part H's: the deployed encoders (nothing in them is retrained), the training and
validation windows, the 23,540 transition windows of the training participants, part G's spliced onsets, the control,
walking cut onto OOD-safe tasks, the 0.5 s median, each validation participant's two cutoffs chosen on the other
three, and the split of the response time into evidence, margin and median. Seeds 0, 1, 2 (the three bundles).

| Head | Input | What it is |
|---|---|---|
| tree | the 41 features | the deployed head, `HistGradientBoostingClassifier` (balanced, 300 iterations). The same fit as D13 part H's 3.0 s arm |
| sngp | the 41 features, standardized | E48's head with E48's settings: spectral-normalized residual MLP (width 256, 3 blocks), random-feature Gaussian-process output layer (512 features), Laplace covariance, mean-field probabilities |
| conv | the TCN-VAE encoder's outputs before the latent, 64 channels at 30 steps of 0.1 s, plus the 2 novelty scores and 7 rhythm features | two strided 1-D convolutions (32 filters; 30 to 15 to 8 steps, order of time kept), the 9 window features joined, one hidden layer of 64, dropout 0.1 |

Each head is fitted twice: on the training windows, and on them plus the transition windows.

A correction to how the convolutional head was proposed: the latent the trees read is not one pooled vector. It is 4
channels at 8 steps of 0.375 s, so the trees already see time, coarsely. What the convolutional head adds is the
encoder's 64 channels at 0.1 s, not time as such.

The two networks are trained as E48 fixed it: Adam, learning rate 1e-3, batch 1,024, class-balanced cross-entropy, at
most 40 epochs, stopped with patience 4 on two training participants held out of the fit. Standardized inputs are
clipped at ±10. The trees use every training participant, so the networks fit on two people fewer. No setting was
tuned on the validation participants, and none will be after the run.

## Hypotheses (written before the run)

- **H1, the data and not the head.** Without transitions in training, every head takes over 1.5 s (median) to exo off
  on sit to stand, step ups and ball toss.
- **H2.** With transitions, every head is under 1.5 s on sit to stand and ball toss, and the heads are within 0.3 s
  of one another there.
- **H3, the convolutional head on step ups.** With transitions it brings step ups under 1.5 s (trees: 2.84 s). This is
  the claim the head was proposed for. My expectation is that it fails: the layer also drops out of exo off between
  step-up repetitions inside their own recordings, which no head on a 3 s window is told to bridge.
- **H4, the cost.** With transitions, the sngp and conv heads are within 0.01 macro F1 of the trees on the steady
  windows and within 0.5 points on safe windows switched off, and no head's control reaches exo off on more than 1%.
- **Expectation for sngp:** no faster than the trees (it reads the same 41 features), possibly steadier on step ups.
- Tug of war is not expected to move for any head.

A head replaces the trees only if it beats them on the response time of at least one task by more than 0.3 s with H4
holding. Otherwise the trees with transitions stay the candidate.

## Result

Not run yet.

## Caveats

- Every walking-to-dangerous transition is a splice, in training and in scoring; the cut by itself moves *u*.
- The convolutional head reads the encoder before its latent, so deploying it would add an output to the TCN-VAE
  engine. Not costed here.
- One architecture and one training recipe per network, fixed in advance: a negative result for a head is for that
  configuration.
