# E47: The leave-task-out sweep under E45's labels, with the JME's features as a classifier arm

| Field | Value |
|---|---|
| ID | E47 |
| Date | 2026-12-03 (set up) |
| Dataset | Nature 2024 (14 training participants; the 8 others scored leave-one-participant-out) |
| Status | Complete (2026-12-03: encoders job 65966557, fits 65966561, summary 65966563; 153 encoder runs and 96 fits, none failed) |
| Sources | E43 (the sweep), E45 (the labels), E46 (the JME-feature arm and its scoring) |
| Code | `ml/nature/awareness/relabel_data.py` (the arrays with E45's regimes); `loto.py` (`train`, output folder from `HIPEXO_LOTO_RUNS`); `jme_probe.py --setup e47` (`fit`, `summary`); `slurm/push_e47.sh`, `slurm/submit_e47.sh` (reusing `loto_train.sbatch`, `jme_probe_fit.sbatch`, `jme_probe_summary.sbatch`); results `ml/nature/awareness/results/e47_*.csv`, `e47_meta.json` |

## Hypothesis

E43 held each task out of every stage, but under E18's hand-set regimes; E45 replaced those with regimes read from the
JME's own per-task performance, and nothing has been retrained since. E46 then found that the frozen JME's features
help the classifier place unseen tasks, against encoders that were still trained for E18's classes.

1. **Baseline (arm A).** With the encoders, classifier and cutoffs all retrained under E45's labels, the pipeline
   should again put an unseen task near the movement it resembles. Expectation: it no longer fails safe for unseen
   stairs (dangerous for this JME, and it looks like walking), as E46 already showed with the old encoders.
2. **JME features (arm B).** If E46's gain was real and not an artefact of mismatched encoders, arm B should still
   beat arm A when both use encoders trained for these labels.

## Method

- **Labels:** E45's for `nature_bilateral_aug` (13 ID, 10 OOD-safe, 3 dangerous: step-ups, lunges, stairs), written into
  a copy of the awareness arrays by `relabel_data.py` (data version `2ada8ca1cb081c76`; base `a1af7bf8ab64f99d`). Every
  stage reads its regimes from that copy.
- **Folds:** E43's: nothing held out, each of the 26 tasks, each of the 5 families; 3 seeds.
- **Per fold, as E43:** the TCN-VAE (ID + OOD-safe, 3 s + spectral, β 128) retrained without the fold's tasks; the
  LSTM-VAE (ID, 3 s raw, β 1) retrained when the fold holds an ID task, else the `none` fold's run. Encoder settings
  are E43's, unchanged. 153 encoder runs (96 TCN-VAE, 57 LSTM-VAE; E43 had 117, because ID now has 13 tasks).
- **Classifier arms, as E46** (same boosted tree, tasks held out, 0.5 s causal median):

  | Arm | Classifier inputs |
  |---|---|
  | A | the 41 awareness features, from the fold's own encoders |
  | B | A + the frozen JME's 160 features (E46's embeddings, reused) |
  | E | the JME's 160 features alone |

- **Participants, as E46:** trees on the 14 training participants; the other 8 scored leave-one-participant-out (cutoffs
  on seven, seen tasks only, applied to the eighth).
- **Metrics:** E46's (notebook 15's summary per fold kind, mean ± SD over seeds, and per participant).
- **Pass rule for arm B, fixed before the run (E46's):** for held-out tasks, the OOD-safe vs dangerous AUROC rises over
  arm A by more than the larger seed SD, the per-participant difference is positive for at least 7 of 8 people, and none
  of dangerous-to-JME-1.0, safe switched off, ID given JME 1.0 gets worse by more than its seed SD. The same is reported
  for held-out families.
- **What follows from it:** if B passes here too, the JME's features go into the classifier, and a VAE conditioned on
  them is worth building only to beat B. If B fails, E46's gain was the encoder mismatch and the idea is dropped.
- **Cluster:** `submit_e47.sh --first` runs one TCN-VAE, one LSTM-VAE and their fit, to be checked with `jobstats`
  before `--rest`. Estimated from E43 and E46: about 65 GPU-hours (TCN-VAE 35 min, LSTM-VAE about 12 min with three
  times the ID windows), 32 CPU-hours of fits, and about 40 GB of encoder exports, written to lab storage
  (`runs_loto_e45`), not the home quota.

## Open decisions (Darius)

1. **Which JME's labels.** `nature_bilateral_aug`, as E46. `ft_nature_bilateral_aug` is the deployment candidate; its
   labels differ on stairs (OOD-safe), backward walking (dangerous) and push (ID), and would need its own embeddings.
2. **Encoder early stopping** still uses the 4 validation participants (reconstruction loss only, no regime enters), as
   in E43. Moving it to a slice of the 14 needs a trainer change and is not in this setup.
3. **Encoder settings** are E43's although the ID set changed from 4 walking tasks to 13 that include lifting, tug of
   war and cutting; the LSTM-VAE's "familiar" now means those 13.

## Result

OOD-safe vs dangerous AUROC, mean ± SD over 3 seeds (`results/e47_summary.csv`; git `6a6f950-dirty`, data version
`2ada8ca1cb081c76`):

| Arm | Seen tasks | Held-out task | Held-out family |
|---|---|---|---|
| A: awareness features, retrained encoders | 0.932 ± 0.009 | 0.707 ± 0.036 | 0.693 ± 0.033 |
| B: A + JME features | 0.973 ± 0.004 | 0.753 ± 0.020 | 0.798 ± 0.009 |
| E: JME features alone | 0.955 ± 0.004 | 0.688 ± 0.010 | 0.785 ± 0.011 |

- **Arm B passes its rule on both fold kinds.** Held-out tasks: +0.046 against a seed spread of 0.036, better for 7 of 8
  people (BT09 is level, 0.739 to 0.734). Held-out families: +0.105 against 0.033, 8 of 8. No guardrail gets worse.
- **Retraining the encoders under E45's labels helped arm A on held-out tasks** (0.658 in E46 to 0.707) but not on
  families (0.689 to 0.693), so E46's gain was not the encoder mismatch.
- **Arm E against arm A:** the JME's features alone are below the VAE pipeline on held-out tasks (0.688 against 0.707,
  inside A's seed spread) and well above it on held-out families (0.785 against 0.693). Per person on tasks, E is
  below A for 4 of 8 and at chance for BT12 (0.495).
- **Guardrails, held-out tasks (A / B / E):** dangerous given JME 1.0 20.0 / 15.8 / 21.6%; dangerous switched off
  30.7 / 42.8 / 37.8%; safe switched off 3.3 / 2.5 / 2.8%; ID given JME 1.0 71.4 / 74.4 / 74.5%.
- **The three dangerous tasks when unseen** (share given JME 1.0, A / B / E): step-ups 0.9 / 0.5 / 3.2%; lunges
  22.2 / 16.5 / 22.9%; stairs 43.2 / 42.5 / 50.0%. Stairs is switched off for 24 / 23 / 11% of windows.
- **Hypothesis 1 holds only in part:** the pipeline no longer fails safe for unseen stairs, as expected, and what it
  does instead is give it full assistance for over 40% of windows in every arm.

**Baselines without a VAE** (`baselines_e45.py`; same folds, labels and leave-one-participant-out cutoffs; nothing here
needs the sweep). OOD-safe vs dangerous AUROC, mean ± SD over seeds:

| Baseline | Seen tasks | Held-out task | Held-out family |
|---|---|---|---|
| E36's gait-phase ensemble (Ψ), not retrained | 0.440 ± 0.026 | 0.440 | 0.440 |
| Regime classifier on the 7 rhythm features | 0.816 ± 0.001 | 0.614 ± 0.006 | 0.490 ± 0.001 |

- The ensemble falls from 0.78 (E18's labels, E36) to below chance: Ψ tracks distance from the gait cycle, and E45's
  dangerous set holds stairs (cyclic) while its safe sets hold non-cyclic tasks. Unseen stairs gets JME 1.0 for 88.5% of
  windows; about 1% of lunges and step-ups are switched off. ID vs OOD-safe stays at 0.831.
- Its numbers do not change with the fold: it was fitted on E18's four walking tasks only, so the fold moves the cutoffs
  alone.
- The classification baseline is arm E (the JME's features alone), scored by the sweep.

## Conclusion

The JME's features go into the regime classifier (arm B): the gain survives encoders trained for these labels, on tasks
and on families, across people. Against the baselines the order on unseen movement is B, then A and E (A ahead on
single tasks, E ahead on families), then the rhythm classifier, then the ensemble (below chance). The VAE pipeline's
case for generalisation is therefore narrow: it beats the ankle paper's ensemble clearly, but a plain classifier on the
frozen JME's features matches it on unseen tasks and beats it on unseen families, and the two together are best.

Unseen stairs is not solved by any arm. It looks like walking to every input here and is dangerous only by the JME's
error, so it needs a signal of the JME's own failure (the forecaster stage) rather than a better encoder.

Next: a VAE conditioned on the JME's features is worth building only if it beats arm B; whether arm E's family result
holds when the JME itself has not trained on the held-out tasks is the caveat to close first.

## Caveats

- **The frozen JME trained on every task,** including each fold's held-out one (as E46). Holding tasks out of the JME
  too would need it retrained per fold.
- E45's labels were derived from the same 8 people this is scored on.
- Three dangerous tasks: a dangerous fold leaves two to learn from.
- The latent-neighbour analysis of E43 (`loto.py neighbours`) is not part of this run; the encoders it needs will exist.
- Not comparable number for number with E43: the labels, the scored people (8 leave-one-out, not 4) and the cutoff
  rule differ. E46 is the comparison for arm B.
