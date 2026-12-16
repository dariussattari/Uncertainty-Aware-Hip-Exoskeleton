# E46: Do the frozen JME's features help the regime classifier place unseen tasks? (probe)

| Field | Value |
|---|---|
| ID | E46 |
| Date | 2026-12-03 |
| Dataset | Nature 2024 (14 training participants; the 8 others, BT09 BT12 BT13 BT21 BT07 BT15 BT19 BT22, scored leave-one-participant-out) |
| Status | Complete (run 2026-12-03, FASRC jobs 65925409, 65925412, 65931072, 65931081). Not yet written up in the research-update documents |
| Sources | Conversation of 2026-12-03 (three-stage comparison: ensemble, VAE, diffusion; whether the JME's embedding belongs in the VAE) |
| Code | `ml/nature/awareness/jme_probe.py` (`embed`, `fit`, `summary`, `tasks`, `check`); `slurm/jme_probe_{embed,fit,summary}.sbatch`, `slurm/submit_jme_probe.sh`, `slurm/push_jme_probe.sh`; `loto.get_layer_features` (split out of `loto.fit`); results `ml/nature/awareness/results/e46_*.csv`, `e46_meta.json`; fits and embeddings on the cluster's lab storage (`runs_jme_probe`) |

## Hypothesis

The regimes now mean "how well the JME estimates this task" (E45). The awareness layer reads the movement (TCN-VAE
latent, LSTM-VAE novelty, rhythm), not the estimator. The frozen JME's last hidden layer is a summary of the same
sensors organized for predicting moment, so it may say more directly whether the estimator is on familiar ground.

**If the JME's features carry regime information the awareness features lack, adding them to the regime classifier
should place tasks the classifier never saw more often in the right bin, most of all OOD-safe against dangerous**
(E43's weak spot: AUROC 0.749 for a held-out task, 35% of unseen dangerous windows switched off).

Prior expectation, written before the run: a small effect or none. The embedding is computed from the same hip and
thigh signals the VAEs read, and the JME trained on every task, so its features need not look unusual on a task held
out of the classifier.

This is the cheap test before building a VAE conditioned on the embedding (no encoder is trained here).

## Method

- **JME:** `nature_bilateral_aug` (D08: Nature-trained, both legs' hip + thigh, no pelvis), frozen, seed *s* paired with
  classifier seed *s*.
- **Embedding:** for every in-task 3 s awareness window, the JME's 80 features at the window's last sample, from its
  own 249-sample window ending there, for each leg (left mirrored, as deployed): 160 values per window.
- **Labels:** E45's per-task regimes for this JME (hip R² ≥ 2/3 ID, < 1/3 dangerous): 13 ID, 10 OOD-safe, 3 dangerous
  (step-ups, lunges, stairs).
- **Encoders:** E42's deployed TCN-VAE and LSTM-VAE runs, unchanged (trained under E18's classes; shared by all arms).
- **Arms** (same boosted tree as E42: `HistGradientBoostingClassifier`, balanced, 300 iterations, random state = seed,
  0.5 s causal median):

  | Arm | Classifier inputs |
  |---|---|
  | A | E42's 41 awareness features |
  | B | A + the 160 JME features |
  | E | the 160 JME features alone |

- **Folds:** E43's (nothing held out, each of the 26 tasks, each of the 5 families), held out of the **classifier
  only**. 3 seeds.
- **Participants:** the tree is fitted on the 14 training participants. The other 8 are scored
  leave-one-participant-out: the *u* cutoffs are chosen on seven (seen tasks only) and applied to the eighth.
- **Metrics** (as notebook 15, on each fold's held-out windows, pooled per fold kind): AUROC of *u* for ID vs OOD-safe
  and OOD-safe vs dangerous; dangerous windows given JME 1.0; dangerous switched off; safe switched off; ID given
  JME 1.0. Mean ± SD over seeds, and per participant.
- **Pass rule, fixed before the run.** Arm B helps if, for held-out tasks (fold kind `task`):
  1. the OOD-safe vs dangerous AUROC rises over arm A by more than the larger of the two arms' seed SDs, and
  2. the per-participant difference (mean over seeds) is positive for at least 7 of the 8 people, and
  3. none of dangerous-to-JME-1.0, safe switched off, ID given JME 1.0 gets worse by more than its seed SD.

  If B passes, a conditioned VAE is worth a designed experiment. If not, the conditioned VAE is dropped.
- **Checks** (`jme_probe.py check`): the embedding through the JME's own head reproduces D08's stored predictions; the
  awareness and JME window tables index the same sample stream; `loto.py check` still reproduces notebook 14.

## Result

All 96 fits completed (code `6a6f950-dirty`, data version `a1af7bf8ab64f99d`). Checks passed on the cluster. Mean ± SD
over 3 seeds, 8 people leave-one-participant-out:

| Held out | Arm | AUROC ID vs OOD-safe | AUROC OOD-safe vs dangerous | Dangerous to JME 1.0 | Dangerous switched off | Safe switched off | ID given JME 1.0 |
|---|---|---|---|---|---|---|---|
| Nothing | A | 0.965 ± 0.004 | 0.942 ± 0.005 | 1.9% | 85% | 0.5% | 90% |
| Nothing | B | **0.983 ± 0.001** | **0.970 ± 0.002** | 1.1% | 94% | 0.3% | 93% |
| Nothing | E | 0.968 ± 0.001 | 0.953 ± 0.004 | 2.2% | 90% | 0.4% | 90% |
| Task | A | 0.715 ± 0.018 | 0.658 ± 0.045 | 28.6 ± 3.4% | 37 ± 5% | 5.1% | 72% |
| Task | B | 0.752 ± 0.012 | **0.705 ± 0.024** | 21.2 ± 1.8% | 44 ± 0% | 4.6% | 74% |
| Task | E | **0.777 ± 0.001** | 0.687 ± 0.007 | 21.3 ± 1.4% | 37 ± 2% | 2.7% | 75% |
| Family | A | 0.760 ± 0.037 | 0.689 ± 0.049 | 9.1 ± 1.1% | 46 ± 5% | 12.9% | 71% |
| Family | B | 0.747 ± 0.028 | **0.789 ± 0.023** | 7.1 ± 0.7% | 44 ± 1% | 7.4% | 78% |
| Family | E | 0.758 ± 0.010 | 0.786 ± 0.011 | 12.2 ± 1.1% | 36 ± 3% | 2.8% | 82% |

- **Pass rule: arm B passes, narrowly for held-out tasks.**
  - Task: gain +0.047 against a seed spread of 0.045 (arm A's); positive for 7 of 8 people (BT09 −0.009); no guardrail
    worse.
  - Family: gain +0.101 against 0.049; positive for 8 of 8; no guardrail worse.
- **The JME's features alone (arm E) are about as good as the whole awareness layer (arm A)** on these labels, held
  out or not, and switch off less safe movement.
- **Per person** (held-out task, OOD-safe vs dangerous, B − A): BT13, BT15, BT19, BT21, BT22 gain 0.08–0.10; BT07, BT12
  gain 0.01–0.02; BT09 loses 0.01.
- **Per dangerous task held out** (share given JME 1.0 / switched off):

  | Task | A | B | E |
  |---|---|---|---|
  | step-ups | 3.5% / 70% | 0.5% / 85% | 4.3% / 59% |
  | lunges | 33% / 31% | 23% / 36% | 22% / 35% |
  | stairs | 51% / 11% | 49% / 14% | 50% / 11% |

- **Unseen stairs gets full torque about half the time in every arm.** This is most of the 21–29% of unseen dangerous
  windows at JME 1.0, against 0.02% in E43 under E18's labels (where stairs was ID).
- The JME's feature norm is about the same on training and scored people (seed 0: train 5.54, val 5.44, test 5.53), so
  by that measure the in-sample gap is small.
- Cluster: one fit task (three arms) 20 min on one core, CPU 90%, 5 GB of 8 GB.

## Conclusion

The prior expectation (small effect or none) was wrong: the frozen JME's features carry regime information the
awareness features lack, and they improve where unseen movement lands, most for a whole unseen family. The gain for a
single unseen task only just clears the seed spread, so it is a signal worth a designed test, not a settled result.

Two things limit what this says about a conditioned VAE. First, arm A's encoders were trained for E18's classes while
the labels are E45's, so part of B's gain may be A's handicap; the E43 sweep under E45's labels (needed anyway) is the
fair baseline, and arm B can ride along in its fits at no encoder cost. Second, arm B already captures the gain with
no change to the VAE; a conditioned VAE has to beat B, not A.

Separately, under E45's labels the pipeline no longer fails safe on unseen stairs: it looks like walking to every
arm, and this JME estimates it badly.

## Next steps

1. Rerun E43 under E45's labels (encoders retrained for the new classes), with arm B added to each fold's fit.
2. Decide on the conditioned VAE from that: it is worth building only if it beats arm B there.
3. Stairs: decide whether it stays dangerous for the deployed JME (`ft_nature_bilateral_aug` scores it OOD-safe), and
   test a stairs-specific signal if it does.

## Caveats

- **The JME trained on every task,** including each fold's held-out one, so this understates how unfamiliar a truly new
  movement would look to it.
- **The JME's features are in-sample on the 14 training participants** (it trained on them) and out-of-sample on the 8
  scored ones; the tree is fitted on the former. The mean feature norm per split is logged to show the size of that gap.
- **The encoders were trained under E18's classes,** not E45's: the LSTM-VAE's "familiar" set is E18's four ID tasks.
  All arms share this, so the comparison between arms stands; the absolute numbers are not E43's.
- **E45's labels were derived from these same 8 people's** JME performance.
- Holdout is at the classifier only, not the encoders (E43 held tasks out of every stage).
- Three dangerous tasks: a dangerous fold leaves two to learn from.
