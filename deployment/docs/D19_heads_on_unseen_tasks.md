# D19: Which head places a task it never trained on in the right regime?

| Field | Value |
|---|---|
| ID | D19 |
| Date | 2026-12-22 (hypotheses written before the full run, after a timing run on two folds; see below) |
| Dataset | Nature 2024, `data/processed_nature/ae`; the 14 training and 4 validation participants, each scored by heads that never saw them (3 folds of 6). The test participants are not scored |
| Status | Set up; not run |
| Sources | Conversation of 2026-12-22: "if there's a better classifier for matching tasks never trained on to the right category but that have features that should place it somewhere". E43, E46, E47 (leave-task-out, always with trees), D14 (heads, never on held-out tasks), E48's SNGP head (set up, not run on held-out tasks) |
| Code | `deployment/analyze_d19_unseen.py` |
| Results | `deployment/results/d19_<labelling>_summary.csv`, `_people.csv`, `_tasks.csv`, `_verdict.csv`, `.json`, `_run.log` |

## Question

E43 found that a task held out of the whole pipeline lands next to its natural neighbours in the features (overlap
0.93), yet the trees switched off only 35% of unseen dangerous windows against 83% of seen ones. E46 and E47 improved
that by adding inputs. The head was never varied on held-out tasks. Does a head that reasons by distance to the
trained tasks place an unseen task better than boosted trees do, on the same inputs?

## Method

`analyze_d19_unseen.py`, seeds 0, 1, 2, the deployed encoders and novelty fit, D16's 105 inputs (41 layer features and
64 recent-signal summaries). Steady windows only; no transition windows.

- **Heads**, all on the same windows:

  | Head | What it is | Settings |
  |---|---|---|
  | tree | the deployed head, `HistGradientBoostingClassifier` | the bundle's (balanced, 300 iterations) |
  | linear | multinomial logistic regression, the simple baseline | balanced, C 1 |
  | prototype | one Gaussian per training task with a shared covariance; a regime's probability is the summed posterior of its tasks, regimes equally likely a priori | none to set |
  | neighbours | the 50 nearest training windows vote, each vote weighted by 1 / its regime's window count | k 50, set here, not tuned |
  | sngp | E48's distance-aware head (spectral-normalized residual MLP, random-feature Gaussian-process output) | E48's, as D14 |

  Every head but the trees reads the inputs standardized on its own fit windows and clipped at 10 (D14's).
- **Folds of tasks:** E43's: nothing held out, each of the 26 tasks, each of the 5 families. A fold that would leave a
  regime without a task to train on is dropped.
- **Held out of what:** the head only. The encoders and the novelty fit are the deployed ones, trained under E18's
  classes, and they saw every task of their own training set. This is E46's set-up, not E47's (whose retrained
  encoders are on the cluster).
- **Participants:** the 18 in 3 folds of 6 (drawn once, generator seed 0). A head is fitted on the other 12
  participants' windows, every 10th window, without the fold's tasks and without the novelty fit's own windows.
- **Labellings:** the deployed one (E18's: 4 ID-safe, 18 OOD-safe, 4 dangerous tasks) and `nature_bilateral_aug`
  (E45's, used by E46 and E47: 13 ID-safe, 10 OOD-safe, 3 dangerous).
- **Cutoffs:** each participant's two *u* cutoffs are chosen on the other 17 participants' out-of-fold smoothed *u*
  (0.5 s causal median), on the fold's seen tasks, every 5th window.
- **Metrics:** E46's, over the held-out windows of all folds of a kind (task, family) and over every window of the
  fold with nothing held out (seen): AUROC of *u* for OOD-safe against dangerous (primary) and ID-safe against
  OOD-safe; dangerous windows given JME 1.0; dangerous windows switched off; safe windows switched off; ID-safe windows
  given JME 1.0. Added here: how often a window is given its own regime, averaged over the three regimes.
- **Check:** `check_heads`: an unseen cluster beside a dangerous task is given dangerous by the two distance heads; a
  fold that empties a regime is dropped; the participant folds partition 18 into three sixes.

## Pass rule (E46's, fixed before the run)

A head beats the trees on a fold kind when, for the held-out windows: the primary AUROC is above the trees' by more
than the larger of the two seed SDs; the per-participant difference is positive for at least 16 of 18 participants
(E46's 7 of 8); and none of dangerous given JME 1.0, safe switched off, ID-safe given JME 1.0 is worse than the trees'
by more than the larger seed SD.

**What follows from it.** A head replaces the trees in further work only if it passes on held-out tasks under both
labellings and its AUROC on seen tasks is within 0.02 of the trees'. Otherwise the trees stay, and the lever for
unseen tasks remains the inputs (E46, E47), not the head.

## Hypotheses (written before the full run)

Seen before these were written: a timing run of seed 0, the deployed labelling, on two folds (nothing held out, and
squats). Its seen-task AUROCs (trees 0.983, neighbours and sngp 0.972, linear 0.942, prototype 0.922) and its squats
row informed H1 and H4; no other held-out number had been seen.

- **H1, the trees are the best head on seen tasks.** Under both labellings every other head's primary AUROC on seen
  tasks is below the trees'; linear and prototype by more than 0.03.
- **H2, the trees' gap from seen to unseen is large.** Under `nature_bilateral_aug` the trees' primary AUROC on
  held-out tasks is between 0.60 and 0.78 (E46's arm A, 41 inputs, 8 other participants: 0.658).
- **H3, neighbours beats the trees on held-out tasks.** It passes the rule on held-out tasks under at least one
  labelling. The reason expected: a vote among nearby windows uses E43's neighbour structure directly, where trees
  split on single features and extrapolate each split without regard to distance.
- **H4, prototype does not.** A shared covariance over 105 inputs makes its posteriors near 0 or 1, so an unseen task
  is given whichever trained task is nearest with full confidence. It fails the rule under both labellings.
- **H5, sngp keeps unseen dangerous windows away from JME 1.0 but does not switch them off.** Its share of held-out
  dangerous windows given JME 1.0 is at or below the trees', and its share switched off is not above the trees' by
  more than 5 points: away from its training windows it flattens towards *u* = 0.5, the ramp.
- **H6, families are harder than tasks for the distance heads.** For neighbours and prototype the primary AUROC on
  held-out families is lower than on held-out tasks, under both labellings: with the family gone no near twin is left
  to vote.
- **H7, no head fixes a label that contradicts the geometry.** Under `nature_bilateral_aug`, unseen stairs
  (dangerous, and it looks like walking) is given JME 1.0 for more than 30% of its windows by every head (E47: over
  40% in every arm). Under the deployed labelling, unseen sit to stand (dangerous, beside squats) is switched off for
  under 50% of its windows by every head.

## Result

Not run.

## Caveats

- Held out of the head only. E47 showed that retraining the encoders without the task changes the trees' held-out
  AUROC (0.658 to 0.707 on tasks), so the levels here are not E47's; the comparison between heads is the result.
- Fitted on every 10th window; the deployed bundle is fitted on every window.
- Steady windows only. D15 to D18's fast switch-off was measured with every task in training and is not tested here.
- k for the neighbours head and the linear head's C are set once and not tuned; a tuned value could do better.
