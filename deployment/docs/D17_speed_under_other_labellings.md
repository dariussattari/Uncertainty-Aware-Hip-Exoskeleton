# D17: Does the speed of exo off hold under other assignments of tasks to ID-safe, OOD-safe and OOD-dangerous?

| Field | Value |
|---|---|
| ID | D17 |
| Date | 2026-12-21 (hypotheses written before the run) |
| Dataset | Nature 2024, `data/processed_nature/ae`; trees fitted on the 14 training participants, scored on the 4 validation participants (BT09, BT12, BT13, BT21), each with cutoffs chosen on the other three. The test participants are not read |
| Status | Set up; not run yet |
| Sources | Conversation of 2026-12-21, after D16: check that the speed findings hold for alternate ID-safe / OOD-safe / OOD-dangerous assignments, in case the assignment is changed |
| Code | `deployment/analyze_d17_labels.py` (labels from `ml/nature/awareness/relabel_data.py` and E45's `e45_jme_regime_labels.csv`) |
| Results | `deployment/results/d17_refit.csv`, `d17_bouts.csv`, `d17_summary.csv`, `d17_recorded.csv`, `d17.json`, `d17_run.log` |

## Question

D13 to D16 found that the trees switch the exo off fast after walking only when they are given (a) walking-to-task
transition windows in training and (b) 64 summaries of the last 0.5 s of raw signal. All of it was measured under one
assignment of the 26 tasks to the three regimes: E18's, set by hand (ID-safe: normal, incline and weighted walking,
stairs; dangerous: sit to stand, ball toss, step ups, tug of war). E45 derived another assignment per joint-moment
estimator from that estimator's own per-task performance, and the assignment may be switched to one of them.

Is the finding about the method, or about those four dangerous tasks?

## Method

`analyze_d17_labels.py`, D15's validation protocol repeated per labelling, seeds 0, 1, 2.

**Labellings** (columns of `e45_jme_regime_labels.csv`):

| Labelling | ID-safe | OOD-dangerous | Why it is here |
|---|---|---|---|
| `e18_label` | 4 tasks: normal, incline, weighted walk, stairs | sit to stand, ball toss, step ups, tug of war | The current one; must reproduce D15 |
| `nature_bilateral_aug` | 13 tasks (walking, curbs, cutting, lift weight, tug of war, ...) | lunges, stairs, step ups | E47's labelling |
| `ft_nature_bilateral_aug` | 14 tasks (the same and push) | lunges, step ups, walk backward | The fine-tuned estimator's: the deployment candidate |
| `scirob_bilateral` | 2 tasks: incline walk, curb down | 15 tasks | The opposite extreme: almost everything is dangerous |

Left out because they cannot be timed: `lab_model` and `scirob_hip_thigh_pelvis` (no steady ID-safe movement on the
validation participants to cut from), `nature_estimator` (no dangerous task). `scirob_hip_thigh` (1 ID task, 19
dangerous) is close to `scirob_bilateral` and is left out for time.

**Redone per labelling:** the walking-to-task cuts of the training participants (D13 part H: 60 bouts per non-ID
task, windows ending 0.05 to 2.95 s after the cut), the trees (deployed settings, every 10th training window), each
validation participant's two cutoffs (chosen on the other three), the scored cuts and the recorded onsets.
"Walking" is steady movement of any task the labelling calls ID-safe.

**Not redone:** the encoders and the novelty fit. They are the deployed ones, trained under E18's labels (LSTM-VAE on
E18's ID-safe tasks, TCN-VAE on E18's ID-safe and OOD-safe tasks). Retraining them per labelling is a cluster job
(E47 did it for `nature_bilateral_aug`); those runs are not on this machine.

**Arms**, two by two:

| Arm | Inputs | Transitions in training |
|---|---|---|
| steady | 41 layer features | no (how the deployed trees are fitted) |
| + recent signal | 41 + 64 | no |
| + transitions | 41 | yes |
| + transitions + recent signal | 41 + 64 | yes (D16's candidate) |

**Scored** on the validation participants: steady windows (macro F1); steady ID-safe movement cut onto each dangerous
task (40 bouts x 2 cuts per task under the current labels as in D15, 20 x 2 under the others), the ID-to-ID control,
and cuts onto OOD-safe tasks (10 bouts per task); the onsets inside the task recordings (rest into task, no splice).

**Check:** under `e18_label` the two arms with transitions are D15's steady heads; the script fails if their macro F1
differs from `d15_refit.csv` by more than 0.002.

## Hypotheses (written before the run)

Bars are D16's: a dangerous task is "fast" when the median time from the cut to exo off is at most 1.0 s and at
least 70% of its bouts are off within 1 s, mean over seeds.

- **H1, the finding carries.** Under each of the three other labellings the candidate arm is fast for at least two
  thirds of that labelling's dangerous tasks, and for every dangerous task it is faster than the steady arm or both
  are already under 1 s.
- **H2, the same two-by-two.** Under each labelling the candidate arm has the lowest mean of per-task median times of
  the four arms, and each part alone (recent signal, transitions) is in between it and the steady arm.
- **H3, the control stays quiet.** The candidate switches off at most 2% of ID-to-ID cuts under every labelling.
- **H4, nothing is paid on steady windows.** The candidate arm's macro F1 on steady windows is at least the steady
  arm's under every labelling.
- **H5, slow tasks are slow by task.** The tasks that miss the bar are the ones that look like the labelling's ID-safe
  movement: stairs (dangerous under `nature_bilateral_aug`, cyclic gait) and walk backward (dangerous under
  `ft_nature_bilateral_aug`) are expected to be the slowest dangerous tasks of their labellings, and stairs is
  expected to miss the bar. Sit to stand, step ups and ball toss are expected to be fast wherever they are dangerous.
- **H6, with no splice.** On the recorded onsets the candidate's median response, where the exo is not already off,
  is at most 0.5 s for every dangerous task with at least 20 onsets, under every labelling.

**Reading, fixed ahead:** if H1 and H3 hold under all three other labellings, the speed result belongs to the method
and survives a switch of assignment. If they fail under one, that labelling and its tasks are named and the result
is stated as conditional on the assignment.

## Caveats known before the run

- The encoders are not retrained. Under another labelling the deployed TCN-VAE has seen in training some tasks that
  are now dangerous (lunges, walk backward, stairs), and the LSTM-VAE's "familiar" movement is still E18's four
  tasks. The recent-signal inputs do not depend on the encoders; the 41 layer features do.
- These are the validation participants, read in D13 to D15. Nothing is chosen here: no arm, cutoff rule or size is
  tuned on them.
- Fewer scored cuts per task under the other labellings (20 bouts x 2 cuts).
- "Walking" before a cut is any ID-safe task of the labelling, so under the two Nature labellings some cuts go from
  lifting a weight or tug of war into the dangerous task.
- Three labellings cannot be timed at all (above).
