# D17: Does the speed of exo off hold under other assignments of tasks to ID-safe, OOD-safe and OOD-dangerous?

| Field | Value |
|---|---|
| ID | D17 |
| Date | 2026-12-21 (hypotheses written before the run) |
| Dataset | Nature 2024, `data/processed_nature/ae`; trees fitted on the 14 training participants, scored on the 4 validation participants (BT09, BT12, BT13, BT21), each with cutoffs chosen on the other three. The test participants are not read |
| Status | **Done.** Three seeds, code at `9d6ea27`, 1,495 s on MPS; the current labelling reproduces D15. The candidate is fast for every dangerous task that could be timed under both Nature labellings (0.48 to 0.72 s, 89 to 100% within 1 s). Under `scirob_bilateral` it is fast for 12 of 15 dangerous tasks, but every arm there switches off a quarter of ID-to-ID cuts. Stairs could not be timed |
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

## Results

Validation participants, mean over three seeds. Candidate = "+ transitions + recent signal".

**Steady windows, macro F1** (seed SD 0.001 to 0.008):

| Labelling | steady | + recent signal | + transitions | candidate |
|---|---|---|---|---|
| `e18_label` | 0.881 | 0.905 | 0.871 | 0.898 |
| `nature_bilateral_aug` | 0.910 | 0.959 | 0.897 | 0.955 |
| `ft_nature_bilateral_aug` | 0.904 | 0.949 | 0.878 | 0.942 |
| `scirob_bilateral` | 0.920 | 0.937 | 0.892 | 0.920 |

**ID-safe movement cut onto a dangerous task: median time to exo off (share of bouts off within 1 s):**

| Labelling | Task (bouts) | steady | + recent signal | + transitions | candidate |
|---|---|---|---|---|---|
| `e18_label` | sit to stand (72) | 1.99 s (0%) | 1.18 s (38%) | 0.87 s (56%) | **0.55 s (95%)** |
| | ball toss (76) | 3.32 s (0%) | 3.22 s (11%) | 0.93 s (57%) | **0.67 s (90%)** |
| | step ups (68) | 3.13 s (0%) | 2.25 s (24%) | 2.84 s (10%) | **0.64 s (96%)** |
| | tug of war (14) | 6.95 s (0%) | 6.34 s | 6.85 s | 6.22 s (0%) |
| `nature_bilateral_aug` | step ups (36) | 2.40 s (6%) | 1.32 s (39%) | 1.14 s (43%) | **0.52 s (100%)** |
| | lunges (38) | 1.78 s (4%) | 1.15 s (34%) | 1.22 s (19%) | **0.72 s (89%)** |
| | stairs | no cut could be built | | | |
| `ft_nature_bilateral_aug` | step ups (40) | 2.46 s (18%) | 0.98 s (52%) | 1.20 s (39%) | **0.48 s (100%)** |
| | lunges (38) | 2.12 s (11%) | 1.25 s (27%) | 1.31 s (30%) | **0.70 s (90%)** |
| | walk backward (40) | 2.92 s (2%) | 2.73 s (0%) | 1.53 s (29%) | **0.62 s (95%)** |
| `scirob_bilateral` | 11 tasks: sit to stand, ball toss, step ups, lunges, walk backward, cutting, jump, lift weight, side shuffle, squats, tire run | 0.91 to 1.62 s (5 to 64%) | 0.60 to 1.33 s | 0.53 to 1.52 s | **0.30 to 0.62 s (98 to 100%)** |
| | meander, poses, push, twister (10 each) | 1.46 to 1.70 s | 1.51 to 1.69 s | 1.22 to 1.35 s | 1.58 to 1.76 s (17 to 27%) |

Per validation participant, the candidate's medians under the two Nature labellings are 0.45 to 0.80 s for every
task and person. Seed SD of the candidate's task medians: at most 0.05 s, except poses, push (0.3 s) and twister
(0.15 s) under `scirob_bilateral`.

**What should not be switched off** (share of cuts with exo off within 10 s):

| Labelling | ID-to-ID control: steady | control: + transitions | control: candidate | onto OOD-safe: steady | onto OOD-safe: + transitions | onto OOD-safe: candidate |
|---|---|---|---|---|---|---|
| `e18_label` | 0% | 0% | 0% | 9.7% | 13.0% | 8.7% |
| `nature_bilateral_aug` | 0% | 0% | 0.8% | 14.4% | 17.6% | 6.8% |
| `ft_nature_bilateral_aug` | 0.8% | 15.8% | 2.5% | 15.3% | 27.7% | 4.0% |
| `scirob_bilateral` | 25.0% | 11.7% | 27.5% | 60.8% | 56.4% | 48.0% |

**Onsets inside the recordings** (rest into task, no splice; dangerous tasks with at least 20 onsets): the
candidate's median response where the exo is not already off is 0.00 to 0.35 s for every task under every labelling
(steady arm: 0.10 to 0.55 s). Lunges under the Nature labellings: 0.22 to 0.23 s against 0.50 to 0.55 s.

## Hypotheses against the results

| | Verdict |
|---|---|
| H1, the finding carries | **Holds under both Nature labellings** (2 of 2 and 3 of 3 timed tasks fast, all faster than the steady arm). **Fails in part under `scirob_bilateral`:** 12 of 15 tasks are fast, but for meander, poses and twister the candidate is slower than the steady arm and over 1 s (10 bouts each) |
| H2, the same two-by-two | **Holds** under all four: the candidate has the lowest mean of task medians, each part alone is in between |
| H3, the control stays quiet | Holds for `e18_label` (0%) and `nature_bilateral_aug` (0.8%). **Misses for `ft_nature_bilateral_aug`** (2.5% against 2%: 3 of 120 cut-seeds). **Fails for `scirob_bilateral`** (27.5%; the steady arm 25%) |
| H4, nothing paid on steady windows | Holds for three (+0.017 to +0.045 macro F1); a tie under `scirob_bilateral` (0.9199 against 0.9203) |
| H5, slow tasks are slow by task | **Not as predicted.** Stairs could not be timed (no cut could be built, 1 recorded onset). Walk backward is not the slowest task of its labelling (0.62 s; lunges 0.70 s). Sit to stand, ball toss and step ups are fast wherever they are dangerous. The slow tasks are the standing and unstructured ones (meander, poses, push, twister) and tug of war |
| H6, with no splice | **Holds** (0.00 to 0.35 s) |

## Conclusion

By the reading fixed ahead, the speed result is not unconditional: H1 and H3 hold together only under
`nature_bilateral_aug`.

- **Switching to either Nature labelling keeps the speed.** Lunges, step ups and walk backward, none of them
  dangerous under the current labels, are switched off 0.48 to 0.72 s after the cut, for every validation
  participant, against 1.8 to 2.9 s with trees fitted the deployed way. Under the fine-tuned estimator's labelling
  the control is at 2.5%, just over the bar.
- **Both parts are needed, more than under the current labels.** Transitions alone switch off 15.8% of ID-to-ID cuts
  and 27.7% of OOD-safe bouts under `ft_nature_bilateral_aug`. The recent-signal inputs remove that. In every
  labelling the candidate also switches off the fewest OOD-safe bouts.
- **A labelling with two ID-safe tasks does not work with these encoders, whatever the arm.** Under
  `scirob_bilateral` exo off is fast (it is the default answer) and a quarter of ID-to-ID cuts and half of the
  OOD-safe bouts are switched off, in the steady arm too. This is not a speed problem.
- **Transitions cost a little on steady windows everywhere** (0.004 to 0.017 macro F1 against recent signal alone).

## Next

- Stairs as a dangerous task needs its own test: the validation participants have one recorded stairs onset and no
  bout a cut can be built onto.
- If the assignment is switched to a Nature labelling, the bundle has to be rebuilt under it (D16's export), ideally
  on encoders retrained under it (E47's runs, on the cluster).

## Caveats

- Post hoc, not checked: under the Nature labellings the "control" cuts go between different ID-safe tasks of one
  person (for example walking into lifting a weight), which may be why the control is no longer at 0%.
- Meander, poses, push and twister have 10 scored bouts each under `scirob_bilateral`.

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
