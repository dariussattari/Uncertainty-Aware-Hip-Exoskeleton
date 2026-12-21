# D16: The awareness bundle with transitions and recent-signal inputs, scored once on the test participants

| Field | Value |
|---|---|
| ID | D16 |
| Date | 2026-12-21 (hypotheses written before the run) |
| Dataset | Nature 2024, `data/processed_nature/ae`; trees fitted on the 14 training participants, cutoffs on the 4 validation participants (BT09, BT12, BT13, BT21), the 4 test participants scored once |
| Status | **Done.** Three seeds, code at `648a764`, every check passed. On the test participants the candidate has a higher macro F1 than the deployed bundle (0.900 against 0.877) and switches off sit to stand in 0.61 s and step ups in 0.70 s (deployed: 2.15 and 2.84 s). Ball toss is fast for one test participant of four: H2 fails there |
| Sources | Conversation of 2026-12-21, after D15's follow-up: build the candidate as an awareness bundle and run it once through the checks and the test participants |
| Code | `deployment/export_awareness_recent.py`; device side in `deployment/awareness.py` (`get_recent`, `Trees.n_features`) and `awareness_runtime.py`; check in `deployment/test_awareness.py` |
| Results | `deployment/results/d16_steady.csv`, `d16_bouts.csv`, `d16_summary.csv`, `d16_recorded.csv`, `d16.json`, `d16_run.log`; bundles `deployment/artifacts/awareness_recent_s{0,1,2}.npz` (not in git, like the deployed ones) |

## Question

D15 found that the deployed trees, given walking-to-task transition windows in training and 64 summaries of the last
0.5 s of raw signal, switch the exo off 0.55 to 0.67 s after walking is cut onto sit to stand, ball toss or step
ups, with a higher macro F1 on steady windows than the deployed layer. That was measured on the validation
participants, with trees fitted on every 10th training window and cutoffs chosen leave-one-participant-out.

Does it hold as a bundle built the way the deployed one is (every training window, one pair of cutoffs from the
validation participants), on the test participants, who have been read by none of D13 to D15?

## Method

`export_awareness_recent.py`, per seed (0, 1, 2), on the deployed encoders and the deployed novelty fit:

| Arm | Trees |
|---|---|
| deployed | The bundle `awareness_s<seed>.npz` as it is: 41 features, steady windows only |
| + transitions | 41 features; D13 part H's transition windows of the training participants (1,126 cuts, windows ending 0.05 to 2.95 s after the cut, walking-to-walking cuts as ID-safe) added to the training set |
| + transitions + recent signal | The same with the 64 recent-signal inputs: mean, std, min and max of each of the 16 raw signals over the last 0.5 s. **The candidate**, saved as `awareness_recent_s<seed>.npz` |

- **Steady windows** are every in-task window of a split, from the encoders' exported latents, exactly as
  `export_awareness.py` reads them (its feature code is now shared, `get_split_features`). Trees: the deployed
  `HistGradientBoostingClassifier` settings, random state = seed, the novelty fit's own windows left out. Cutoffs:
  best macro F1 of the smoothed *u* on the validation participants. Test participants: macro F1 with those cutoffs.
- **Transitions** (the training ones, and the scored ones) are encoded here from the raw signal with the same
  encoders in PyTorch.
- **Timing**, per split (validation, test), with each bundle's own cutoffs as the device applies them: D15's spliced
  set (walking cut onto each dangerous task, 40 bouts x 2 cuts per task; the walking-to-walking control; walking cut
  onto each OOD-safe task, 10 bouts), 10 s after each cut; and every onset inside the task recordings (no splice).
  The validation numbers are a bridge to D15, not a result: the cutoffs were chosen on those participants.
- **Device side.** `awareness.get_recent` computes the 64 inputs from the raw 3 s window the runtime already holds;
  a bundle states how many inputs its trees read, and `awareness_runtime.py` adds the 64 when it is 105. Old bundles
  load unchanged.

Checks before a bundle is saved: the deployed trees on these features reproduce the bundle's stored test macro F1
and cutoffs; the tree arrays match scikit-learn to 1e-12; `awareness.get_recent` on single windows equals the inputs
the trees were fitted on; the encoders run here move the deployed *u* by less than 0.05 at the 99th percentile
against the exported latents (the size is logged); the saved bundle loads to the same outputs. D13's next step named
"E33's checks"; there is no such list in E33, and these are the checks `export_awareness.py` runs, minus the
comparison with notebook 14, which holds only for the deployed trees.

## Hypotheses (written before the run)

Deployed bundle on the test participants (E42, notebook 14): macro F1 0.869, 0.883, 0.878 for seeds 0, 1, 2
(`14_test_scores.csv`); safe windows switched off 3.2%, 1.9%, 2.3%. D15 on the validation participants: +0.028 macro
F1; sit to stand 0.55 s, ball toss 0.67 s, step ups 0.64 s to exo off; OOD-safe bouts switched off within 10 s
8.8%; control 0%; recorded onsets 0.27 to 0.35 s.

All on the **test** participants, the candidate against the deployed bundle:

- **H1, steady windows.** Macro F1 is not lower than the deployed bundle's by more than 0.005 in the mean over
  seeds, and the share of safe windows switched off is not higher. Expected: higher F1, by less than on validation.
- **H2, speed.** Median time from the cut to exo off is at most 1.0 s on each of sit to stand, ball toss and step
  ups (mean over seeds), with at least 70% of bouts off within 1 s, and each is at least 0.5 s faster than the
  deployed bundle.
- **H3, the control.** Walking cut onto walking reaches exo off on at most 2% of bouts.
- **H4, OOD-safe tasks out of walking.** Switched off within 10 s on at most 15% of bouts, and not more than 5
  points above the deployed bundle.
- **H5, no splice.** On the recorded onsets of the three dangerous tasks, among onsets where the exo was not already
  off, the median response is at most 0.5 s.
- **H6, what each part gives.** Transitions alone (41 features) are faster than deployed on sit to stand and ball
  toss but leave step ups above 1.5 s; the recent signal is what brings step ups down (as on validation).
- Tug of war is not expected to move (median above 3 s for every arm).

If H1 to H3 hold, the candidate replaces the deployed bundle as the one to take to the lab exo. If H2 fails on the
test participants while holding on validation, the speed is partly the choice of cutoffs on those participants, and
the bundle is not ready. Nothing about the candidate is changed after this run; the test participants are read once.

## Result (three seeds, mean ± std over seeds, code `648a764`)

All checks passed for all three seeds; the bundles are saved. The run took 2,150 s on MPS.

**Steady windows, test participants** (137,955 windows; trees fitted on 565,140 steady windows, plus 23,540
transition windows for the two new arms):

| Arm | Macro F1 | Safe windows switched off | Recall, dangerous | Recall, OOD-safe | Recall, ID-safe |
|---|---|---|---|---|---|
| deployed | 0.877 ± 0.007 | 2.4 ± 0.6% | 0.802 | 0.937 | 0.891 |
| + transitions | 0.870 ± 0.002 | 3.3 ± 0.1% | 0.831 | 0.923 | 0.887 |
| + transitions + recent signal | **0.900 ± 0.003** | **1.4 ± 0.6%** | 0.827 | 0.960 | 0.879 |

The candidate is above the deployed bundle in every seed (+0.035, +0.014, +0.022). Dangerous windows sent to JME 1.0:
0% for the candidate and the deployed bundle.

**Walking cut onto a dangerous task, test participants** (median time from the cut to exo off; share of bouts off
within 1 s):

| Arm | Sit to stand (80) | Ball toss (78) | Step ups (74) | Tug of war (10) | Control (78) |
|---|---|---|---|---|---|
| deployed | 2.15 ± 0.11 s, 0% | 3.38 ± 0.14 s, 0% | 2.84 ± 0.06 s, 0% | 9.09 s, off on 33% | 0% off |
| + transitions | 1.44 ± 0.48 s, 36% | 2.89 ± 0.69 s, 33% | 2.53 ± 0.01 s, 5% | 6.25 s, off on 60% | 0.4% off |
| + transitions + recent signal | **0.61 ± 0.04 s, 90%** | **0.88 ± 0.04 s, 55%** | **0.70 ± 0.00 s, 92%** | 8.73 s, off on 53% | 0% off |

Off inside the first repetition, candidate: sit to stand 86%, ball toss 61%, step ups 82% (deployed: 4%, 0.4%, 0%).

**Ball toss is not one number.** Per test participant, the candidate's median time to exo off:

| | BT07 (34 bouts) | BT15 (16) | BT19 (12) | BT22 (16) |
|---|---|---|---|---|
| ball toss, seeds 0 / 1 / 2 | 0.75 / 0.75 / 0.75 s | 1.10 / 3.25 / 3.25 s | 2.15 / 3.22 / 3.22 s | 1.27 / 2.42 / 2.48 s |
| ball toss, off within 1 s | 88% | 6 to 38% | 25 to 50% | 25 to 44% |
| sit to stand (median over seeds) | 0.65 s | 0.68 s | 0.60 s | 0.40 s |
| step ups | 0.70 s | 0.65 s | 0.75 s | 0.70 s |

The pooled 0.88 s is BT07, who has the most bouts. For the other three the exo is off about as late as with the
deployed bundle (3.3 to 3.5 s) in two seeds of three. The JME 1.0 band is left early for everyone (median 0.4 s,
latest 0.7 s after the cut), so assistance is ramping down; it is the second cutoff that is not reached. On the
validation participants ball toss was 0.65 to 0.92 s per person.

**Walking cut onto an OOD-safe task, test participants** (144 bouts): switched off within 10 s on 16.0 ± 2.4%
(deployed), 22.2 ± 2.1% (+ transitions), 14.4 ± 4.5% (candidate; 9.7, 18.8, 14.6% by seed). Mean time off in the 10
s: 0.17, 0.28, 0.12 s. As before it is squats (75%), twister (67%), lift weight (50%) and lunges (33%).

**Onsets inside the recordings, no splice, test participants** (456 sit to stand, 75 ball toss, 84 step ups):

| Arm | Sit to stand | Ball toss | Step ups | Step ups off inside the repetition |
|---|---|---|---|---|
| deployed | 0.31 s | 0.38 s | 0.28 s | 81% |
| + transitions + recent signal | 0.23 ± 0.03 s | 0.35 ± 0.09 s | 0.23 ± 0.03 s | 97% |

Median over onsets where the exo was not already off (already off for the candidate: 79%, 22%, 70%). OOD-safe
recorded onsets preceded by exo off: 1.2% (deployed 1.6%); ID-safe 0%.

**Validation participants, the bridge to D15** (bundle cutoffs, chosen on them): candidate 0.58 ± 0.02 s (98% within
1 s), 0.78 ± 0.06 s (78%), 0.68 ± 0.03 s (95%) for sit to stand, ball toss, step ups; D15 had 0.55, 0.67, 0.64 s.
Transitions alone are much weaker here than in D14 (ball toss 1.62 ± 1.32 s against 0.93 s, OOD-safe bouts off 18%
against 13%).

### Hypotheses

| | Verdict | |
|---|---|---|
| H1, steady windows | **Holds** | +0.024 macro F1, fewer safe windows switched off (1.4% against 2.4%) |
| H2, speed | **Holds for sit to stand and step ups, fails for ball toss** | Ball toss: median 0.88 s and 2.5 s faster than deployed, but 55% within 1 s (bar: 70%), and three participants of four are not fast |
| H3, control | **Holds** | 0 of 78 in every seed |
| H4, OOD-safe out of walking | **Holds in the mean, not in every seed** | 14.4% (bar 15%), 1.6 points under deployed; seed 1 is 18.8% |
| H5, no splice | **Holds** | 0.23 to 0.35 s |
| H6, what each part gives | **Holds** | Transitions alone leave step ups at 2.53 s; the recent signal brings them to 0.70 s |
| Tug of war | Not moved, as expected | 8.7 s, off on half the bouts |

## Conclusion

1. **The candidate is a better bundle than the deployed one on every measure taken here, on people it has never
   seen:** higher macro F1, fewer safe windows switched off, no dangerous window at JME 1.0, and exo off 1.5 to 2.1
   s sooner on sit to stand and step ups, for every test participant.
2. **Ball toss out of walking is not solved.** It is fast for one test participant and about as slow as before for
   three. By the rule written before the run (H1 to H3 must hold) the candidate does not simply replace the deployed
   bundle: it is the better bundle, with ball toss still open. The assistance does ramp down within 0.4 s; what is
   late is the full cut.
3. **The recent-signal inputs are what works, and transitions alone do not survive the full training set.** With
   every steady window in training (565,140 against D14's every 10th), the 23,540 transition windows are 4% of the
   set instead of about 30%, and transitions alone lose most of what D14 measured and cost macro F1. With the
   recent-signal inputs the result is the same at both sizes. Weighting the transition windows is the obvious lever
   for ball toss; it was not tried here, and it must be chosen on the validation participants, since the test
   participants have now been read.
4. Tug of war and squats, lift weight and lunges out of walking are where they were.

Next: (a) why ball toss stays under the second cutoff for BT15, BT19 and BT22, on `d16_bouts.csv` and the validation
participants only (weight of the transition windows, or more ball-toss cuts in training); (b) the device path: run
`awareness_runtime.py` with `awareness_recent_s<seed>.npz` on the Jetson, time `get_recent`, and give the replay
tools the 64 inputs; (c) marked walking-to-dangerous transitions on the lab exo.

## Caveats

- The test participants have been read once for this candidate. Any change made because of the ball-toss result is
  a new candidate and cannot be scored on them again as if unseen.
- 10 tug-of-war bouts and 12 to 16 ball-toss bouts per participant for three of the four: the per-person medians
  are coarse.
- The encoders run locally move the deployed *u* by 0.019 to 0.026 at the 99th percentile (`d16.json`; bound
  0.05) against the exported latents.

## Caveats known before the run

- Every transition is a splice; D15's follow-up argued the speed is not the splice's, but a real slowing and turning
  approach is in no recording.
- The steady features come from exported latents and the transition features from the encoders run locally (MPS).
  The check above bounds the difference; it is not zero.
- The device path (`awareness_runtime.py` with a 105-input bundle) is not run on the Jetson here, and the replay
  tools (`deployed_replay.py`) do not compute the recent-signal inputs yet.
