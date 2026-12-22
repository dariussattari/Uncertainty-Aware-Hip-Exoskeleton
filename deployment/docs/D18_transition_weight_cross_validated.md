# D18: The weight of the transition windows at full training size, cross-validated over 18 participants

| Field | Value |
|---|---|
| ID | D18 |
| Date | 2026-12-21 (hypotheses written before the run) |
| Dataset | Nature 2024, `data/processed_nature/ae`; the 14 training and 4 validation participants, each scored by trees that never saw them (6 folds of 3). The test participants are not read |
| Status | Set up; not run yet |
| Sources | Conversation of 2026-12-21, after D17: close the open items. D16 (ball toss slow for three of four test participants), D15 and D17 (fast at every 10th window) |
| Code | `deployment/analyze_d18_weight.py` |
| Results | `deployment/results/d18_steady.csv`, `d18_tasks.csv`, `d18_bouts.csv`, `d18_summary.csv`, `d18_recorded.csv`, `d18.json`, `d18_run.log` |

## Question

Two protocols disagree on ball toss out of walking. D15 and D17 fit the trees on every 10th training window, where
the transition windows are about 30% of the training set, and all four validation participants are fast. D16 fits
on every window as the bundle does, transitions are 4%, and three of four test participants are slow (2.4 to 3.3 s).
Two explanations are mixed: the share of transition windows, and the participants (four people each).

1. With the trees at full size, does weighting the transition windows make ball toss fast?
2. How do the times spread over 18 participants instead of 4?
3. The same run gives, over 18 participants, what the earlier ones gave over 4: tug of war, and OOD-safe bouts
   switched off after walking.

## Method

`analyze_d18_weight.py`, seeds 0, 1, 2, deployed encoders and novelty fit, D16's 105 inputs.

- **Folds:** the 18 participants in 6 folds of 3 (drawn once, generator seed 0). Per fold the trees are fitted on
  the other 15 participants' steady windows (every window, the novelty fit's own left out) and their transition
  windows (D13 part H's cuts: 60 bouts per non-ID task over the training participants, 17 over the validation
  participants, so about 4 per person and task; windows ending 0.05 to 2.95 s after the cut).
- **Weight:** each transition window counts 1, 5 or 20 times a steady window (`sample_weight`): about 4%, 17% and 45%
  of the weight. Weight 1 is D16's bundle.
- **Cutoffs:** each participant's two cutoffs are chosen on the other 17 participants' out-of-fold smoothed *u*
  (every 5th window).
- **Scored, out of fold:** steady windows per participant; steady ID-safe movement cut onto dangerous bouts (140
  bouts per task over the training participants, 40 x 2 over the validation participants, about 10 per person and
  task where they have them), the ID-to-ID control, cuts onto OOD-safe bouts; the onsets inside the recordings;
  per task, the share of steady windows in each band.
- **Check:** `check_folds` (six folds of three, every participant in one, the same on every call).

## Hypotheses (written before the run)

"Fast" as in D16: median time from the cut to exo off at most 1.0 s. Per participant: the median over their bouts,
mean over seeds.

- **H1, D16's failure shows in cross-validation.** At weight 1, ball toss is slower than 1 s for at least 6 of the
  18 participants.
- **H2, the weight fixes it.** At weight 20, ball toss is fast for at least 14 of 18 participants and at least 70%
  of all ball toss bouts are off within 1 s.
- **H3, sit to stand and step ups do not need it.** Both are fast for at least 16 of 18 participants at every
  weight.
- **H4, the price.** From weight 1 to 20 the mean per-participant macro F1 on steady windows falls by at most 0.010,
  the control stays at or under 2%, and OOD-safe bouts switched off within 10 s rise by at most 5 points.
- **H5, tug of war is not a transition problem.** Its time does not improve with the weight (median over 5 s at
  every weight), and its steady windows are in the exo-off band less than 60% of the time: the trees do not
  recognize it even well into the bout.
- **H6, OOD-safe switch-offs are a few tasks.** Squats, lift weight and lunges make up more than half of the
  OOD-safe bouts switched off, at every weight.

**Choice, fixed ahead:** the smallest weight at which sit to stand, ball toss and step ups each have a pooled median
at most 1 s with at least 70% of bouts off within 1 s, ball toss is fast for at least 14 of 18 participants, and
H4's three limits hold against weight 1. If no weight qualifies, the weight is not the fix and the per-participant
table decides the next test.

## Caveats known before the run

- The encoders and the novelty fit were trained on the 14 training participants. For them only the trees are held
  out; the 4 validation participants are held out from everything and are reported separately.
- All cuts are splices. Tug of war has 30 bouts over the 18 participants (1 to 3 each), none with an onset inside
  the recording.
- A bundle built at the chosen weight is a new candidate. The test participants were read once for D16's; scoring
  another on them would be a second look and is not part of this experiment.
