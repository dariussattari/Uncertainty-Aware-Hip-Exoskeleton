# D20: The bundle with the transition windows weighted five times

| Field | Value |
|---|---|
| ID | D20 |
| Date | 2026-12-22 (hypotheses written before the run) |
| Dataset | Nature 2024, `data/processed_nature/ae`; trees on the 14 training participants, cutoffs on the 4 validation participants, the validation participants timed. The test participants are not scored |
| Status | Set up; not run |
| Sources | D18 (weight 5 chosen by its pre-set rule); D16 (the bundle at weight 1, whose test participants were scored once); conversation of 2026-12-22 |
| Code | `deployment/export_awareness_recent.py --weight 5 --stem awareness_w5 --tag d20` (validation and test participants) |
| Results | `deployment/artifacts/awareness_w5_s{0,1,2}.npz` (not in git); `deployment/results/d20_steady.csv`, `d20_bouts.csv`, `d20_summary.csv`, `d20_recorded.csv`, `d20.json`, `d20_run.log` |

## Question

D18 chose weight 5 for the transition windows from a cross-validation over 18 participants, with trees fitted on 15
of them. The bundle that would be deployed is fitted on the 14 training participants with its cutoffs chosen on the
4 validation participants, as D16's was. Does that bundle behave as D18 says, and does it run through the device's
per-window path?

## Method

`export_awareness_recent.py`, D16's build with two changes: each transition window counts 5 times a steady one in the
trees' fit (`sample_weight`), and the test participants are left out (`--splits val`).

- **Fit:** every in-task window of the 14 training participants (the novelty fit's own left out) and D13 part H's
  transition windows, 105 inputs, the deployed encoders and novelty fit. Seeds 0, 1, 2.
- **Cutoffs:** on the validation participants' smoothed *u*, as every bundle's.
- **Timed, validation participants, the bundle's own cutoffs:** D16's cuts (walking cut onto dangerous bouts, the
  walking-to-walking control, cuts onto OOD-safe bouts) and the onsets inside the recordings.
- **Steady windows:** scored on the validation participants, whose windows also chose the cutoffs, so that score is
  in-sample for the two cutoffs (not for the trees).
- **Comparison:** D16's weight-1 bundle on the same validation cuts (`d16_summary.csv`, `d16_bouts.csv`, split
  val), and the deployed bundle as an arm of this run.
- **Checks, the script's:** the tree arrays match scikit-learn; the per-window path gives the training inputs; the
  saved bundle loads to the same outputs. After the run: `CpuAwareness(seed, 'awareness_w5')` stepped window by
  window against the batch path.
- **Why the test participants are left out:** they were scored once, for D16's bundle. Scoring a second candidate on
  them would make them a tuning set. Whether to do that is Darius's decision.

## Hypotheses (written before the run)

Validation participants, pooled over three seeds, D16's weight-1 figures in brackets.

- **H1, ball toss gets faster.** Median time to exo off at most 0.70 s and at least 85% of bouts within 1 s
  (0.78 s, 78%); each of the four participants has a median under 1 s.
- **H2, sit to stand and step ups stay fast.** At least 90% of bouts within 1 s for each (98%, 95%).
- **H3, no cost.** The control is switched off in at most 2% of cuts; OOD-safe bouts switched off are at most 2
  points above D16's on the same cuts; the bundle's macro F1 on steady validation windows is above the deployed
  arm's for every seed.
- **H4, tug of war is unmoved.** Median over 5 s.
- **H5, the device path matches.** Stepped window by window on the CPU, the raw probabilities and the smoothed *u*
  are within 2e-3 of the batch path.

## Second read of the test participants (added 2026-12-22, before the run)

Darius decided to score this bundle on the 4 test participants as well ("Yea let's do it"), so the run is
`--splits val test`. This is their **second read**: D16's weight-1 bundle was scored on them, and its ball toss
result there (three of four participants slow) is what led to D18 and the weight. Weight 5 itself was chosen on the
18 other participants by D18's pre-set rule, so the leak is indirect, but the test figures below are no longer an
untouched estimate. D18's cross-validation over 18 participants stays the unbiased one.

A first attempt at the validation-only run was stopped by a restart of the machine after seed 0 had printed its
steady validation scores (macro F1 0.916 for this bundle, 0.886 for the deployed arm). With the test participants
among the splits the steady windows are scored on them, as in D16, so H3's steady clause is read on the test
participants.

D16's weight-1 figures on the test cuts in brackets (`d16_bouts.csv`).

- **T1, ball toss is fixed for most of them.** At least three of the four test participants have a median time to
  exo off under 1 s (one of four: BT07 0.75 s, BT22 1.45 s, BT19 3.22 s, BT15 3.25 s), and at least 70% of bouts are
  off within 1 s (55%).
- **T2, sit to stand and step ups stay fast.** At least 85% of bouts within 1 s for each (90%, 92%).
- **T3, no cost.** Macro F1 on steady test windows within 0.005 of D16's mean over seeds (0.900); the control switched
  off in at most 2% of cuts (0%); OOD-safe bouts switched off at most 2 points above D16's (14.4%).

## Result

Not run.
