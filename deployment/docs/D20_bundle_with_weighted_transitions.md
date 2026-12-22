# D20: The bundle with the transition windows weighted five times

| Field | Value |
|---|---|
| ID | D20 |
| Date | 2026-12-22 (hypotheses written before the run) |
| Dataset | Nature 2024, `data/processed_nature/ae`; trees on the 14 training participants, cutoffs on the 4 validation participants, the validation participants timed. The test participants are not scored |
| Status | **Done.** Three seeds, code at `f069531`, 5,023 s on MPS. On the test participants ball toss is under 1 s for three of four (one of four at weight 1) with no cost on steady windows or OOD-safe bouts; sit to stand keeps its median but its share within 1 s falls from 90% to 80%. The bundles pass the per-window device path |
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

`d20_bouts.csv`, `d20_steady.csv`, pooled over three seeds; weight 1 is D16's bundle on the same cuts
(`d16_bouts.csv`). Time from the cut to exo off: median, share of bouts within 1 s.

| | Validation, weight 1 | Validation, weight 5 | Test, weight 1 | Test, weight 5 |
|---|---|---|---|---|
| Ball toss | 0.80 s, 78% | 0.70 s, 90% | 0.90 s, 55% | 0.80 s, 68% |
| Sit to stand | 0.57 s, 98% | 0.60 s, 97% | 0.60 s, 90% | 0.60 s, 80% |
| Step ups | 0.70 s, 95% | 0.65 s, 96% | 0.70 s, 92% | 0.65 s, 96% |
| Tug of war | 6.3 s | 6.0 s | 9.2 s | 9.4 s |
| Walking-to-walking control switched off | 0% | 0% | 0% | 0% |
| OOD-safe bouts switched off | 11.6% | 9.9% | 14.4% | 9.5% |

Ball toss, median per participant (weight 1 to weight 5):

| Validation | | Test | |
|---|---|---|---|
| BT09 | 0.80 to 0.70 s | BT07 | 0.75 to 0.75 s |
| BT12 | 0.65 to 0.55 s | BT15 | 3.25 to 0.85 s |
| BT13 | 0.92 to 0.90 s | BT19 | 3.22 to 0.80 s |
| BT21 | 0.78 to 0.65 s | BT22 | 1.45 to 1.30 s |

Steady test windows, macro F1 per seed: weight 5 0.901, 0.908, 0.907 (mean 0.905); weight 1 mean 0.900; the deployed
bundle 0.869, 0.883, 0.878. Safe windows switched off 1.0 to 1.1%; no dangerous window given JME 1.0.

Onsets inside the recordings (no splice), median: ball toss 0.25 s (validation) and 0.20 s (test); step ups 0.05 s;
sit to stand 0.00 s.

Device path: `check_cpu_awareness.py --stem awareness_w5`, each seed stepped over 56 consecutive validation windows:
raw probabilities and smoothed *u* equal to the batch path's.

## Verdicts

| | Verdict |
|---|---|
| H1 | **Holds.** 0.70 s, 90% within 1 s; the four medians are 0.55 to 0.90 s |
| H2 | **Holds.** 97% and 96% |
| H3 | **Holds.** Control 0%; OOD-safe 9.9% against 11.6%; above the deployed arm for every seed (read on the test participants) |
| H4 | **Holds.** 6.0 s on validation, 9.4 s on test |
| H5 | **Holds.** No difference on any seed |
| T1 | **Half.** Three of four participants are under 1 s (one of four at weight 1); 68% of bouts within 1 s, short of the 70% set |
| T2 | **Fails for sit to stand.** 80% within 1 s against the 85% set (90% at weight 1); step ups 96% |
| T3 | **Holds.** 0.905 against 0.900; control 0%; OOD-safe 9.5% against 14.4% |

## Conclusion

The weight-5 bundle does on the test participants what D18's cross-validation said it would for ball toss: the two
participants who waited over 3 s at weight 1 (BT15, BT19) are at 0.85 and 0.80 s. BT22 stays slow (1.3 s), which is
D18's picture too (16 of 18 fast, two slow). Steady windows and OOD-safe bouts are no worse; OOD-safe switch-offs
are lower.

The cost found is on sit to stand. Its median is unchanged (0.60 s) but the slow tail grows: 80% of test bouts within
1 s against 90%, and the 90th percentile moves from 1.0 to 1.4 s. All four test participants and all three seeds move
the same way, so it is not one person or one seed. D18 showed the same direction over 18 participants (95%, 92%, 88%
at weights 1, 5, 20). On the validation participants it does not show (98% to 97%).

Read with the caveat of the section above: this is the test participants' second read, and the first one prompted
the weight.

## Next

- Why sit to stand's tail grows with the weight (the weighted ball toss transitions start from standing, as the
  end of a sit to stand does) and whether a weight between 1 and 5, or a per-task weight, keeps both. To be decided
  on the 18 participants of D18, not on the test participants.
- BT22, BT17 and BT23 on ball toss.
- The Jetson's packaged runtime has to be rebuilt before this bundle can run on the device.
