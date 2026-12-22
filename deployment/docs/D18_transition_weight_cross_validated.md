# D18: The weight of the transition windows at full training size, cross-validated over 18 participants

| Field | Value |
|---|---|
| ID | D18 |
| Date | 2026-12-21 (hypotheses written before the run) |
| Dataset | Nature 2024, `data/processed_nature/ae`; the 14 training and 4 validation participants, each scored by trees that never saw them (6 folds of 3). The test participants are not read |
| Status | **Done.** Three seeds, code at `e12cc44` plus the empty-fold guard, 3,209 s on MPS. At weight 1 ball toss is slow for 6 of 18 participants; at weight 5 for 2, with no cost on steady windows, the control or OOD-safe bouts. **Weight 5 is chosen.** Tug of war is a recognition problem, not a transition one |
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

## Results

Out of fold, 18 participants, mean over three seeds (seed SD in brackets where it matters).

| | Weight 1 (D16's) | Weight 5 | Weight 20 |
|---|---|---|---|
| Macro F1, steady windows, mean per participant | 0.901 (0.002) | 0.906 (0.002) | 0.904 (0.001) |
| Lowest participant's macro F1 | 0.832 | 0.838 | 0.839 |
| Safe steady windows switched off | 1.3% | 1.1% | 1.1% |
| Sit to stand: median, within 1 s, participants fast | 0.52 s, 95%, 18 of 18 | 0.51 s, 92%, 18 | 0.51 s, 88%, 18 |
| Step ups | 0.70 s, 91%, 17 of 18 | 0.62 s, 96%, 17 | 0.60 s, 96%, 17 |
| **Ball toss** | 0.71 s, 75%, **12 of 18** | 0.63 s, 85%, **16 of 18** | 0.63 s, 83%, 16 of 18 |
| Tug of war (37 cuts) | 6.5 s, off in 64% | 6.1 s, 64% | 6.3 s, 66% |
| ID-to-ID control switched off | 0.15% | 0.15% | 0% |
| OOD-safe bouts switched off within 10 s (583 cuts) | 13.0% (0.3) | 11.2% (0.4) | 11.6% (0.6) |

- **Ball toss per participant, weight 1:** twelve are at 0.55 to 0.96 s; BT13 and BT16 at 1.1 s, BT14 1.9 s, BT17
  2.8 s, BT11 3.0 s, BT23 6.2 s. **Weight 5:** sixteen at 0.50 to 0.96 s; BT17 1.9 s, BT23 3.7 s. The four validation
  participants: 0.60 to 1.07 s at weight 1, 0.50 to 0.81 s at weight 5.
- **Onsets inside the recordings** (no splice): median response 0.23 to 0.27 s for sit to stand, ball toss and step
  ups at every weight, 93 to 100% inside the bout.
- **Tug of war, steady windows:** 59% in the exo-off band, 41% in the ramp band, 0% at JME 1.0, the same at every
  weight. After a cut the layer leaves JME 1.0 in 0.35 to 0.47 s and then sits in the ramp band; exo off is held for
  1.6 s of the 10 s on average.
- **OOD-safe bouts switched off, by task (weight 1 / 5):** squats 92% / 72%, lift weight 49% / 38%, poses 22% / 26%,
  twister 19% / 17%, lunges 15% / 12%, jump 13% / 15%, push 13% / 14%, meander 10% / 16%; ten other tasks 0 to 5%.
  Squats, lift weight and lunges are 70% / 64% of all switch-offs. Their steady windows are in the exo-off band
  17% / 13% (squats), 4% / 3% (lift weight) and under 1% (lunges) of the time.

## Hypotheses against the results

| | Verdict |
|---|---|
| H1, D16's failure shows in cross-validation | **Holds:** 6 of 18 slower than 1 s at weight 1 |
| H2, the weight fixes it | **Holds:** 16 of 18 fast and 83% within 1 s at weight 20; weight 5 does the same (16, 85%) |
| H3, sit to stand and step ups do not need it | **Holds:** 18 and 17 of 18 at every weight |
| H4, the price | **Holds, and there is no price:** macro F1 +0.003, control 0%, OOD-safe switch-offs 1.4 points lower |
| H5, tug of war is not a transition problem | **Holds:** over 6 s at every weight; 59% of its steady windows in the exo-off band (bar: under 60%) |
| H6, OOD-safe switch-offs are a few tasks | **Holds:** squats, lift weight and lunges are 62 to 70% of them |

**Choice, by the rule fixed ahead: weight 5**, the smallest weight that meets every condition.

## Conclusion

- **The two protocols disagreed because of the share of transition windows, and because four people is few.** At
  D16's share (4%), a third of 18 participants are slow on ball toss; D16's three slow test participants were not
  bad luck. Weighting the transition windows five times brings sixteen of eighteen under 1 s and costs nothing
  that was measured. Twenty times adds nothing.
- **Two participants stay slow on ball toss** (BT17, BT23) at every weight.
- **Tug of war cannot be fixed at the transition.** The trees put only 59% of its steady windows in the exo-off band.
  Assistance is ramped down within half a second and stays ramped; it is never at JME 1.0.
- **Squats after walking are switched off most of the time** (72% at weight 5), inside the first repetition. The
  start of a squat and of sitting down are the same hip movement. Under both Nature labellings of D17 squats and
  sit to stand are in the same regime and this conflict is gone (OOD-safe switch-offs 6.8% and 4.0% there).

## Post hoc: is tug of war late because its recordings start with standing?

Not planned before the run. Every tug of war bout begins at the start of its recording, so the first seconds might
be standing before the pull. For the 30 bouts: the 0.5 s spread of hip velocity reaches half its maximum 0.5 to
4.4 s after the recording starts (median about 1.5 s), and exo off comes a median 5.1 s after that (correlation of
the two times 0.70, 21 bouts that are switched off). Part of the wait is standing, most of it is not. Half-maximum
is an arbitrary mark; no threshold was tuned.

## Next

- Build the bundle at weight 5 as D16 built its (a new candidate). Whether to score it on the test participants,
  which D16's candidate was already scored on, is an open decision.
- BT17 and BT23 on ball toss: look at their bouts before designing anything.
- Tug of war needs a decision outside the trees: another assignment (ID-safe under both Nature labellings), or a
  signal the hip sensors do not carry.

## Caveats

- For the 14 training participants the encoders are not held out; the four validation participants, held out from
  everything, show the same pattern.
- Ball toss: 15 to 52 bouts per participant exist, about 10 cuts each were scored (202 cuts in all).

## Caveats known before the run

- The encoders and the novelty fit were trained on the 14 training participants. For them only the trees are held
  out; the 4 validation participants are held out from everything and are reported separately.
- All cuts are splices. Tug of war has 30 bouts over the 18 participants (1 to 3 each), none with an onset inside
  the recording.
- A bundle built at the chosen weight is a new candidate. The test participants were read once for D16's; scoring
  another on them would be a second look and is not part of this experiment.
