# D14: Is the head the wait? Trees, an SNGP head and a convolutional head on D13's transitions

| Field | Value |
|---|---|
| ID | D14 |
| Date | 2026-12-21 (hypotheses written before the run; run the same day) |
| Dataset | Nature 2024, `data/processed_nature/ae`; validation participants BT09, BT12, BT13, BT21 |
| Status | **Done.** Three seeds, code at `8026e36`. The convolutional head is faster than the trees on every task in every seed and passes the rule set before the run, narrowly; it switches more OOD-safe movement off after walking |
| Sources | Conversation of 2026-12-21, after D13 part H: "could it be that using a tree is the reason", and the proposal of a convolutional classifier at the end; E48's SNGP head (`ml/common/models/regime_head.py`, brought over from the E48 branch unchanged) |
| Code | `deployment/analyze_d14_heads.py`; its check is in `deployment/test_d13.py` |
| Results | `deployment/results/d14_refit.csv`, `d14_delay.csv`, `d14_summary.csv`, `d14.json`, `d14_run.log` |

## Question

[D13](D13_lstm_vae_window_and_sae.md) part G found that out of walking, exo off comes 2 to 3 s after a short dangerous
movement begins, and part H that refitting the boosted trees with spliced transitions in their training set brings sit
to stand to 0.87 s and ball toss to 0.93 s, for 0.011 macro F1. Step ups stayed at 2.84 s: the class is named in 0.5 s
but *u* does not hold above the exo-off cutoff. Is any of what is left the head's?

## Method

Everything not listed is D13 part H's: the deployed encoders (nothing in them is retrained), the training and
validation windows, the 23,540 transition windows of the training participants, part G's spliced onsets, the control,
walking cut onto OOD-safe tasks, the 0.5 s median, each validation participant's two cutoffs chosen on the other
three, and the split of the response time into evidence, margin and median. Seeds 0, 1, 2 (the three bundles).

| Head | Input | What it is |
|---|---|---|
| tree | the 41 features | the deployed head, `HistGradientBoostingClassifier` (balanced, 300 iterations). The same fit as D13 part H's 3.0 s arm |
| sngp | the 41 features, standardized | E48's head with E48's settings: spectral-normalized residual MLP (width 256, 3 blocks), random-feature Gaussian-process output layer (512 features), Laplace covariance, mean-field probabilities |
| conv | the TCN-VAE encoder's outputs before the latent, 64 channels at 30 steps of 0.1 s, plus the 2 novelty scores and 7 rhythm features | two strided 1-D convolutions (32 filters; 30 to 15 to 8 steps, order of time kept), the 9 window features joined, one hidden layer of 64, dropout 0.1 |

Each head is fitted twice: on the training windows, and on them plus the transition windows.

A correction to how the convolutional head was proposed: the latent the trees read is not one pooled vector. It is 4
channels at 8 steps of 0.375 s, so the trees already see time, coarsely. What the convolutional head adds is the
encoder's 64 channels at 0.1 s, not time as such.

The two networks are trained as E48 fixed it: Adam, learning rate 1e-3, batch 1,024, class-balanced cross-entropy, at
most 40 epochs, stopped with patience 4 on two training participants held out of the fit. Standardized inputs are
clipped at ±10. The trees use every training participant, so the networks fit on two people fewer. No setting was
tuned on the validation participants, and none will be after the run.

## Hypotheses (written before the run)

- **H1, the data and not the head.** Without transitions in training, every head takes over 1.5 s (median) to exo off
  on sit to stand, step ups and ball toss.
- **H2.** With transitions, every head is under 1.5 s on sit to stand and ball toss, and the heads are within 0.3 s
  of one another there.
- **H3, the convolutional head on step ups.** With transitions it brings step ups under 1.5 s (trees: 2.84 s). This is
  the claim the head was proposed for. My expectation is that it fails: the layer also drops out of exo off between
  step-up repetitions inside their own recordings, which no head on a 3 s window is told to bridge.
- **H4, the cost.** With transitions, the sngp and conv heads are within 0.01 macro F1 of the trees on the steady
  windows and within 0.5 points on safe windows switched off, and no head's control reaches exo off on more than 1%.
- **Expectation for sngp:** no faster than the trees (it reads the same 41 features), possibly steadier on step ups.
- Tug of war is not expected to move for any head.

A head replaces the trees only if it beats them on the response time of at least one task by more than 0.3 s with H4
holding. Otherwise the trees with transitions stay the candidate.

## Result

Three seeds, mean ± std over seeds. Times are the median from the cut to the smoothed *u* at exo off. The tree rows
reproduce D13 part H to the digit.

**Time to exo off, walking cut onto a dangerous task**

| Head | Transitions in training | Sit to stand | Ball toss | Step ups | Tug of war |
|---|---|---|---|---|---|
| tree | no | 1.99 ± 0.12 s | 3.32 ± 0.06 s | 3.13 ± 0.04 s | 6.95 ± 0.74 s |
| sngp | no | 1.88 ± 0.25 s | 3.30 ± 0.00 s | 3.22 ± 0.16 s | 6.68 ± 0.76 s |
| conv | no | 1.58 ± 0.10 s | 2.91 ± 0.78 s | 2.96 ± 0.21 s | 6.42 ± 0.03 s |
| tree | yes | 0.87 ± 0.14 s | 0.93 ± 0.18 s | 2.84 ± 0.16 s | 6.85 ± 0.79 s |
| sngp | yes | 0.80 ± 0.10 s | 0.89 ± 0.15 s | 2.49 ± 0.34 s | 6.48 ± 0.29 s |
| conv | yes | 0.62 ± 0.13 s | 0.64 ± 0.05 s | 1.93 ± 0.48 s | 6.48 ± 0.24 s |

**Exo off within 1 s of the cut, with transitions in training**

| Head | Sit to stand | Ball toss | Step ups |
|---|---|---|---|
| tree | 56 ± 7% | 57 ± 13% | 10 ± 9% |
| sngp | 66 ± 12% | 64 ± 16% | 15 ± 13% |
| conv | 83 ± 16% | 77 ± 18% | 28 ± 13% |

**Steady windows and safe movement, with transitions in training** (the deployed trees without transitions: macro F1
0.881, safe switched off 1.73%)

| Head | Macro F1 | by seed, against the trees | Safe switched off | Control at exo off | Walking, then an OOD-safe task: switched off within 10 s |
|---|---|---|---|---|---|
| tree | 0.870 | | 1.89% | 0% | 13.0% |
| sngp | 0.853 | -0.024, -0.019, -0.011 | 2.03% | 0.4% | 18.0% |
| conv | 0.862 | -0.012, -0.005, -0.008 | 1.97% | 0% | 19.4% |

- **H1 holds.** Without transitions every head is over 1.5 s on all three tasks (the fastest: conv on sit to stand,
  1.58 s). The wait is the training data's, whatever the head.
- **H2 holds, at its edge.** With transitions every head is under 1 s on sit to stand and ball toss. The spread
  between heads is 0.25 s and 0.29 s, and it is one-sided: conv is the fastest on both tasks in all three seeds.
- **H3 fails.** The convolutional head brings step ups to 1.93 s, not under 1.5 s. It is 0.34, 1.36 and 1.02 s
  faster than the trees by seed, and uneven across people: BT09 1.15 s and BT21 0.60 s, BT12 and BT13 2.35 s.
  Its median filter follows in 0.38 s against the trees' 0.80 s: once it is above the cutoff it stays there more.
- **H4 holds for conv on the mean and fails for sngp.** conv: -0.008 macro F1 against the trees (over 0.01 in one
  seed), safe switched off +0.09 points, control 0 of 240. sngp: -0.017.
- **The sngp head is no faster than the trees** (within 0.1 s on sit to stand and ball toss, 0.35 s on step ups with
  a seed spread as large) and less accurate. As expected: it reads the same 41 features.
- **By the rule set before the run, conv qualifies**: over 0.3 s faster than the trees on step ups (0.91 s) with H4
  holding. It does not clear 0.3 s on sit to stand (0.25 s) or ball toss (0.29 s).
- **Not in the rule, and against it:** walking cut onto an OOD-safe task is switched off within 10 s on 19.4% of
  bouts for conv against 13.0% for the trees: squats 88% against 62%, lunges 67% against 42%, lift weight 78%
  against 70%, jump 30% against 19% (5 to 10 bouts per task and seed). sngp does the same (18.0%). The faster heads
  are also the ones that call squats and lunges out of walking dangerous.
- Tug of war does not move for any head.
- Against the deployed layer the whole change (conv with transitions) is -0.019 macro F1 on steady windows.

## Follow-up: OOD-safe tasks switched off after walking (2026-12-21)

**Question.** Walking cut onto squats, lunges, lift weight and jump is switched off more by the faster heads. Does
that happen during the movement or after it, and is it a property of the transition or of the movement itself?

### Read from the first run's `d14_delay.csv` (post hoc, no new run)

Each spliced bout's `in_task_s` is the time after the cut that windows still end in the labelled bout (one
repetition: median 1.1 s jump, 1.7 s squats and lift weight, 1.9 s lunges); the piece runs on for 10 s in the same
recording. Share of bouts switched off (three seeds pooled; 24 to 27 bouts per task, 8 or 9 distinct):

| Task | Head | Transitions in training | Off within 10 s | Off inside the repetition |
|---|---|---|---|---|
| squats | tree | no / yes | 50% / 62% | 4% / 38% |
| squats | sngp | no / yes | 71% / 88% | 12% / 50% |
| squats | conv | no / yes | 71% / 88% | 58% / 71% |
| lunges | tree | no / yes | 33% / 42% | 4% / 25% |
| lunges | sngp | no / yes | 25% / 67% | 0% / 38% |
| lunges | conv | no / yes | 33% / 67% | 4% / 50% |
| lift weight | tree | no / yes | 67% / 70% | 26% / 30% |
| lift weight | sngp | no / yes | 70% / 70% | 44% / 44% |
| lift weight | conv | no / yes | 63% / 78% | 56% / 56% |
| jump | tree | no / yes | 0% / 19% | 0% / 19% |
| jump | sngp | no / yes | 4% / 22% | 0% / 11% |
| jump | conv | no / yes | 7% / 30% | 0% / 22% |

- **During the movement, not after.** With transitions the conv head switches squats off at a median 0.75 s into a
  1.7 s repetition, lunges at 0.8 s, lift weight at 1.0 s.
- **The confusion was already there.** Without transitions every head switches off 50 to 71% of squats and 63 to 70%
  of lift-weight bouts within 10 s; the trees and sngp did it late, mostly after the first repetition; conv was already inside it on squats and lift weight. Transitions in training
  and a faster head make the same call earlier (and on more lunges and jumps), as they do for the dangerous tasks.
- Every one of these bouts leaves JME 1.0 within 3 s, as it should.
- The other OOD-safe tasks are not affected: curbs, cutting, side shuffle, start and stop, tire run, backward walk,
  obstacle walk 0% for every head.

### Hypotheses for the new table (written after the reading above, before the run)

The new table (`d14_tasks.csv`) has no splice and no median: per task, the share of its steady validation windows
(the ones macro F1 is scored on) in each band, each participant with cutoffs chosen on the others.

- **H5, the movement and not the transition.** In steady windows, without transitions, every head puts more than 20%
  of squats and of lift-weight windows in the exo-off band, against under 5% for the OOD-safe class as a whole.
- **H6.** Transitions in training change the steady-window exo-off share of squats, lunges, lift weight and jump by
  less than 5 points for every head: they move the call earlier, they do not make more of them.

If H5 holds, the thing to settle is the label (a squat and a sit to stand without the chair are close to the same
hip motion), not the head.

### Result of the new table (three seeds, code `48b011f`, `d14_tasks.csv`)

The rerun reproduces the first run's `d14_delay.csv` exactly (every response time, all heads). Share of each task's
steady validation windows in the exo-off band, mean over seeds (std at most 2.1 points, sngp on squats 5.4):

| Task (steady windows) | tree, no / yes | sngp, no / yes | conv, no / yes |
|---|---|---|---|
| squats (235) | 17.6% / 20.1% | 18.3% / 20.6% | 19.0% / 18.4% |
| poses (974) | 10.2% / 10.0% | 11.3% / 9.7% | 11.4% / 10.4% |
| lift weight (1,224) | 5.3% / 6.3% | 7.7% / 7.1% | 4.3% / 5.3% |
| jump (1,295) | 1.7% / 2.2% | 2.8% / 3.2% | 2.1% / 3.3% |
| lunges (789) | 2.2% / 2.3% | 2.1% / 2.2% | 2.2% / 1.7% |
| all OOD-safe | 2.25% / 2.46% | 2.75% / 2.64% | 2.40% / 2.56% |

The other 13 OOD-safe tasks are under 2% for every head. For scale, the dangerous tasks' steady windows are in the
exo-off band at 96% (sit to stand), 69 to 75% (ball toss), 59 to 85% (step ups; conv 83 to 85%) and 51 to 57% (tug of war).

- **H5 fails.** Squats are at 17.6 to 19.0% without transitions, just under the 20% bar, and lift weight at 4 to 8%,
  far under it. Squats are the one OOD-safe task a head confuses with a dangerous one in steady windows; lunges,
  jump and lift weight are close to the class average.
- **H6 holds.** Transitions change these shares by at most 2.5 points (trees on squats); the heads agree within 3.

### What this says

- The switch-offs happen **during** the first repetition, not after it.
- They are **not** a steady-state confusion, except partly for squats: 2% of steady lunge windows are in the exo-off
  band, yet 42 to 67% of lunge bouts out of walking are switched off. The per-bout number counts one 0.5 s visit to
  the band anywhere in 10 s, and the 10 s holds what the steady windows leave out: the first repetition entered from
  walking and the movement between repetitions.
- Transitions in training do not make the heads call these tasks dangerous more often in steady windows (H6); they
  make the first repetition out of walking look like the start of a dangerous task. A walk into a squat or a lunge
  is close to a walk into a sit or a step up, and the training transitions label the second kind exo off.
- So the label is not shown wrong by this: 80% of steady squat windows and 98% of lunge windows are kept on. What
  is open is which part of the 10 s the late switch-offs fall in (between repetitions, or after the labelled bouts),
  which the saved times do not separate for the pieces whose response comes after the first repetition.
- The cost of a faster exo off is therefore a brief exo off at the start of squats, lunges and lift weight after
  walking, for every head, largest for conv. Whether that is acceptable is a controller question: exo off for part
  of the first squat is the conservative error.

## Conclusion

The head is a small part of the wait and the training data the large one: transitions in training take the trees
from 2 to 3 s to under 1 s on two of three tasks, and no head is fast without them. Given transitions, a convolutional
head on the encoder's outputs is a further 0.25 to 0.9 s faster and gets the exo off within 1 s on about 80% of sit
to stand and ball toss bouts against 57%. It pays 0.008 macro F1 and switches off more squats and lunges that follow
walking. An SNGP head on the same features as the trees buys nothing here.

Step ups are not solved by any head (1.93 s at best, two of four people at 2.35 s), and tug of war by none.

Next: (a) done in the follow-up above: the switch-offs fall inside the first repetition and are not a steady-state
confusion (squats in part); still open is how long each lasts and where the late ones fall; (b) the conv head tested once on the test participants and through E33's checks before any bundle;
(c) step ups and tug of war as D13 left them; (d) marked transitions on the lab exo.

## Caveats

- Every walking-to-dangerous transition is a splice, in training and in scoring; the cut by itself moves *u*.
- The convolutional head reads the encoder before its latent, so deploying it would add an output to the TCN-VAE
  engine. Not costed here.
- One architecture and one training recipe per network, fixed in advance: a negative result for a head is for that
  configuration.
