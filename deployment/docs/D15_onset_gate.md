# D15: Exo off decided at the start of the movement: an onset head behind a gate

| Field | Value |
|---|---|
| ID | D15 |
| Date | 2026-12-21 (hypotheses written before the run; run the same day) |
| Dataset | Nature 2024, `data/processed_nature/ae`; validation participants BT09, BT12, BT13, BT21 |
| Status | **Done.** Three seeds, code at `7fe623d`. The recent-signal inputs, not the gate, are the result: the one head with them and no gate gets exo off in 0.55 to 0.67 s on sit to stand, ball toss and step ups, with a higher macro F1 than the deployed layer. A follow-up (code `8364b56`) finds the speed is not the splice: movement-only inputs keep it, and on onsets with no splice the response is 0.27 to 0.35 s |
| Sources | Conversation of 2026-12-21, after D14's follow-up: "maybe we need to specifically have turn on and off be controlled by signals that fire directly at the start of the movement? Or make that our training set for what we already have" |
| Code | `deployment/analyze_d15_onset.py`; its check is in `deployment/test_d13.py` |
| Results | `deployment/results/d15_refit.csv`, `d15_bouts.csv`, `d15_summary.csv`, `d15.json`, `d15_run.log` |

## Question

D13 part H and D14 already put the start of a movement into the training set: windows ending 0.05 to 2.95 s after a
cut from walking, added to the steady windows of the one head. That head has to serve both jobs, and two things were
left: step ups (the class is named in about 0.5 s, but *u* does not hold above the exo-off cutoff: 2.84 s for the
trees, 1.93 s for the convolutional head), and squats, lunges and lift weight switched off in their first repetition
after walking.

Two ideas are tested here.

1. **A decision made at the start and held.** A second head that is trained on nothing but the start of a movement,
   read only when a movement starts, whose exo-off call is held instead of being re-argued every 50 ms.
2. **Signals that fire at the start.** Inputs that describe the last 0.5 s only, next to the 3 s features.

## Method

All encoders are the deployed ones. Training transitions are D13 part H's (1,126 cuts on the training participants,
23,540 windows, walking-to-walking cuts included as ID-safe); the scored transitions are D14's (part G's
walking-to-dangerous splices with its walking-to-walking control, part H's walking-to-OOD-safe splices), 10 s after
each cut. Trees are the deployed `HistGradientBoostingClassifier` settings. Cutoffs for each validation participant
are chosen on the other three.

| Arm | What decides exo off |
|---|---|
| steady head | D14's trees with transitions on the 41 features: smoothed *u* in the exo-off band. The reference; must reproduce D14 |
| steady head + recent signal | The same with 64 more inputs: mean, std, min and max of each of the 16 signals over the last 0.5 s. No gate |
| onset gate: layer | The steady head as above, **or** the gate: an onset head (trees fitted on the 23,540 transition windows only, 41 features) |
| onset gate: recent signal | The gate with an onset head on the 64 recent-signal inputs only |
| onset gate: layer + recent signal | The gate with an onset head on all 105 inputs |

**The gate**, fixed before the run: the onset head is read for 1.5 s after the steady head's smoothed *u* leaves the
JME 1.0 band (the trigger; it does so within 3 s on every OOD bout in D14). If the onset head's largest class is
OOD-dangerous in 3 windows in a row (0.15 s) inside that time, exo off is held for 3 s, by which time a window holds
only the new movement and the steady head rules alone. The onset head has no cutoff and nothing of the gate is tuned
on the validation participants.

Reported per task: share of bouts switched off within 10 s, within 1 s and inside the first repetition, the median
time to exo off, and the mean time spent off in the 10 s (new here; D14's follow-up had no duration).

## Hypotheses (written before the run)

Reference from D14, trees with transitions: sit to stand 0.87 s, ball toss 0.93 s, step ups 2.84 s; walking to an
OOD-safe task switched off within 10 s on 13.0% of bouts; control 0%.

- **H1, step ups.** The gate on the layer features brings the median time to exo off on step ups under 1.5 s.
  A held decision is what step ups lacked.
- **H2.** With the gate, sit to stand and ball toss are under 0.8 s, and off within 1 s on more than 70% of bouts
  (trees: 56% and 57%).
- **H3, the control.** Walking cut onto walking reaches exo off on at most 1% of bouts for every gate arm.
- **H4, the cost. Expected to fail.** The gate does not raise the share of walking-to-OOD-safe bouts switched off
  within 10 s by more than 5 points over the steady head. My expectation is that it does: the first second of a
  squat out of walking is close to the first second of a sit, and now one call holds exo off for 3 s.
- **H5, recent signal.** Adding the recent-signal inputs changes something that matters: against the same arm on the
  layer features alone, it is more than 0.1 s faster on at least one dangerous task, or switches off at least 5
  points fewer OOD-safe bouts. No expectation either way. The steady head with recent signal must also stay within
  0.005 macro F1 of the steady head on steady windows.
- Tug of war is not expected to move: its first seconds are quiet (D13 part G).

The gate is a candidate only if H1 and H3 hold and the mean time OOD-safe bouts spend switched off is at most 1.5
times the steady head's. Otherwise D14's result stands as it is.

## Result (three seeds, mean ± std over seeds, code `7fe623d`)

The steady head reproduces D14's trees with transitions (0.87 / 0.93 / 2.84 s, 13.0%).

**Walking to a dangerous task: median time to exo off, and the share of bouts off within 1 s**

| Arm | Sit to stand | Ball toss | Step ups | Tug of war | Control off |
|---|---|---|---|---|---|
| steady head | 0.87 ± 0.14 s, 56% | 0.93 ± 0.18 s, 57% | 2.84 ± 0.16 s, 10% | 6.85 ± 0.79 s | 0% |
| steady head + recent signal | 0.55 ± 0.05 s, 95% | 0.67 ± 0.03 s, 90% | 0.64 ± 0.01 s, 96% | 6.22 ± 0.14 s | 0% |
| onset gate: layer | 0.43 ± 0.01 s, 97% | 0.55 ± 0.09 s, 94% | 0.77 ± 0.18 s, 66% | 6.04 ± 2.07 s | 26.7 ± 3.6% |
| onset gate: recent signal | 0.40 ± 0.00 s, 99% | 0.52 ± 0.03 s, 96% | 0.52 ± 0.03 s, 99.5% | 6.85 ± 0.79 s | 0.4 ± 0.7% |
| onset gate: layer + recent signal | 0.46 ± 0.01 s, 99.5% | 0.52 ± 0.03 s, 97% | 0.53 ± 0.03 s, 98.5% | 6.85 ± 0.79 s | 0% |

The steady head leaves JME 1.0 (the gate's trigger) at a median 0.35 to 0.43 s after the cut, 0.28 to 0.30 s with
the recent signal. Step ups per participant, steady head + recent signal: 0.35, 0.55, 0.65, 0.70 s (steady head:
1.98 to 2.92 s). Exo off is reached inside the first repetition on 84 to 95% of dangerous bouts with the recent
signal and no gate, against 12% (step ups) to 61% for the steady head.

**Walking to an OOD-safe task (the cost), and steady windows**

| Arm | OOD-safe bouts off within 10 s | Inside the first repetition | Mean time off in 10 s | Macro F1, steady windows | Safe windows switched off |
|---|---|---|---|---|---|
| steady head | 13.0 ± 1.1% | 8.0% | 0.14 s | 0.870 | 1.89% |
| steady head + recent signal | 8.8 ± 1.5% | 4.3% | 0.06 s | 0.898 (+0.025, +0.028, +0.030 by seed) | 1.02% |
| onset gate: layer | 27.4 ± 3.5% | 25.8% | 0.94 s | as the steady head | |
| onset gate: recent signal | 14.4 ± 0.4% | 9.2% | 0.29 s | as the steady head | |
| onset gate: layer + recent signal | 14.7 ± 1.5% | 10.6% | 0.34 s | as the steady head | |

Steady head + recent signal by task, bouts off within 10 s (steady head in brackets): squats 33% (62%), lunges 4%
(42%), lift weight 52% (70%), jump 22% (19%), poses 20%, push 20%. Lift weight and lunges are never switched off
inside the first repetition, squats on 17% of bouts (38%). Its macro F1 is above the deployed layer's (0.881) and its
weakest participant is at 0.841 to 0.859 (steady head 0.839 to 0.849).

**Hypotheses**

- **H1 holds.** The gate on the layer features: step ups 0.77 s (0.65 / 0.68 / 0.98 by seed).
- **H2 holds.** Sit to stand 0.43 s and ball toss 0.55 s, 97% and 94% within 1 s.
- **H3 fails for the layer features, holds with the recent signal.** The onset head on the 41 features calls the
  walking-to-walking control dangerous on 26.7% of bouts; the cut alone trips the trigger and that head then fires.
  With recent-signal inputs: 0.4% and 0%.
- **H4 fails for the layer features, as expected (27.4% against 13.0%), and holds with the recent signal** (14.4%
  and 14.7%).
- **H5 holds, by a wide margin, and not where I looked for it.** The recent signal in the steady head with no gate
  is 0.3 s faster on sit to stand and ball toss, 2.2 s faster on step ups, switches off 4 points fewer OOD-safe
  bouts and is 0.028 macro F1 better on steady windows, in every seed.
- **The rule for the gate is not met by any gate arm:** the layer gate fails H3; the recent-signal gates hold OOD-safe
  bouts off for 0.29 and 0.34 s on average against a bar of 0.21 s.
- Tug of war does not move, as expected.

## Conclusion

The switch at the start of the movement comes from **what the head reads, not from a second head or a latch**. Sixty-four
numbers describing the last 0.5 s of raw signal, added to the 41 features of the existing trees with transitions in
training, give exo off at a median 0.55 to 0.67 s after the cut on sit to stand, ball toss and step ups (90 to 96% of
bouts within 1 s), solve step ups for all four participants, halve the time OOD-safe movement is switched off, and
raise macro F1 on steady windows from 0.870 to 0.898. It is better than D14's convolutional head on every count
(0.62 / 0.64 / 1.93 s, 19.4% of OOD-safe bouts, 0.862), with no change to the encoders or the engine.

The gate adds about 0.1 s on top of that and costs two to five times the time OOD-safe movement spends switched off.
It is not worth having next to the recent-signal inputs.

Why the 41 features were slow: every one of them is a summary of 3 s (the latent's steps, the novelty scores, the
rhythm features), so 0.5 s of a new movement is a sixth of what they describe. The recent-signal inputs describe
only the new movement.

Tug of war is still unsolved: its first seconds are quiet in every signal.

## Caveats

- **(Tested in the follow-up above: the speed holds without posture inputs and without a splice.)** The splice may
  flatter the timing, and the recent signal is the input best placed to profit from it. A cut goes
  from walking straight to the first sample of the task's recording: a person seated before a sit to stand, or
  standing still before a step up or a ball toss. The posture changes over the blend (a fraction of a second), which
  a body cannot do, and 0.5 s after the cut the recent-signal inputs hold only the new posture. The response times
  (about 0.5 s plus the median) are what that would give. In a real approach the person slows, stops and turns
  first; whether that gives the same lead is not known from spliced data. Three things say the gain is not only the
  splice: the walking-to-walking control is never switched off, fewer OOD-safe bouts are switched off and not more,
  and macro F1 on steady windows, which hold no splice, rises in every seed.
- Which of the 64 inputs carry it: measured in the follow-up (both; the spreads give the speed).
- The recent signals are in raw units. The validation participants are not in training, so the result does hold
  across people in this dataset; another sensor mounting or exo is not covered.
- The test participants have not been touched.

## Follow-up: is the speed the splice? (2026-12-21)

Two checks on the first caveat, both on the steady head with no gate.

1. **Posture or movement.** The 64 recent-signal inputs are split: *level* (the 16 means: where the body is) and
   *spread* (the 16 standard deviations and 16 ranges, max minus min: how much it moves, with no posture in them). A
   splice changes the level at once and for good; it cannot fake the spread beyond the 0.25 s around the cut that
   the walking-to-walking control also has.
2. **Onsets with no splice.** Every steady head is timed on the onsets inside the task recordings (rest into the
   task, the same recording throughout), as D13 part G timed the deployed layer: there the deployed layer was
   already in exo off before 93% of sit to stand, 46% of step up and 12% of ball toss repetitions, and took 0.40 to
   0.48 s on the rest.

A real approach lies between the two kinds of onset: walking, then the stance the task starts from, then the
movement. The splice measures walking straight into that stance; the recorded onset measures the stance into the
movement.

### Hypotheses (written before the run)

- **H6, movement carries it.** With the spread inputs alone added (no level), the median time to exo off on the
  splices is under 1.0 s on sit to stand, ball toss and step ups, and macro F1 on steady windows is at least 0.885
  (steady head 0.870, all 64 inputs 0.898). If it fails and the level inputs alone pass, the speed is posture, which
  the splice hands over for free.
- **H7, no splice.** On the recorded onsets of the dangerous tasks, the steady head with the recent signal is in exo
  off before the onset at least as often as the steady head (within 5 points), and on the others its median response
  is no slower and at most 0.5 s.
- **H8, the cost with no splice.** On the recorded onsets of OOD-safe tasks, the recent signal does not put more of
  them in exo off before or at the onset: the share whose state before the onset is exo off rises by at most 2 points.

No expectation on H6. H7 and H8 I expect to hold.

### Result (three seeds, mean ± std over seeds, code `8364b56`)

The rerun reproduces every per-bout time of the first run.

**Splices (walking to a dangerous task): median time to exo off, share within 1 s**

| Steady head with | Sit to stand | Ball toss | Step ups | OOD-safe bouts off | Macro F1, steady windows |
|---|---|---|---|---|---|
| layer features only | 0.87 ± 0.14 s, 56% | 0.93 ± 0.18 s, 57% | 2.84 ± 0.16 s, 10% | 13.0 ± 1.1% | 0.870 |
| + recent spread (movement, 32 inputs) | 0.62 ± 0.03 s, 86% | 0.76 ± 0.04 s, 80% | 0.79 ± 0.01 s, 74% | 12.8 ± 1.9% | 0.894 |
| + recent level (posture, 16 inputs) | 0.58 ± 0.05 s, 72% | 0.73 ± 0.04 s, 75% | 0.65 ± 0.00 s, 95% | 9.0 ± 2.3% | 0.891 |
| + both (64 inputs) | 0.55 ± 0.05 s, 95% | 0.67 ± 0.03 s, 90% | 0.64 ± 0.01 s, 96% | 8.8 ± 1.5% | 0.898 |

The control is never switched off by any of them.

**Recorded onsets of dangerous tasks, no splice** (640 sit to stand, 107 ball toss, 95 step up onsets per seed)

| Steady head with | Already in exo off before the onset (sit to stand / ball toss / step ups) | Median response of the rest | Of the rest, off inside the repetition (step ups) |
|---|---|---|---|
| layer features only | 91.5% / 14.3% / 37.9% | 0.38 / 0.44 / 0.45 s | 82% |
| + recent spread | 86.1% / 8.4% / 40.4% | 0.17 / 0.38 / 0.31 s | 100% |
| + recent level | 86.1% / 2.8% / 37.5% | 0.23 / 0.35 / 0.30 s | 99% |
| + both | 86.4% / 2.5% / 31.2% | 0.27 / 0.35 / 0.30 s | 99.5% |

Std over seeds of the medians is at most 0.05 s. Every onset not already off is answered, and over 96% within 1 s
for every head with recent inputs. OOD-safe recorded onsets whose state before the onset is exo off: 0.76% (layer
only), 0.35% (both), 0.88% (spread), 0.21% (level); ID-safe: 0% for all.

**Hypotheses**

- **H6 holds.** Movement alone, with no posture input, gives 0.62 / 0.76 / 0.79 s on the splices and 0.894 macro F1.
  Posture alone passes as well. They add up: the spread gives the speed, the level is what cuts the OOD-safe
  switch-offs (9.0% against 12.8%) and takes step ups from 74% to 95% within 1 s.
- **H7 holds on time and fails on the share already off.** With no splice the response is 0.27 to 0.35 s against
  0.38 to 0.45 s. But the head with both inputs is in exo off before the onset less often: ball toss 2.5% against
  14.3%, step ups 31.2% against 37.9%, sit to stand 86.4% against 91.5% (more than the 5 points allowed on two of
  three). It no longer calls standing still before a ball toss dangerous, and then answers the toss in 0.35 s.
- **H8 holds.** Fewer OOD-safe onsets are preceded by exo off, not more.

### What this says

The speed is not made by the splice. Inputs that hold no posture keep almost all of it, and where there is no splice
at all the head with recent inputs is faster still: about 0.3 s from the start of the movement, with every step up
repetition caught inside the repetition (82% before).

A real approach is walking, then the stance, then the movement. From walking into the stance the measured time is
0.55 to 0.67 s (splice, an upper kind of jump); from the stance into the movement it is 0.27 to 0.35 s (recorded). In
both the exo is off before or within about half a second of the dangerous movement starting. What remains unmeasured
is the slow part in between, a person decelerating and turning, which no recording here holds.

## Caveats known before the run

- Every transition is a splice, in training and in scoring.
- The gate is scored on 10 s pieces after a cut. How often the steady head leaves JME 1.0 and the onset head then
  fires inside long recorded bouts with no cut is not measured here.
- The onset head sees 1,126 training cuts; the 16 recent signals are in raw units, so a sensor mounted differently
  shifts them.
