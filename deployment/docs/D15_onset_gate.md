# D15: Exo off decided at the start of the movement: an onset head behind a gate

| Field | Value |
|---|---|
| ID | D15 |
| Date | 2026-12-21 (hypotheses written before the run; run the same day) |
| Dataset | Nature 2024, `data/processed_nature/ae`; validation participants BT09, BT12, BT13, BT21 |
| Status | **Set up, not run yet** |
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

## Caveats known before the run

- Every transition is a splice, in training and in scoring.
- The gate is scored on 10 s pieces after a cut. How often the steady head leaves JME 1.0 and the onset head then
  fires inside long recorded bouts with no cut is not measured here.
- The onset head sees 1,126 training cuts; the 16 recent signals are in raw units, so a sensor mounted differently
  shifts them.
