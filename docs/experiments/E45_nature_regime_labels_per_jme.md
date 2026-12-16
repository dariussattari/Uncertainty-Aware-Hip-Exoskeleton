# E45: Regime labels per JME, from each JME's own per-task performance

| Field | Value |
|---|---|
| ID | E45 |
| Date | 2026-11-20 |
| Dataset | Nature 2024, D08's validation and test windows (BT09, BT12, BT13, BT21; BT07, BT15, BT19, BT22), data version in `e45_meta.json` |
| Status | **Labels derived; thresholds proposed, not yet confirmed by Darius.** Nothing retrained |
| Sources | This conversation (2026-11-20), following E43 and E44 |
| Code | `ml/nature/estimator/jme_regime_labels.py` (`test_jme_regime_labels.py`); results `ml/nature/estimator/results/e45_jme_task_scores.csv`, `e45_jme_regime_labels.csv`, `e45_meta.json`, figure `e45_jme_regime_labels.png` |

## Hypothesis

E18's regimes were set by hand for one estimator (the paper's), and E44 showed they do not follow even that estimator's
reported performance. The project now carries six candidate JMEs (`data_processing/python/estimators.ESTIMATORS`). If
the regimes are defined purely by how well a JME estimates each task, every JME gets its own labels, and they should
differ a lot between a Nature-trained and a Sci-Rob-trained JME.

## Method

- **Predictions.** No model was trained or run: D08 already scored every candidate on every Nature validation and test
  window (`d08_nature.npz`, 1.24 M windows, both legs, 8 people that no candidate trained on). The Lab Model has
  predictions for the 4 test people only, through the Sci-Rob cohort's average IMU mounting (D08: approximate). The
  Nature Estimator (the paper's JME as deployed, `torque_estimated`) is added as a reference; it exists for 5 of the 8.
- **Score.** Hip R² of the estimate against inverse dynamics per task and person, averaged over the 3 seeds, then over
  people (the paper's headline metric and its inter-subject mean).
- **Rule, fixed before the labels were read:**

  | Regime | Controller | Score |
  |---|---|---|
  | ID-safe | JME at 1.0 | R² ≥ 2/3 |
  | OOD-safe | JME ramped down | 1/3 ≤ R² < 2/3 |
  | OOD-dangerous | exo off | R² < 1/3 |

  Three controllers, three equal bands of R² between "no better than a constant" and "perfect". The upper line is
  about the lowest per-task hip R² at which the paper ran full assistance (0.65, stairs, Extended Data Fig. 4a).
- **Near a threshold:** the participant-bootstrap 95% interval of the score (4,000 resamples) contains 1/3 or 2/3.
- **Context, not in the rule:** `ev_off` = 1 − SSE / Σ moment² (0 = no closer to the moment than the exo switched off),
  RMSE, normalized MAE, wrong-direction share (E27's definition).

## Result

Tasks per regime (26 tasks):

| JME | ID-safe | OOD-safe | OOD-dangerous | Near a threshold | Differ from E18 |
|---|---|---|---|---|---|
| Nature → Sci-Rob: both legs, perturbed | 14 | 9 | 3 | 11 | 16 |
| Nature: both legs, perturbed | 13 | 10 | 3 | 14 | 14 |
| Sci-Rob: both legs | 2 | 9 | 15 | 10 | 17 |
| Sci-Rob: hip + thigh | 1 | 6 | 19 | 6 | 17 |
| Sci-Rob: hip + thigh + pelvis | 1 | 4 | 21 | 8 | 20 |
| Lab Model (4 people, approximate mounting) | 0 | 5 | 21 | 5 | 21 |
| *Nature Estimator (paper, reference; 5 people)* | 16 | 10 | 0 | 18 | 17 |

The full task × JME grid is `e45_jme_regime_labels.png` (cell = regime, number = R²).

- **Nature-trained JMEs** (both; R² in brackets is Nature → Sci-Rob):
  - ID-safe: level, incline, weighted, dynamic and obstacle walk, curbs, cutting, start-stop, turn and step, tire run,
    lift weight, tug of war (0.76); push only for the fine-tuned one (0.67, 1 of 3 seeds).
  - OOD-safe: jump, meander, poses, side shuffle, twister, squats, ball toss (0.53), sit-to-stand (0.51).
  - OOD-dangerous: step-ups (−0.12, 40% wrong direction), lunges (0.15, 36%), then walk backward (0.33) for the
    fine-tuned model and stairs (0.15) for the Nature-only one.
- **Stairs is not ID for any JME** (best 0.46, the paper's own estimator). It is one of E18's four familiar tasks.
- **E18's dangerous tasks are mostly not the badly estimated ones.** For the Nature-trained JMEs, tug of war is ID-safe,
  ball toss and sit-to-stand are OOD-safe; only step-ups stays dangerous. Lunges and walk backward, OOD-safe in E18,
  are the new dangerous ones. The paper's estimator has no dangerous task at all (it has shank, foot and insole
  sensors: lunges 0.85, step-ups 0.75).
- **Sci-Rob-trained JMEs and the Lab Model have almost no ID-safe task on Nature data**: incline walk and curb down at
  best, and level walking is only OOD-safe (0.39 to 0.61). Their labels are mostly "off".
- **Many labels are fragile.** 5 to 14 of 26 tasks per JME sit near a threshold with 8 people. The 3 seeds disagree on
  5 of the 130 task labels (Nature → Sci-Rob: push, walk backward; Nature: side shuffle; Sci-Rob hip + thigh: dynamic
  walk; Sci-Rob + pelvis: obstacle walk).

Sensitivity of the counts (ID / OOD-safe / dangerous) to the thresholds:

| Thresholds | Nature → Sci-Rob | Nature | Sci-Rob both legs | Sci-Rob hip + thigh | Sci-Rob + pelvis | Lab Model |
|---|---|---|---|---|---|---|
| R² 0.60 / 0.30 | 16 / 8 / 2 | 15 / 8 / 3 | 4 / 7 / 15 | 3 / 5 / 18 | 1 / 4 / 21 | 0 / 5 / 21 |
| **R² 2/3 / 1/3** | 14 / 9 / 3 | 13 / 10 / 3 | 2 / 9 / 15 | 1 / 6 / 19 | 1 / 4 / 21 | 0 / 5 / 21 |
| R² 0.70 / 0.40 | 12 / 10 / 4 | 12 / 8 / 6 | 1 / 8 / 17 | 1 / 5 / 20 | 1 / 3 / 22 | 0 / 3 / 23 |
| R² 0.75 / 0.50 | 9 / 12 / 5 | 8 / 9 / 9 | 0 / 7 / 19 | 1 / 3 / 22 | 0 / 4 / 22 | 0 / 3 / 23 |
| `ev_off` 2/3 / 1/3 | 21 / 3 / 2 | 18 / 5 / 3 | 5 / 13 / 8 | 1 / 8 / 17 | 1 / 10 / 15 | 1 / 5 / 20 |

R² and `ev_off` disagree on tasks with a large sustained moment (sit-to-stand, squats, ball toss, lift weight): the JME
gets the level and direction right (`ev_off` 0.8 to 0.9, wrong direction 1 to 5%) but not the variation around it
(R² about 0.5).

## Tasks per regime, per JME

Hip R² in brackets, best first; * = near a threshold (bootstrap interval contains 1/3 or 2/3).

**Nature → Sci-Rob: both legs, perturbed**

| Regime | Tasks |
|---|---|
| ID-safe (14) | normal walk (0.88), incline walk (0.88), cutting (0.81), curb up (0.80), dynamic walk (0.80), lift weight (0.77), tug of war (0.76), start stop (0.75), curb down (0.75), tire run (0.74), turn and step (0.73), weighted walk* (0.70), obstacle walk* (0.69), push* (0.67) |
| OOD-safe (9) | jump* (0.66), meander* (0.63), poses (0.57), side shuffle* (0.56), ball toss (0.53), sit to stand* (0.51), twister* (0.51), squats* (0.45), stairs* (0.37) |
| OOD-dangerous (3) | walk backward* (0.33), lunges (0.15), step ups (−0.12) |

**Sci-Rob: both legs**

| Regime | Tasks |
|---|---|
| ID-safe (2) | incline walk* (0.72), curb down* (0.69) |
| OOD-safe (9) | curb up* (0.65), normal walk (0.61), start stop (0.55), obstacle walk (0.53), tug of war (0.51), dynamic walk* (0.45), turn and step (0.45), weighted walk* (0.40), stairs* (0.37) |
| OOD-dangerous (15) | meander* (0.28), cutting* (0.27), squats* (0.26), jump* (0.25), lift weight (0.14), tire run (0.12), poses (0.09), push (0.06), side shuffle (−0.00), step ups (−0.10), ball toss (−0.11), sit to stand (−0.14), twister (−0.18), lunges (−0.26), walk backward (−0.27) |

**Sci-Rob: hip + thigh**

| Regime | Tasks |
|---|---|
| ID-safe (1) | incline walk (0.76) |
| OOD-safe (6) | curb down* (0.63), curb up (0.62), obstacle walk* (0.57), start stop (0.49), weighted walk* (0.48), normal walk (0.39) |
| OOD-dangerous (19) | dynamic walk* (0.32), turn and step* (0.28), stairs* (0.21), meander (0.09), step ups (0.06), cutting (0.06), tire run (−0.01), side shuffle (−0.04), push (−0.05), poses (−0.16), lunges (−0.19), walk backward (−0.25), twister (−0.27), jump (−0.32), tug of war (−0.57), lift weight (−0.65), squats (−1.55), ball toss (−1.68), sit to stand (−3.11) |

**Nature: both legs, perturbed**

| Regime | Tasks |
|---|---|
| ID-safe (13) | incline walk (0.88), normal walk (0.88), cutting (0.81), curb up (0.79), tug of war (0.77), tire run (0.76), dynamic walk* (0.76), start stop (0.75), weighted walk (0.75), curb down (0.73), lift weight* (0.73), turn and step* (0.72), obstacle walk* (0.70) |
| OOD-safe (10) | jump* (0.65), meander* (0.62), poses* (0.59), push* (0.59), ball toss (0.49), squats* (0.48), sit to stand* (0.47), twister* (0.38), side shuffle* (0.36), walk backward* (0.36) |
| OOD-dangerous (3) | lunges (0.18), stairs* (0.15), step ups (−0.26) |

**Sci-Rob: hip + thigh + pelvis**

| Regime | Tasks |
|---|---|
| ID-safe (1) | curb down* (0.70) |
| OOD-safe (4) | curb up* (0.57), incline walk* (0.53), normal walk (0.53), dynamic walk* (0.38) |
| OOD-dangerous (21) | start stop* (0.27), obstacle walk* (0.26), tire run (0.24), turn and step (0.20), push (0.16), stairs* (0.16), cutting (0.14), step ups (0.11), lift weight (0.03), lunges (−0.02), weighted walk* (−0.04), side shuffle (−0.05), twister (−0.05), poses (−0.07), meander (−0.09), tug of war (−0.14), jump (−0.44), walk backward (−0.93), squats (−1.23), ball toss (−1.26), sit to stand (−1.63) |

**Lab Model**

| Regime | Tasks |
|---|---|
| ID-safe (0) | none |
| OOD-safe (5) | incline walk* (0.59), curb up (0.59), curb down* (0.57), normal walk (0.40), tug of war* (0.36) |
| OOD-dangerous (21) | obstacle walk* (0.27), dynamic walk (0.18), lunges (0.16), cutting (0.06), step ups (0.01), turn and step (−0.04), weighted walk* (−0.06), start stop (−0.10), tire run (−0.42), stairs (−0.43), push (−0.53), jump (−0.54), meander (−0.57), poses (−0.59), lift weight (−0.64), side shuffle (−0.88), twister (−0.92), ball toss (−1.22), squats (−1.49), walk backward (−1.52), sit to stand (−2.82) |

**Nature Estimator (paper, reference)**

| Regime | Tasks |
|---|---|
| ID-safe (16) | normal walk (0.88), lunges (0.85), incline walk (0.83), lift weight (0.82), cutting (0.81), tire run (0.76), step ups (0.75), curb down* (0.74), obstacle walk* (0.72), start stop* (0.72), curb up* (0.71), jump* (0.71), weighted walk* (0.69), side shuffle* (0.69), dynamic walk* (0.69), push* (0.68) |
| OOD-safe (10) | turn and step* (0.65), tug of war* (0.64), squats* (0.63), walk backward* (0.63), poses* (0.58), meander* (0.57), twister (0.55), ball toss* (0.52), stairs* (0.46), sit to stand* (0.40) |
| OOD-dangerous (0) | none |

## Conclusion

Performance-based regimes are estimator-specific and look nothing like E18's. For the two Nature-trained candidates the
rule gives a usable three-way split (14 / 9 / 3) with step-ups and lunges as the clear "off" tasks. For the Sci-Rob
family and the Lab Model the rule says they should not run at full gain on almost anything in the Nature task set,
which is a statement about cross-dataset transfer (D08), not only about tasks.

## Open decisions (Darius)

1. **Thresholds and metric.** R² at 2/3 and 1/3 is a proposal. `ev_off` would move the large-moment tasks
   (sit-to-stand, squats, ball toss) into ID-safe; decide whether "performs well" means tracking the variation (R²) or
   being closer to the moment than off (`ev_off`).
2. **Which JME's labels train the awareness layer.** Only the Nature-trained ones give enough ID tasks to train the
   novelty detector on Nature data. The Sci-Rob family would need its labels from Sci-Rob data instead.
3. **Stairs.** It drops out of ID under every variant; the LSTM-VAE's "familiar" set changes with it.

## Next steps

1. With the choices above: a `controller_class` variant per JME read from `e45_jme_regime_labels.csv`, retrain the
   TCN-VAE and classifier, rerun E43 (as E44's next steps).
2. Score the Lab Model on the 4 validation people too (`lab_model_windows.py --streams`), for 8 people like the others.

## Caveats

- Labels come from the validation and test people, the same people the awareness layer is later scored on. The labels
  are per task, not per window, but the test set is no longer untouched for anything tuned against these labels.
- 8 people (Lab Model 4, Nature Estimator 5); intervals are wide and per-person R² is unstable on tasks with little
  variance (poses, sit-to-stand).
- Offline, as-recorded inputs; no exo torque in the loop. The Lab Model's Nature inputs are approximate (D08).
