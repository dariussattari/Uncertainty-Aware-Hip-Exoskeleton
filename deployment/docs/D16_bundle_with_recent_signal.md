# D16: The awareness bundle with transitions and recent-signal inputs, scored once on the test participants

| Field | Value |
|---|---|
| ID | D16 |
| Date | 2026-12-21 (hypotheses written before the run) |
| Dataset | Nature 2024, `data/processed_nature/ae`; trees fitted on the 14 training participants, cutoffs on the 4 validation participants (BT09, BT12, BT13, BT21), the 4 test participants scored once |
| Status | **Set up; not run yet.** |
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

## Caveats known before the run

- Every transition is a splice; D15's follow-up argued the speed is not the splice's, but a real slowing and turning
  approach is in no recording.
- The steady features come from exported latents and the transition features from the encoders run locally (MPS).
  The check above bounds the difference; it is not zero.
- The device path (`awareness_runtime.py` with a 105-input bundle) is not run on the Jetson here, and the replay
  tools (`deployed_replay.py`) do not compute the recent-signal inputs yet.
