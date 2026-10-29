# E42: The regime classifier without LOF

| Field | Value |
|---|---|
| ID | E42 |
| Date | 2026-10-29 |
| Dataset | Nature 2024 (14 training, 4 validation, 4 test participants) |
| Status | Complete. Not yet written up in the research-update documents |
| Sources | Notebook `14_classifier_without_lof.ipynb`; deployment plan step 4 |
| Code / notebooks | `notebooks/nature/model_exploration/onboard/14_classifier_without_lof.ipynb`; results `onboard/results/14_{val_scores,test_scores,per_task,held_out_dangerous}.csv`; deployed through `deployment/awareness.py`, `deployment/export_awareness.py` |

## Hypothesis

E38 found LOF adds little to the regime classifier on its own (permutation drop in macro F1 0.013 ± 0.023, within
noise) next to Mahalanobis and posterior variance on the same LSTM-VAE latent. On the Jetson, LOF is the only costly
novelty score: a 20-nearest-neighbour search over 15,000 stored latents, most of the 5.6 ms novelty scoring takes per
window (D04). Refitting E39's recommended classifier without the LOF column should keep its decision quality.

## Method

- E39's training fit, unchanged except for the features: 14 training participants without the novelty scores' 15,000
  fit windows, `HistGradientBoostingClassifier` (balanced, 300 iterations, random state = seed), 0.5 s causal median,
  *u* cutoffs on the 4 validation participants, 3 seeds.
- Two fits: **with LOF** (E39's 42 features, refitted; reproduces E39's cutoffs and test scores exactly) and **without
  LOF** (41 features).
- Decision rule, fixed before fitting, on validation only: drop LOF if the no-LOF fit's mean validation macro F1 is
  within 0.01 of the LOF fit's for both the argmax and the *u* decision, and no validation dangerous window reaches JME
  1.0.
- Then the test participants scored once, and each dangerous task left out of fitting in turn (E39's protocol, argmax).

## Result

**Validation** (the *u* cutoffs are chosen here, so *u* is optimistic for both fits alike):

| Decision | Features | Macro F1 | Dangerous to JME 1.0 | Safe switched off |
|---|---|---|---|---|
| argmax | with LOF | 0.874 ± 0.015 | 0.078% | 3.4% |
| argmax | without LOF | 0.880 ± 0.011 | 0.081% | 3.3% |
| *u* | with LOF | 0.883 ± 0.010 | 0.009% | 1.6% |
| *u* | without LOF | **0.892 ± 0.005** | **0%** | 1.5% |

- The rule as written fails on its last clause: the no-LOF argmax decision sends up to 0.13% of validation dangerous
  windows to JME 1.0 in one seed. The LOF fit does the same (0.078%), so the clause should have been "no worse than
  the LOF fit". This correction was made after seeing the results. On the deployed *u* decision the no-LOF fit meets
  the absolute clause too.

**Test participants** (scored once; *u*, cutoffs on validation):

| Features | Cutoffs | Macro F1 | Recall ID / OOD-safe / dangerous | Dangerous to JME 1.0 | Safe switched off |
|---|---|---|---|---|---|
| with LOF (E39) | 0.21 / 0.85 | 0.875 ± 0.006 | 0.89 / 0.93 / 0.82 | 0% | 2.7% |
| without LOF | 0.17 / 0.86 | **0.877 ± 0.007** | 0.89 / 0.94 / 0.80 | 0% | 2.4% |

- Per task, the main shift is ID-safe movement sent to the ramped JME instead of JME 1.0: stairs 41% (29% with
  LOF), weighted walk 23% (19%).
- **Unseen dangerous tasks** (share switched off): ball toss 61% (60% with LOF), sit-to-stand 60% (62%), tug of war 34%
  (38%), step-ups 5% (3%); all four 39.9% against 41.1%, 0.1% to JME 1.0 against 0.0%.
- Novelty scoring per window on the Jetson: 0.13 ms (p99 0.16) without LOF, against 5.6 ms with it (D04); on the Mac
  0.2 → 0.01 ms. The bundles shrink from 5–6 MB to 0.5–2.3 MB
  (the trees remain).

## Conclusion

Drop LOF. Without it, the classifier matches E39 on the test participants (macro F1 0.877 against 0.875, no dangerous
window at JME 1.0, fewer safe windows switched off), and the device no longer needs the neighbour search or the
15,000 stored latents. It does send more stair walking to the ramped JME, which is the safe direction. The deployed
bundles (`deployment/artifacts/awareness_s*.npz`) are now this 41-feature fit.

## Caveats

- Four test participants; the differences are within seed noise in both directions.
- The decision rule's last clause was corrected after the results were seen (see Result).
- The Jetson timing is of the novelty step alone; the full awareness loop has not been re-timed end to end.
