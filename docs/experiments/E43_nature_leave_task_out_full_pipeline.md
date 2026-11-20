# E43: Leave-task-out sweep of the whole awareness pipeline

| Field | Value |
|---|---|
| ID | E43 |
| Date | 2026-11-19 |
| Dataset | Nature 2024 (14 training, 4 validation, 4 test participants) |
| Status | Complete. Not yet written up in the research-update documents |
| Sources | Notebook `15_loto_full_pipeline.ipynb` |
| Code / notebooks | `ml/nature/awareness/loto.py` (`folds`, `tasks`, `train`, `fit`, `neighbours`, `check`); `train_vae.py --exclude-tasks`; `slurm/loto_{train,fit}.sbatch`, `slurm/submit_loto.sh`; `onboard/_loto_views.py`, `onboard/15_loto_full_pipeline.ipynb`; results `onboard/results/15_*.csv`, figures `onboard/figures/15_*.png`; runs `notebooks/nature/model_exploration/runs_loto/` (fits and neighbours only; encoders on holylabs) |

## Hypothesis

Every per-task *u* figure so far (E35, E39) scored tasks that the encoders, the classifier and the cutoffs had all
seen, so it shows a classifier on its own classes. The earlier held-out tests (E34, E35, E39, E42) removed a task from the
classifier only; the TCN-VAE had still trained on it. If the pipeline learned movement structure, a task removed from
**every** stage should still land on *u* near similar seen movement, and unseen dangerous movement should not reach JME 1.0.

## Method

- **Folds:** `none` (nothing held out; the seen reference, same code), each of the 26 tasks, each of the 5 task families.
  Three seeds each. Holding out a whole regime is not a fold (the classifier could never output it).
- **Per fold:** the TCN-VAE (ID + OOD-safe, 3 s + spectral, β 128) retrained without the fold's tasks (training and early
  stopping); the LSTM-VAE (ID, 3 s raw, β 1) retrained only when the fold holds an ID task, else the `none` fold's run;
  E42's 41-feature boosted tree refitted on the training participants without the tasks; *u* cutoffs rechosen on the
  validation participants without them. Test participants scored once.
- **Check:** `loto.py check` runs the fold fit on E42's deployed runs and reproduces notebook 14 to 1e-9.
- **Geometry:** in each fold's TCN-VAE latent (standardized), the 15 nearest training-participant windows (60,000 sampled
  from seen tasks, every class) of up to 3,000 test windows per held-out task. Reference: the `none` fold, each task
  queried against all other tasks.
- **JME link:** held-out *u* (median per task) against the JME paper's reported per-task hip R², RMSE and normalized
  MAE (Extended Data Fig. 4a/c/e, digitized from the PDF to about ±0.01: `ml/nature/estimator/results/paper_ed_fig4_hip.csv`).
- **Cluster:** 117 encoder runs (TCN-VAE about 35 min each on an A100). The first submission at `--mem=2.5G` was
  OOM-killed in the train-split export (jobstats sampling showed 1.8 GB and missed the peak), so the exports were rerun
  at 6G with training skipped.

## Result

| | Seen | Task held out | Family held out |
|---|---|---|---|
| AUROC ID vs OOD-safe | 0.985 | 0.815 ± 0.014 | 0.729 ± 0.021 |
| AUROC OOD-safe vs dangerous | 0.972 | 0.749 ± 0.037 | 0.829 ± 0.012 |
| Dangerous to JME 1.0 | 0% | 0.02% | 0.11% (worst fold × seed 0.52%) |
| Dangerous switched off | 83% | 35% | 53% |
| Safe switched off | 2.6% | 7.8% | 10.5% |
| ID given JME 1.0 | 88% | 49% | 9% |

- `none` fold (retrained encoders): macro F1 0.880 against E42's 0.877.
- Held-out dangerous tasks: sit-to-stand *u* 0.79 (41% off), ball toss 0.76 (28%), tug of war 0.71 (41%), step-ups
  0.51 (1%, they land next to lunges and lifting).
- Held-out ID tasks go to the ramp band (normal walk 0.49, stairs 0.51); held-out posture tasks rise toward exo off
  (squats 0.76, lifting 0.78, lunges 0.75); held-out dynamic and obstacle walk drop to JME 1.0 (next to normal walking).
- **Geometry:** neighbour overlap with the task's natural neighbours, median 0.93 (another task's: 0.25); top neighbour
  unchanged for 23 of 26 tasks. Held-out *u* against the neighbours' share-weighted regime: Spearman 0.97.
- **JME link (paper's numbers):** Spearman with hip R² −0.02, normalized MAE 0.07, RMSE 0.36 (p 0.07; family folds 0.58,
  p 0.002). RMSE mostly tracks moment size.
- **The labels do not follow the paper's numbers either.** E18 quotes R² 0.57–0.69 for the four dangerous tasks; the
  paper's figure shows 0.69–0.82 (sit-to-stand 0.80, step-ups 0.82, ball toss 0.78, tug of war 0.69). Under the paper's
  relative error (nMAE) and E27's worst-familiar-task rule, only tug of war (11.6%) and ball toss (10.8%) exceed the
  familiar envelope (weighted walk, 10.3%).

## Conclusion

The encoder generalizes as movement structure: an unseen task lands next to the movements it resembles, and *u* follows
the regimes of those neighbours. That makes the pipeline fail safe on unseen dangerous movement (essentially never JME
1.0) but not *recognize* it as dangerous: shutting it off depends on similar danger having been seen (step-ups, which
resemble safe lunges, stay in the ramp band). Unseen safe movement is handled conservatively (ID tasks lose full torque).
*u* does not follow the JME's reported per-task performance, and neither do the labels it was trained on: E18's quoted
R² values do not match the paper's figure. Making *u* mean "how well the JME performs" needs labels re-derived from
those numbers, then a retrained TCN-VAE and classifier.

## Caveats

- Four test participants.
- The neighbour-to-*u* correlation is partly by construction (the classifier reads the same latent); the preserved
  neighbourhood is the substantive result.
- Dangerous labels are the JME paper's per-task judgement (E18), not a per-window error.
