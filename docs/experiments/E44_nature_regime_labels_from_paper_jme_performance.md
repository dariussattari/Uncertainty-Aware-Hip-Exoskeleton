# E44: Regime labels from the JME paper's reported per-task performance

| Field | Value |
|---|---|
| ID | E44 |
| Date | 2026-11-19 |
| Dataset | Nature 2024; Molinaro, Scherpereel et al., *Nature* 2024, Extended Data Fig. 4 (`docs/papers/s41586-024-08157-7.pdf`, page 17) |
| Status | **Work in progress.** Labels audited and a relabel rule drafted; two decisions pending (below), nothing retrained |
| Sources | This conversation (2026-11-19), following E43 |
| Code / notebooks | `ml/nature/estimator/results/paper_ed_fig4_hip.csv` (digitized paper values); `onboard/_loto_views.get_paper_per_task`; `onboard/15_loto_full_pipeline.ipynb` sections 5 and 5.1; figure `onboard/figures/15_loto_jme_error_plane.png`; results `onboard/results/15_loto_jme_correlation.csv` |

## Hypothesis

The intent of the three regimes is that *u* follows **how well the JME performs** on a movement: JME at 1.0 where it is
good, ramped down where it is worse, exo off where it fails. The labels were set in E18 "from the paper's per-task
results". If so, the tasks should separate by the paper's reported hip R² and RMSE, and *u* (seen and held out, E43)
should follow those numbers.

## Method

- **Paper values.** The paper gives per-task results only as bars in Extended Data Fig. 4 (exact numbers are in its
  Supplementary Data 1, not in the repo). The page was rendered at 2.5× with PDFKit; the blue bars ("Our Approach",
  online, 10 subjects) of panels a (hip R²), c (hip RMSE, N·m/kg) and e (hip normalized MAE, % of the moment's
  peak-to-peak range) were read by pixel height against the axis ticks (about ±0.01). Paper tasks are mapped to the 26
  dataset folders as in `moment_data.PAPER_TASKS` (toe and heel walk → dynamic_walk, calisthenics → side_shuffle,
  run → tire_run, step over → obstacle_walk, turn → turn_and_step, push and pull recovery → push). Tasks with two bars
  (incline/declined walk, stair ascent/descent, jump in place/across) are averaged; the single curb bar goes to curb up
  and curb down.
- **Notebook 15, section 5:** Spearman between each task's median *u* (seen, task held out, family held out; E43) and
  the paper's hip R², RMSE and nMAE. **Section 5.1:** the paper's RMSE (x) against R² (y), coloured by *u*, shaped by
  label.
- **Relabel rule (E27's, applied to the paper's numbers):** an OOD task is dangerous if its error is worse than the
  worst of the four ID-safe tasks.

## Result

**E18's quoted numbers do not match the paper.** Paper's blue bars against E18:

| Task | E18 (R² / RMSE) | Paper, Extended Data Fig. 4 (R² / RMSE / nMAE) |
|---|---|---|
| Sit-to-stand | 0.57 / 0.19 | 0.80 / 0.145 / 6.1% |
| Step-ups | 0.69 / 0.26 | 0.82 / 0.24 / 6.9% |
| Tug of war | 0.58 / 0.21 | 0.69 / 0.20 / 11.6% |
| Ball toss | 0.66 / 0.32 | 0.78 / 0.31 / 10.8% |

They match neither the blue nor the red (baseline) bars; their source is unknown.

**The labels do not separate in the paper's error plane** (5.1): the dangerous tasks are spread out (sit-to-stand
among the safe tasks, ball toss at the worst RMSE), and ID-safe stairs has the lowest R² of any task (0.65).

**_u_ does not follow the paper's per-task performance** (Spearman, 26 tasks):

| *u* from | R² | nMAE | RMSE |
|---|---|---|---|
| seen | −0.12 | 0.20 | 0.31 |
| task held out | −0.02 | 0.07 | 0.36 (p 0.07) |
| family held out | 0.17 | −0.02 | 0.58 (p 0.002) |

RMSE mostly tracks moment size (E27: Spearman 0.81 with moment size), so its correlation is not evidence that *u*
follows relative JME quality.

**Relabel under the worst-familiar rule** (envelopes from the ID-safe tasks: R² 0.654 stairs, RMSE 0.18 stairs, nMAE
10.26% weighted walk):

| Metric | Dangerous | Changes from the current labels |
|---|---|---|
| nMAE (recommended: relative, comparable across moment sizes) | tug of war 11.6%, ball toss 10.8% | step-ups (6.9%) and sit-to-stand (6.1%) → OOD-safe. Dynamic walk (10.1%) sits just under the line |
| R² | none | all four dangerous → OOD-safe |
| RMSE | ball toss, lunges, cutting, step-ups, squats, side shuffle, tug of war, lift weight, tire run, jump | 10 tasks, mostly big-moment tasks |

## Conclusion (so far)

The regime labels, and so *u*, do not encode the JME's reported per-task performance: E18's numbers are not the paper's.
On the paper's relative error (nMAE), only tug of war and ball toss are worse than the worst familiar task. E43's
conclusions about geometry and fail-safe behaviour stand, but its "dangerous" class is the old one.

## Open decisions (Darius)

1. **Metric for "how well the JME performs":** nMAE (recommended), R² or RMSE, or a combination. Consider adding E27's
   wrong-direction share, which none of the paper's metrics show (push: 11.9%).
2. **What ID-safe means:** keep the 4 familiar tasks (the LSTM-VAE novelty detector is trained on exactly those) and
   relabel only safe/dangerous, or make all three regimes performance-based (stairs and weighted walk are not among the
   JME's best tasks).

## Next steps

1. Write the chosen rule into the labels (a new `controller_class` variant beside E18's, so both stay comparable).
2. Retrain the TCN-VAE (its training set is ID + OOD-safe, which changes) and refit the classifier: about 2 GPU-hours for
   the deployment encoders. Re-score test, then rerun E43 on the new labels (about 50 GPU-hours, `loto.py`; the fold list
   is unchanged).
3. Re-check E43 section 5 on the new labels: held-out *u* against the paper's nMAE.
4. Ask for or locate the paper's Supplementary Data 1 to replace the digitized values with exact ones.
5. Find where E18's numbers came from (Live_Update.docx "SEP 25 – OCT 2"), and correct E18 and the README.

## Caveats

- Digitized values, about ±0.01; online results on the paper's 10 participants, not ours.
- E27's rule makes the boundary depend on the single worst familiar task.
- Nothing has been retrained; every *u* in this entry is from the current (E18) labels.

## Housekeeping open on the cluster

- `runs_loto/` (about 40 GB, E43 encoders) is being moved to `/n/holylabs/LABS/pslade_lab/Lab/dsattari/hipexo_runs/` by
  job 62183981 (`slurm/move_runs.sh`, symlink left behind). Not confirmed finished: check
  `sacct -j 62183981` and `df -h ~` (home was 95 of 95 GB). Everything notebook 15 needs is already local.
