# E48: A smooth regime head and a regime-shaped VAE latent in place of the boosted tree

| Field | Value |
|---|---|
| ID | E48 |
| Date | 2026-12-18 (set up) |
| Dataset | Nature 2024 (14 training participants; the 8 others scored leave-one-participant-out, as E46 and E47) |
| Status | **Set up, not run.** The code passes its check on synthetic data (`test_regime_heads.py`); nothing has touched the real arrays or the cluster |
| Sources | Conversation of 2026-12-18; a pasted recommendation (author not given) to replace the boosted tree with a smooth, distance-aware classifier, shape the VAE latent with a supervised contrastive loss, add an open-set fallback and synthesize dangerous examples in the latent; E47 (protocol and reference arms) |
| Code | `ml/common/models/regime_head.py` (`get_supcon_loss`, `SNGPHead`, `GaussianRegimes`); `ml/nature/awareness/train_vae.py --supcon`; `loto.ENCODERS['tcn_sup']`; `ml/nature/awareness/regime_heads.py` (`fit`, `summary`, `pilot`); `slurm/push_e48.sh`, `slurm/submit_e48.sh`, `slurm/e48_{fit,summary,pilot}.sbatch`; check `ml/nature/awareness/test_regime_heads.py` |

## Hypothesis

The pasted recommendation makes three claims that this pipeline can test, and E47's leave-task-out sweep is already the
test bench for them (tasks held out of every stage, scored on people nothing was fitted on):

1. **Head.** A boosted tree cuts the feature space into boxes and cannot extrapolate, so a smooth, distance-aware head on
   the same features should place unseen tasks better.
2. **Latent.** The TCN-VAE organizes its latent by movement, not by regime. A supervised contrastive term on the
   posterior mean, with the regime as the label, should pull each regime's tasks together so that an unseen task of that
   regime lands with them.
3. **Fallback.** A window far from both safe regimes in the latent should be switched off whatever the head says, so
   that only what is safe needs defining.

The question E48 answers is whether (1) and (2) together should replace the tree of E47's arm B (the awareness features
plus the frozen JME's features, held-out task AUROC 0.753, family 0.798).

**Prior expectation, written before the run.**

- *Head alone: a small effect or none.* E43 found that a held-out task lands among its natural neighbours in the latent
  (overlap 0.93), that is inside the region the training windows fill, where a tree and a smooth head both interpolate.
  The two differ far from the data, and there an SNGP head gives about 1/3 to each regime, which is *u* = 0.5: the ramp
  band, not exo off. So the head can lower "dangerous given JME 1.0" but cannot by itself raise "dangerous switched off".
- *Latent: uncertain.* It is the piece with a mechanism, and E47's arm A is weakest on held-out families (0.693). But
  with 26 tasks and three dangerous ones, the contrastive term can be satisfied by recognizing tasks, and a dangerous
  fold leaves two dangerous tasks to learn from.
- *Fallback: expected to cost more than it gives.* E37 found OOD-safe and dangerous tasks in the same periphery of the
  novelty space, so unseen safe tasks should be switched off along with unseen dangerous ones. And unseen stairs, the
  open failure of E47 (JME 1.0 for over 40% of windows in every arm), looks like walking to every input here, so a
  distance rule should not catch it.

## What the recommendation says against what is already measured here

| Claim in the note | Bearing of earlier results |
|---|---|
| A boosted tree is among the worst classifiers for unseen dangerous movement | Not tested before. E47's tree is the reference this experiment must beat. On a synthetic three-cluster check the tree gave one regime over 0.9 for about 40% of points far from the data and the SNGP head for none (`test_regime_heads.py`); that is a toy, not evidence about this data |
| An RBF-kernel SVM suits fewer than 5,000 labelled windows | The classifier is fitted on about 0.57 M windows (`jme_probe_fit.sbatch`), where an exact kernel SVM is not practical. SNGP's output layer is an RBF-kernel machine in random-feature form, so one head covers both suggestions |
| Define only what is safe; everything far from it is dangerous | E37 (periphery shared by OOD-safe and dangerous) and E32 (training on safe movement lowered dangerous detection, 0.757 to 0.69). Tested here as the `+F` arms |
| Synthesize dangerous examples by pushing latents outward along high-jerk directions | **Not in this run.** The regimes are defined by the JME's error (E45): stairs is dangerous and tug of war is ID, so "extreme kinematics" is not the label. Jerk features did not help (E19). A synthetic "far means dangerous" class would teach the head what the fallback already does by rule |
| Edge latency under 0.2 to 0.3 ms per head | Not measured. A device timing belongs to a deployment experiment, and only for an arm that passes |

## Method

Everything not listed is E47's: E45's labels for `nature_bilateral_aug`, the 32 folds (nothing held out, 26 tasks, 5
families), 3 seeds, heads fitted on the 14 training participants without the fold's tasks, the 0.5 s causal median, *u*
and its two cutoffs chosen leave-one-participant-out on the other 8 people's seen tasks, the same metrics.

**Feature sets**

| Set | Contents |
|---|---|
| A | E47's 41 awareness features (TCN-VAE latent 32, LSTM-VAE novelty 2, rhythm 7), the fold's own encoders |
| B | A + the frozen JME's 160 features |
| L | the TCN-VAE latent alone (32) |
| S, SB, Z | A, B and L with the latent of the **regime-shaped TCN-VAE** in place of E47's |

**Regime-shaped TCN-VAE** (`train_vae.py --supcon W`, `loto.ENCODERS['tcn_sup']`): E47's TCN-VAE (3 s + spectral,
β 128, fixed variance) with two changes. It trains on all three regimes (E47's saw ID + OOD-safe), and its objective is
NLL + β KL + W · SupCon, the supervised contrastive loss (Khosla et al. 2020, temperature 0.1) on the L2-normalized
posterior mean with the window's regime as the label. The fold's tasks are held out of it as before. Early stopping
stays on the validation negative ELBO alone, so no regime label of the validation participants (who are scored) picks
the epoch. The LSTM-VAE is E47's, unchanged.

**SupCon weight, by a pilot fixed in advance** (`submit_e48.sh --pilot`, `regime_heads.py pilot`): on the `none` fold,
seed 0, train W = 0 (three regimes, no contrastive term) and W = 10, 100, 1,000, 10,000. Take the largest W whose
validation reconstruction MSE is within 10% of W = 0's, the kind of rule that set the sparse autoencoder's penalty
(`train_ae.SPARSITY_WEIGHT`: the strongest that kept reconstruction within about 30%). No held-out-task score enters
the choice.

**Heads**

| Head | What it is |
|---|---|
| tree | E42's `HistGradientBoostingClassifier` (balanced, 300 iterations). A-tree and B-tree are read from E47's fits, not refitted |
| sngp | Spectral-normalized residual MLP (width 256, 3 blocks, residual scale 0.9) with a random-Fourier-feature Gaussian-process output layer (512 features, RBF kernel) and a Laplace posterior; probabilities by the mean-field correction (Liu et al. 2020). Standardized inputs, balanced class weights, Adam 1e-3, batch 1,024, at most 40 epochs, stopped on 2 of the 14 training participants. Settings fixed here, not tuned |
| gauss | One Gaussian per regime with a shared covariance on a latent (equal-prior LDA): the latent used directly as the classification space, with no further classifier |

**Arms**

| Stage | Arms | Needs |
|---|---|---|
| reference | A-tree, B-tree | E47's fits |
| `heads` | A-sngp, B-sngp, L-gauss | E47's encoder exports; CPU only |
| `shaped` | S-tree, SB-tree, S-sngp, SB-sngp, Z-gauss | the shaped encoders (GPU), then CPU |

**Fallback** (every arm also as `<arm>+F`): a window's novelty is the smaller of its squared Mahalanobis distances to
the ID-safe and OOD-safe Gaussians of its stage's latent (L or Z), after the 0.5 s causal median. A window above the
99th percentile of the other seven people's seen safe windows gets *u* = 1. The threshold and the cutoffs are both
chosen on those seven people with the fallback applied, so about 1% of seen safe windows are switched off by
construction.

**Pass rules, fixed before the run.** Each is E46's rule (`jme_probe.get_verdict`): on held-out tasks the OOD-safe vs
dangerous AUROC rises by more than the larger seed SD, the per-participant difference is positive for at least 7 of 8
people, and none of dangerous-to-JME-1.0, safe switched off, ID given JME 1.0 gets worse by more than its seed SD. The
same is reported for held-out families.

| Comparison | Arm | Against | Answers |
|---|---|---|---|
| head | B-sngp | B-tree | Claim 1, features unchanged |
| latent | SB-tree | B-tree | Claim 2, head unchanged |
| **replacement** | **SB-sngp** | **B-tree** | **Decides whether the tree is retired** |
| latent alone | Z-gauss | L-gauss | Does shaping make the latent a classification space by itself |
| fallback on the tree | B-tree+F | B-tree | Claim 3 on the current pipeline |
| fallback on the replacement | SB-sngp+F | SB-sngp | Claim 3 on the candidate |

- **What follows.** If *replacement* passes on tasks and families, SB-sngp becomes the regime classifier and gets a
  device implementation and timing. If only *latent* passes, the shaped encoder replaces E47's under the tree. If only
  *head* passes, the tree is replaced on the existing encoders, with no retraining. If none passes, the tree stays and
  the idea is dropped. A fallback is adopted only if its own comparison passes.
- **Stairs is reported separately** (share of unseen stairs windows given JME 1.0, per arm), since it is the open
  failure and the pooled AUROC can improve without it.

**Cluster** (`submit_e48.sh`; every job requests one core, per the project rules):

| Step | Jobs | Estimated cost (not measured) |
|---|---|---|
| `--heads-first`, then `--heads` | 96 CPU fits, summary | about 40 CPU-hours |
| `--pilot` | 5 TCN-VAE runs on a GPU | about 3.5 GPU-hours |
| `--shaped-first`, then `--shaped` | 95 more TCN-VAE runs, 96 CPU fits, summary | about 63 GPU-hours, 150 CPU-hours, 25 GB of exports on lab storage (`runs_loto_e45`) |

The estimates scale E46's and E47's job times (TCN-VAE 35 min; three trees under 2 h) and a 20 ms SNGP step timed on
one core of a development container. Each `-first` step runs one job to check with `jobstats` before the array, and the
`--mem` and `--time` requests in `e48_fit.sbatch` are placeholders until then. The shaped encoder is E47's model with
one extra 1,024 × 1,024 product per step, so the job layout is E47's; the pilot's log gives its seconds per epoch to
compare.

The `heads` stage costs no GPU time and answers claim 1 alone, so it can run first.

## Open decisions (Darius)

1. **The pilot rule for the SupCon weight** (largest W keeping validation MSE within 10% of W = 0). A looser bound
   gives a more regime-shaped, less reconstructive latent.
2. **Contrast by regime,** as proposed (task-agnostic). Contrasting by task or family would be a different experiment.
3. **The shaped encoder trains on dangerous windows.** Until now no encoder did (`train_ae.TRAIN_CLASSES`).
4. **Fallback percentile** (99th: 1% of seen safe windows switched off by construction).
5. **What a tie is worth.** The rule above needs a gain to change anything. Z-gauss would drop the tree, the LSTM-VAE
   features and the rhythm features from the classifier, so a tie there might still be worth taking for the device.
6. **Which JME's labels:** `nature_bilateral_aug`, inherited from E47 (its open decision 1).

## Result

Not run.

## Caveats

- **The shaped latent is in-sample for the labels** on the 14 training participants, and the heads are fitted on those
  latents. Scoring is on 8 other people, so the numbers are honest, but a head fitted on tighter clusters than it will
  meet can be over-confident. Cross-fitting the encoder would remove this and is not in this setup.
- **A null result for the head could be a poorly set head.** Its settings are fixed without tuning; the seen-task
  scores against the tree show whether it is a competent classifier at all.
- Six comparisons on two fold kinds; one decides, the others explain.
- E47's caveats carry over: the frozen JME trained on every task including each fold's held-out one, E45's labels come
  from the same 8 people, and there are three dangerous tasks.
- The spectral norms are estimated by one power iteration per training step, so the distance bounds hold approximately.
- None of these arms exists in `deployment/awareness.py`. The SNGP head at inference is a few matrix products and needs
  neither scikit-learn nor PyTorch, but that code is not written.
