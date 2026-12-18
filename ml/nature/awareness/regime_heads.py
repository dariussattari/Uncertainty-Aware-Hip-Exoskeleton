"""E48: a smooth, distance-aware regime head and a regime-shaped VAE latent against the boosted tree, on unseen tasks.

    python ml/nature/awareness/regime_heads.py train-tasks > ml/nature/awareness/slurm/e48_train_tasks.txt   # GPU lines (loto_train.sbatch)
    python ml/nature/awareness/regime_heads.py tasks --stage heads > ml/nature/awareness/slurm/e48_heads_tasks.txt
    python ml/nature/awareness/regime_heads.py tasks --stage shaped > ml/nature/awareness/slurm/e48_shaped_tasks.txt
    python ml/nature/awareness/regime_heads.py fit --stage heads --fold task_squats --seed 0     # CPU; E47's encoders
    python ml/nature/awareness/regime_heads.py fit --stage shaped --fold task_squats --seed 0    # CPU; the shaped encoder
    python ml/nature/awareness/regime_heads.py pilot-reference          # GPU: the three-regime TCN-VAE without SupCon
    python ml/nature/awareness/regime_heads.py pilot                    # the SupCon weight the pilot rule picks
    python ml/nature/awareness/regime_heads.py summary                  # metrics and the pass rules -> results/e48_*

Everything is E47's protocol (``jme_probe.py --setup e47``): E45's labels, loto's folds, trees and heads fitted on the 14
training participants without the fold's tasks, the 8 other people scored leave-one-participant-out, the same metrics.
``--data-dir`` must be ``relabel_data.py``'s copy of the arrays and ``HIPEXO_LOTO_RUNS`` E47's sweep folder.

Feature sets (per window)
    A    E47's 41 awareness features (TCN-VAE latent 32, LSTM-VAE novelty 2, rhythm 7), the fold's own encoders
    B    A + the frozen JME's 160 features                                  (E47's winning arm with the tree)
    L    the TCN-VAE latent alone (32)
    S    A with the latent of the regime-shaped TCN-VAE (``loto.ENCODERS['tcn_sup']``: trained on all three regimes
         with a supervised contrastive term on its posterior mean, without the fold's tasks)
    SB   S + the JME's features
    Z    the shaped latent alone (32)

Heads
    tree   the boosted tree of E42-E47 (``loto.CLASSIFIER``). A-tree and B-tree are read from E47's fits, not refitted.
    sngp   ``models.regime_head.SNGPHead``: spectral-normalized residual MLP + random-feature GP output layer.
    gauss  one Gaussian per regime with a shared covariance on a latent (``models.regime_head.GaussianRegimes``).

Stages: ``heads`` fits A-sngp, B-sngp and L-gauss on E47's encoder exports (no GPU, nothing retrained); ``shaped`` fits
S-tree, SB-tree, S-sngp, SB-sngp and Z-gauss once the shaped encoders exist. Each fit writes
``<loto runs>/<fold>/e48_<stage>_s<seed>.npz``.

Open-set fallback (arms named ``<arm>+F``): a window's novelty is the smaller of its squared Mahalanobis distances to the
ID-safe and OOD-safe Gaussians of its stage's latent (L or Z), after the 0.5 s causal median. A window whose novelty is
above the ``FALLBACK_QUANTILE`` of the other seven people's seen safe windows gets u = 1 (exo off), whatever the head
said. The threshold and the u cutoffs are both chosen on those seven people with the fallback applied.
"""
import argparse
import json
import logging
import os
from pathlib import Path
import sys
import time

import numpy as np
import numpy.typing as npt
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import jme_probe as jp  # noqa: E402  (puts ml/common, the onboard helpers and deployment on the path)
import loto  # noqa: E402
import _loto_views as lv  # noqa: E402
import _novelty_scores as ns  # noqa: E402
import _regime_classifier as rc  # noqa: E402
import awareness as aw  # noqa: E402
import relabel_data as rd  # noqa: E402
from models.regime_head import fit_gaussian_regimes  # noqa: E402

LOG = logging.getLogger('regime_heads')
STAGES = {'heads': ('tcn', ('A-sngp', 'B-sngp', 'L-gauss')),                     # stage -> (encoder, arms it fits)
          'shaped': ('tcn_sup', ('S-tree', 'SB-tree', 'S-sngp', 'SB-sngp', 'Z-gauss'))}
E47_ARMS = {'A-tree': 'A', 'B-tree': 'B'}                                       # read from E47's probe_s<seed>.npz
ARM_STAGE = {**{a: s for s, (_, arms) in STAGES.items() for a in arms}, **{a: 'heads' for a in E47_ARMS}}   # whose latent the fallback uses
FALLBACK = '+F'
FALLBACK_QUANTILE = 0.99                # of the seen safe windows' novelty: about 1% of them are switched off by construction
# the pass rules, fixed before the run (docs/experiments/E48): arm, the arm it must beat by jp.get_verdict's rule
COMPARISONS = {'head': ('B-sngp', 'B-tree'), 'latent': ('SB-tree', 'B-tree'), 'replacement': ('SB-sngp', 'B-tree'),
               'latent alone': ('Z-gauss', 'L-gauss'), 'fallback on the tree': ('B-tree+F', 'B-tree'),
               'fallback on the replacement': ('SB-sngp+F', 'SB-sngp')}
DECIDES = 'replacement'
# SNGP head training (fixed before the run; nothing here is tuned on the scored people)
SNGP = {'width': 256, 'blocks': 3, 'n_random': 512, 'lengthscale': 1.0, 'residual_scale': 0.9, 'ridge': 1.0}
HEAD_LR, HEAD_BATCH, HEAD_EPOCHS, HEAD_PATIENCE = 1e-3, 1024, 40, 4
STOP_PEOPLE = 2                         # training participants (the last in sorted order) held out to stop the head's training
SMOKE_EPOCHS = 2
# the SupCon weight pilot ('none' fold, seed 0): the largest weight whose validation MSE stays within this of weight 0
PILOT_WEIGHTS = (10, 100, 1000, 10000)
PILOT_MSE_RISE = 0.10
PILOT_ROOT = loto.OUT_ROOT / 'pilot_e48' / 'vae'


# ----------------------------------------------------------------------------- heads

def get_class_weights(y: npt.NDArray[np.int64], n_classes: int) -> npt.NDArray[np.float64]:
    """'balanced' weights, n / (K n_k); 0 for a class without windows. (N,) -> (K,)."""
    counts = np.bincount(y, minlength = n_classes).astype(np.float64)
    return np.divide(len(y), n_classes * counts, out = np.zeros(n_classes), where = counts > 0)


def fit_sngp(x: npt.NDArray, y: npt.NDArray, subject: npt.NDArray, seed: int, smoke: bool = False):
    """Train an SNGP head on (N, F) features with regime labels (N,) and return ``predict(x) -> (M, 3)`` probabilities in
    REGIMES order, and the epochs run. Features are standardized on the fitting windows; classes are weighted as
    'balanced'; training stops on the weighted cross-entropy of the ``STOP_PEOPLE`` held-out training participants."""
    import torch
    from models.regime_head import SNGPHead
    torch.set_num_threads(int(os.environ.get('SLURM_CPUS_PER_TASK', 1)))        # threads follow the allocation
    torch.manual_seed(seed)
    people = np.unique(subject)
    stop = np.isin(subject, people[-STOP_PEOPLE:]) if len(people) > STOP_PEOPLE else np.zeros(len(subject), bool)
    codes = pd.Categorical(y, categories = list(aw.REGIMES)).codes.astype(np.int64)
    if (codes < 0).any():
        raise ValueError(f'labels outside {aw.REGIMES}')
    mean, std = x[~stop].mean(axis = 0), x[~stop].std(axis = 0) + 1e-6
    to_tensor = lambda a: torch.from_numpy(((a - mean) / std).astype(np.float32))   # noqa: E731
    xt, yt = to_tensor(x[~stop]), torch.from_numpy(codes[~stop])
    xs, ys = to_tensor(x[stop]), torch.from_numpy(codes[stop])
    weight = torch.from_numpy(get_class_weights(codes[~stop], len(aw.REGIMES)).astype(np.float32))
    model = SNGPHead(x.shape[1], len(aw.REGIMES), seed = seed, **SNGP)
    opt = torch.optim.Adam(model.parameters(), lr = HEAD_LR)
    generator = torch.Generator().manual_seed(seed)
    best, best_state, stale, epochs = float('inf'), None, 0, 0
    for epoch in range(SMOKE_EPOCHS if smoke else HEAD_EPOCHS):
        model.train()
        for batch in torch.randperm(len(xt), generator = generator).split(HEAD_BATCH):
            loss = torch.nn.functional.cross_entropy(model(xt[batch]), yt[batch], weight = weight) + model.get_prior_penalty(len(xt))
            opt.zero_grad(set_to_none = True)
            loss.backward()
            opt.step()
        epochs = epoch + 1
        if not len(xs):                                                          # too few people to hold any out
            continue
        model.eval()
        with torch.no_grad():
            held = sum(torch.nn.functional.cross_entropy(model(xs[b]), ys[b], weight = weight, reduction = 'sum').item()
                       for b in torch.arange(len(xs)).split(8 * HEAD_BATCH)) / float(weight[ys].sum())
        if not np.isfinite(held):
            raise FloatingPointError(f'epoch {epoch}: the head\'s held-out loss is not finite')
        if held < best:
            best, stale, best_state = held, 0, {k: v.clone() for k, v in model.state_dict().items()}
        else:
            stale += 1
            if stale >= HEAD_PATIENCE:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    model.fit_covariance(xt[b] for b in torch.arange(len(xt)).split(8 * HEAD_BATCH))

    def predict(features: npt.NDArray) -> npt.NDArray[np.float64]:
        ft = to_tensor(features)
        return np.concatenate([model.predict_proba(ft[b]).numpy() for b in torch.arange(len(ft)).split(8 * HEAD_BATCH)]).astype(np.float64)

    return predict, epochs


def fit_tree(x: npt.NDArray, y: npt.NDArray, seed: int, smoke: bool = False):
    """E42's boosted tree; returns ``predict(x) -> (M, 3)`` in REGIMES order."""
    from sklearn.ensemble import HistGradientBoostingClassifier
    model = HistGradientBoostingClassifier(**{**loto.CLASSIFIER, **({'max_iter': 20} if smoke else {})}, random_state = seed).fit(x, y)
    return lambda features: pd.DataFrame(model.predict_proba(features), columns = model.classes_)[list(aw.REGIMES)].to_numpy()


def get_novelty(distances: npt.NDArray, rows: pd.DataFrame) -> npt.NDArray[np.float64]:
    """The fallback's score: the smaller squared distance to the two safe regimes' Gaussians, after the 0.5 s causal
    median by recording. (N, 3) in REGIMES order -> (N,)."""
    safe = [aw.REGIMES.index(r) for r in (aw.ID, aw.SAFE)]
    return ns.get_causal_median(distances[:, safe].min(axis = 1), rows['rec'].to_numpy(), rows['end'].to_numpy())


def fit_arms(arms: tuple[str, ...], features: dict[str, dict[str, npt.NDArray]], latent: str, y: npt.NDArray,
             subject: npt.NDArray, scored: dict[str, pd.DataFrame], seed: int, smoke: bool = False) -> dict[str, npt.NDArray]:
    """Fit each arm ('<features>-<head>') on ``features[<features>]['train']`` (already cut to the fitting windows, with
    labels ``y`` and participants ``subject``) and score the windows of ``scored`` (split -> its rows, in the order of the
    features): ``proba_<arm>`` (N, 3) smoothed, REGIMES order; plus, from the Gaussians on ``features[latent]``,
    ``distances`` (N, 3) and the fallback's ``novelty`` (N,)."""
    out = {}
    gaussians = fit_gaussian_regimes(features[latent]['train'], y, aw.REGIMES)
    for arm in arms:
        t0 = time.time()
        name, head = arm.split('-')
        x = features[name]
        if head == 'sngp':
            predict, epochs = fit_sngp(x['train'], y, subject, seed, smoke)
            out[f'epochs_{arm}'] = np.array(epochs)
        elif head == 'tree':
            predict = fit_tree(x['train'], y, seed, smoke)
        elif head == 'gauss':
            if name != latent:
                raise ValueError(f'{arm}: the Gaussian head reads the stage\'s latent, {latent!r}')
            predict = gaussians.predict_proba
        else:
            raise ValueError(f'unknown head in {arm!r}')
        proba = np.concatenate([rc.get_smoothed(predict(x[s]), rows) for s, rows in scored.items()])
        if not np.isfinite(proba).all():
            raise FloatingPointError(f'arm {arm}: non-finite probabilities')
        out[f'proba_{arm}'] = proba.astype(np.float32)
        LOG.info('arm %s: %d features, %d fit windows, %.0f s', arm, x['train'].shape[1], len(y), time.time() - t0)
    distances = {s: gaussians.get_distances(features[latent][s]) for s in scored}
    out['distances'] = np.concatenate(list(distances.values())).astype(np.float32)
    out['novelty'] = np.concatenate([get_novelty(distances[s], rows) for s, rows in scored.items()]).astype(np.float32)
    return out


def get_fit_path(stage: str, fold: str, seed: int, smoke: bool = False) -> Path:
    return loto.OUT_ROOT / (fold + ('_smoke' if smoke else '')) / f'e48_{stage}_s{seed}.npz'


def run_fit(stage: str, fold: str, seed: int, held: list[str], tables: dict[str, pd.DataFrame], smoke: bool) -> Path:
    """One fold's arms of one stage, tasks held out as in E47 (out of the encoders, the heads and the cutoffs)."""
    arch, arms = STAGES[stage]
    id_tasks = loto.get_id_tasks(tables['raw_3s'])
    encoder, detector = loto.get_run(fold, arch, seed, held, id_tasks), loto.get_run(fold, 'lstm', seed, held, id_tasks)
    for run in (encoder, detector):
        if not (run / 'latents_train.npz').exists():
            raise FileNotFoundError(f'{run}/latents_train.npz is missing: has its `loto.py train` job finished?')
    rows, x = loto.get_layer_features(encoder, detector, tables)
    emb = jp.add_embedding(rows, x, seed, smoke)
    keep = jp.get_fit_mask(rows['train'], detector, tables, held)
    full = {'A': x, 'B': {s: np.hstack([x[s], emb[s]]) for s in loto.SPLITS}, 'L': {s: x[s][:, :aw.LATENT_DIM] for s in loto.SPLITS}}
    names = {'heads': {'A': 'A', 'B': 'B', 'L': 'L'}, 'shaped': {'S': 'A', 'SB': 'B', 'Z': 'L'}}[stage]   # the same layouts, another encoder
    features = {name: {'train': full[layout]['train'][keep], **{s: full[layout][s] for s in jp.SCORED}} for name, layout in names.items()}
    scored = {s: rows[s] for s in jp.SCORED}
    result = fit_arms(arms, features, 'L' if stage == 'heads' else 'Z', rows['train']['controller_class'].astype(str).to_numpy()[keep],
                      rows['train']['subject'].astype(str).to_numpy()[keep], scored, seed, smoke)
    table = pd.concat(scored.values(), ignore_index = True)
    out = get_fit_path(stage, fold, seed, smoke)
    out.parent.mkdir(parents = True, exist_ok = True)
    tmp = out.with_suffix('.tmp.npz')
    np.savez(tmp, **result, rec = table['rec'].to_numpy(), end = table['end'].to_numpy(), held_out = np.array(held, dtype = str),
             n_fit_windows = int(keep.sum()), encoder = str(encoder), detector = str(detector), supcon = loto.SUPCON if stage == 'shaped' else 0.0)
    os.replace(tmp, out)                                                        # atomic: a crash never leaves half a file
    return out


# ----------------------------------------------------------------------------- scoring

def get_arm_windows(arm: str, fold: str, seed: int, held: list[str], u: npt.NDArray, novelty: npt.NDArray,
                    scored: pd.DataFrame) -> pd.DataFrame:
    """The fold's scored windows for one arm, without and with the fallback (``<arm>`` and ``<arm>+F``): u and the regime
    given under leave-one-participant-out cutoffs. For each person the fallback threshold (the ``FALLBACK_QUANTILE`` of
    novelty over the other people's seen safe windows) and the cutoffs come from the other people's seen-task windows.
    ``scored`` is aligned with ``u``: subject, task, controller_class."""
    task, regime, subject = (scored[c].astype(str).to_numpy() for c in ('task', 'controller_class', 'subject'))
    seen = ~np.isin(task, held)
    on = ~seen if held else np.ones(len(task), bool)
    safe = np.isin(regime, (aw.ID, aw.SAFE))
    plain, forced = np.empty(len(u), dtype = object), np.empty(len(u), dtype = object)
    u_forced = u.copy()
    for person in np.unique(subject):
        others, own = (subject != person) & seen, subject == person
        plain[own] = rc.get_banded(u[own], rc.get_cutoffs(u[others], regime[others]))
        threshold = np.quantile(novelty[others & safe], FALLBACK_QUANTILE)
        u_others = np.where(novelty[others] > threshold, 1.0, u[others])
        u_forced[own] = np.where(novelty[own] > threshold, 1.0, u[own])
        forced[own] = rc.get_banded(u_forced[own], rc.get_cutoffs(u_others, regime[others]))
    base = {'kind': lv.get_kind(fold), 'fold': fold, 'seed': seed, 'subject': subject[on], 'task': task[on], 'regime': regime[on]}
    return pd.concat([pd.DataFrame({'arm': arm, **base, 'u': u[on].astype(np.float32), 'given': plain[on]}),
                      pd.DataFrame({'arm': arm + FALLBACK, **base, 'u': u_forced[on].astype(np.float32), 'given': forced[on]})],
                     ignore_index = True)


def get_fits(smoke: bool = False) -> pd.DataFrame:
    """One row per (fold, seed) of E47's sweep: its probe file and whichever E48 stage files exist."""
    rows = []
    for probe in sorted(loto.OUT_ROOT.glob('*/probe_s?.npz')):
        fold, seed = probe.parent.name, int(probe.stem[-1])
        if fold.endswith('_smoke') != smoke:
            continue
        name = fold.removesuffix('_smoke')
        paths = {stage: get_fit_path(stage, name, seed, smoke) for stage in STAGES}
        rows.append({'fold': name, 'seed': seed, 'probe': probe, **{s: p if p.exists() else None for s, p in paths.items()}})
    return pd.DataFrame(rows)


def load_arm(fit: pd.Series, arm: str, scored: pd.DataFrame) -> tuple[npt.NDArray, npt.NDArray, pd.DataFrame, list[str]] | None:
    """u (N,), the fallback's novelty (N,), the windows' labels and the fold's held-out tasks for one arm of one fit;
    None when the stage it needs has not been fitted."""
    stage = ARM_STAGE[arm]
    if fit[stage] is None:
        return None
    d = np.load(fit[stage])
    keys = pd.DataFrame({'rec': d['rec'], 'end': d['end']})
    if arm in E47_ARMS:
        probe = np.load(fit['probe'])
        proba = rc.get_aligned(probe[f'proba_{E47_ARMS[arm]}'], pd.DataFrame({'rec': probe['rec'], 'end': probe['end']}), keys)
    else:
        proba = d[f'proba_{arm}']
    labels = keys.merge(scored, on = ['rec', 'end'], how = 'left')
    if labels['task'].isna().any():
        raise ValueError(f'{fit[stage]}: windows that are not in the scored participants\' table')
    return aw.get_uncertainty(proba), d['novelty'].astype(np.float64), labels, d['held_out'].tolist()


def summarize(tables: dict[str, pd.DataFrame], data_dir: Path, smoke: bool = False) -> dict:
    """Score every arm over every fit and write results/e48_{summary,per_person,per_task}.csv and e48_meta.json; returns
    the verdicts. One arm at a time, so the scored windows of all arms are never in memory together."""
    scored = pd.concat([rc.get_split_rows(tables['raw_3s'], s) for s in jp.SCORED], ignore_index = True)[['rec', 'end', 'subject', 'task', 'controller_class']]
    fits = get_fits(smoke)
    if fits.empty:
        raise FileNotFoundError(f'no E47 fits under {loto.OUT_ROOT} (probe_s<seed>.npz): HIPEXO_LOTO_RUNS must be E47\'s sweep folder')
    frames = {'summary': [], 'per_person': [], 'per_task': []}
    n_fits = {}
    for arm in ARM_STAGE:
        parts = []
        for _, fit in fits.iterrows():
            loaded = load_arm(fit, arm, scored)
            if loaded is not None:
                u, novelty, labels, held = loaded
                parts.append(get_arm_windows(arm, fit['fold'], fit['seed'], held, u, novelty, labels))
        n_fits[arm] = len(parts)
        if not parts:
            LOG.info('arm %s: no fits yet', arm)
            continue
        windows = pd.concat(parts, ignore_index = True)
        frames['summary'].append(windows.groupby(['arm', 'kind', 'seed']).apply(jp.get_metrics).reset_index())
        frames['per_person'].append(windows.groupby(['arm', 'kind', 'seed', 'subject']).apply(jp.get_metrics).reset_index())
        g = windows.groupby(['arm', 'kind', 'task', 'regime', 'seed'])
        per_task = g['u'].median().rename('u median').to_frame()
        for r in aw.REGIMES:
            per_task[f'given {r} (%)'] = 100 * g['given'].apply(lambda s, r = r: np.mean(s == r))
        frames['per_task'].append(per_task.groupby(['arm', 'kind', 'task', 'regime']).mean().reset_index())
        LOG.info('arm %s: %d fits, %d scored windows', arm, len(parts), len(windows) // 2)
    if not frames['summary']:
        raise FileNotFoundError(f'no E48 fits under {loto.OUT_ROOT} (e48_<stage>_s<seed>.npz)')
    results = {name: pd.concat(parts, ignore_index = True) for name, parts in frames.items()}
    prefix = 'e48_smoke' if smoke else 'e48'
    jp.RESULTS.mkdir(exist_ok = True)
    for name, frame in results.items():
        frame.to_csv(jp.RESULTS / f'{prefix}_{name}.csv', index = False)
    have = set(map(tuple, results['summary'][['arm', 'kind']].drop_duplicates().to_numpy()))   # a partial sweep is scored on what it has
    verdict = {name: {kind: jp.get_verdict(results['summary'], results['per_person'], kind, arm, against)
                      for kind in ('task', 'family') if {(arm, kind), (against, kind)} <= have}
               for name, (arm, against) in COMPARISONS.items()}
    verdict = {name: kinds for name, kinds in verdict.items() if kinds}
    sha = HERE / 'GIT_SHA'
    shaped = [p for p in fits['shaped'] if p is not None]
    meta = {'experiment': 'E48', 'jme': jp.JME, 'labels': rd.LABELS.name, 'arms': list(ARM_STAGE), 'fits_per_arm': n_fits,
            'comparisons': {k: list(v) for k, v in COMPARISONS.items()}, 'decides': DECIDES, 'fallback_quantile': FALLBACK_QUANTILE,
            'sngp': SNGP, 'head_training': {'lr': HEAD_LR, 'batch': HEAD_BATCH, 'max_epochs': HEAD_EPOCHS, 'patience': HEAD_PATIENCE, 'stop_people': STOP_PEOPLE},
            'supcon_weight': sorted({float(np.load(p)['supcon']) for p in shaped}), 'classifier': loto.CLASSIFIER, 'seeds': sorted(set(fits['seed'].tolist())),
            'git_sha': sha.read_text().strip() if sha.exists() else None, 'data_version': json.loads((data_dir / 'meta.json').read_text())['data_version'],
            'pass_rule': {'primary': jp.PRIMARY, 'min_people': jp.MIN_PEOPLE, 'guardrails': list(jp.GUARDRAILS)}, 'verdict': verdict}
    (jp.RESULTS / f'{prefix}_meta.json').write_text(json.dumps(meta, indent = 1))
    return verdict


# ----------------------------------------------------------------------------- the SupCon weight pilot

def get_pilot_choice(mse: dict[float, float], rise: float = PILOT_MSE_RISE) -> float:
    """The largest SupCon weight whose validation MSE is within ``rise`` of weight 0's. ``mse``: weight -> validation MSE,
    weight 0 included."""
    if 0 not in mse:
        raise KeyError('the pilot needs the weight-0 reference run (pilot-reference)')
    passing = [w for w, v in mse.items() if w > 0 and v <= (1 + rise) * mse[0]]
    if not passing:
        raise ValueError(f'no weight keeps the validation MSE within {rise:.0%} of {mse[0]:.4f}: {mse}')
    return max(passing)


def get_pilot_runs() -> pd.DataFrame:
    """The pilot's runs ('none' fold, seed 0): weight, validation MSE, NLL, KL and SupCon at the best epoch."""
    stem = loto.ENCODERS['tcn'][1]
    runs = {0.0: PILOT_ROOT / f'{stem}_s0', **{float(p.name.split('_sc')[1].split('_')[0]): p
                                               for p in (loto.OUT_ROOT / 'none' / 'vae').glob(f'{stem}_sc*_s0')}}
    rows = []
    for weight, run in sorted(runs.items()):
        if (run / 'summary.json').exists():
            s = json.loads((run / 'summary.json').read_text())
            rows.append({'weight': weight, **{k: s.get(f'val_{k}') for k in ('mse', 'nll', 'kl', 'supcon')}, 'best_epoch': s['best_epoch'],
                         'minutes': s['minutes']})
    return pd.DataFrame(rows)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description = __doc__, formatter_class = argparse.RawDescriptionHelpFormatter)
    parser.add_argument('command', choices = ('train-tasks', 'tasks', 'fit', 'summary', 'pilot-reference', 'pilot'))
    parser.add_argument('--stage', choices = sorted(STAGES), default = 'heads')
    parser.add_argument('--fold', default = None)
    parser.add_argument('--seed', type = int, default = 0)
    parser.add_argument('--data-dir', type = Path, default = loto.DATA_DIR)
    parser.add_argument('--smoke', action = 'store_true')
    a = parser.parse_args(argv)
    logging.basicConfig(level = logging.INFO, format = '%(asctime)s %(message)s', datefmt = '%H:%M:%S')
    t0 = time.time()
    if a.command == 'pilot':
        runs = get_pilot_runs()
        print(runs.to_string(index = False))
        print(f'SupCon weight by the pilot rule (validation MSE within {PILOT_MSE_RISE:.0%} of weight 0): '
              f'{get_pilot_choice(dict(zip(runs["weight"], runs["mse"]))):g}')
        return
    if a.command == 'pilot-reference':
        import train_vae as tv                                                  # torch: only this command needs it here
        args = loto.ENCODERS['tcn_sup'][0].split()
        args[args.index('--supcon') + 1] = '0'
        tv.main(args + ['--seed', '0', '--out-root', str(PILOT_ROOT), '--data-dir', str(a.data_dir)] + (['--smoke'] if a.smoke else []))
        return
    stored, regimes = loto.load_tables(a.data_dir), rd.load_regimes(jp.JME)
    tables = {k: rd.get_relabelled(t, regimes) for k, t in stored.items()}
    if any((tables[k]['controller_class'].astype(str) != stored[k]['controller_class'].astype(str)).any() for k in stored):
        raise ValueError(f'E48 needs the arrays relabelled for {jp.JME} (relabel_data.py); {a.data_dir} carries other regimes')
    folds = loto.get_folds(tables['raw_3s'])
    if a.command == 'train-tasks':
        print('\n'.join(f'train --fold {fold} --arch tcn_sup --seed {s}' for fold in folds for s in loto.SEEDS))
    elif a.command == 'tasks':
        print('\n'.join(f'fit --stage {a.stage} --fold {fold} --seed {s}' for fold in folds for s in loto.SEEDS))
    elif a.command == 'summary':
        print(json.dumps(summarize(tables, a.data_dir, a.smoke), indent = 1))
    elif a.fold not in folds:
        raise KeyError(f'unknown fold {a.fold!r}; see `loto.py folds`')
    else:
        LOG.info('-> %s', run_fit(a.stage, a.fold, a.seed, folds[a.fold], tables, a.smoke))
    LOG.info('done in %.1f min', (time.time() - t0) / 60)


if __name__ == '__main__':
    main()
