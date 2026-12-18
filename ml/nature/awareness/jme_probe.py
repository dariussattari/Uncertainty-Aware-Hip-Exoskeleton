"""E46 probe: do the frozen JME's last-layer features help the regime classifier place tasks it never saw?

    python ml/nature/awareness/jme_probe.py check                   # embedding reproduces D08's predictions; tables share one stream
    python ml/nature/awareness/jme_probe.py embed --seed 0          # the JME's features for every in-task 3 s window (GPU / MPS)
    python ml/nature/awareness/jme_probe.py tasks > ml/nature/awareness/slurm/jme_probe_tasks.txt
    python ml/nature/awareness/jme_probe.py fit --fold task_squats --seed 0     # three arms, tasks held out of the classifier
    python ml/nature/awareness/jme_probe.py summary                 # leave-one-participant-out cutoffs, metrics, pass rule

No encoder is trained. The awareness features are E42's (``loto.get_layer_features`` on the deployed TCN-VAE and LSTM-VAE
runs); the regimes are E45's per-task labels for ``JME``; the JME is frozen (D08 run, seed paired with the classifier's).

    embedding   the JME's 80 features at a 3 s window's last sample, from its own 249-sample window ending there, per leg
                (inputs as deployed: left leg mirrored) -> 160 values per window, [left | right]
    arms        A  E42's 41 features        B  A + the embedding        E  the embedding alone
    folds       loto's: nothing held out, each task, each family; held out of the classifier only
    people      trees on the 14 training participants; the 8 others scored leave-one-participant-out: u cutoffs chosen on
                seven (seen tasks), applied to the eighth

Each fit writes ``runs_jme_probe/<fold>/fit_s<seed>.npz`` (the 8 people's windows and each arm's smoothed probabilities);
``summary`` writes ``results/e46_{summary,per_person,per_task}.csv`` and ``e46_meta.json``.

``--setup e47`` is the same fit and scoring on the leave-task-out sweep rerun under E45's labels (E47): each fold's own
encoders (``loto.py train`` on ``relabel_data.py``'s copy of the arrays, so the fold's tasks are held out of the encoders
too), fits in ``<loto runs>/<fold>/probe_s<seed>.npz``, results ``results/e47_*``. ``--data-dir`` must be that copy.

    python ml/nature/awareness/jme_probe.py tasks --setup e47 --data-dir data/processed_nature/ae_e45_nature_bilateral_aug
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
REPO = HERE.parents[2]
sys.path.insert(0, str(HERE))
import loto  # noqa: E402  (puts ml/common, the onboard helpers and deployment on the path)
import _loto_views as lv  # noqa: E402
import _novelty_scores as ns  # noqa: E402
import _regime_classifier as rc  # noqa: E402
import awareness as aw  # noqa: E402
import relabel_data as rd  # noqa: E402

LOG = logging.getLogger('jme_probe')
JME = 'nature_bilateral_aug'                                # D08: Nature-trained, both legs' hip + thigh, no pelvis
ARMS = ('A', 'B', 'E')
SCORED = ('val', 'test')                                    # the 8 people neither the JME nor the encoders trained on
BATCH = 4096
SMOKE_STRIDE = 25                                           # --smoke: every 25th window, 20 boosting iterations
EXPLORE = REPO / 'notebooks' / 'nature' / 'model_exploration'
JME_RUNS = Path(os.environ.get('HIPEXO_JME_RUNS', REPO / 'ml' / 'nature' / 'estimator' / 'runs' / 'd08'))
JME_DATA = Path(os.environ.get('HIPEXO_JME_NATURE', REPO / 'data' / 'processed_nature' / 'jme22'))
TCN_RUNS = Path(os.environ.get('HIPEXO_PROBE_TCN', EXPLORE / 'runs_train_class' / 'id_ood_safe' / 'vae'))
LSTM_RUNS = Path(os.environ.get('HIPEXO_PROBE_LSTM', EXPLORE / 'runs' / 'vae'))
OUT_ROOT = HERE / 'runs_jme_probe'
SETUPS = {'e46': "E42's deployed encoders: tasks held out of the classifier only",
          'e47': "each loto fold's own encoders, retrained under E45's labels without the fold's tasks"}
RESULTS = HERE / 'results'
METRICS = ('AUROC ID vs OOD-safe', 'AUROC OOD-safe vs dangerous', 'dangerous to JME 1.0 (%)', 'dangerous switched off (%)',
           'safe switched off (%)', 'ID given JME 1.0 (%)')
PRIMARY = 'AUROC OOD-safe vs dangerous'
GUARDRAILS = {'dangerous to JME 1.0 (%)': 1, 'safe switched off (%)': 1, 'ID given JME 1.0 (%)': -1}   # sign of "worse"
MIN_PEOPLE = 7                                              # of 8: the pass rule's per-participant clause


# ----------------------------------------------------------------------------- labels and windows

def get_encoders(setup: str, fold: str, seed: int, held: list[str], id_tasks: set[str]) -> tuple[Path, Path]:
    """The (TCN-VAE, LSTM-VAE) runs a fit reads: E42's deployed ones, or the fold's own from the loto sweep."""
    if setup == 'e47':
        runs = (loto.get_run(fold, 'tcn', seed, held, id_tasks), loto.get_run(fold, 'lstm', seed, held, id_tasks))
    else:
        runs = (TCN_RUNS / f'{loto.ENCODERS["tcn"][1]}_s{seed}', LSTM_RUNS / f'{loto.ENCODERS["lstm"][1]}_s{seed}')
    return runs


def get_fit_path(setup: str, fold: str, seed: int, smoke: bool) -> Path:
    name = fold + ('_smoke' if smoke else '')
    return loto.OUT_ROOT / name / f'probe_s{seed}.npz' if setup == 'e47' else OUT_ROOT / name / f'fit_s{seed}.npz'


def get_stream_offsets(windows: pd.DataFrame, window: int) -> pd.Series:
    """Each recording's first sample in the concatenated stream, from a window table (start is global, end is local)."""
    offset = windows['start'] + window - 1 - windows['end']
    per_rec = offset.groupby(windows['rec']).agg(['min', 'max'])
    if not (per_rec['min'] == per_rec['max']).all():
        raise ValueError('a recording has windows with different stream offsets')
    return per_rec['min']


def get_window_ends(table: pd.DataFrame, window: int, smoke: bool) -> pd.DataFrame:
    """rec, end and the global index of the last sample of every in-task window of an awareness table."""
    rows = table.loc[table['in_task'], ['rec', 'end', 'start', 'split']].reset_index(drop = True)
    rows = rows.iloc[::SMOKE_STRIDE].reset_index(drop = True) if smoke else rows
    return rows.assign(last = rows['start'] + window - 1).drop(columns = 'start')


# ----------------------------------------------------------------------------- the JME's features

def load_jme(seed: int, device):
    """The frozen JME of one seed, its channel indices into the 22-channel inputs, and its standardization."""
    import torch
    from models.moment_tcn import MomentTCN
    meta = json.loads((JME_DATA / 'meta.json').read_text())
    ckpt = torch.load(JME_RUNS / f'{JME}_s{seed}' / 'best.pt', map_location = 'cpu', weights_only = True)
    idx = [meta['channels'].index(c) for c in ckpt['channels']]
    model = MomentTCN(len(idx), n_outputs = len(ckpt['joints'])).to(device)
    model.load_state_dict(ckpt['model'])
    if model.receptive_field != int(meta['window']):
        raise ValueError(f'JME window {model.receptive_field} != data window {meta["window"]}')
    return model.eval(), idx, ckpt['mean'].to(device), ckpt['std'].to(device)


def get_embedding(model, raw, last: npt.NDArray[np.int64], legs: npt.NDArray[np.int64], idx: list[int], mean, std
                  ) -> tuple[npt.NDArray[np.float32], npt.NDArray[np.float32]]:
    """The JME's last-layer features (N, 80) and its hip moment (N,) for the windows ending at global sample ``last`` on
    leg ``legs``; raw (n, 2, 22) unstandardized on the model's device. fp32 without autocast, as deployed."""
    import torch
    offsets = torch.arange(1 - model.receptive_field, 1, device = raw.device)
    feats, preds = [], []
    with torch.inference_mode():
        for e, l in zip(torch.from_numpy(last).to(raw.device).split(BATCH), torch.from_numpy(legs).to(raw.device).split(BATCH)):
            x = raw[e[:, None] + offsets, l[:, None]][:, :, idx]                # (B, W, 22) -> (B, W, C)
            x = ((x - mean) / std).transpose(1, 2).contiguous()                  # (B, W, C) -> (B, C, W)
            h = model.blocks(x)[:, :, -1]                                        # (B, F, W) -> (B, F)
            feats.append(h.float().cpu())
            preds.append(model.head(h)[:, 0].float().cpu())
    feat, pred = torch.cat(feats).numpy(), torch.cat(preds).numpy()
    if not (np.isfinite(feat).all() and np.isfinite(pred).all()):
        raise FloatingPointError('non-finite JME features (a window reaches samples with missing inputs?)')
    return feat, pred


def embed(seed: int, data_dir: Path, device, smoke: bool) -> Path:
    """Write ``runs_jme_probe/embedding_s<seed>.npz``: rec, end, emb (N, 160) for every in-task 3 s window."""
    import torch
    meta = json.loads((data_dir / 'meta.json').read_text())
    setting = meta['inputs']['raw_3s']
    ends = get_window_ends(pd.read_parquet(data_dir / setting['table']), int(setting['window']), smoke)
    model, idx, mean, std = load_jme(seed, device)
    raw = torch.from_numpy(np.load(JME_DATA / 'inputs.npy')).to(device)         # (n, 2, 22)
    last = ends['last'].to_numpy(np.int64)
    emb = np.concatenate([get_embedding(model, raw, last, np.full(len(last), leg, np.int64), idx, mean, std)[0]
                          for leg in (0, 1)], axis = 1)                         # (N, 80) x 2 -> (N, 160), [left | right]
    norm = pd.Series(np.linalg.norm(emb, axis = 1)).groupby(ends['split'].astype(str).to_numpy()).mean()
    LOG.info('seed %d: %d windows, mean feature norm per split %s', seed, len(emb), norm.round(3).to_dict())
    out = OUT_ROOT / f'embedding_s{seed}{"_smoke" if smoke else ""}.npz'
    out.parent.mkdir(parents = True, exist_ok = True)
    tmp = out.with_suffix('.tmp.npz')
    np.savez(tmp, rec = ends['rec'].to_numpy(), end = ends['end'].to_numpy(), emb = emb.astype(np.float32),
             norm_split = norm.index.to_numpy(dtype = str), norm_mean = norm.to_numpy(), jme = JME,
             jme_data_version = json.loads((JME_DATA / 'meta.json').read_text())['data_version'], data_version = meta['data_version'])
    os.replace(tmp, out)
    return out


# ----------------------------------------------------------------------------- the classifier arms

def add_embedding(rows: dict[str, pd.DataFrame], x: dict[str, npt.NDArray], seed: int, smoke: bool) -> dict[str, npt.NDArray[np.float32]]:
    """The frozen JME's features (N, 160) for each split's windows. A smoke embedding covers every 25th window, so
    ``rows`` and ``x`` are cut down, in place, to the windows that have one."""
    export = np.load(OUT_ROOT / f'embedding_s{seed}{"_smoke" if smoke else ""}.npz')
    emb_keys = pd.DataFrame({'rec': export['rec'], 'end': export['end']})
    emb = {}
    for s in loto.SPLITS:
        have = rows[s][['rec', 'end']].merge(emb_keys.assign(hit = True), on = ['rec', 'end'], how = 'left')['hit'].notna().to_numpy()
        if not (smoke or have.all()):
            raise KeyError(f'{int((~have).sum())} {s} windows have no JME embedding')
        rows[s], x[s] = rows[s][have].reset_index(drop = True), x[s][have]
        emb[s] = rc.get_aligned(export['emb'], emb_keys, rows[s][['rec', 'end']])     # (N, 160)
    return emb


def get_fit_mask(train: pd.DataFrame, detector: Path, tables: dict[str, pd.DataFrame], held: list[str]) -> npt.NDArray[np.bool_]:
    """Training-participant windows a classifier is fitted on: not the fold's tasks, and not the windows the detector's
    novelty scores were fitted on (in-sample scores). Raises when that leaves a regime without windows."""
    fit_windows = rc.get_score_fit_windows(detector, tables['raw_3s'])
    in_sample = train[['rec', 'end']].merge(fit_windows.assign(hit = True), on = ['rec', 'end'], how = 'left')['hit'].notna().to_numpy()
    keep = ~in_sample & ~train['task'].astype(str).isin(held).to_numpy()
    left = set(train['controller_class'].astype(str).to_numpy()[keep])
    if left != set(aw.REGIMES):
        raise ValueError(f'holding out {held} leaves the classifier without a regime: {sorted(left)}')
    return keep


def fit(fold: str, seed: int, held: list[str], tables: dict[str, pd.DataFrame], smoke: bool, encoder: Path, detector: Path) -> dict:
    """The three arms' trees fitted on the training participants without ``held``, on the features of one TCN-VAE run
    (``encoder``) and one LSTM-VAE run (``detector``); the 8 other people's smoothed regime probabilities per arm.
    ``tables`` carry E45's labels."""
    from sklearn.ensemble import HistGradientBoostingClassifier
    rows, x = loto.get_layer_features(encoder, detector, tables)
    emb = add_embedding(rows, x, seed, smoke)
    features = {'A': x, 'B': {s: np.hstack([x[s], emb[s]]) for s in loto.SPLITS}, 'E': emb}
    y = rows['train']['controller_class'].astype(str).to_numpy()
    keep = get_fit_mask(rows['train'], detector, tables, held)
    settings = {**loto.CLASSIFIER, **({'max_iter': 20} if smoke else {})}
    scored = pd.concat([rows[s] for s in SCORED], ignore_index = True)
    out = {'rec': scored['rec'].to_numpy(), 'end': scored['end'].to_numpy(), 'held_out': np.array(held, dtype = str),
           'n_fit_windows': int(keep.sum())}
    for arm in ARMS:
        t0 = time.time()
        model = HistGradientBoostingClassifier(**settings, random_state = seed).fit(features[arm]['train'][keep], y[keep])
        proba = [rc.get_smoothed(pd.DataFrame(model.predict_proba(features[arm][s]), columns = model.classes_)[list(aw.REGIMES)].to_numpy(),
                                 rows[s]) for s in SCORED]                      # (N, 3) each, REGIMES order
        out[f'proba_{arm}'] = np.concatenate(proba).astype(np.float32)
        if not np.isfinite(out[f'proba_{arm}']).all():
            raise FloatingPointError(f'arm {arm}: non-finite probabilities')
        LOG.info('fold %s seed %d arm %s: %d features, %d fit windows, %.0f s', fold, seed, arm, features[arm]['train'].shape[1],
                 int(keep.sum()), time.time() - t0)
    return out


def run_fit(setup: str, fold: str, seed: int, held: list[str], tables: dict[str, pd.DataFrame], smoke: bool) -> Path:
    encoder, detector = get_encoders(setup, fold, seed, held, loto.get_id_tasks(tables['raw_3s']))
    for run in (encoder, detector):
        if not (run / 'latents_train.npz').exists():
            raise FileNotFoundError(f'{run}/latents_train.npz is missing (setup {setup}: has its encoder job finished?)')
    out = get_fit_path(setup, fold, seed, smoke)
    out.parent.mkdir(parents = True, exist_ok = True)
    tmp = out.with_suffix('.tmp.npz')
    np.savez(tmp, **fit(fold, seed, held, tables, smoke, encoder, detector), encoder = str(encoder), detector = str(detector))
    os.replace(tmp, out)                                                        # atomic: a crash never leaves half a file
    return out


# ----------------------------------------------------------------------------- scoring

def get_scored_windows(path: Path, scored: pd.DataFrame) -> pd.DataFrame:
    """One fit as rows: per arm, each window the fold scores (its held-out tasks; every task for 'none') with u and the
    regime given under leave-one-participant-out cutoffs (chosen on the other people's seen-task windows)."""
    d = np.load(path)
    keys = pd.DataFrame({'rec': d['rec'], 'end': d['end']})
    rows = keys.merge(scored, on = ['rec', 'end'], how = 'left')
    if rows['task'].isna().any():
        raise ValueError(f'{path}: windows that are not in the scored participants\' table')
    task, regime, subject = (rows[c].astype(str).to_numpy() for c in ('task', 'controller_class', 'subject'))
    held = d['held_out'].tolist()
    seen = ~np.isin(task, held)
    on = ~seen if held else np.ones(len(task), bool)
    fold = path.parent.name
    parts = []
    for arm in ARMS:
        u = aw.get_uncertainty(d[f'proba_{arm}'])
        given = np.empty(len(u), dtype = object)
        for person in np.unique(subject):
            others = (subject != person) & seen
            given[subject == person] = rc.get_banded(u[subject == person], rc.get_cutoffs(u[others], regime[others]))
        parts.append(pd.DataFrame({'arm': arm, 'kind': lv.get_kind(fold), 'fold': fold, 'seed': int(path.stem[-1]),
                                   'subject': subject[on], 'task': task[on], 'regime': regime[on],
                                   'u': u[on].astype(np.float32), 'given': given[on]}))
    return pd.concat(parts, ignore_index = True)


def get_auroc(positive: npt.NDArray, negative: npt.NDArray) -> float:
    """``lv.get_auroc``, NaN when a side is empty (a person without windows of a regime)."""
    return lv.get_auroc(positive, negative) if len(positive) and len(negative) else float('nan')


def get_metrics(g: pd.DataFrame) -> pd.Series:
    """Notebook 15's summary of one group of scored windows."""
    u, r, given = g['u'].to_numpy(), g['regime'].to_numpy(), g['given'].to_numpy()
    dang, safe, ident = r == ns.DANGEROUS, np.isin(r, (ns.ID, ns.SAFE)), r == ns.ID
    with np.errstate(invalid = 'ignore'), np.testing.suppress_warnings() as quiet:
        quiet.filter(RuntimeWarning)                                            # mean of an empty selection -> NaN
        values = [get_auroc(u[r == ns.SAFE], u[ident]), get_auroc(u[dang], u[r == ns.SAFE]),
                  100 * np.mean(given[dang] == ns.ID), 100 * np.mean(given[dang] == ns.DANGEROUS),
                  100 * np.mean(given[safe] == ns.DANGEROUS), 100 * np.mean(given[ident] == ns.ID)]
    return pd.Series(values, index = list(METRICS))


def get_verdict(summary: pd.DataFrame, per_person: pd.DataFrame, kind: str = 'task', arm: str = 'B', against: str = 'A') -> dict:
    """E46's pass rule for ``arm`` against ``against`` (B against A in E46 and E47) on one fold kind (fixed before the
    run; see the experiment file)."""
    s = summary[summary['kind'] == kind].groupby('arm')[list(METRICS)].agg(['mean', 'std'])
    gain = float(s.loc[arm, (PRIMARY, 'mean')] - s.loc[against, (PRIMARY, 'mean')])
    spread = float(max(s.loc[against, (PRIMARY, 'std')], s.loc[arm, (PRIMARY, 'std')]))
    person = per_person[per_person['kind'] == kind].groupby(['arm', 'subject'])[PRIMARY].mean().unstack('arm')
    better = int(((person[arm] - person[against]) > 0).sum())
    worse = {m: bool(sign * (s.loc[arm, (m, 'mean')] - s.loc[against, (m, 'mean')]) > max(s.loc[against, (m, 'std')], s.loc[arm, (m, 'std')]))
             for m, sign in GUARDRAILS.items()}
    return {'kind': kind, 'gain': gain, 'seed_spread': spread, 'people_better': better, 'people': int(person.notna().all(axis = 1).sum()),
            'guardrail_worse': worse, 'passes': bool(gain > spread and better >= MIN_PEOPLE and not any(worse.values()))}


def summarize(tables: dict[str, pd.DataFrame], data_dir: Path, setup: str) -> dict:
    """Score every fit of one setup and write its result tables and ``<setup>_meta.json``; returns the verdict."""
    scored = pd.concat([rc.get_split_rows(tables['raw_3s'], s) for s in SCORED], ignore_index = True)[['rec', 'end', 'subject', 'task', 'controller_class']]
    pattern = get_fit_path(setup, '*', 0, False)
    paths = sorted(p for p in pattern.parents[1].glob(f'*/{pattern.name.replace("_s0", "_s*")}') if not p.parent.name.endswith('_smoke'))
    if not paths:
        raise FileNotFoundError(f'no fits matching {pattern}')
    windows = pd.concat([get_scored_windows(p, scored) for p in paths], ignore_index = True)
    summary = windows.groupby(['arm', 'kind', 'seed']).apply(get_metrics).reset_index()
    per_person = windows.groupby(['arm', 'kind', 'seed', 'subject']).apply(get_metrics).reset_index()
    g = windows.groupby(['arm', 'kind', 'task', 'regime', 'seed'])
    per_task = g['u'].median().rename('u median').to_frame()
    for r in aw.REGIMES:
        per_task[f'given {r} (%)'] = 100 * g['given'].apply(lambda s, r = r: np.mean(s == r))
    per_task = per_task.groupby(['arm', 'kind', 'task', 'regime']).mean().reset_index()
    RESULTS.mkdir(exist_ok = True)
    for name, frame in (('summary', summary), ('per_person', per_person), ('per_task', per_task)):
        frame.to_csv(RESULTS / f'{setup}_{name}.csv', index = False)
    verdict = {kind: get_verdict(summary, per_person, kind) for kind in ('task', 'family')}
    embeddings = {p.stem: dict(zip(np.load(p)['norm_split'].tolist(), np.load(p)['norm_mean'].round(4).tolist()))
                  for p in sorted(OUT_ROOT.glob('embedding_s?.npz'))}
    sha = HERE / 'GIT_SHA'
    meta = {'experiment': setup.upper(), 'encoders': SETUPS[setup], 'jme': JME, 'labels': rd.LABELS.name, 'arms': {'A': 'E42 features (41)', 'B': 'A + JME embedding (160)', 'E': 'JME embedding (160)'},
            'seeds': list(loto.SEEDS), 'classifier': loto.CLASSIFIER, 'fits': len(paths), 'folds': sorted({p.parent.name for p in paths}),
            'git_sha': sha.read_text().strip() if sha.exists() else None, 'data_version': json.loads((data_dir / 'meta.json').read_text())['data_version'],
            'embedding_norm_per_split': embeddings, 'pass_rule': {'primary': PRIMARY, 'min_people': MIN_PEOPLE, 'guardrails': list(GUARDRAILS)},
            'verdict': verdict}
    (RESULTS / f'{setup}_meta.json').write_text(json.dumps(meta, indent = 1))
    return verdict


# ----------------------------------------------------------------------------- checks

def check(data_dir: Path, device) -> None:
    """The awareness and JME window tables index one sample stream; the embedding through the JME's head reproduces D08's
    stored predictions; an awareness window's embedding is the JME window's that ends on the same sample."""
    import torch
    meta = json.loads((data_dir / 'meta.json').read_text())
    setting = meta['inputs']['raw_3s']
    table = pd.read_parquet(data_dir / setting['table'])
    jme_meta = json.loads((JME_DATA / 'meta.json').read_text())
    windows = pd.read_parquet(JME_DATA / 'windows.parquet')
    ae_offsets, jme_offsets = get_stream_offsets(table, int(setting['window'])), get_stream_offsets(windows, int(jme_meta['window']))
    both = ae_offsets.index.intersection(jme_offsets.index)
    if not (len(both) and (ae_offsets[both] == jme_offsets[both]).all() and meta['n_samples'] == jme_meta['n_samples']):
        raise AssertionError('the awareness and JME tables do not index the same sample stream')
    print(f'stream offsets agree on {len(both)} recordings ({meta["n_samples"]:,} samples)')

    stored = np.load(JME_RUNS / f'{JME}_s0' / 'd08_nature.npz')
    pick = np.random.default_rng(0).choice(len(stored['rows']), 20_000, replace = False)
    rows = windows.iloc[stored['rows'][pick]]
    model, idx, mean, std = load_jme(0, device)
    raw = torch.from_numpy(np.load(JME_DATA / 'inputs.npy')).to(device)
    last = (rows['start'] + int(jme_meta['window']) - 1).to_numpy(np.int64)
    feat, pred = get_embedding(model, raw, last, rows['leg'].to_numpy(np.int64), idx, mean, std)
    np.testing.assert_allclose(pred, stored['pred'][pick], atol = 2e-3, rtol = 0)   # fp32 on another device; D08 ran on an A100 with TF32 (D07: 1e-3)
    print(f'head(embedding) reproduces D08 on {len(pick):,} windows (max |diff| {np.abs(pred - stored["pred"][pick]).max():.1e} N m/kg)')

    ends = get_window_ends(table, int(setting['window']), smoke = True).iloc[:2000]
    assert (ends['last'] == ae_offsets[ends['rec']].to_numpy() + ends['end']).all()
    print(f'embedding shape {feat.shape}; awareness windows end on their recording\'s own samples\ncheck passed')


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description = __doc__, formatter_class = argparse.RawDescriptionHelpFormatter)
    parser.add_argument('command', choices = ('check', 'embed', 'tasks', 'fit', 'summary'))
    parser.add_argument('--fold', default = None)
    parser.add_argument('--seed', type = int, default = 0)
    parser.add_argument('--data-dir', type = Path, default = loto.DATA_DIR)
    parser.add_argument('--device', default = None)
    parser.add_argument('--smoke', action = 'store_true')
    parser.add_argument('--setup', choices = sorted(SETUPS), default = 'e46')
    a = parser.parse_args(argv)
    logging.basicConfig(level = logging.INFO, format = '%(asctime)s %(message)s', datefmt = '%H:%M:%S')
    t0 = time.time()
    if a.command in ('check', 'embed'):
        from train_ae import resolve_device                       # torch: only these two commands need it
        device = resolve_device(a.device)
        if a.command == 'check':
            check(a.data_dir, device)
        else:
            LOG.info('-> %s', embed(a.seed, a.data_dir, device, a.smoke))
    else:
        stored, regimes = loto.load_tables(a.data_dir), rd.load_regimes(JME)
        tables = {k: rd.get_relabelled(t, regimes) for k, t in stored.items()}
        if a.setup == 'e47' and any((tables[k]['controller_class'].astype(str) != stored[k]['controller_class'].astype(str)).any() for k in stored):
            raise ValueError(f'setup e47 needs the arrays relabelled for {JME} (relabel_data.py); {a.data_dir} carries other regimes')
        folds = loto.get_folds(tables['raw_3s'])
        if a.command == 'tasks':
            print('\n'.join(f'fit --setup {a.setup} --fold {fold} --seed {s}' for fold in folds for s in loto.SEEDS))
        elif a.command == 'summary':
            print(json.dumps(summarize(tables, a.data_dir, a.setup), indent = 1))
        elif a.fold not in folds:
            raise KeyError(f'unknown fold {a.fold!r}; see `loto.py folds`')
        else:
            LOG.info('-> %s', run_fit(a.setup, a.fold, a.seed, folds[a.fold], tables, a.smoke))
    LOG.info('done in %.1f min', (time.time() - t0) / 60)


if __name__ == '__main__':
    main()
