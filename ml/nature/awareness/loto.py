"""Leave-task-out sweep of the whole awareness pipeline (E43): does u extrapolate to movement it never saw?

    python ml/nature/awareness/loto.py folds                     # the folds and what each holds out
    python ml/nature/awareness/loto.py tasks > ml/nature/awareness/slurm/loto_train_tasks.txt   # GPU lines (loto_train.sbatch)
    python ml/nature/awareness/loto.py fit-tasks > ml/nature/awareness/slurm/loto_fit_tasks.txt # CPU lines (loto_fit.sbatch)
    bash ml/nature/awareness/slurm/submit_loto.sh                # on the cluster: both arrays, fits after the encoders
    python ml/nature/awareness/loto.py train --fold task_squats --arch tcn --seed 0   # one encoder, then its train-split export
    python ml/nature/awareness/loto.py fit --fold task_squats --seed 0               # the awareness layer of one fold (CPU)
    python ml/nature/awareness/loto.py neighbours --fold task_squats --seed 0        # where the held-out task lands (CPU)
    python ml/nature/awareness/loto.py check                     # fit() on E42's runs reproduces notebook 14 (laptop)

One fold removes a set of tasks H from every stage that learns, then scores the test participants once:

    TCN-VAE (ID + OOD-safe, 3 s + spectral, beta 128)   retrained without H (training and early-stopping windows)
    LSTM-VAE (ID, 3 s raw, beta 1) + novelty fit        retrained without H when H holds an ID task; otherwise the
                                                        'none' fold's run (it never saw an OOD task anyway)
    boosted-tree regime classifier (E42, 41 features)   fitted on the training participants without H
    u cutoffs                                           chosen on the validation participants without H

Folds (``get_folds``): 'none' (nothing held out: the seen reference, same code), every task alone (26), and every task
family (5; e.g. stairs + curbs + step-ups together, so a held-out task has no near twin left in training). Holding out a
whole regime is not a fold: the classifier could then never output it.

Each fit writes ``runs_loto/<fold>/fit_s<seed>.npz``: the test participants' windows (rec, end), their smoothed class
probabilities, u, the cutoffs, and the held-out tasks. Notebook 15 reads them.
"""
import argparse
import json
import logging
import os
from pathlib import Path
import re
import sys
import time

import numpy as np
import numpy.typing as npt
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
for folder in (REPO / 'ml' / 'common', HERE, REPO / 'notebooks' / 'nature' / 'model_exploration' / 'onboard', REPO / 'deployment'):
    sys.path.insert(0, str(folder))
import _novelty_scores as ns  # noqa: E402
import _regime_classifier as rc  # noqa: E402
import awareness as aw  # noqa: E402

LOG = logging.getLogger('loto')
SEEDS = (0, 1, 2)
SPLITS = ('train', 'val', 'test')
OUT_ROOT = Path(os.environ.get('HIPEXO_LOTO_RUNS', HERE / 'runs_loto'))      # E47 reruns the sweep into its own folder
DATA_DIR = Path(os.environ.get('HIPEXO_NATURE_AE_DATA', REPO / 'data' / 'processed_nature' / 'ae'))
# the deployed pipeline's two encoders (E39, E42): train_vae.py arguments, and the run folder name without the seed
ENCODERS = {'tcn': ('--arch tcn --inputs raw_3s_spectral --beta 128 --decoder-variance fixed --train-class ID-safe+OOD-safe',
                    'tcn_vae_raw_3s_spectral_b128_fixed'),
            'lstm': ('--arch lstm --inputs raw_3s --beta 1 --decoder-variance fixed --train-class ID-safe',
                     'lstm_vae_raw_3s_b1_fixed')}
# E48's regime-shaped TCN-VAE: the 'tcn' encoder trained on all three regimes with a supervised contrastive term on its
# posterior mean (train_vae.py --supcon). The weight comes from the pilot (regime_heads.py pilot); it is part of the run
# folder's name, so runs at different weights never collide.
SUPCON = float(os.environ.get('HIPEXO_SUPCON', 100))
ENCODERS['tcn_sup'] = (f'--arch tcn --inputs raw_3s_spectral --beta 128 --decoder-variance fixed '
                       f'--train-class ID-safe+OOD-safe+OOD-dangerous --supcon {SUPCON:g}',
                       f'tcn_vae_raw_3s_spectral_b128_fixed_sc{SUPCON:g}')
CLASSIFIER = {'class_weight': 'balanced', 'max_iter': 300}                     # notebook 06's choice, random state = seed


def get_slug(name: str) -> str:
    """'stairs / curbs / step-ups' -> 'stairs_curbs_step_ups'."""
    return re.sub(r'[^a-z0-9]+', '_', name.lower()).strip('_')


def load_tables(data_dir: Path) -> dict[str, pd.DataFrame]:
    meta = json.loads((data_dir / 'meta.json').read_text())
    return {k: pd.read_parquet(data_dir / meta['inputs'][k]['table']) for k in ('raw_3s', 'raw_3s_spectral')}


def get_folds(table: pd.DataFrame) -> dict[str, list[str]]:
    """Fold name -> held-out tasks: 'none', each task, each family."""
    rows = table.loc[table['in_task'], ['task', 'family']].astype(str).drop_duplicates()
    families = {f: sorted(g['task']) for f, g in rows.groupby('family')}
    return {'none': [], **{f'task_{t}': [t] for t in sorted(rows['task'])}, **{f'family_{get_slug(f)}': ts for f, ts in families.items()}}


def get_id_tasks(table: pd.DataFrame) -> set[str]:
    rows = table[table['in_task']]
    return set(rows.loc[rows['controller_class'] == aw.ID, 'task'].astype(str))


def get_run(fold: str, arch: str, seed: int, held: list[str], id_tasks: set[str]) -> Path:
    """The encoder run a fold uses: its own, except the LSTM-VAE of a fold that holds out no ID task ('none''s)."""
    own = arch != 'lstm' or bool(set(held) & id_tasks)
    return OUT_ROOT / (fold if own else 'none') / 'vae' / f'{ENCODERS[arch][1]}_s{seed}'


def get_train_tasks(folds: dict[str, list[str]], id_tasks: set[str]) -> list[str]:
    """One `loto.py train` line per encoder run the sweep needs; 'none' first (the smoke and jobstats task)."""
    lines = []
    for fold, held in folds.items():
        for arch in ('tcn', 'lstm'):
            if arch == 'tcn' or fold == 'none' or set(held) & id_tasks:
                lines += [f'train --fold {fold} --arch {arch} --seed {s}' for s in SEEDS]
    return lines


def train(fold: str, arch: str, seed: int, held: list[str], data_dir: Path, smoke: bool) -> None:
    """Train one fold's encoder, then export every training-participant window (``encode_split``) for the classifier."""
    import encode_split as es                                       # torch: only the GPU jobs need it
    import train_vae as tv
    root = OUT_ROOT / fold / 'vae'
    args = f'{ENCODERS[arch][0]} --seed {seed}'.split() + ['--out-root', str(root), '--data-dir', str(data_dir)]
    tv.main(args + (['--exclude-tasks', '+'.join(held)] if held else []) + (['--smoke'] if smoke else []))
    run = root / f'{ENCODERS[arch][1]}_s{seed}{"_smoke" if smoke else ""}'
    if (run / 'latents_train.npz').exists():
        LOG.info('%s: latents_train.npz exists', run)
    else:
        n = es.write_vae_split(run, 'train', data_dir, es.resolve_device(None))
        LOG.info('%s: %d training-participant windows -> latents_train.npz', run, n)


def get_detector_latents(run: Path, table: pd.DataFrame, keys: pd.DataFrame, split: str
                         ) -> tuple[npt.NDArray[np.float32], npt.NDArray[np.float32]]:
    """The LSTM-VAE's z and logvar for the windows in ``keys``, from the export that holds that split. (N, 32) x 2."""
    export = np.load(run / {'train': 'latents_train.npz', 'val': 'latents_val.npz', 'test': 'latents.npz'}[split])
    pick = ~export['is_train'] if split == 'test' else np.ones(len(export['rows']), bool)   # latents.npz: test part
    labels = ns.get_labels(table, export['rows'][pick])
    return tuple(rc.get_aligned(export[k][pick], labels, keys) for k in ('z', 'logvar'))


def get_layer_features(encoder: Path, detector: Path, tables: dict[str, pd.DataFrame]
                       ) -> tuple[dict[str, pd.DataFrame], dict[str, npt.NDArray[np.float64]]]:
    """Each split's in-task windows (``rc.get_split_rows``) and their E42 classifier features (N, 41): the TCN-VAE latent,
    the LSTM-VAE novelty scores (fitted on the detector's exported training sample) and the rhythm features."""
    rows = {s: rc.get_split_rows(tables['raw_3s'], s) for s in SPLITS}
    keys = {s: r[['rec', 'end']] for s, r in rows.items()}
    export = np.load(detector / 'latents.npz')
    fit_idx, _ = ns.get_fit_split(int(export['is_train'].sum()))
    novelty_fit = aw.fit_novelty(export['z'][export['is_train']][fit_idx], export['logvar'][export['is_train']][fit_idx])
    tcn = {s: rc.get_split_latents(encoder, tables['raw_3s_spectral'], keys[s], s) for s in ('train', 'val')}
    tcn['test'] = rc.get_latents(encoder, tables['raw_3s_spectral'], {'val': keys['val'], 'test': keys['test']})['test']
    x = {s: aw.get_features(tcn[s], aw.score_novelty(novelty_fit, *get_detector_latents(detector, tables['raw_3s'], keys[s], s)),
                            rows[s][list(aw.RHYTHM)].to_numpy(dtype = np.float64)) for s in SPLITS}   # (N, 41) each
    return rows, x


def fit(encoder: Path, detector: Path, held: list[str], seed: int, tables: dict[str, pd.DataFrame]) -> dict:
    """The E42 awareness layer without the tasks in ``held``: novelty on the detector's exported training sample, trees on
    the training participants (without the novelty fit windows), cutoffs on the validation participants; the test
    participants scored once. Returns the test windows' smoothed probabilities and u, and the cutoffs."""
    rows, x = get_layer_features(encoder, detector, tables)
    keys = {s: r[['rec', 'end']] for s, r in rows.items()}
    y = {s: r['controller_class'].astype(str).to_numpy() for s, r in rows.items()}
    seen = {s: ~r['task'].astype(str).isin(held).to_numpy() for s, r in rows.items()}

    fit_windows = rc.get_score_fit_windows(detector, tables['raw_3s'])
    in_sample = keys['train'].merge(fit_windows.assign(hit = True), on = ['rec', 'end'], how = 'left')['hit'].notna().to_numpy()
    keep = ~in_sample & seen['train']
    if set(y['train'][keep]) != set(aw.REGIMES):
        raise ValueError(f'holding out {held} leaves the classifier without a regime: {sorted(set(y["train"][keep]))}')
    model = HistGradientBoostingClassifier(**CLASSIFIER, random_state = seed).fit(x['train'][keep], y['train'][keep])

    def get_proba(s: str) -> npt.NDArray[np.float64]:                          # (N, 3), REGIMES order, smoothed
        p = pd.DataFrame(model.predict_proba(x[s]), columns = model.classes_)[list(aw.REGIMES)].to_numpy()
        return rc.get_smoothed(p, rows[s])

    proba = {s: get_proba(s) for s in ('val', 'test')}
    cutoffs = rc.get_cutoffs(aw.get_uncertainty(proba['val'][seen['val']]), y['val'][seen['val']])
    u = aw.get_uncertainty(proba['test'])
    if not np.isfinite(u).all():
        raise FloatingPointError('non-finite u on the test participants')
    return {'rec': keys['test']['rec'].to_numpy(), 'end': keys['test']['end'].to_numpy(), 'proba': proba['test'], 'u': u,
            'cutoffs': np.array(cutoffs), 'held_out': np.array(held, dtype = str), 'n_fit_windows': int(keep.sum())}


def run_fit(fold: str, seed: int, held: list[str], tables: dict[str, pd.DataFrame]) -> Path:
    id_tasks = get_id_tasks(tables['raw_3s'])
    encoder, detector = (get_run(fold, a, seed, held, id_tasks) for a in ('tcn', 'lstm'))
    for run in (encoder, detector):
        if not (run / 'latents_train.npz').exists():
            raise FileNotFoundError(f'{run}/latents_train.npz is missing: its `loto.py train` job has not finished')
    out = OUT_ROOT / fold / f'fit_s{seed}.npz'
    result = fit(encoder, detector, held, seed, tables)
    tmp = out.with_suffix('.tmp.npz')
    np.savez(tmp, **result, encoder = str(encoder.relative_to(HERE)), detector = str(detector.relative_to(HERE)))
    os.replace(tmp, out)                                                        # atomic: a crash never leaves half a file
    return out


NEIGHBOURS = 15                  # k of the k-NN vote, as notebook 03's participant-held-out k-NN
REFERENCE_WINDOWS = 60_000       # training-participant windows the neighbours are drawn from
QUERY_WINDOWS = 3_000            # per held-out task, test-participant windows


def get_neighbour_shares(fold: str, seed: int, held: list[str], tables: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Where the fold's TCN-VAE latent puts each held-out task: the share of its test windows' k nearest training
    windows (seen tasks only, every class) that belong to each task. The 'none' fold queries every task against the
    others, giving each task's natural neighbours with nothing held out. Latents standardized by the reference sample."""
    from sklearn.neighbors import NearestNeighbors
    rng = np.random.default_rng(seed)
    encoder = OUT_ROOT / fold / 'vae' / f'{ENCODERS["tcn"][1]}_s{seed}'
    table = tables['raw_3s_spectral']
    train, test = np.load(encoder / 'latents_train.npz'), np.load(encoder / 'latents.npz')
    train_task = table['task'].astype(str).to_numpy()[train['rows']]
    test_rows = test['rows'][~test['is_train']]
    test_z, test_task = test['z'][~test['is_train']], table['task'].astype(str).to_numpy()[test_rows]
    queries = held or sorted(set(test_task))
    out = []
    for task in queries:
        excluded = set(held) | {task}
        pool = np.flatnonzero(~np.isin(train_task, list(excluded)))
        ref = np.sort(rng.choice(pool, min(REFERENCE_WINDOWS, len(pool)), replace = False))
        mean, std = train['z'][ref].mean(axis = 0), train['z'][ref].std(axis = 0) + 1e-6
        on = np.flatnonzero(test_task == task)
        on = np.sort(rng.choice(on, min(QUERY_WINDOWS, len(on)), replace = False))
        nn = NearestNeighbors(n_neighbors = NEIGHBOURS).fit((train['z'][ref] - mean) / std)
        idx = nn.kneighbors((test_z[on] - mean) / std, return_distance = False)       # (Q, k) into ref
        shares = pd.Series(train_task[ref][idx].ravel()).value_counts(normalize = True)
        out.append(pd.DataFrame({'fold': fold, 'seed': seed, 'task': task, 'neighbour': shares.index, 'share': shares.to_numpy()}))
    return pd.concat(out, ignore_index = True)


def check(tables: dict[str, pd.DataFrame]) -> None:
    """fit() with nothing held out, on E42's runs, reproduces notebook 14's test scores (without LOF, u) to 1e-9."""
    root = REPO / 'notebooks' / 'nature' / 'model_exploration'
    want = pd.read_csv(root / 'onboard' / 'results' / '14_test_scores.csv')
    want = want[(want['features'] == 'without LOF') & (want['decision'] == 'u')].set_index('seed')
    y = rc.get_split_rows(tables['raw_3s'], 'test')['controller_class'].astype(str).to_numpy()
    n_fit = {}
    for seed in SEEDS:
        got = fit(root / 'runs_train_class' / 'id_ood_safe' / 'vae' / f'{ENCODERS["tcn"][1]}_s{seed}',
                  root / 'runs' / 'vae' / f'{ENCODERS["lstm"][1]}_s{seed}', [], seed, tables)
        metrics = rc.get_regime_metrics(y, rc.get_banded(got['u'], tuple(got['cutoffs'])))
        np.testing.assert_allclose([*got['cutoffs'], metrics['macro F1'], metrics['dangerous sent to JME 1.0 (%)']],
                                   want.loc[seed, ['cutoff 1', 'cutoff 2', 'macro F1', 'dangerous sent to JME 1.0 (%)']],
                                   atol = 1e-9, err_msg = f'seed {seed}')
        n_fit[seed] = got['n_fit_windows']
        print(f'seed {seed}: cutoffs {tuple(got["cutoffs"])}, macro F1 {metrics["macro F1"]:.4f}: matches notebook 14')
    # holding a task out removes exactly its training windows from the classifier's fit
    got = fit(root / 'runs_train_class' / 'id_ood_safe' / 'vae' / f'{ENCODERS["tcn"][1]}_s0',
              root / 'runs' / 'vae' / f'{ENCODERS["lstm"][1]}_s0', ['squats'], 0, tables)
    train = rc.get_split_rows(tables['raw_3s'], 'train')
    fit_windows = rc.get_score_fit_windows(root / 'runs' / 'vae' / f'{ENCODERS["lstm"][1]}_s0', tables['raw_3s'])
    squats = train[train['task'].astype(str) == 'squats'][['rec', 'end']].merge(fit_windows, how = 'left', indicator = True)
    assert n_fit[0] - got['n_fit_windows'] == int((squats['_merge'] == 'left_only').sum()), (n_fit[0], got['n_fit_windows'])
    print('check passed')


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description = __doc__, formatter_class = argparse.RawDescriptionHelpFormatter)
    parser.add_argument('command', choices = ('folds', 'tasks', 'fit-tasks', 'train', 'fit', 'neighbours', 'check'))
    parser.add_argument('--fold', default = None)
    parser.add_argument('--arch', choices = sorted(ENCODERS), default = 'tcn')
    parser.add_argument('--seed', type = int, default = 0)
    parser.add_argument('--data-dir', type = Path, default = DATA_DIR)
    parser.add_argument('--smoke', action = 'store_true')
    a = parser.parse_args(argv)
    logging.basicConfig(level = logging.INFO, format = '%(asctime)s %(message)s', datefmt = '%H:%M:%S')
    t0 = time.time()
    tables = load_tables(a.data_dir)
    folds, id_tasks = get_folds(tables['raw_3s']), get_id_tasks(tables['raw_3s'])
    if a.command == 'folds':
        for fold, held in folds.items():
            print(f'{fold:40s} {"+".join(held) or "-"}')
    elif a.command == 'tasks':
        lines = get_train_tasks(folds, id_tasks)
        print('\n'.join(lines))
        print(f'{len(lines)} encoder runs over {len(folds)} folds', file = sys.stderr)
    elif a.command == 'fit-tasks':
        print('\n'.join(f'fit --fold {fold} --seed {s}' for fold in folds for s in SEEDS))
    elif a.command == 'check':
        check(tables)
    elif a.fold not in folds:
        raise KeyError(f'unknown fold {a.fold!r}; see `loto.py folds`')
    elif a.command == 'train':
        train(a.fold, a.arch, a.seed, folds[a.fold], a.data_dir, a.smoke)
    elif a.command == 'neighbours':
        out = OUT_ROOT / a.fold / f'neighbours_s{a.seed}.csv'
        get_neighbour_shares(a.fold, a.seed, folds[a.fold], tables).to_csv(out, index = False)
        LOG.info('fold %s, seed %d -> %s', a.fold, a.seed, out)
    else:
        LOG.info('fold %s, seed %d -> %s', a.fold, a.seed, run_fit(a.fold, a.seed, folds[a.fold], tables))
    LOG.info('done in %.1f min', (time.time() - t0) / 60)


if __name__ == '__main__':
    main()
