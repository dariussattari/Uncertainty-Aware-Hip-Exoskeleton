"""D16: the awareness bundle with walking-to-task transitions in the trees' training set and the recent-signal inputs,
built as ``export_awareness.py`` builds the deployed one and scored once on the test participants.

    .venv/bin/python deployment/export_awareness_recent.py --seeds 0 1 2

Per seed, three sets of trees on the deployed encoders and novelty fit:

  deployed                   the bundle ``awareness_s<seed>.npz`` as it is (41 features, steady windows).
  + transitions              the same 41 features; D13 part H's transition windows of the training participants added
                             to the training set.
  + transitions + recent     the 41 features and D15's 64 recent-signal inputs (mean, std, min, max of each raw signal
                             over the last 0.5 s), with the transitions: the candidate, saved as
                             ``awareness_recent_s<seed>.npz``.

Steady windows: every in-task window of the split, as ``export_awareness.py`` reads them (the encoders' exported
latents). The trees are fitted on the 14 training participants, the two u cutoffs chosen on the 4 validation
participants, and the 4 test participants scored once. Transitions and onsets are encoded here from the raw signal.
Timed per split (validation, test) with each bundle's own cutoffs, as the device would: walking cut onto dangerous and
OOD-safe bouts (``analyze_d13_delay.build_splices``) and the onsets inside the task recordings.

Checks before anything is saved: the deployed trees on these features give the bundle's stored test macro F1; the tree
arrays match scikit-learn; the per-window path of the device (``awareness.get_recent`` and ``get_features``) gives the
training inputs; the saved bundle loads to the same outputs.

``d16_steady.csv``, ``d16_bouts.csv``, ``d16_summary.csv``, ``d16_recorded.csv``, ``d16.json``.

D20 builds the same bundle with the transition windows weighted (D18's choice) and without scoring the test
participants: the trees on the 14 training participants, the cutoffs on the validation participants, and the
validation participants timed with them:

    .venv/bin/python deployment/export_awareness_recent.py --seeds 0 1 2 --weight 5 --splits val --stem awareness_w5 --tag d20
"""
import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np
import numpy.typing as npt
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analyze_d13 as d13  # noqa: E402
import analyze_d13_delay as dd  # noqa: E402
import analyze_d13_layer as dl  # noqa: E402
import analyze_d13_transitions as dh  # noqa: E402
import analyze_d15_onset as d15  # noqa: E402
import awareness as aw  # noqa: E402
from encoder_model import WINDOW  # noqa: E402
import export_awareness as ea  # noqa: E402  (also puts the notebook's helpers on the path)
import _regime_classifier as rc  # noqa: E402

DEPLOYED, MOVED, RECENT = 'deployed', '+ transitions', '+ transitions + recent signal'
N_INPUTS = {DEPLOYED: aw.N_FEATURES, MOVED: aw.N_FEATURES, RECENT: aw.N_FEATURES + aw.N_RECENT}
TIMED = ('val', 'test')
N_CHECK = 2_000                                  # windows of each check


def encode_inputs(layer: dl.Layer, signals: npt.NDArray[np.float32], starts: npt.NDArray[np.int64], device: torch.device,
                  rhythm: npt.NDArray[np.float32] | None = None) -> npt.NDArray[np.float64]:
    """The 105 inputs of raw 3 s windows through the deployed encoders and the bundle's novelty fit; NaN where the
    window has no rhythm features. (n, 16), (N,) -> (N, 105)"""
    encoded = dl.encode_layer(layer, signals, starts, device, rhythm)
    novelty = aw.score_novelty(layer.bundle.novelty, encoded['mu'], encoded['logvar'])      # (N, 2)
    return np.concatenate([encoded['tcn_mu'], novelty, encoded['rhythm'], d15.get_recent(signals, starts)],
                          axis = 1).astype(np.float64)


def get_onsets(table: pd.DataFrame, signals: npt.NDArray[np.float32], split: str) -> tuple[npt.NDArray[np.float32], pd.DataFrame]:
    """D15's scored transitions for one participant split: walking cut onto dangerous bouts (with the walking-to-walking
    control) and onto OOD-safe bouts."""
    dangerous = dd.build_splices(table, signals, dd.Sizes(), np.random.default_rng(0), split)
    safe = dd.build_splices(table, signals, dh.SAFE, np.random.default_rng(1), split, regimes = (aw.SAFE,))
    kept = (safe[1]['task'] != dd.CONTROL).to_numpy()
    return np.concatenate([dangerous[0], safe[0][kept]]), pd.concat([dangerous[1], safe[1][kept]], ignore_index = True)


def score_steady(trees: aw.Trees, x: dict[str, npt.NDArray[np.float64]], y: dict[str, npt.NDArray], rows: dict[str, pd.DataFrame],
                 scored: str = 'test') -> tuple[tuple[float, float], dict[str, float]]:
    """The two u cutoffs on the validation participants' smoothed u and the ``scored`` participants' metrics with them
    (``scored = 'val'``: the cutoffs' own participants, so the test participants are not scored)."""
    proba = {s: rc.get_smoothed(dl.get_proba(trees, x[s]), rows[s]) for s in {'val', scored}}
    cutoffs = rc.get_cutoffs(aw.get_uncertainty(proba['val']), y['val'])
    banded = rc.get_regime_metrics(y[scored], aw.get_regime(aw.get_uncertainty(proba[scored]), cutoffs))
    argmax = rc.get_regime_metrics(y[scored], np.array(aw.REGIMES)[proba[scored].argmax(axis = 1)])
    return cutoffs, {'cutoff 1': cutoffs[0], 'cutoff 2': cutoffs[1], **banded, 'argmax macro F1': argmax['macro F1']}


def time_onsets(trees: aw.Trees, cutoffs: tuple[float, float], x: npt.NDArray[np.float64], labels: pd.DataFrame) -> pd.DataFrame:
    """Per spliced bout, the time from the cut to exo off with the bundle's cutoffs. ``x`` (pairs, T, inputs)."""
    proba = dl.get_proba(trees, x.reshape(-1, x.shape[2])).reshape(*x.shape[:2], -1)        # (pairs, T, 3)
    band = dd.get_band(aw.get_uncertainty(dl.get_median(proba)), cutoffs)                   # (pairs, T - LEAD)
    left = band >= 1
    edge = left & ~np.concatenate([np.zeros((len(left), 1), dtype = bool), left[:, :-1]], axis = 1)
    return d15.time_bouts(band == d15.DANGER, edge, labels)


def run_seed(seed: int, layer: dl.Layer, tables: dict[str, pd.DataFrame], signals: npt.NDArray[np.float32],
             device: torch.device, training: tuple, onsets: dict[str, tuple], recorded: dict[str, tuple], weight: float = 1.0
             ) -> tuple[aw.AwarenessBundle, dict[str, pd.DataFrame]]:
    """One seed: the candidate bundle and every arm's steady scores and times. ``onsets``' splits are the ones timed;
    the steady windows are scored on the test participants only if they are among them. ``weight``: of a transition
    window against a steady one in the trees' fit."""
    scored = 'test' if 'test' in onsets else 'val'
    table = tables['raw_3s_spectral']
    rows = {s: rc.get_split_rows(tables['raw_3s'], s) for s in ea.SPLITS}
    y = {s: r['controller_class'].astype(str).to_numpy() for s, r in rows.items()}
    kept = {s: table.loc[(table['split'] == s) & table['in_task'], ['rec', 'end', 'start']] for s in ea.SPLITS}
    for s in ea.SPLITS:                                                                     # the two tables hold the same windows
        np.testing.assert_array_equal(kept[s][['rec', 'end']].to_numpy(), rows[s][['rec', 'end']].to_numpy())
    starts = {s: k['start'].to_numpy() for s, k in kept.items()}
    novelty_fit, steady, in_sample, _ = ea.get_split_features(seed, tables, rows)
    np.testing.assert_array_equal(novelty_fit.maha_chol, layer.bundle.novelty.maha_chol, err_msg = 'not the deployed novelty fit')
    x = {s: np.concatenate([steady[s], d15.get_recent(signals, starts[s])], axis = 1) for s in ea.SPLITS}   # (N, 105)

    # the device's per-window path and the encoders run here against the inputs the trees are fitted on
    pick = np.sort(np.random.default_rng(seed).choice(len(x['val']), N_CHECK, replace = False))
    windows = np.stack([signals[s:s + WINDOW].T for s in starts['val'][pick]])              # (N_CHECK, 16, 600)
    np.testing.assert_allclose(aw.get_recent(windows), x['val'][pick, aw.N_FEATURES:], rtol = 1e-9, atol = 1e-9)
    again = encode_inputs(layer, signals, starts['val'][pick], device, rows['val'][list(aw.RHYTHM)].to_numpy(dtype = np.float32)[pick])
    moved_u = np.abs(aw.get_uncertainty(dl.get_proba(layer.bundle.trees, again[:, :aw.N_FEATURES]))
                     - aw.get_uncertainty(dl.get_proba(layer.bundle.trees, x['val'][pick, :aw.N_FEATURES])))
    if np.quantile(moved_u, 0.99) > 0.05:
        raise ValueError(f'the encoders run here do not give the exported latents: u moves by {np.quantile(moved_u, 0.99):.3f} (99th pct)')

    # the transition windows of the training participants (D13 part H), encoded from the raw pieces
    train_pieces, train_labels = training
    moved, moved_true = dh.get_transition_windows(table, train_pieces, train_labels, dh.EVERY)
    x_moved = encode_inputs(layer, train_pieces.reshape(-1, train_pieces.shape[2]), moved, device)
    finite = np.isfinite(x_moved).all(axis = 1)
    fit_x = np.concatenate([x['train'][~in_sample], x_moved[finite]])
    fit_y = np.concatenate([y['train'][~in_sample], moved_true[finite]])
    fit_weight = None if weight == 1.0 else np.concatenate([np.ones(int((~in_sample).sum())), np.full(int(finite.sum()), weight)])
    if not np.isfinite(fit_x).all():
        raise FloatingPointError('non-finite classifier inputs')
    trees, cutoffs, steady_rows = {DEPLOYED: layer.bundle.trees}, {}, []
    for arm in (MOVED, RECENT):
        classifier = HistGradientBoostingClassifier(**ea.CLASSIFIER, random_state = seed).fit(fit_x[:, :N_INPUTS[arm]], fit_y, sample_weight = fit_weight)
        trees[arm] = ea.get_trees(classifier)
        sk = pd.DataFrame(classifier.predict_proba(x[scored][:N_CHECK, :N_INPUTS[arm]]), columns = classifier.classes_)[list(aw.REGIMES)]
        np.testing.assert_allclose(aw.get_proba(trees[arm], x[scored][:N_CHECK, :N_INPUTS[arm]]), sk.to_numpy(), atol = 1e-12,
                                   err_msg = f'seed {seed}, {arm}: tree arrays vs sklearn')
    for arm in (DEPLOYED, MOVED, RECENT):
        cutoffs[arm], scores = score_steady(trees[arm], {s: x[s][:, :N_INPUTS[arm]] for s in {'val', scored}}, y, rows, scored)
        steady_rows.append({'arm': arm, 'n_train': len(fit_y) if arm != DEPLOYED else int((~in_sample).sum()), f'n_{scored}': len(y[scored]), **scores})
    if scored == 'test':
        np.testing.assert_allclose(steady_rows[0]['macro F1'], layer.bundle.meta['test_macro_f1_u'], atol = 1e-9,
                                   err_msg = 'the deployed trees do not reproduce their stored test score')
    np.testing.assert_allclose(cutoffs[DEPLOYED], layer.bundle.cutoffs, atol = 1e-12)

    bouts, inside = [], []
    for split in onsets:
        pieces, piece_labels = onsets[split]
        grid = dd.get_splice_starts(pieces)                                                 # (pairs, T)
        x_onsets = encode_inputs(layer, pieces.reshape(-1, pieces.shape[2]), grid.ravel(), device).reshape(*grid.shape, -1)
        labels, wanted, there, back = recorded[split]
        x_recorded = encode_inputs(layer, signals, table['start'].to_numpy()[wanted], device,
                                   table[list(aw.RHYTHM)].to_numpy(dtype = np.float32)[wanted])
        for arm in (DEPLOYED, MOVED, RECENT):
            bouts.append(time_onsets(trees[arm], cutoffs[arm], x_onsets[:, :, :N_INPUTS[arm]], piece_labels).assign(arm = arm, split = split))
            found = dl.get_proba(trees[arm], x_recorded[:, :N_INPUTS[arm]])
            inside.append(d15.time_recorded(found, {who: cutoffs[arm] for who in labels['subject'].unique()}, labels, there, back
                                            ).assign(arm = arm, split = split))

    meta = {**layer.bundle.meta, 'fit': 'train (14 participants) + D13 part H transition windows, u cutoffs on val (4), '
            '41 features + 64 recent-signal inputs (D16)', 'n_classifier_windows': len(fit_y), 'n_transition_windows': int(finite.sum()),
            'transition_weight': weight, f'{scored}_macro_f1_u': steady_rows[2]['macro F1'], 'git_sha': ea.get_git_sha(), 'n_trees': int(trees[RECENT].roots.size),
            'n_nodes': int(len(trees[RECENT].value)), 'recent_s': aw.RECENT_S,
            'features': layer.bundle.meta['features'] + [f'recent_{stat}_{i}' for stat in ('mean', 'std', 'min', 'max') for i in range(d15.N_SIGNALS)],
            'u_moved_by_local_encoders_p99': float(np.quantile(moved_u, 0.99))}
    bundle = aw.AwarenessBundle(novelty = layer.bundle.novelty, trees = trees[RECENT], cutoffs = cutoffs[RECENT], meta = meta)
    return bundle, {'steady': pd.DataFrame(steady_rows), 'bouts': pd.concat(bouts, ignore_index = True),
                    'recorded': pd.concat(inside, ignore_index = True)}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description = __doc__.split('\n')[0])
    parser.add_argument('--seeds', type = int, nargs = '+', default = list(ea.SEEDS))
    parser.add_argument('--out', type = Path, default = d13.RESULTS)
    parser.add_argument('--device', default = None)
    parser.add_argument('--weight', type = float, default = 1.0, help = 'of a transition window against a steady one (D18 chose 5)')
    parser.add_argument('--splits', nargs = '+', default = list(TIMED), choices = TIMED, help = 'participants timed; without test they are not scored')
    parser.add_argument('--stem', default = 'awareness_recent', help = 'the bundles are <stem>_s<seed>.npz')
    parser.add_argument('--tag', default = 'd16', help = 'prefix of the result files')
    a = parser.parse_args(argv)
    t0 = time.time()
    device = d13.resolve_device(a.device)
    meta = json.loads((ea.DATA / 'meta.json').read_text())
    tables = {k: pd.read_parquet(ea.DATA / meta['inputs'][k]['table']) for k in ('raw_3s', 'raw_3s_spectral')}
    table = tables['raw_3s_spectral']
    signals = np.load(ea.DATA / 'signals.npy', mmap_mode = 'r')                              # (n_samples, 16) raw units
    training = dd.build_splices(table, signals, dh.TRAIN, np.random.default_rng(0), 'train', dh.ALL)   # D13 part H's
    onsets = {split: get_onsets(table, signals, split) for split in a.splits}
    recorded = {split: dd.get_recorded_onsets(table, split) for split in a.splits}
    found, bundles = [], []
    for seed in a.seeds:
        layer = dl.load_layer(ea.REPO, ea.OUT, seed, device)
        bundle, frames = run_seed(seed, layer, tables, signals, device, training, onsets, recorded, a.weight)
        bundles.append(bundle)
        found.append({name: frame.assign(seed = seed) for name, frame in frames.items()})
        print(f'seed {seed} ({time.time() - t0:.0f} s)\n{frames["steady"].round(4).to_string()}', flush = True)
    frames = {name: pd.concat([f[name] for f in found], ignore_index = True) for name in found[0]}
    frames['summary'] = pd.concat([d15.summarize(g).assign(seed = seed, split = split)
                                   for (seed, split), g in frames['bouts'].groupby(['seed', 'split'])], ignore_index = True)
    a.out.mkdir(parents = True, exist_ok = True)
    for name, frame in frames.items():
        frame.insert(0, 'seed', frame.pop('seed'))
        frame.to_csv(a.out / f'{a.tag}_{name}.csv', index = False, float_format = '%.6g')
    for bundle in bundles:                                                                  # every seed checked before saving
        path = ea.OUT / f"{a.stem}_s{bundle.meta['seed']}.npz"
        aw.save_bundle(bundle, path)
        x_check = np.random.default_rng(bundle.meta['seed']).normal(size = (500, N_INPUTS[RECENT]))
        np.testing.assert_array_equal(aw.get_proba(aw.load_bundle(path).trees, x_check), aw.get_proba(bundle.trees, x_check))
        print(f'wrote {path.relative_to(ea.REPO)} ({path.stat().st_size / 1e6:.1f} MB)')
    (a.out / f'{a.tag}.json').write_text(json.dumps(
        {'git_sha': ea.get_git_sha(), 'data_version': meta.get('data_version'), 'device': str(device), 'torch': torch.__version__,
         'seeds': a.seeds, 'classifier': ea.CLASSIFIER, 'transition_weight': a.weight, 'splits': a.splits, 'stem': a.stem, 'recent_s': aw.RECENT_S, 'every': dh.EVERY, 'train_sizes': vars(dh.TRAIN),
         'onset_sizes': vars(dd.Sizes()), 'safe_sizes': vars(dh.SAFE),
         'u_moved_by_local_encoders_p99': [b.meta['u_moved_by_local_encoders_p99'] for b in bundles]}, indent = 2, default = str))
    print(f'wrote {a.tag}_steady.csv, {a.tag}_bouts.csv, {a.tag}_summary.csv, {a.tag}_recorded.csv and {a.tag}.json to {a.out} in {time.time() - t0:.0f} s')


if __name__ == '__main__':
    main()
