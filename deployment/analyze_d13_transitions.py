"""D13, part H: is the wait out of walking the training data's? The trees refitted with transitions in their training set.

    .venv/bin/python deployment/analyze_d13_transitions.py --seeds 0 1 2

Part G found that walking cut onto a short dangerous movement is switched off 2 to 3 s after it begins, that the wait
is the trees' evidence, and that shorter windows barely move it. Every recording holds one task, so no training window
has walking and another movement in it. This part gives the trees such windows and times part G's transitions again.

  training transitions   for the training participants: 6 s of steady ID-safe movement cut onto a bout's onset, every
                         task of every class (``analyze_d13_delay.build_splices``), and onto steady ID-safe movement
                         (the cut alone: stays ID-safe). The windows that end up to 3 s after the cut and in the bout
                         are added to the trees' training windows with the bout's class, the label rule of the
                         dataset (a window has the class of the task its end is in).
  arms                   the TCN-VAE on 3.0, 1.6 and 1.0 s (part F's refit), each without and with the transitions.
                         The encoders are the deployed ones; only the trees are refitted.
  read on                the validation participants: part E's steady windows (macro F1, with each participant's
                         cutoffs chosen on the others), part G's spliced onsets (the time to exo off and its three
                         sources), the control (the cut alone), and walking cut onto OOD-safe tasks, which must not be
                         switched off.

``d13_transitions_refit.csv``, ``d13_transitions_delay.csv`` (per spliced bout), ``d13_transitions_summary.csv``.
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
import analyze_d13_tcn as dt  # noqa: E402
import awareness as aw  # noqa: E402
from encoder_model import WINDOW  # noqa: E402
from export_awareness import CLASSIFIER  # noqa: E402

ARMS = (dt.Arm('TCN-VAE at 3.0 s'), dt.Arm('TCN-VAE at 1.6 s', tcn = 320), dt.Arm('TCN-VAE at 1.0 s', tcn = 200))
TRAIN = dd.Sizes(bouts_per_task = 60, splices_per_bout = 1, target_s = 3.0)    # training participants, every class
SAFE = dd.Sizes(bouts_per_task = 10, splices_per_bout = 1)                     # validation: walking cut onto OOD-safe tasks
EVERY = 2                                                                    # training transitions: every 2nd window (0.1 s)
ALL = (aw.SAFE, aw.DANGEROUS)


def get_transition_windows(table: pd.DataFrame, pieces: npt.NDArray[np.float32], labels: pd.DataFrame, every: int
                           ) -> tuple[npt.NDArray[np.int64], npt.NDArray]:
    """The training windows of spliced pieces: those that end after the cut, still hold walking, and end in the bout
    (the table row of the same window end says so). Returns their starts in the pieces laid end to end and their
    classes. (pairs, samples, 16) -> (N,), (N,)"""
    steps = np.arange(1, WINDOW // d13.STRIDE, every)                                        # windows 0.05 s to 2.95 s after the cut
    starts = (pieces.shape[1] * np.arange(len(pieces)))[:, None] + dd.WALK - WINDOW + d13.STRIDE * steps   # (pairs, K)
    row_start = labels['begin'].to_numpy()[:, None] + d13.STRIDE * steps - WINDOW            # the same window end in the recording
    in_task = pd.Series(table['in_task'].to_numpy(bool), index = table['start'].to_numpy())
    inside = in_task.reindex(row_start.ravel()).fillna(False).to_numpy(bool).reshape(row_start.shape)
    regime = np.broadcast_to(labels['controller_class'].to_numpy()[:, None], starts.shape)
    return starts[inside], regime[inside]


def count_left(proba: npt.NDArray[np.float64], cutoffs: dict[str, tuple[float, float]], labels: pd.DataFrame) -> npt.NDArray[np.bool_]:
    """Whether each spliced bout's smoothed u leaves JME 1.0 within 3 s of the cut. (pairs, T, 3) -> (pairs,)"""
    u = aw.get_uncertainty(dl.get_median(proba))[:, :WINDOW // d13.STRIDE + 1]              # from the window at the cut
    first = np.array([cutoffs[who][0] for who in labels['subject']])
    return (np.nan_to_num(u, nan = -np.inf) >= first[:, None]).any(axis = 1)


def run_seed(seed: int, layer: dl.Layer, table: pd.DataFrame, signals: npt.NDArray[np.float32], sets: d13.SampleSets,
             context: npt.NDArray[np.bool_], stride: int, device: torch.device, training: tuple, onsets: tuple
             ) -> tuple[pd.DataFrame, pd.DataFrame]:
    """One seed: the refit table (one row per arm, without and with transitions) and the per-bout times on ``onsets``."""
    starts = table['start'].to_numpy()
    stored = table[list(aw.RHYTHM)].to_numpy(dtype = np.float32)
    rows = {'train': dl.get_refit_rows(table, 'train', stride, context, sets.fit_rows),
            'val': dl.get_refit_rows(table, 'val', stride, context, np.array([], dtype = np.int64))}
    true = {k: table['controller_class'].astype(str).to_numpy()[r] for k, r in rows.items()}
    person = table['subject'].astype(str).to_numpy()[rows['val']]
    pieces, piece_labels = onsets
    grid = dd.get_splice_starts(pieces)                                                       # (pairs, T)
    train_pieces, train_labels = training
    moved, moved_true = get_transition_windows(table, train_pieces, train_labels, EVERY)
    parts = {**{k: dt.Part(signals, starts[r], stored[r]) for k, r in rows.items()},
             'onsets': dt.Part(pieces.reshape(-1, pieces.shape[2]), grid.ravel(), history = False),
             'moved': dt.Part(train_pieces.reshape(-1, train_pieces.shape[2]), moved, history = False)}
    encoded = dt.encode_parts(layer, parts, dt.Part(signals, starts[sets.fit_rows]), ARMS, device)
    refit, delay = [], []
    for arm in ARMS:
        x = {k: dt.get_features(encoded[k], arm) for k in parts}
        for with_transitions in (False, True):
            fit_x = np.concatenate([x['train'], x['moved']]) if with_transitions else x['train']
            fit_y = np.concatenate([true['train'], moved_true]) if with_transitions else true['train']
            trees = HistGradientBoostingClassifier(**CLASSIFIER, random_state = seed).fit(fit_x, fit_y)
            proba = dt.get_proba(trees, x['val'])
            cutoffs = dt.get_person_cutoffs(aw.get_uncertainty(proba), true['val'], person)
            begun = dt.get_proba(trees, x['onsets']).reshape(*grid.shape, -1)                 # (pairs, T, 3)
            about = {'arm': arm.name, 'tcn_window_s': arm.tcn / d13.RATE_HZ, 'transitions_in_training': with_transitions}
            timed = dt.time_onsets(begun, cutoffs, piece_labels).assign(left_jme1_in_3s = count_left(begun, cutoffs, piece_labels), **about)
            delay.append(timed)
            control = timed['task'] == dd.CONTROL
            refit.append({**about, 'n_train': len(fit_y), 'n_transition_windows': len(moved_true) if with_transitions else 0,
                          'n_val': len(rows['val']), **dl.score_refit(proba, true['val'], person),
                          'control: left JME 1.0 within 3 s (%)': 100 * timed.loc[control, 'left_jme1_in_3s'].mean(),
                          'control: exo off (%)': 100 * timed.loc[control, 'response_s'].notna().mean()})
    return pd.DataFrame(refit), pd.concat(delay, ignore_index = True)


def main(argv: list[str] | None = None, sizes: d13.Sizes = d13.Sizes(), train_sizes: dd.Sizes = TRAIN,
         onset_sizes: dd.Sizes = dd.Sizes(), safe_sizes: dd.Sizes = SAFE) -> None:
    parser = argparse.ArgumentParser(description = __doc__.split('\n')[0])
    parser.add_argument('--seeds', type = int, nargs = '+', default = [0], help = 'awareness bundles (the deployed candidates: 0 1 2)')
    parser.add_argument('--data-dir', type = Path, default = d13.DATA)
    parser.add_argument('--repo', type = Path, default = dl.REPO, help = "the root the bundles' run paths are relative to")
    parser.add_argument('--bundles', type = Path, default = dl.BUNDLES)
    parser.add_argument('--out', type = Path, default = d13.RESULTS)
    parser.add_argument('--device', default = None)
    a = parser.parse_args(argv)
    t0 = time.time()
    device = d13.resolve_device(a.device)
    table = pd.read_parquet(a.data_dir / d13.TABLE, columns = ['start', 'rec', 'end', 'subject', 'task', 'in_task', 'controller_class',
                                                                'split', *aw.RHYTHM])
    signals = np.load(a.data_dir / 'signals.npy', mmap_mode = 'r')                          # (n_samples, 16) raw units
    context = d13.get_context(table)
    training = dd.build_splices(table, signals, train_sizes, np.random.default_rng(0), 'train', ALL)
    dangerous = dd.build_splices(table, signals, onset_sizes, np.random.default_rng(0))     # part G's transitions
    safe = dd.build_splices(table, signals, safe_sizes, np.random.default_rng(1), regimes = (aw.SAFE,))
    kept = (safe[1]['task'] != dd.CONTROL).to_numpy()                                      # part G's set has the control
    onsets = (np.concatenate([dangerous[0], safe[0][kept]]), pd.concat([dangerous[1], safe[1][kept]], ignore_index = True))
    refits, delays = [], []
    for seed in a.seeds:
        layer = dl.load_layer(a.repo, a.bundles, seed, device)
        sets, _ = d13.get_sample_sets(seed, a.repo / layer.bundle.meta['detector_run'], table, signals, sizes, context)
        refit, delay = run_seed(seed, layer, table, signals, sets, context, sizes.refit_stride, device, training, onsets)
        refits.append(refit.assign(seed = seed))
        delays.append(delay.assign(seed = seed))
        print(f'seed {seed} ({time.time() - t0:.0f} s)\n{refit.round(4).to_string()}')
    delay = pd.concat(delays, ignore_index = True)
    keys = ['seed', 'arm', 'tcn_window_s', 'transitions_in_training']
    frames = {'refit': pd.concat(refits, ignore_index = True), 'delay': delay,
              'summary': pd.concat([dd.summarize(g).assign(**dict(zip(keys, key)))
                                    for key, g in delay.groupby(keys, sort = False)], ignore_index = True)}
    a.out.mkdir(parents = True, exist_ok = True)
    for name, frame in frames.items():
        frame.insert(0, 'seed', frame.pop('seed'))
        frame.to_csv(a.out / f'd13_transitions_{name}.csv', index = False, float_format = '%.6g')
    meta = json.loads((a.data_dir / 'meta.json').read_text()) if (a.data_dir / 'meta.json').exists() else {}
    (a.out / 'd13_transitions.json').write_text(json.dumps(
        {'git_sha': d13.get_git_sha(), 'data_version': meta.get('data_version'), 'device': str(device), 'torch': torch.__version__,
         'seeds': a.seeds, 'classifier': CLASSIFIER, 'every': EVERY, 'train_sizes': vars(train_sizes), 'safe_sizes': vars(safe_sizes),
         'training_pieces': training[1].groupby(['controller_class', 'task']).size().rename('n').reset_index().to_dict('records'),
         'onset_pieces': onsets[1].groupby(['controller_class', 'task']).size().rename('n').reset_index().to_dict('records')},
        indent = 2, default = str))
    print(f'wrote {", ".join(f"d13_transitions_{name}.csv" for name in frames)} and d13_transitions.json to {a.out} in {time.time() - t0:.0f} s')


if __name__ == '__main__':
    main()
