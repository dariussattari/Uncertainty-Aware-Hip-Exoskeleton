"""D17: does the speed of exo off hold if the tasks are assigned to the three regimes differently?

    .venv/bin/python deployment/analyze_d17_labels.py --seeds 0 1 2

D13 to D16 timed exo off under one assignment of the 26 tasks to ID-safe, OOD-safe and OOD-dangerous (E18's, by hand).
E45 gives another per joint-moment estimator, read from that estimator's own per-task performance. Here D15's
validation protocol is repeated under several of them. Everything that reads a label is redone per labelling: the
walking-to-task cuts in training, the trees, the cutoffs, the scored cuts. The encoders and the novelty fit are the
deployed ones and are not retrained (they were trained under E18's labels).

Per labelling, two by two sets of trees on every ``refit_stride``-th training window:

  steady                           41 layer features, steady windows only (how the deployed trees are fitted)
  + recent signal                  41 + D15's 64 recent-signal inputs, steady windows only
  + transitions                    41, with D13 part H's transition windows built under the labelling
  + transitions + recent signal    both: D16's candidate

Scored on the validation participants, each with cutoffs chosen on the other three: steady windows, steady ID-safe
movement cut onto every dangerous task (with the ID-to-ID control) and onto OOD-safe tasks, and the onsets inside the
task recordings. Under ``CURRENT`` the two arms with transitions are D15's steady heads; ``check_against_d15`` fails if
they do not reproduce ``d15_refit.csv``.

``d17_refit.csv``, ``d17_bouts.csv``, ``d17_summary.csv``, ``d17_recorded.csv``, ``d17.json``.
"""
import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import sys
import time

import numpy as np
import numpy.typing as npt
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analyze_d13 as d13  # noqa: E402
import analyze_d13_delay as dd  # noqa: E402
import analyze_d13_layer as dl  # noqa: E402
import analyze_d13_tcn as dt  # noqa: E402
import analyze_d13_transitions as dh  # noqa: E402
import analyze_d15_onset as d15  # noqa: E402
import awareness as aw  # noqa: E402
from export_awareness import CLASSIFIER  # noqa: E402

sys.path.insert(0, str(dl.REPO / 'ml' / 'nature' / 'awareness'))
import relabel_data as rd  # noqa: E402

CURRENT = 'e18_label'
# E45's columns with steady ID-safe movement to cut from and a dangerous task to cut onto, on the validation participants
LABELLINGS = (CURRENT, 'nature_bilateral_aug', 'ft_nature_bilateral_aug', 'scirob_bilateral')
ARMS = {'steady': ('layer', False), '+ recent signal': ('layer + recent signal', False),
        '+ transitions': ('layer', True), '+ transitions + recent signal': ('layer + recent signal', True)}
D15_ARMS = {'+ transitions': d15.STEADY, '+ transitions + recent signal': d15.STEADY_RECENT}
OTHER = dd.Sizes(bouts_per_task = 20)            # scored cuts per dangerous task under the other labellings (CURRENT: D15's 40)


@dataclass(frozen = True)
class Cuts:
    """One labelling's spliced sets and recorded onsets."""
    training: tuple[npt.NDArray[np.float32], pd.DataFrame]       # training participants, every non-ID class (D13 part H)
    onsets: tuple[npt.NDArray[np.float32], pd.DataFrame]         # validation: onto dangerous, the control, onto OOD-safe
    recorded: pd.DataFrame                                       # validation: one row per onset inside a recording


def build_cuts(table: pd.DataFrame, signals: npt.NDArray[np.float32], sizes: dd.Sizes) -> Cuts:
    """D15's sets under the labels in ``table['controller_class']``, with D15's generators."""
    training = dd.build_splices(table, signals, dh.TRAIN, np.random.default_rng(0), 'train', dh.ALL)
    dangerous = dd.build_splices(table, signals, sizes, np.random.default_rng(0))
    safe = dd.build_splices(table, signals, dh.SAFE, np.random.default_rng(1), regimes = (aw.SAFE,))
    kept = (safe[1]['task'] != dd.CONTROL).to_numpy()
    onsets = (np.concatenate([dangerous[0], safe[0][kept]]), pd.concat([dangerous[1], safe[1][kept]], ignore_index = True))
    return Cuts(training, onsets, dd.get_recorded_onsets(table)[0])


def time_cuts(proba: npt.NDArray[np.float64], cutoffs: dict[str, tuple[float, float]], labels: pd.DataFrame) -> pd.DataFrame:
    """Per spliced bout, the time from the cut to exo off, each participant with their cutoffs. (pairs, T, 3)"""
    u = aw.get_uncertainty(dl.get_median(proba))                                              # (pairs, T - LEAD)
    band = np.stack([dd.get_band(u[i], cutoffs[who]) for i, who in enumerate(labels['subject'])])
    left = band >= 1
    edge = left & ~np.concatenate([np.zeros((len(left), 1), dtype = bool), left[:, :-1]], axis = 1)
    return d15.time_bouts(band == d15.DANGER, edge, labels)


def run_seed(seed: int, layer: dl.Layer, tables: dict[str, pd.DataFrame], signals: npt.NDArray[np.float32],
             fit_rows: npt.NDArray[np.int64], context: npt.NDArray[np.bool_], stride: int, device: torch.device,
             cuts: dict[str, Cuts]) -> dict[str, pd.DataFrame]:
    """One seed: every labelling's and arm's steady scores, per-bout times on the cuts and on the recorded onsets."""
    table = tables[CURRENT]                                                                   # rows are the same in all
    starts = table['start'].to_numpy()
    stored = table[list(aw.RHYTHM)].to_numpy(dtype = np.float32)
    rows = {'train': dl.get_refit_rows(table, 'train', stride, context, fit_rows),
            'val': dl.get_refit_rows(table, 'val', stride, context, np.array([], dtype = np.int64))}
    person = table['subject'].astype(str).to_numpy()[rows['val']]
    _, wanted, there, back = dd.get_recorded_onsets(table)
    parts = {**{k: dt.Part(signals, starts[r], stored[r]) for k, r in rows.items()},
             'recorded': dt.Part(signals, starts[wanted], stored[wanted])}
    grid, moved = {}, {}
    for name, cut in cuts.items():
        grid[name] = dd.get_splice_starts(cut.onsets[0])                                      # (pairs, T)
        moved[name] = dh.get_transition_windows(tables[name], *cut.training, dh.EVERY)
        parts[f'{name}|onsets'] = dt.Part(cut.onsets[0].reshape(-1, cut.onsets[0].shape[2]), grid[name].ravel(), history = False)
        parts[f'{name}|moved'] = dt.Part(cut.training[0].reshape(-1, cut.training[0].shape[2]), moved[name][0], history = False)
    encoded = dt.encode_parts(layer, parts, dt.Part(signals, starts[fit_rows]), (d15.ARM,), device)
    x = {k: d15.get_input_sets(dt.get_features(encoded[k], d15.ARM), d15.get_recent(part.signals, part.starts))
         for k, part in parts.items()}                                                        # (N, 41) and (N, 105) among them
    refit, bouts, inside = [], [], []
    for name, cut in cuts.items():
        true = {k: tables[name]['controller_class'].astype(str).to_numpy()[r] for k, r in rows.items()}
        for arm, (inputs, with_transitions) in ARMS.items():
            fit_x = np.concatenate([x['train'][inputs], x[f'{name}|moved'][inputs]]) if with_transitions else x['train'][inputs]
            fit_y = np.concatenate([true['train'], moved[name][1]]) if with_transitions else true['train']
            trees = d15.fit_trees(fit_x, fit_y, seed)
            proba = dt.get_proba(trees, x['val'][inputs])
            cutoffs = dt.get_person_cutoffs(aw.get_uncertainty(proba), true['val'], person)
            begun = dt.get_proba(trees, x[f'{name}|onsets'][inputs]).reshape(*grid[name].shape, -1)       # (pairs, T, 3)
            about = {'labelling': name, 'arm': arm}
            bouts.append(time_cuts(begun, cutoffs, cut.onsets[1]).assign(**about))
            inside.append(d15.time_recorded(dt.get_proba(trees, x['recorded'][inputs]), cutoffs, cut.recorded, there, back).assign(**about))
            refit.append({**about, 'n_train': len(fit_y), 'n_val': len(rows['val']), **dl.score_refit(proba, true['val'], person)})
    return {'refit': pd.DataFrame(refit), 'bouts': pd.concat(bouts, ignore_index = True), 'recorded': pd.concat(inside, ignore_index = True)}


def check_against_d15(refit: pd.DataFrame, reference: Path) -> None:
    """Under the current labels the arms with transitions are D15's steady heads: the same macro F1 per seed."""
    old = pd.read_csv(reference).set_index(['seed', 'arm'])['macro F1']
    mine = refit[refit['labelling'] == CURRENT].set_index(['seed', 'arm'])['macro F1']
    for arm, d15_arm in D15_ARMS.items():
        for seed in sorted(set(refit['seed']) & set(old.index.get_level_values('seed'))):
            np.testing.assert_allclose(mine[(seed, arm)], old[(seed, d15_arm)], atol = 2e-3,
                                       err_msg = f'seed {seed}, {arm}: not D15\'s {d15_arm}')


def main(argv: list[str] | None = None, sizes: d13.Sizes = d13.Sizes()) -> None:
    parser = argparse.ArgumentParser(description = __doc__.split('\n')[0])
    parser.add_argument('--seeds', type = int, nargs = '+', default = [0])
    parser.add_argument('--labellings', nargs = '+', default = list(LABELLINGS))
    parser.add_argument('--data-dir', type = Path, default = d13.DATA)
    parser.add_argument('--out', type = Path, default = d13.RESULTS)
    parser.add_argument('--device', default = None)
    a = parser.parse_args(argv)
    t0 = time.time()
    device = d13.resolve_device(a.device)
    table = pd.read_parquet(a.data_dir / d13.TABLE, columns = ['start', 'rec', 'end', 'subject', 'task', 'in_task', 'controller_class',
                                                                'split', *aw.RHYTHM])
    signals = np.load(a.data_dir / 'signals.npy', mmap_mode = 'r')                          # (n_samples, 16) raw units
    regimes = {name: rd.load_regimes(name) for name in a.labellings}
    if CURRENT in regimes and not (table['task'].astype(str).map(regimes[CURRENT]) == table['controller_class'].astype(str)).all():
        raise ValueError(f'{CURRENT} is not the labelling of {a.data_dir}')
    tables = {name: rd.get_relabelled(table, r).assign(controller_class = lambda f: f['controller_class'].astype(str))
              for name, r in regimes.items()}
    context = d13.get_context(table)
    cuts = {name: build_cuts(t, signals, dd.Sizes() if name == CURRENT else OTHER) for name, t in tables.items()}
    for name, cut in cuts.items():
        print(f'{name}: {len(cut.training[1])} training cuts, {len(cut.onsets[1])} scored cuts, {len(cut.recorded)} recorded onsets', flush = True)
    found = []
    for seed in a.seeds:
        layer = dl.load_layer(dl.REPO, dl.BUNDLES, seed, device)
        sets, _ = d13.get_sample_sets(seed, dl.REPO / layer.bundle.meta['detector_run'], table, signals, sizes, context)
        frames = run_seed(seed, layer, tables, signals, sets.fit_rows, context, sizes.refit_stride, device, cuts)
        found.append({k: f.assign(seed = seed) for k, f in frames.items()})
        print(f'seed {seed} ({time.time() - t0:.0f} s)\n{frames["refit"].round(4).to_string()}', flush = True)
    frames = {k: pd.concat([f[k] for f in found], ignore_index = True) for k in found[0]}
    frames['summary'] = pd.concat([d15.summarize(g).assign(seed = seed, labelling = name)
                                   for (seed, name), g in frames['bouts'].groupby(['seed', 'labelling'], sort = False)], ignore_index = True)
    a.out.mkdir(parents = True, exist_ok = True)
    for name, frame in frames.items():
        frame.insert(0, 'seed', frame.pop('seed'))
        frame.to_csv(a.out / f'd17_{name}.csv', index = False, float_format = '%.6g')
    meta = json.loads((a.data_dir / 'meta.json').read_text()) if (a.data_dir / 'meta.json').exists() else {}
    (a.out / 'd17.json').write_text(json.dumps(
        {'git_sha': d13.get_git_sha(), 'data_version': meta.get('data_version'), 'device': str(device), 'torch': torch.__version__,
         'seeds': a.seeds, 'classifier': CLASSIFIER, 'labels': rd.LABELS.name, 'regimes': regimes, 'recent_s': d15.RECENT_S,
         'every': dh.EVERY, 'train_sizes': vars(dh.TRAIN), 'onset_sizes': {CURRENT: vars(dd.Sizes()), 'others': vars(OTHER)},
         'safe_sizes': vars(dh.SAFE)}, indent = 2, default = str))
    if CURRENT in regimes and (a.out / 'd15_refit.csv').exists():
        check_against_d15(frames['refit'], a.out / 'd15_refit.csv')
        print('the current labelling reproduces D15')
    print(f'wrote d17_refit.csv, d17_bouts.csv, d17_summary.csv, d17_recorded.csv and d17.json to {a.out} in {time.time() - t0:.0f} s')


if __name__ == '__main__':
    main()
