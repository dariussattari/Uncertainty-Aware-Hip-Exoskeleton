"""D15: exo off decided at the start of a movement. An onset head, gated by the layer leaving walking.

    .venv/bin/python deployment/analyze_d15_onset.py --seeds 0 1 2

D13 part H and D14 put walking-to-task transition windows into the training set of the one head that also reads steady
movement. Here the start of a movement gets its own head and its own rule:

  steady head   D14's trees with transitions on the 41 features; exo off while its smoothed *u* is in the exo-off band.
  onset head    trees fitted on the transition windows only (windows ending 0.05 to 2.95 s after a cut from walking,
                walking-to-walking cuts included), never on steady windows.
  onset gate    the onset head is read only for ``ONSET_S`` after the steady head's smoothed *u* leaves the JME 1.0
                band. If it names the dangerous class in ``VOTE`` windows in a row there, exo off is held for
                ``HOLD_S``; the steady head's own exo off counts as before.

Inputs: the 41 layer features, the ``RECENT_S`` of raw signal before the decision (mean, std, min and max of each of
the 16 signals: "signals that fire at the start of the movement"), or both. One more arm gives the steady head the
recent-signal inputs with no gate.

Scored on D13 part G's walking-to-dangerous splices and part H's walking-to-OOD-safe splices (10 s after each cut),
with each validation participant's cutoffs chosen on the others. ``d15_bouts.csv`` (per spliced bout and arm),
``d15_summary.csv`` (per seed, arm and task), ``d15_refit.csv`` (the steady heads on steady windows).

Follow-up: is the recent signal's speed the splice? Two more steady heads split the recent-signal inputs into their
level (the 16 means: posture) and their spread (the 16 stds and 16 ranges: movement, no posture), and every steady
head is timed on the onsets inside the task recordings, rest into task with no splice, as D13 part G timed the
deployed layer (``d15_recorded.csv``, per onset and arm).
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
import analyze_d13_transitions as dh  # noqa: E402
import awareness as aw  # noqa: E402
from encoder_model import WINDOW  # noqa: E402
from export_awareness import CLASSIFIER  # noqa: E402

ARM = dt.Arm('deployed lengths')
ONSET_S = 1.5            # the onset head is read for this long after the steady head leaves JME 1.0
VOTE = 3                 # windows in a row (0.15 s) that must name the dangerous class
HOLD_S = 3.0             # exo off is held this long after the gate fires: until a window holds only the new movement
RECENT_S = 0.5           # raw signal summarized for the recent-signal inputs
STEADY, STEADY_RECENT = 'steady head', 'steady head + recent signal'
STEADY_HEADS = {STEADY: 'layer', STEADY_RECENT: 'layer + recent signal',
                'steady head + recent spread': 'layer + recent spread', 'steady head + recent level': 'layer + recent level'}
INPUTS = ('layer', 'recent signal', 'layer + recent signal')
N_SIGNALS = 16
DANGER = aw.REGIMES.index(aw.DANGEROUS)


def get_recent(signals: npt.NDArray[np.float32], starts: npt.NDArray[np.int64], chunk: int = 4096) -> npt.NDArray[np.float64]:
    """Mean, std, min and max of each signal over the last ``RECENT_S`` of every 3 s window. (n, 16), (N,) -> (N, 64)"""
    length = int(RECENT_S * d13.RATE_HZ)
    out = []
    for i in range(0, len(starts), chunk):
        rows = starts[i:i + chunk, None] + WINDOW - length + np.arange(length)                # (b, length)
        x = np.asarray(signals[rows.ravel()], dtype = np.float64).reshape(*rows.shape, -1)    # (b, length, 16)
        out.append(np.concatenate([x.mean(axis = 1), x.std(axis = 1), x.min(axis = 1), x.max(axis = 1)], axis = 1))
    return np.concatenate(out)


def hold_for(flag: npt.NDArray[np.bool_], n: int, every: bool = False) -> npt.NDArray[np.bool_]:
    """Per window, whether ``flag`` was True in any (or ``every``) one of it and the ``n - 1`` windows before it;
    windows before the first count as False. (B, T) -> (B, T)"""
    padded = np.concatenate([np.zeros((len(flag), n - 1), dtype = bool), flag], axis = 1)
    seen = np.lib.stride_tricks.sliding_window_view(padded, n, axis = 1)                      # (B, T, n)
    return seen.all(axis = 2) if every else seen.any(axis = 2)


def get_gated_off(band: npt.NDArray[np.int64], votes: npt.NDArray[np.bool_]) -> tuple[npt.NDArray[np.bool_], npt.NDArray[np.bool_]]:
    """The onset gate. ``band`` (B, T): the steady head's smoothed band per window, 50 ms apart, from the window at the
    cut (0 is JME 1.0, -1 no decision). ``votes`` (B, T): the onset head names the dangerous class. -> exo off (B, T)
    and the windows where the steady head leaves JME 1.0 (B, T)."""
    left = band >= 1
    edge = left & ~np.concatenate([np.zeros((len(left), 1), dtype = bool), left[:, :-1]], axis = 1)
    read = hold_for(edge, int(ONSET_S / dl.STEP_S))
    fired = read & hold_for(votes, VOTE, every = True)
    return (band == DANGER) | hold_for(fired, int(HOLD_S / dl.STEP_S)), edge


def time_bouts(off: npt.NDArray[np.bool_], edge: npt.NDArray[np.bool_], labels: pd.DataFrame) -> pd.DataFrame:
    """Per spliced bout: seconds from the cut to exo off and to leaving JME 1.0, and the time spent off. (B, T) x 2"""
    in_task_s = labels['in_task'].to_numpy() * dl.STEP_S
    response = dd.get_first(off)
    return pd.concat([labels.drop(columns = ['in_task', 'begin']).reset_index(drop = True), pd.DataFrame({
        'response_s': response, 'left_jme1_s': dd.get_first(edge), 'off_total_s': off.sum(axis = 1) * dl.STEP_S,
        'in_task_s': in_task_s, 'responded_in_task': response < in_task_s})], axis = 1)


def summarize(bouts: pd.DataFrame) -> pd.DataFrame:
    """Per arm and task: the share of bouts switched off, when, and for how long."""
    grouped = bouts.groupby(['arm', 'controller_class', 'task'], sort = False)
    done = bouts.dropna(subset = ['response_s']).groupby(['arm', 'controller_class', 'task'], sort = False)['response_s']
    return pd.DataFrame({
        'bouts': grouped.size(), 'people': grouped['subject'].nunique(), 'bout_median_s': grouped['in_task_s'].median(),
        'off_pct': 100 * grouped['response_s'].agg(lambda r: r.notna().mean()),
        'off_in_1s_pct': 100 * grouped['response_s'].agg(lambda r: (r <= 1.0).mean()),
        'off_in_task_pct': 100 * grouped['responded_in_task'].mean(),
        'response_s_median': done.median(), 'response_s_p90': done.quantile(0.9),
        'left_jme1_s_median': grouped['left_jme1_s'].median(), 'off_total_s_mean': grouped['off_total_s'].mean()}).reset_index()


def get_input_sets(feats: npt.NDArray[np.float64], recent: npt.NDArray[np.float64]) -> dict[str, npt.NDArray[np.float64]]:
    """The input sets of the arms from the 41 layer features and ``get_recent``'s 64. (N, 41), (N, 64)"""
    mean, std, low, high = (recent[:, i * N_SIGNALS:(i + 1) * N_SIGNALS] for i in range(4))   # (N, 16) each
    return {'layer': feats, 'recent signal': recent, 'layer + recent signal': np.concatenate([feats, recent], axis = 1),
            'layer + recent spread': np.concatenate([feats, std, high - low], axis = 1),
            'layer + recent level': np.concatenate([feats, mean], axis = 1)}


def time_recorded(found: npt.NDArray[np.float64], cutoffs: dict[str, tuple[float, float]], labels: pd.DataFrame,
                  there: npt.NDArray[np.bool_], back: npt.NDArray[np.int64]) -> pd.DataFrame:
    """D13 part G's timing of the recorded onsets (``dd.get_recorded_onsets``) for one head, each participant with their
    cutoffs: the time from the onset to the band of the bout's class. ``found`` (N, 3) on the windows encoded."""
    proba = np.full((*there.shape, len(aw.REGIMES)), np.nan)
    proba[there] = found[back]
    target = labels['controller_class'].map(aw.REGIMES.index).to_numpy()
    timed = pd.concat([dd.decompose(proba[group.index.to_numpy()], dd.BEFORE + dl.LEAD, target[group.index.to_numpy()], cutoffs[who],
                                    group['in_task'].to_numpy()).set_index(group.index)
                       for who, group in labels.groupby('subject')]).sort_index()
    return pd.concat([labels.drop(columns = ['in_task']), timed], axis = 1)


def fit_trees(x: npt.NDArray[np.float64], y: npt.NDArray, seed: int) -> HistGradientBoostingClassifier:
    if not np.isfinite(x).all():
        raise FloatingPointError('non-finite classifier inputs')
    return HistGradientBoostingClassifier(**CLASSIFIER, random_state = seed).fit(x, y)


def run_seed(seed: int, layer: dl.Layer, table: pd.DataFrame, signals: npt.NDArray[np.float32], sets: d13.SampleSets,
             context: npt.NDArray[np.bool_], stride: int, device: torch.device, training: tuple, onsets: tuple
             ) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """One seed: the steady heads' scores on steady windows, every arm's per-bout times on ``onsets``, and the steady
    heads' times on the recorded onsets."""
    starts = table['start'].to_numpy()
    stored = table[list(aw.RHYTHM)].to_numpy(dtype = np.float32)
    rows = {'train': dl.get_refit_rows(table, 'train', stride, context, sets.fit_rows),
            'val': dl.get_refit_rows(table, 'val', stride, context, np.array([], dtype = np.int64))}
    true = {k: table['controller_class'].astype(str).to_numpy()[r] for k, r in rows.items()}
    person = table['subject'].astype(str).to_numpy()[rows['val']]
    pieces, piece_labels = onsets
    grid = dd.get_splice_starts(pieces)                                                       # (pairs, T)
    train_pieces, train_labels = training
    moved, moved_true = dh.get_transition_windows(table, train_pieces, train_labels, dh.EVERY)
    recorded, wanted, there, back = dd.get_recorded_onsets(table)
    parts = {**{k: dt.Part(signals, starts[r], stored[r]) for k, r in rows.items()},
             'recorded': dt.Part(signals, starts[wanted], stored[wanted]),
             'onsets': dt.Part(pieces.reshape(-1, pieces.shape[2]), grid.ravel(), history = False),
             'moved': dt.Part(train_pieces.reshape(-1, train_pieces.shape[2]), moved, history = False)}
    encoded = dt.encode_parts(layer, parts, dt.Part(signals, starts[sets.fit_rows]), (ARM,), device)
    x = {}
    for k, part in parts.items():
        x[k] = get_input_sets(dt.get_features(encoded[k], ARM), get_recent(part.signals, part.starts))   # (N, 41), (N, 64)
    fit_y = np.concatenate([true['train'], moved_true])
    refit, bouts, onsets_in, band = [], [], [], {}
    for name, inputs in STEADY_HEADS.items():
        trees = fit_trees(np.concatenate([x['train'][inputs], x['moved'][inputs]]), fit_y, seed)
        proba = dt.get_proba(trees, x['val'][inputs])
        cutoffs = dt.get_person_cutoffs(aw.get_uncertainty(proba), true['val'], person)
        u = aw.get_uncertainty(dl.get_median(dt.get_proba(trees, x['onsets'][inputs]).reshape(*grid.shape, -1)))   # (pairs, T - LEAD)
        band[name] = np.stack([dd.get_band(u[i], cutoffs[who]) for i, who in enumerate(piece_labels['subject'])])
        left = band[name] >= 1
        edge = left & ~np.concatenate([np.zeros((len(left), 1), dtype = bool), left[:, :-1]], axis = 1)
        bouts.append(time_bouts(band[name] == DANGER, edge, piece_labels).assign(arm = name))
        onsets_in.append(time_recorded(dt.get_proba(trees, x['recorded'][inputs]), cutoffs, recorded, there, back).assign(arm = name))
        refit.append({'arm': name, 'n_train': len(fit_y), 'n_val': len(rows['val']), **dl.score_refit(proba, true['val'], person)})
    for inputs in INPUTS:
        onset_trees = fit_trees(x['moved'][inputs], moved_true, seed)
        named = dt.get_proba(onset_trees, x['onsets'][inputs]).reshape(*grid.shape, -1)[:, dl.LEAD:].argmax(axis = 2)   # (pairs, T - LEAD)
        off, edge = get_gated_off(band[STEADY], named == DANGER)
        bouts.append(time_bouts(off, edge, piece_labels).assign(arm = f'onset gate: {inputs}'))
    return pd.DataFrame(refit), pd.concat(bouts, ignore_index = True), pd.concat(onsets_in, ignore_index = True)


def main(argv: list[str] | None = None, sizes: d13.Sizes = d13.Sizes(), train_sizes: dd.Sizes = dh.TRAIN,
         onset_sizes: dd.Sizes = dd.Sizes(), safe_sizes: dd.Sizes = dh.SAFE) -> None:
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
    training = dd.build_splices(table, signals, train_sizes, np.random.default_rng(0), 'train', dh.ALL)   # D13 part H's
    dangerous = dd.build_splices(table, signals, onset_sizes, np.random.default_rng(0))     # D13 part G's transitions
    safe = dd.build_splices(table, signals, safe_sizes, np.random.default_rng(1), regimes = (aw.SAFE,))
    kept = (safe[1]['task'] != dd.CONTROL).to_numpy()
    onsets = (np.concatenate([dangerous[0], safe[0][kept]]), pd.concat([dangerous[1], safe[1][kept]], ignore_index = True))
    refits, bouts, recorded = [], [], []
    for seed in a.seeds:
        layer = dl.load_layer(a.repo, a.bundles, seed, device)
        sets, _ = d13.get_sample_sets(seed, a.repo / layer.bundle.meta['detector_run'], table, signals, sizes, context)
        refit, timed, inside = run_seed(seed, layer, table, signals, sets, context, sizes.refit_stride, device, training, onsets)
        refits.append(refit.assign(seed = seed))
        bouts.append(timed.assign(seed = seed))
        recorded.append(inside.assign(seed = seed))
        print(f'seed {seed} ({time.time() - t0:.0f} s)\n{refit.round(4).to_string()}', flush = True)
    timed = pd.concat(bouts, ignore_index = True)
    frames = {'refit': pd.concat(refits, ignore_index = True), 'bouts': timed, 'recorded': pd.concat(recorded, ignore_index = True),
              'summary': pd.concat([summarize(g).assign(seed = seed) for seed, g in timed.groupby('seed')], ignore_index = True)}
    a.out.mkdir(parents = True, exist_ok = True)
    for name, frame in frames.items():
        frame.insert(0, 'seed', frame.pop('seed'))
        frame.to_csv(a.out / f'd15_{name}.csv', index = False, float_format = '%.6g')
    meta = json.loads((a.data_dir / 'meta.json').read_text()) if (a.data_dir / 'meta.json').exists() else {}
    (a.out / 'd15.json').write_text(json.dumps(
        {'git_sha': d13.get_git_sha(), 'data_version': meta.get('data_version'), 'device': str(device), 'torch': torch.__version__,
         'seeds': a.seeds, 'classifier': CLASSIFIER, 'onset_s': ONSET_S, 'vote': VOTE, 'hold_s': HOLD_S, 'recent_s': RECENT_S,
         'every': dh.EVERY, 'train_sizes': vars(train_sizes), 'safe_sizes': vars(safe_sizes)}, indent = 2, default = str))
    print(f'wrote d15_refit.csv, d15_bouts.csv, d15_summary.csv, d15_recorded.csv and d15.json to {a.out} in {time.time() - t0:.0f} s')


if __name__ == '__main__':
    main()
