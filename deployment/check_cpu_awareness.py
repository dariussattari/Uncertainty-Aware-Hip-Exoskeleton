"""The replay tools' per-window awareness path (``deployed_replay.CpuAwareness``) against the batch path a bundle is
built with, on a stretch of consecutive validation windows with no gap.

    .venv/bin/python deployment/check_cpu_awareness.py --stem awareness_w5 --seeds 0 1 2

Raw class probabilities and the smoothed u must agree within ``ATOL``. A stretch with a gap is not used: the device's
causal median is over time, the batch one over a count of windows, and they differ across a gap.
"""
import argparse
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / 'data_processing' / 'python')]
import analyze_d13 as d13  # noqa: E402
import analyze_d13_layer as dl  # noqa: E402
import awareness as aw  # noqa: E402
import deployed_replay as dr  # noqa: E402
from encoder_model import WINDOW  # noqa: E402
import export_awareness as ea  # noqa: E402
from export_awareness_recent import encode_inputs  # noqa: E402

ATOL = 2e-3
N_WINDOWS = 400
TASK = 'sit_to_stand'                            # the stretch is the longest gap-free one that holds this task


def get_stretch(table: pd.DataFrame) -> pd.DataFrame:
    """The first ``N_WINDOWS`` windows of the longest gap-free validation stretch with ``TASK`` in it."""
    val = table[(table['split'] == 'val') & table['in_task'] & np.isfinite(table[list(aw.RHYTHM)]).all(axis = 1)].sort_values(['rec', 'end'])
    run = ((val['end'].diff() != d13.STRIDE) | (val['rec'] != val['rec'].shift())).cumsum()
    longest = run[val['task'] == TASK].value_counts().idxmax()
    return val[run == longest].iloc[:N_WINDOWS]


def check_seed(seed: int, stem: str, rows: pd.DataFrame, signals: np.ndarray) -> tuple[float, float]:
    """Raises if the two paths differ. -> the largest difference in the raw probabilities and in the smoothed u."""
    cpu = torch.device('cpu')
    runtime = dr.CpuAwareness(seed, stem)
    layer = dl.load_layer(ea.REPO, ea.OUT, seed, cpu)
    rhythm = rows[list(aw.RHYTHM)].to_numpy(dtype = np.float32)
    x = encode_inputs(layer, signals, rows['start'].to_numpy(), cpu, rhythm)                 # (N, 105)
    batch = aw.get_proba(runtime.bundle.trees, x[:, :runtime.bundle.trees.n_features])       # (N, 3)
    stepped, u_stepped = [], []
    for start, end, f in zip(rows['start'], rows['end'], rhythm):
        window = np.asarray(signals[start:start + WINDOW], dtype = np.float32).T[None]       # (1, 16, 600)
        decision = runtime.step(window, f[None], int(end))
        stepped.append(decision.window.proba)
        u_stepped.append(decision.u)
    u_batch = aw.get_uncertainty(dl.get_median(batch[None]))[0]                              # (N - LEAD,)
    np.testing.assert_allclose(np.array(stepped), batch, atol = ATOL, err_msg = f'seed {seed}: raw probabilities')
    np.testing.assert_allclose(np.array(u_stepped)[dl.LEAD:], u_batch[:len(u_stepped) - dl.LEAD], atol = ATOL, err_msg = f'seed {seed}: smoothed u')
    return float(np.abs(np.array(stepped) - batch).max()), float(np.abs(np.array(u_stepped)[dl.LEAD:] - u_batch[:len(u_stepped) - dl.LEAD]).max())


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description = __doc__.split('\n')[0])
    parser.add_argument('--stem', default = 'awareness_recent')
    parser.add_argument('--seeds', type = int, nargs = '+', default = list(ea.SEEDS))
    a = parser.parse_args(argv)
    torch.set_num_threads(2)
    table = pd.read_parquet(ea.DATA / 'windows_raw_3s_spectral.parquet')
    signals = np.load(ea.DATA / 'signals.npy', mmap_mode = 'r')                              # (n_samples, 16) raw units
    rows = get_stretch(table)
    for seed in a.seeds:
        t0 = time.time()
        moved = check_seed(seed, a.stem, rows, signals)
        print(f'{a.stem}_s{seed}: stepwise == batch on {len(rows)} consecutive windows (max |diff| proba {moved[0]:.1e}, u {moved[1]:.1e}; {time.time() - t0:.0f} s)')


if __name__ == '__main__':
    main()
