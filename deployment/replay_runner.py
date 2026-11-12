"""On the Jetson: stream Sci-Rob trials sample by sample through the moment engine, as the device will (stage A).

    python deployment/replay_runner.py ml/nature/estimator/runs/hip_thigh_aug_s2 [--subjects dev|all|AB15,...]

Per participant file of ``scirob_replay.py`` (data/replay/scirob/, copied from the Mac) and variant: each sample of
each trial is pushed into a 249-sample ring buffer per leg; every ``STRIDE``-th sample (100 Hz) whose buffer holds 249
finite samples, the two windows are mirrored (left leg, from moment.json) and run through the TensorRT engine in one
call. The engine is the one ``moment_engine.py`` built and checked; channels, window and mirroring come from its
moment.json. Writes data/replay/scirob/predictions/jetson/<subject>.npz: ``pred_<variant>`` (n, 2) N m/kg (NaN where no
prediction), and per call ``engine_ms`` (engine only) and ``step_ms`` (window assembly, copy in, engine, copy out).

``--data`` streams another folder in the same format, e.g. a lab-exo recording converted by ``exo_sd_replay.py convert`` (D10; commit c8f0999)
(``--data data/exo_walk/2026-11-05/converted --subjects HIP011_recovered --variants calibrated``); predictions then go
to ``<data>/predictions/<out>/``.

Options for the device tests: ``--variants``, ``--out`` (another predictions folder), ``--gc-freeze`` (collect, freeze
and disable Python's garbage collector before streaming), ``--cpu N`` (pin the process to one core). Participants whose
output file exists are skipped, so an interrupted run resumes.
"""
import argparse
import gc
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import moment_engine as me  # noqa: E402
import moment_model as mm  # noqa: E402

DATA = Path(__file__).resolve().parents[1] / 'data' / 'replay' / 'scirob'
VARIANTS = ('nominal', 'calibrated')
DEV = ('AB15', 'AB19', 'AB25', 'AB29')                  # as scirob_replay.DEV (that module needs the Mac's caches)
STRIDE = 2                                               # as replay_reference.STRIDE: 100 Hz at 200 Hz


class LegBuffers:
    """Both legs' last ``window`` samples, written twice into a (2 window) array so the current window is always one
    contiguous slice; counts consecutive finite samples so incomplete windows are skipped."""

    def __init__(self, window: int, n_channels: int) -> None:
        self.window = window
        self.data = np.zeros((2 * window, 2, n_channels), np.float32)
        self.pos = 0
        self.finite_run = 0

    def push(self, sample: np.ndarray) -> None:
        """One (2, C) sample, legs (left, right)."""
        self.data[self.pos] = sample
        self.data[self.pos + self.window] = sample
        self.pos = (self.pos + 1) % self.window
        self.finite_run = self.finite_run + 1 if np.isfinite(sample).all() else 0

    def window_ready(self) -> bool:
        return self.finite_run >= self.window

    def get_window(self) -> np.ndarray:
        """(2, C, W): legs, channels, time oldest first."""
        return self.data[self.pos:self.pos + self.window].transpose(1, 2, 0)


def get_subjects(choice: str, data: Path = DATA) -> list[str]:
    files = sorted(f.stem for f in data.glob('AB*.npz'))
    groups = {'dev': [s for s in files if s in DEV], 'final': [s for s in files if s not in DEV], 'all': files}
    return groups.get(choice, choice.split(','))


def main() -> None:
    parser = argparse.ArgumentParser(description = __doc__.split('\n')[0])
    parser.add_argument('run', type = Path)
    parser.add_argument('--subjects', default = 'dev', help = "'dev', 'final', 'all' or a comma-separated list")
    parser.add_argument('--limit-trials', type = int, default = None, help = 'only the first N trials per participant (smoke test)')
    parser.add_argument('--engine', default = 'moment.engine')
    parser.add_argument('--variants', default = ','.join(VARIANTS), help = 'comma-separated: nominal, calibrated')
    parser.add_argument('--out', default = 'jetson', help = 'folder under data/replay/scirob/predictions/')
    parser.add_argument('--gc-freeze', action = 'store_true', help = "freeze and disable Python's garbage collector")
    parser.add_argument('--cpu', type = int, default = None, help = 'pin the process to this core')
    parser.add_argument('--data', type = Path, default = DATA, help = 'folder of replay files (default: the Sci-Rob replay)')
    args = parser.parse_args()
    variants = args.variants.split(',')
    if not set(variants) <= set(VARIANTS):
        raise ValueError(f'unknown variants {variants}; expected some of {VARIANTS}')
    spec = json.loads((args.run / me.get_spec_name(args.engine)).read_text())
    if spec['engine'] != args.engine:
        raise ValueError(f"moment.json describes {spec['engine']}, not {args.engine}: rebuild with moment_engine.py")
    channels, window = spec['input']['channels'], spec['input']['window_samples']
    sign = mm.get_left_sign(channels)[:, None]                                  # (C, 1)
    if sign.ravel().tolist() != [-1.0 if c in spec['input']['left_leg_negate'] else 1.0 for c in channels]:
        raise ValueError('mirroring rule disagrees with moment.json')
    runner = me.EngineRunner(args.run / args.engine)
    out = args.data / 'predictions' / args.out
    out.mkdir(parents = True, exist_ok = True)
    if args.cpu is not None:
        os.sched_setaffinity(0, {args.cpu})
    if args.gc_freeze:
        gc.collect()
        gc.freeze()
        gc.disable()
    print(f'variants {variants}, out {out.name}, gc frozen {args.gc_freeze}, cpu {args.cpu}', flush = True)
    for subject in [s for s in get_subjects(args.subjects, args.data) if not (out / f'{s}.npz').exists()]:
        data = np.load(args.data / f'{subject}.npz')
        have = [str(c) for c in data['channels']]
        if not set(channels) <= set(have):
            raise ValueError(f'{subject}: engine channels {channels} are not all in the replay channels {have}')
        cols = [have.index(c) for c in channels]                                 # e.g. own leg only (8 of 16)
        result, engine_ms, step_ms = {}, [], []
        t0 = time.perf_counter()
        for variant in variants:
            x_all = data[f'x_{variant}'][..., cols]                              # (N, 2, C), legs unmirrored
            pred = np.full((len(x_all), 2), np.nan, np.float32)
            for start, length in list(zip(data['start'], data['length']))[:args.limit_trials]:
                buffers = LegBuffers(window, len(channels))
                for t in range(length):
                    buffers.push(x_all[start + t])
                    if t >= window - 1 and (t - (window - 1)) % STRIDE == 0 and buffers.window_ready():
                        s0 = time.perf_counter()
                        w = buffers.get_window().copy()                          # (2, C, W)
                        w[0] *= sign                                             # mirror the left leg
                        gpu = torch.from_numpy(w).cuda(non_blocking = False)
                        e0 = time.perf_counter()
                        y = runner(gpu)                                          # (2, 1), synchronized
                        e1 = time.perf_counter()
                        pred[start + t] = y[:, 0].cpu().numpy()
                        step_ms.append(1e3 * (time.perf_counter() - s0))
                        engine_ms.append(1e3 * (e1 - e0))
            result[f'pred_{variant}'] = pred
        tmp = out / f'{subject}.tmp.npz'
        np.savez(tmp, **result, engine_ms = np.array(engine_ms, np.float32), step_ms = np.array(step_ms, np.float32),
                 stride = STRIDE, engine = args.engine, gc_frozen = args.gc_freeze, cpu = -1 if args.cpu is None else args.cpu)
        os.replace(tmp, out / f'{subject}.npz')                                 # atomic: a crash never leaves half a file
        print(f'{subject}: {len(step_ms):,} calls in {time.perf_counter() - t0:.0f} s; step median '
              f'{np.median(step_ms):.2f} ms, p99 {np.percentile(step_ms, 99):.2f} ms', flush = True)


if __name__ == '__main__':
    main()
