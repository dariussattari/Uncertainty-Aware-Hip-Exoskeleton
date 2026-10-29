"""Sample real validation windows and their reference awareness outputs, for the on-device check (check_awareness_real.py).

    .venv/bin/python deployment/export_awareness_check.py            # writes deployment/artifacts/awareness_check.npz

Draws ``--n`` in-task windows of the validation participants (all 26 tasks; the test participants stay untouched) from
the 3 s window table and writes, shared across seeds: the raw signals (N, 16, 600) and the 7 features (N, 7), exactly
as training fed them before standardization. Per seed, two references, both through ``awareness.py`` and that seed's
bundle:

    s<seed>_fp32_*     the encoders in fp32 PyTorch on the CPU here (encoder_model.py): what the device must reproduce
    s<seed>_export_*   the runs' exported latents (latents_val.npz; the TCN-VAE encoded on the cluster under bf16): what
                       notebook 14 and the bundle's cutoffs were computed from

Probabilities are per window, unsmoothed (the sampled windows are not consecutive; test_awareness.py checks the
smoothing). Needs data/processed_nature/ae and the runs' latents_val.npz.
"""
import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / 'deployment'))
import awareness as aw  # noqa: E402
from encoder_model import FEATURES, WINDOW, load_encoder  # noqa: E402

DATA = REPO / 'data' / 'processed_nature' / 'ae'
SEEDS = (0, 1, 2)
OUT = REPO / 'deployment' / 'artifacts' / 'awareness_check.npz'


def get_export(run: Path, rows: np.ndarray) -> dict[str, np.ndarray]:
    """A run's exported validation latents (z, logvar) for window-table ``rows``. (N, 32) each."""
    export = np.load(run / 'latents_val.npz')
    index = pd.Series(np.arange(len(export['rows'])), index = export['rows'])
    pick = index.loc[rows].to_numpy()
    return {k: export[k][pick] for k in ('z', 'logvar')}


def get_reference(bundle: aw.AwarenessBundle, lstm_z: np.ndarray, lstm_logvar: np.ndarray, tcn_z: np.ndarray,
                  features: np.ndarray) -> dict[str, np.ndarray]:
    """Novelty, unsmoothed probabilities and the per-window u regime of some latents through awareness.py."""
    novelty = aw.score_novelty(bundle.novelty, lstm_z, lstm_logvar.astype(np.float32))
    proba = aw.get_proba(bundle.trees, aw.get_features(tcn_z, novelty, features))
    return {'novelty': novelty, 'proba': proba, 'regime': aw.get_regime(aw.get_uncertainty(proba), bundle.cutoffs).astype(str)}


def main() -> None:
    parser = argparse.ArgumentParser(description = __doc__.split('\n')[0])
    parser.add_argument('--n', type = int, default = 1024)
    parser.add_argument('--seed', type = int, default = 0)
    args = parser.parse_args()

    windows = pd.read_parquet(DATA / 'windows_raw_3s_spectral.parquet')
    candidates = np.flatnonzero(((windows['split'] == 'val') & windows['in_task']).to_numpy())
    rows = np.sort(np.random.default_rng(args.seed).choice(candidates, args.n, replace = False))
    signals_all = np.load(DATA / 'signals.npy', mmap_mode = 'r')                # (n_samples, 16) raw units
    starts = windows['start'].to_numpy()[rows]
    signals = np.ascontiguousarray(signals_all[starts[:, None] + np.arange(WINDOW)].transpose(0, 2, 1), dtype = np.float32)  # (N, W, 16) -> (N, 16, W)
    features = windows[list(FEATURES)].to_numpy(np.float32)[rows]               # (N, 7)
    if not (np.isfinite(signals).all() and np.isfinite(features).all()):
        raise FloatingPointError('non-finite check windows')

    out = {'signals': signals, 'features': features, 'rows': rows, 'tasks': windows['task'].to_numpy(dtype = str)[rows],
           'labels': windows['controller_class'].to_numpy(dtype = str)[rows]}                  # plain str, no pickles
    for seed in SEEDS:
        bundle = aw.load_bundle(REPO / 'deployment' / 'artifacts' / f'awareness_s{seed}.npz')
        detector, encoder = (load_encoder(REPO / bundle.meta[k])[0] for k in ('detector_run', 'encoder_run'))
        with torch.inference_mode():
            x, f = torch.from_numpy(signals), torch.from_numpy(features)
            lstm = [t.numpy() for t in detector(x)]
            tcn = encoder(x, f)[0].numpy()
        fp32 = get_reference(bundle, lstm[0], lstm[1], tcn, features)
        out.update({f's{seed}_fp32_lstm_mu': lstm[0], f's{seed}_fp32_lstm_logvar': lstm[1], f's{seed}_fp32_tcn_mu': tcn,
                    **{f's{seed}_fp32_{k}': v for k, v in fp32.items()}})
        det, enc = (get_export(REPO / bundle.meta[k], rows) for k in ('detector_run', 'encoder_run'))
        export = get_reference(bundle, det['z'], det['logvar'], enc['z'], features)
        out.update({f's{seed}_export_{k}': v for k, v in export.items()})
        agree = float(np.mean(fp32['regime'] == export['regime']))
        print(f'seed {seed}: fp32 here vs the exported latents: max |Δ tcn z| {np.abs(tcn - enc["z"]).max():.3g}, '
              f'max |Δ proba| {np.abs(fp32["proba"] - export["proba"]).max():.3g}, regime agreement {agree:.2%}')
    OUT.parent.mkdir(exist_ok = True)
    tmp = OUT.with_name('awareness_check.tmp.npz')
    np.savez(tmp, **out)
    tmp.replace(OUT)
    print(f'wrote {OUT.relative_to(REPO)} ({OUT.stat().st_size / 1e6:.0f} MB): {args.n} validation windows, '
          f'{len(set(out["tasks"]))} tasks')


if __name__ == '__main__':
    main()
