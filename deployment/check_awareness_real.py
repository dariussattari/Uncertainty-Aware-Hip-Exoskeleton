"""On the Jetson: run the whole awareness layer (awareness_runtime.py) on real validation windows and time it.

    python deployment/check_awareness_real.py [--engine encoder.engine]

Reads ``deployment/artifacts/awareness_check.npz`` (export_awareness_check.py) and, per seed, runs every window through
``AwarenessRuntime.encode`` (LSTM-VAE in PyTorch on the GPU, TCN-VAE engine, novelty, trees), then compares with the
Mac's fp32 PyTorch reference and with the cluster-export reference notebook 14 scored. Fails (thresholds fixed before
the first run) if any latent differs from the fp32 reference by more than ``MAX_LATENT`` or fewer than
``MIN_AGREEMENT`` of the per-window u regimes match it. Then times ``step`` (one window, smoothing included) and its
parts, batch 1, as the device runs it. Writes ``deployment/artifacts/awareness_check_<engine stem>.json``.
"""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import awareness as aw  # noqa: E402
import awareness_runtime as ar  # noqa: E402
from encoder_engine import time_ms  # noqa: E402

MAX_LATENT = 1e-2
MIN_AGREEMENT = 0.99
SEEDS = (0, 1, 2)


def main() -> None:
    parser = argparse.ArgumentParser(description = __doc__.split('\n')[0])
    parser.add_argument('--engine', default = 'encoder.engine', help = 'TCN-VAE engine file in each encoder run folder')
    args = parser.parse_args()
    data = np.load(HERE / 'artifacts' / 'awareness_check.npz')
    signals, features = data['signals'], data['features']                     # (N, 16, 600), (N, 7)
    results, failures = {'windows': len(signals), 'tasks': int(len(set(data['tasks']))), 'engine': args.engine,
                         'torch': torch.__version__, 'thresholds': {'max_latent': MAX_LATENT, 'min_agreement': MIN_AGREEMENT}}, []
    for seed in SEEDS:
        runtime = ar.load_runtime(HERE.parent, seed, args.engine)
        outs = [runtime.encode(signals[i:i + 1], features[i:i + 1]) for i in range(len(signals))]
        got = {'lstm_mu': np.concatenate([o.lstm_mu for o in outs]), 'lstm_logvar': np.concatenate([o.lstm_logvar for o in outs]),
               'tcn_mu': np.concatenate([o.tcn_mu for o in outs]), 'proba': np.stack([o.proba for o in outs])}
        regime = aw.get_regime(aw.get_uncertainty(got['proba']), runtime.bundle.cutoffs).astype(str)
        ref = {k: data[f's{seed}_fp32_{k}'] for k in ('lstm_mu', 'lstm_logvar', 'tcn_mu', 'proba', 'regime')}
        export = {k: data[f's{seed}_export_{k}'] for k in ('proba', 'regime')}
        r = {f'max_abs_{k}_vs_fp32': float(np.abs(got[k] - ref[k]).max()) for k in ('lstm_mu', 'lstm_logvar', 'tcn_mu', 'proba')}
        r.update({'regime_agreement_vs_fp32': float(np.mean(regime == ref['regime'])),
                  'max_abs_proba_vs_export': float(np.abs(got['proba'] - export['proba']).max()),
                  'regime_agreement_vs_export': float(np.mean(regime == export['regime'])),
                  'regime_agreement_fp32_vs_export': float(np.mean(ref['regime'] == export['regime']))})

        # latency, batch 1, as the device runs it: a stream of windows 10 samples apart through step(), and its parts
        x, f = signals[:1], features[:1]
        xt, ft = torch.from_numpy(x).cuda(), torch.from_numpy(f).cuda()
        counter = iter(range(10 ** 9))
        with torch.inference_mode():
            lstm_mu, lstm_logvar = (t.cpu().numpy() for t in runtime.detector(xt))
            tcn_mu = runtime.regime_encoder(xt, ft)[0].cpu().numpy()
            r['latency_ms'] = {
                'step (whole awareness window)': time_ms(lambda: runtime.step(x, f, 600 + 10 * next(counter))),
                'LSTM-VAE encoder (PyTorch)': time_ms(lambda: runtime.detector(xt)),
                'TCN-VAE encoder (engine)': time_ms(lambda: runtime.regime_encoder(xt, ft)),
                'novelty scores': time_ms(lambda: aw.score_novelty(runtime.bundle.novelty, lstm_mu, lstm_logvar)),
                'regime classifier': time_ms(lambda: aw.get_proba(runtime.bundle.trees,
                                                                  aw.get_features(tcn_mu, aw.score_novelty(runtime.bundle.novelty, lstm_mu, lstm_logvar), f)))}
        results[f'seed {seed}'] = r
        latent = max(r[f'max_abs_{k}_vs_fp32'] for k in ('lstm_mu', 'lstm_logvar', 'tcn_mu'))
        if latent > MAX_LATENT or r['regime_agreement_vs_fp32'] < MIN_AGREEMENT:
            failures.append(f'seed {seed}: latent max abs {latent:.3g}, regime agreement {r["regime_agreement_vs_fp32"]:.2%}')
        print(f"seed {seed}: |Δ latent| ≤ {latent:.2e}, |Δ proba| ≤ {r['max_abs_proba_vs_fp32']:.2e}, regime agreement "
              f"{r['regime_agreement_vs_fp32']:.2%} vs fp32, {r['regime_agreement_vs_export']:.2%} vs the cluster export; "
              f"step {r['latency_ms']['step (whole awareness window)']['median']:.2f} ms "
              f"(p99 {r['latency_ms']['step (whole awareness window)']['p99']:.2f})", flush = True)
    out = HERE / 'artifacts' / f'awareness_check_{Path(args.engine).stem}.json'
    out.write_text(json.dumps(results, indent = 2))
    print(f'wrote {out}')
    if failures:
        raise AssertionError('; '.join(failures))
    print('awareness real-data check: ok')


if __name__ == '__main__':
    main()
