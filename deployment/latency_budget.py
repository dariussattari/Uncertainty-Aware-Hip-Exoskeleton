"""On the Jetson: time every per-window component of the uncertainty-aware controller, as deployed, and the two loops together.

    python deployment/latency_budget.py ml/nature/estimator/runs/hip_thigh_aug_s2 [--seed 0]

The trained models on a real validation window (``deployment/artifacts/awareness_check.npz``): the JME engine
(``moment.engine`` in ``run``); the awareness layer of one seed through ``awareness_runtime`` (LSTM-VAE in PyTorch, TCN-VAE
as a TensorRT engine, no LOF since E42). The TCN-VAE in PyTorch is timed too, as D04 ran it. Each component: 500 timed
calls after 50 warm-up, batch 1, CUDA synchronized, TF32 off (true fp32, as deployed).

Then the two loops at once, as the controller will run them (plan step 11): the JME paced every 10 ms in the main
thread, first alone, then with ``AwarenessRuntime.step`` paced every 50 ms in a second thread, ``CONCURRENT_S`` each.
Records each JME call, how late each tick started, and each awareness step.

Writes deployment/artifacts/latency_budget_s<seed>.json and prints a table. D04's original run (stand-in weights, LOF,
TCN-VAE in PyTorch) is data/replay/scirob/latency_budget.json. Not timed: building the windows and the 7 rhythm features
from live data (plan step 12).
"""
import argparse
import json
from pathlib import Path
import sys
import threading
import time

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / 'ml' / 'common'))
import awareness as aw  # noqa: E402
import awareness_runtime as ar  # noqa: E402
from encoder_engine import summarize, time_ms  # noqa: E402
from encoder_model import load_encoder  # noqa: E402
import moment_engine as me  # noqa: E402

JME_PERIOD_S, AWARENESS_PERIOD_S = 0.010, 0.050
CONCURRENT_S = 60


def run_paced(fn, period_s: float, n: int, t0: float) -> tuple[np.ndarray, np.ndarray]:
    """Call ``fn`` every ``period_s`` from ``t0``, ``n`` times. Returns each call's duration and how late it started (ms)."""
    took, late = np.empty(n), np.empty(n)
    for i in range(n):
        target = t0 + i * period_s
        time.sleep(max(0.0, target - time.perf_counter()))
        start = time.perf_counter()
        fn()
        took[i], late[i] = 1e3 * (time.perf_counter() - start), 1e3 * (start - target)
    return took, late


def time_concurrent(jme, runtime: ar.AwarenessRuntime, x: np.ndarray, f: np.ndarray, with_awareness: bool) -> dict:
    """The JME loop for CONCURRENT_S, alone or with the awareness loop in a second thread."""
    n_jme, n_aw = round(CONCURRENT_S / JME_PERIOD_S), round(CONCURRENT_S / AWARENESS_PERIOD_S)
    counter = iter(range(10 ** 9))
    aware = {}

    def awareness_loop() -> None:
        aware['took'], aware['late'] = run_paced(lambda: runtime.step(x, f, 600 + 10 * next(counter)), AWARENESS_PERIOD_S,
                                                 n_aw, t0)

    t0 = time.perf_counter() + 0.1
    thread = threading.Thread(target = awareness_loop) if with_awareness else None
    if thread:
        thread.start()
    took, late = run_paced(jme, JME_PERIOD_S, n_jme, t0)
    if thread:
        thread.join()
    out = {'JME call': summarize(took), 'JME tick start delay': summarize(late),
           'JME calls > 10 ms': int((took > 10).sum()), 'JME ticks started > 10 ms late': int((late > 10).sum()), 'JME ticks': n_jme}
    if aware:
        out.update({'awareness step': summarize(aware['took']), 'awareness step start delay': summarize(aware['late']),
                    'awareness steps > 50 ms': int((aware['took'] > 50).sum()), 'awareness steps': n_aw})
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description = __doc__.split('\n')[0])
    parser.add_argument('run', type = Path, help = 'JME run folder holding moment.engine')
    parser.add_argument('--seed', type = int, default = 0, help = 'awareness seed')
    args = parser.parse_args()
    repo = HERE.parent
    runtime = ar.load_runtime(repo, args.seed)                    # also turns TF32 off
    data = np.load(HERE / 'artifacts' / 'awareness_check.npz')
    x, f = data['signals'][:1], data['features'][:1]                 # (1, 16, 600), (1, 7) raw units
    xt, ft = torch.from_numpy(x).cuda(), torch.from_numpy(f).cuda()
    tcn_torch, _ = load_encoder(repo / runtime.bundle.meta['encoder_run'])
    tcn_torch = tcn_torch.cuda()
    jme_runner = me.EngineRunner(args.run / 'moment.engine')
    w = torch.randn(*jme_runner.buffers['window'].shape, device = 'cuda')
    window = runtime.encode(x, f)
    n_trees = int(runtime.bundle.trees.roots.size)
    smoother = aw.CausalMedian()
    counter = iter(range(10 ** 9))

    results = {'seed': args.seed, 'jme_run': str(args.run), 'torch': torch.__version__, 'n_trees': n_trees}
    with torch.inference_mode():
        results['JME engine (both legs)'] = time_ms(lambda: jme_runner(w))
        results['LSTM-VAE encoder, PyTorch'] = time_ms(lambda: runtime.detector(xt))
        results['TCN-VAE encoder, PyTorch'] = time_ms(lambda: tcn_torch(xt, ft))
        results['TCN-VAE encoder, TensorRT'] = time_ms(lambda: runtime.regime_encoder(xt, ft))
    results['novelty scores (Mahalanobis + variance)'] = time_ms(
        lambda: aw.score_novelty(runtime.bundle.novelty, window.lstm_mu, window.lstm_logvar))
    results['regime classifier'] = time_ms(
        lambda: aw.get_proba(runtime.bundle.trees, aw.get_features(window.tcn_mu, window.novelty, f)))
    results['causal median + u + regime'] = time_ms(
        lambda: aw.get_regime(aw.get_uncertainty(smoother.push(next(counter) * 10, window.proba)), runtime.bundle.cutoffs))
    results['awareness step (whole window)'] = time_ms(lambda: runtime.step(x, f, 600 + 10 * next(counter)))
    runtime.reset()
    results['two loops, JME alone'] = time_concurrent(lambda: jme_runner(w), runtime, x, f, with_awareness = False)
    results['two loops, JME + awareness thread'] = time_concurrent(lambda: jme_runner(w), runtime, x, f, with_awareness = True)

    out = HERE / 'artifacts' / f'latency_budget_s{args.seed}.json'
    out.write_text(json.dumps(results, indent = 2))
    print(f'{"component":50s} {"median":>8s} {"p99":>8s} {"max":>8s}  (ms)')
    for k, v in results.items():
        if isinstance(v, dict) and 'median' in v:
            print(f'{k:50s} {v["median"]:8.2f} {v["p99"]:8.2f} {v["max"]:8.2f}')
    for name in ('two loops, JME alone', 'two loops, JME + awareness thread'):
        print(f'{name}: ' + json.dumps(results[name]))
    print(f'wrote {out}')


if __name__ == '__main__':
    main()
