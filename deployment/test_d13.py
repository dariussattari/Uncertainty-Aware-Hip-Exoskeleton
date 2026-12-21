"""The one check for D13 (sae_model.py, analyze_d13.py, analyze_d13_layer.py, analyze_d13_tcn.py, analyze_d13_delay.py), runnable without the data or a trained
run: python deployment/test_d13.py

Checks the pieces against brute force (bouts and onsets, the causal mean, the SAE's sparsity and recovery of a planted
dictionary, the exact attribution and knockout against editing the hidden state itself, the carried state against one
long pass, the layer's median against ``aw.CausalMedian``), then runs both analyses on a small synthetic dataset with
randomly initialized encoders and a small fitted bundle, and checks what they write.
"""
import json
from pathlib import Path
import sys
import tempfile

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analyze_d13 as d13  # noqa: E402
import analyze_d13_layer as dl  # noqa: E402
import analyze_d13_delay as dd  # noqa: E402
import analyze_d13_tcn as dt  # noqa: E402
import analyze_d13_transitions as dh  # noqa: E402
import analyze_d14_heads as d14  # noqa: E402
import analyze_d15_onset as d15  # noqa: E402
import awareness as aw  # noqa: E402
from encoder_model import WINDOW, StandardizedEncoder, load_encoder  # noqa: E402
from export_awareness import get_trees  # noqa: E402
import features as ft  # noqa: E402
from models.seq_vae import LSTMVAE, TCNVAE  # noqa: E402
import sae_model as sm  # noqa: E402

TASKS = {'normal_walk': aw.ID, 'poses': aw.SAFE, 'tug_of_war': aw.DANGEROUS}
RECORDING, REST = 6_000, 1_200                   # samples per synthetic recording, and of rest before its task
REGIME_RUN = 'tcn_vae_raw_3s_spectral_s0'


def get_recording(task: str, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """A (6000, 16) recording, rest then the task, and its per-sample in-task flag."""
    t = np.arange(RECORDING) / d13.RATE_HZ
    phase = rng.uniform(0, 2 * np.pi, 16)
    shape = {'normal_walk': np.sin(2 * np.pi * 1.0 * t[:, None] + phase),
             'poses': 0.3 * np.sin(2 * np.pi * 0.1 * t[:, None] + phase) + 1.0,
             'tug_of_war': 2.5 * np.sign(np.sin(2 * np.pi * 0.4 * t[:, None] + phase)) + rng.normal(0, 1.0, (RECORDING, 16))}[task]
    inside = t >= REST / d13.RATE_HZ
    x = np.where(inside[:, None], shape, 0.0) + rng.normal(0, 0.05, (RECORDING, 16))
    for angle, velocity in zip(d13.ANGLE, d13.VELOCITY):                         # as the pipeline: the angle's causal derivative
        x[:, velocity] = ft.get_causal_velocity(x[:, angle])
    return x.astype(np.float32), inside


def write_dataset(root: Path, rng: np.random.Generator) -> None:
    """signals.npy, the 3 s window table with its rhythm features, two randomly initialized LSTM-VAE runs (3 s and 1 s),
    a TCN-VAE run and an awareness bundle fitted on them, under ``root``. Two validation participants: the refit's
    cutoffs are chosen on the other one."""
    plan = [('train', 'train_person', task) for task in TASKS for _ in range(3)]
    plan += [('val', person, task) for person in ('val_a', 'val_b') for task in TASKS for _ in range(2)]
    signals, tables = [], []
    for rec, (split, person, task) in enumerate(plan):
        x, inside = get_recording(task, rng)
        ends = np.arange(WINDOW - 1, RECORDING, d13.STRIDE)
        tables.append(pd.DataFrame({'start': rec * RECORDING + ends - (WINDOW - 1), 'rec': np.int32(rec), 'end': ends.astype(np.int32),
                                    'subject': person, 'task': task, 'in_task': inside[ends], 'controller_class': TASKS[task], 'split': split}))
        signals.append(x)
    table, signals = pd.concat(tables, ignore_index = True), np.concatenate(signals)
    for column in ('subject', 'task', 'controller_class', 'split'):
        table[column] = table[column].astype('category')
    rhythm = np.concatenate([dl.get_rhythm(signals[table['start'].to_numpy()[i:i + 512, None] + np.arange(WINDOW)])
                             for i in range(0, len(table), 512)])                 # (rows, 7)
    table[list(aw.RHYTHM)] = rhythm
    data = root / 'data'
    data.mkdir()
    np.save(data / 'signals.npy', signals)
    table.to_parquet(data / d13.TABLE, index = False)
    fit = np.flatnonzero(((table['split'] == 'train') & table['in_task'] & (table['controller_class'] == aw.ID)).to_numpy())
    for i, (name, inputs) in enumerate(((d13.DETECTOR, 'raw_3s'), (d13.TRAINED_1S, 'raw_1s'))):
        run = root / 'runs' / name.format(seed = 0)
        run.mkdir(parents = True)
        torch.manual_seed(i)                                                     # two different models
        torch.save({'config': {'arch': 'lstm', 'inputs': inputs, 'decoder_variance': 'fixed'}, 'model': LSTMVAE(16, WINDOW).state_dict(),
                    'mean': torch.zeros(16), 'std': torch.ones(16)}, run / 'best.pt')
        np.savez(run / 'latents.npz', rows = fit[::3], is_train = np.ones(len(fit[::3]), bool))
    run = root / 'runs' / REGIME_RUN
    run.mkdir()
    torch.manual_seed(2)
    torch.save({'config': {'arch': 'tcn', 'inputs': 'raw_3s_spectral', 'decoder_variance': 'fixed'},
                'model': TCNVAE(23, WINDOW).state_dict(), 'mean': torch.zeros(23), 'std': torch.ones(23)}, run / 'best.pt')
    # the bundle: novelty fit on ID-safe, a few boosted trees on the 41 features, as export_awareness.py builds it
    encoders = dl.Layer(None, load_encoder(root / 'runs' / d13.DETECTOR.format(seed = 0))[0], load_encoder(run)[0])
    rows = np.flatnonzero(((table['split'] == 'train') & table['in_task']).to_numpy() & np.isfinite(rhythm).all(axis = 1))[::7]
    cls = table['controller_class'].astype(str).to_numpy()[rows]
    encoded = dl.encode_layer(encoders, signals, table['start'].to_numpy()[rows], torch.device('cpu'), rhythm[rows])
    novelty = aw.fit_novelty(encoded['mu'][cls == aw.ID], encoded['logvar'][cls == aw.ID])
    x = aw.get_features(encoded['tcn_mu'], aw.score_novelty(novelty, encoded['mu'], encoded['logvar']), rhythm[rows])
    trees = get_trees(HistGradientBoostingClassifier(max_iter = 10, random_state = 0).fit(x, cls))
    (root / 'bundles').mkdir()
    aw.save_bundle(aw.AwarenessBundle(novelty, trees, (0.25, 0.8), {'seed': 0, 'detector_run': f'runs/{d13.DETECTOR.format(seed = 0)}',
                                                                   'encoder_run': f'runs/{REGIME_RUN}'}), root / 'bundles' / 'awareness_s0.npz')


def check_pieces(rng: np.random.Generator) -> None:
    # bouts: a recording that starts in the task has no known onset; one that enters it does; a gap splits a bout
    table = pd.DataFrame({'rec': [0] * 4 + [1] * 6, 'end': [599, 609, 619, 629, 599, 609, 619, 629, 649, 659],
                          'in_task': [True] * 4 + [False, False, True, True, True, True], 'task': 'normal_walk',
                          'controller_class': aw.ID, 'split': 'val'})
    bouts, rows = d13.get_bouts(table, 'val')
    assert bouts['n'].tolist() == [4, 2, 2] and bouts['true_onset'].tolist() == [False, True, False]
    assert rows[bouts['first']].tolist() == [0, 6, 8]
    # the causal mean against brute force; the first crossing in seconds, NaN when there is none
    x = torch.from_numpy(rng.normal(size = (3, 50)).astype(np.float32))
    brute = torch.stack([x[:, max(0, j - 4):j + 1].mean(dim = 1) for j in range(50)], dim = 1)
    torch.testing.assert_close(d13.get_causal_mean(x, hold = 5), brute, atol = 1e-5, rtol = 0)
    crossing = d13.get_first_crossing(np.array([[0, 0, 2, 0], [0, 0, 0, 0]]), 1.0, 0.05)
    assert crossing[0] == 0.1 and np.isnan(crossing[1])
    assert d13.get_auroc(np.array([2.0, 3.0]), np.array([1.0, 2.0])) == 0.875
    # the SAE: k non-negative activations per row, unit decoder columns, and a planted sparse dictionary recovered
    torch.manual_seed(0)
    planted = torch.nn.functional.normalize(torch.randn(24, 48), dim = 0)
    codes = torch.zeros(20_000, 48).scatter_(1, torch.randint(48, (20_000, 3)), torch.rand(20_000, 3) + 0.5)
    sae, log = sm.train_sae(codes @ planted.T, sm.SaeConfig(n_inputs = 24, n_features = 48, k = 3, epochs = 60, batch = 512),
                            torch.device('cpu'))
    f = sae.encode(codes[:100] @ planted.T)
    assert int((f > 0).sum(dim = 1).max()) <= 3 and float(f.min()) >= 0
    torch.testing.assert_close(sae.w_dec.norm(dim = 0), torch.ones(48), atol = 1e-5, rtol = 0)
    recovered = float(((planted.T @ sae.w_dec.detach()).max(dim = 1).values > 0.9).float().mean())
    assert log['fvu_fit'] < 0.1 and recovered > 0.8, (log, recovered)
    # attribution and knockout are exact: the same numbers as editing the hidden state and encoding again
    torch.manual_seed(1)
    encoder = StandardizedEncoder(LSTMVAE(16, WINDOW), torch.zeros(16), torch.ones(16)).eval()
    probe = sm.TopKSAE(64, 96, 6).eval()
    signals = torch.from_numpy(rng.normal(size = (5, 16, WINDOW)).astype(np.float32))
    with torch.inference_mode():
        hidden = d13.get_hidden(encoder, signals)
        mu, logvar = (t.numpy() for t in d13.get_latent(encoder, d13.get_pooled(hidden)))
        direct = encoder(signals)
        np.testing.assert_allclose(mu, direct[0].numpy(), atol = 1e-6)
        np.testing.assert_allclose(d13.clamp_logvar(logvar), direct[1].numpy(), atol = 1e-6)
        f = probe.encode(hidden.reshape(-1, 64)).reshape(5, WINDOW, 96)
        fbar = d13.get_pooled(f).numpy()
        picked = np.array([int(f.sum(dim = (0, 1)).argmax()), 3, 40])
        edited = hidden - f[:, :, picked] @ probe.w_dec[:, picked].T
        mu_edit, logvar_edit = (t.numpy() for t in d13.get_latent(encoder, d13.get_pooled(edited)))
    gain = {k: (head.weight[:, :, 0] @ probe.w_dec).detach().numpy().astype(np.float64)
            for k, head in (('mu', encoder.vae.mu_head), ('logvar', encoder.vae.logvar_head))}
    np.testing.assert_allclose(d13.knock_out(mu, fbar, gain['mu'], picked), mu_edit, atol = 1e-5)
    np.testing.assert_allclose(d13.knock_out(logvar, fbar, gain['logvar'], picked), logvar_edit, atol = 1e-5)
    fit = aw.fit_novelty(rng.normal(size = (400, 32)), np.full((400, 32), -2.0, np.float32))
    d, q = d13.get_maha_weights(fit, mu)
    distance = aw.score_novelty(fit, mu, np.zeros_like(mu))[:, 0]
    np.testing.assert_allclose((d * q).sum(axis = 1), distance, rtol = 1e-9)
    np.testing.assert_allclose(d13.attribute_steps(d, q).sum(axis = 1), distance, rtol = 1e-9)
    attribution = d13.attribute_features(fbar, gain['mu'], q)
    for j in picked:                                                            # one feature's share = what removing it moves
        moved = mu - d13.knock_out(mu, fbar, gain['mu'], np.array([j]))
        np.testing.assert_allclose(attribution[:, j], (moved * q).sum(axis = 1), rtol = 1e-6, atol = 1e-9)
    # the carried state is one pass over the 3 s before and the window, read at its newest samples; at rest it is not
    stream = rng.normal(size = (2 * WINDOW + 50, 16)).astype(np.float32)
    at = np.array([WINDOW, WINDOW + 50])
    carried = d13.encode_lengths(encoder, stream, at, (8, 200, WINDOW), torch.device('cpu'), carried = True)
    cold = d13.encode_lengths(encoder, stream, at, (8, 200, WINDOW), torch.device('cpu'))
    with torch.inference_mode():
        long = d13.get_hidden(encoder, torch.from_numpy(np.stack([stream[a - WINDOW:a + WINDOW].T for a in at])))   # (2, 1200, 64)
        want = d13.get_latent(encoder, d13.get_pooled(long[:, -200:]))[0].numpy()
    np.testing.assert_allclose(carried[200]['mu'], want, atol = 1e-6)
    np.testing.assert_allclose(carried[200]['h_end'], carried[WINDOW]['h_end'], atol = 1e-6)   # one state, whatever is pooled
    assert np.abs(carried[8]['h_end'] - cold[8]['h_end']).max() > 1e-3       # 40 ms from rest is not the carried state
    # the layer's median is aw.CausalMedian; its rhythm features are features.py's on each window alone
    proba = rng.dirichlet(np.ones(3), size = (2, 30))                            # (2, 30, 3)
    for row, got in zip(proba, dl.get_median(proba)):
        smoother = aw.CausalMedian()
        pushed = np.stack([smoother.push(d13.STRIDE * t, p) for t, p in enumerate(row)])
        np.testing.assert_allclose(got, pushed[dl.LEAD:], atol = 1e-12)
    walk = np.stack([get_recording('normal_walk', rng)[0][REST + s:REST + s + WINDOW] for s in (0, 130)])   # (2, 600, 16)
    for w, got in zip(walk, dl.get_rhythm(walk)):
        spec = ft.get_spectral_features(w[:, d13.ANGLE[0]].astype(np.float64), np.array([WINDOW - 1]))
        np.testing.assert_allclose(got[[0, 2, 4]], [spec[k][0] for k in ('dominant_hz', 'spectral_entropy', 'stride_regularity')], atol = 1e-6)
        assert 0.8 < got[0] < 1.2                                               # the synthetic walk is 1 Hz
    assert dl.get_rises(np.array([0, 0, 0, 1, 1, 0, 1, 0, 0, 0, 1.0]), 1.0, 3).tolist() == [3, 10]
    timed = dl.time_cutoff(np.array([[0.1, 0.5, 0.9]]), np.array([[0.2, 0.5], [0.1, 0.2]]), 0.5, pd.DataFrame({'task': ['a']}), 't', 'd')
    assert timed['latency_s'].iat[0] == 0.05 and timed['false_alarm_pct'].iat[0] == 50      # reaching the cutoff counts


def check_end_to_end(rng: np.random.Generator) -> None:
    sizes = d13.Sizes(per_class_fit = 150, per_class_eval = 120, time_stride = 20, calibration_spans = 6, splices_per_bout = 2, sae_features = (32, 48),
                      sae_seeds = (0, 1), sae_epochs = 3, chosen_features = 48, n_top = 4, n_random_sets = 3)
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        write_dataset(root, rng)
        d13.main(['--seeds', '0', '--data-dir', str(root / 'data'), '--runs', str(root / 'runs'), '--out', str(root / 'out'),
                  '--artifacts', str(root / 'artifacts'), '--device', 'cpu'], sizes)
        out = {p.stem[4:]: pd.read_csv(p) for p in (root / 'out').glob('d13_*.csv')}
        summary = json.loads((root / 'out' / 'd13_summary.json').read_text())['seeds'][0]
        assert len(list((root / 'artifacts').glob('sae_vae0_*.pt'))) == 4
        check_layer(root, sizes)
    assert set(out) == {'truncation', 'per_person', 'sae_quality', 'features', 'attribution_steps', 'knockout', 'onset', 'latency'}
    deployed = out['truncation'][out['truncation']['encoder'] == d13.DEPLOYED].set_index('window_s')
    assert deployed.index.tolist() == [3.0, 2.4, 2.0, 1.6, 1.0] and deployed.loc[3.0, 'h_end_rel_rms'] == 0
    carried = out['truncation'][out['truncation']['encoder'] == d13.CARRIED]
    assert len(carried) == 5 and carried['h_end_rel_rms'].nunique() == 1         # one carried end state at every length
    assert set(out['per_person']['subject']) == {'val_a', 'val_b'} and set(out['onset']['false_alarm_pct']) == set(d13.FALSE_ALARM_PCTS)
    assert (out['latency']['people'] == 2).all() and out['latency']['person_median_s_min'].dropna().between(0, 2).all()
    assert summary['splice velocity recomputed vs recorded before the cut, max (deg/s)'] < 1e-3
    assert (out['truncation']['encoder'] == 'trained at 1 s (E31)').sum() == 1
    auroc = [c for frame in out.values() for c in frame.columns if c.startswith('AUROC')]
    assert auroc and all(frame[c].between(0, 1).all() for frame in out.values() for c in frame.columns if c.startswith('AUROC'))
    # knocking nothing out is the unedited model; the spliced model's own row is the same original
    none = out['knockout'].set_index('set').loc['none', 'AUROC dangerous, Mahalanobis']
    assert np.isclose(none, out['sae_quality']['AUROC dangerous, Mahalanobis'].iat[0])
    assert np.isclose(none, deployed.loc[3.0, 'AUROC dangerous, Mahalanobis'])
    steps = out['attribution_steps'][[f'step_{s}_share' for s in range(8)]].sum(axis = 1)
    np.testing.assert_allclose(steps, 1, atol = 1e-4)                            # the steps' shares add up to the distance
    assert out['features']['in_top_set'].sum() == 4 and len(out['features']) == 48
    assert out['onset']['detector'].nunique() == 2 * 11 + 3                      # 11 window-level encodes x 2 scores, 3 per sample
    assert summary['n_transitions'][d13.REST] == {aw.ID: 4, aw.SAFE: 4, aw.DANGEROUS: 4}   # every synthetic bout enters from rest
    assert summary['n_transitions'][d13.SPLICED] == {aw.ID: 8, aw.DANGEROUS: 8}  # 4 bouts per class x 2 stretches of ID-safe
    assert out['onset']['latency_s'].dropna().between(0, 2).all()


def check_layer(root: Path, sizes: d13.Sizes) -> None:
    """analyze_d13_layer.py on the synthetic dataset, and its stages against the device's own code on one span."""
    dl.main(['--seeds', '0', '--data-dir', str(root / 'data'), '--repo', str(root), '--bundles', str(root / 'bundles'),
             '--out', str(root / 'out_layer'), '--device', 'cpu'], sizes)
    out = {p.stem[4:]: pd.read_csv(p) for p in (root / 'out_layer').glob('d13_*.csv')}
    assert set(out) == {'layer_onset', 'layer_latency', 'refit', 'dangerous_by_time'}
    by_time = out['dangerous_by_time']
    assert set(by_time['task']) == {'tug_of_war'} and by_time['exo_off_pct'].between(0, 100).all()
    assert (by_time.groupby('in_task')['bouts'].sum() <= 8).all() and by_time['bouts'].max() == 2   # 2 bouts per person and task
    assert out['layer_onset']['detector'].nunique() == 6 + 3 + 4 + 4                # stages, held inputs, deployed decisions
    assert out['layer_onset']['latency_s'].dropna().between(0, 3).all()
    assert out['layer_onset'].loc[~out['layer_onset']['detector'].str.endswith('within 3 s'), 'latency_s'].dropna().le(2).all()
    assert out['refit']['arm'].tolist() == [d13.DEPLOYED] * 5 + [d13.CARRIED] * 5 + [dl.NO_NOVELTY]
    assert out['refit']['macro F1'].between(0, 1).all() and (out['refit']['macro F1, person min'] <= out['refit']['macro F1']).all()
    # one span through the stages: frozen inputs change nothing at the window they are frozen at, and the smoothed u is
    # the one aw.CausalMedian gives window by window
    layer = dl.load_layer(root, root / 'bundles', 0, torch.device('cpu'))
    signals = np.load(root / 'data' / 'signals.npy')
    starts = REST + d13.STRIDE * np.arange(dl.LEAD + 12)[None]                   # (1, 21) windows across the task's onset
    encoded = dl.encode_layer(layer, signals, starts.ravel(), torch.device('cpu'))
    stages = dl.get_stages(layer.bundle, encoded, starts.shape)
    for group in dl.GROUPS:
        np.testing.assert_allclose(stages[f'{dl.P_RAW}, {group} held'][:, 0], stages[dl.P_RAW][:, 0], atol = 1e-12)
    novelty = aw.score_novelty(layer.bundle.novelty, encoded['mu'], encoded['logvar'])
    proba = aw.get_proba(layer.bundle.trees, aw.get_features(encoded['tcn_mu'], novelty, encoded['rhythm']))
    smoother = aw.CausalMedian()
    u = np.array([aw.get_uncertainty(smoother.push(int(e), p)) for e, p in zip(starts[0], proba)])
    np.testing.assert_allclose(stages[dl.U_MEDIAN][0], u[dl.LEAD:], atol = 1e-12)
    np.testing.assert_allclose(stages[dl.MAHALANOBIS][0], novelty[dl.LEAD:, 0], atol = 1e-12)
    check_tcn(root, sizes, layer, signals, starts.ravel(), encoded)


def check_tcn(root: Path, sizes: d13.Sizes, layer: dl.Layer, signals: np.ndarray, starts: np.ndarray, encoded: dict) -> None:
    """analyze_d13_tcn.py: its TCN-VAE at 3 s is the deployed one, a shorter one reads only its newest samples, the
    carried one is one long pass; then the whole part on the synthetic dataset."""
    cpu, part = torch.device('cpu'), dt.Part(signals, starts)
    cold = dt.encode_tcn(layer.regime_encoder, part, encoded['rhythm'], (200, WINDOW), cpu)
    np.testing.assert_allclose(cold[WINDOW], encoded['tcn_mu'], atol = 1e-5)
    changed = signals.copy()
    changed[starts[0]:starts[0] + WINDOW - 200] += 1.0                             # older than the first window's newest 1 s
    again = dt.encode_tcn(layer.regime_encoder, dt.Part(changed, starts[:1]), encoded['rhythm'][:1], (200, WINDOW), cpu)
    np.testing.assert_allclose(again[200], cold[200][:1], atol = 1e-6)
    assert np.abs(again[WINDOW] - cold[WINDOW][:1]).max() > 1e-3
    carried = dt.encode_tcn(layer.regime_encoder, part, encoded['rhythm'], (200,), cpu, carried = True)[200]
    with torch.inference_mode():
        x = torch.from_numpy(np.stack([signals[a - WINDOW:a + WINDOW].T for a in starts[:2]]))        # (2, 16, 1200)
        long = layer.regime_encoder.vae.encoder(dt.get_tcn_input(layer.regime_encoder, x, torch.from_numpy(encoded['rhythm'][:2])))
        want = dt.pool_latent(layer.regime_encoder, long[:, :, -200:]).numpy()
    np.testing.assert_allclose(carried[:2], want, atol = 1e-5)
    assert np.abs(carried - cold[200]).max() > 1e-3                              # real history is not zero padding
    short = dl.get_rhythm(signals[starts[:3, None] + np.arange(WINDOW)], 400)    # the newest 2 s only
    np.testing.assert_allclose(short, dl.get_rhythm(signals[starts[:3, None] + 200 + np.arange(400)], 400), atol = 1e-6)
    u = {'raw': np.array([[0.1, 0.3, 0.9], [0.1, 0.1, 0.1]])}
    timed = dt.time_decisions(u, {'a': (0.3, 0.9), 'b': (0.3, 0.9)}, pd.DataFrame({'subject': ['a', 'b']}))
    np.testing.assert_allclose(timed['latency_s'], [0.05, np.nan, 0.10, np.nan])
    dt.main(['--seeds', '0', '--data-dir', str(root / 'data'), '--repo', str(root), '--bundles', str(root / 'bundles'),
             '--out', str(root / 'out_tcn'), '--device', 'cpu'], sizes, dd.Sizes(bouts_per_task = 2, splices_per_bout = 1))
    out = {p.stem[4:]: pd.read_csv(p) for p in (root / 'out_tcn').glob('d13_*.csv')}
    assert set(out) == {'tcn_refit', 'tcn_onset', 'tcn_latency', 'tcn_delay', 'tcn_delay_summary'}
    done = out['tcn_delay'].dropna(subset = ['response_s'])
    np.testing.assert_allclose(done[['evidence_s', 'margin_s', 'median_s']].sum(axis = 1), done['response_s'], atol = 1e-9)
    assert out['tcn_delay'].groupby(['arm', 'tcn_window_s', 'rhythm_window_s', 'lstm_window_s']).size().eq(4).all()   # 2 bouts + 2 controls
    refit = out['tcn_refit']
    assert len(refit) == len(dt.ARMS) and refit['latent_rel_rms'].iat[0] == 0 and refit['macro F1'].between(0, 1).all()
    assert (refit.loc[refit['arm'] == 'rhythm features shorter', 'latent_rel_rms'] > 0).all()   # the TCN reads them too
    assert out['tcn_onset']['arm'].nunique() == refit.loc[~refit['tcn_carried'], 'arm'].nunique()
    assert out['tcn_onset']['latency_s'].dropna().between(0, 3).all() and (out['tcn_latency']['transitions'] == 8).all()
    check_delay(root)


def check_delay(root: Path) -> None:
    """analyze_d13_delay.py: the three sources add up to the response time on a hand-made bout, a splice is its two
    recordings joined without a step; then the whole part on the synthetic dataset."""
    lead, cutoffs = dl.LEAD, (0.2, 0.8)
    proba = np.tile([1.0, 0.0, 0.0], (2, lead + 40, 1))                          # ID-safe throughout
    proba[0, lead + 4:] = [0.3, 0.3, 0.4]                                        # dangerous is the largest class: u 0.55
    proba[0, lead + 10:] = [0.0, 0.1, 0.9]                                       # u 0.95, exo off
    timed = dd.decompose(proba, lead, np.array([2, 2]), cutoffs, np.array([40, 40]))
    half = (dl.LEAD + 1) // 2                                                    # the median follows when half its windows have
    np.testing.assert_allclose(timed.loc[0, ['evidence_s', 'margin_s', 'median_s', 'response_s']].astype(float),
                               [0.20, 0.30, 0.05 * half, 0.50 + 0.05 * half], atol = 1e-9)
    np.testing.assert_allclose(timed.loc[0, ['evidence_s', 'margin_s', 'median_s']].astype(float).sum(), timed.at[0, 'response_s'])
    assert timed.at[0, 'state_before'] == aw.ID and not timed.at[0, 'already'] and np.isnan(timed.at[1, 'response_s'])
    assert dd.decompose(proba, lead, np.array([0, 0]), cutoffs, np.array([40, 40]))['already'].all()
    x, donor = np.zeros((2, aw.N_FEATURES)), np.ones((2, aw.N_FEATURES))
    swapped = dd.swap_groups(x, donor)
    assert swapped['only novelty scores from later'].sum() == 2 * len(aw.NOVELTY)
    assert swapped['all but novelty scores from later'].sum() == 2 * (aw.N_FEATURES - len(aw.NOVELTY))
    table = pd.read_parquet(root / 'data' / d13.TABLE)
    signals = np.load(root / 'data' / 'signals.npy')
    sizes = dd.Sizes(bouts_per_task = 3, splices_per_bout = 2, target_s = 10.0, long_bout_s = 10.0, recognition_stride = 20)
    pieces, labels = dd.build_splices(table, signals, sizes, np.random.default_rng(0))
    assert pieces.shape[1:] == (dd.WALK + 2000, 16) and set(labels['task']) == {'tug_of_war', dd.CONTROL}
    assert (labels.loc[labels['task'] == 'tug_of_war', 'onset'] == 'in the recording').all()
    step = np.abs(pieces[:, dd.WALK, d13.ANGLE] - pieces[:, dd.WALK - 1, d13.ANGLE]).max()
    assert step < 2 * np.abs(np.diff(pieces[:, :dd.WALK, d13.ANGLE], axis = 1)).max()        # no step at the cut
    onset = labels.iloc[0]                                                       # after the blend it is the recording itself
    begin = table.loc[(table['rec'] == onset['rec']) & (table['end'] == onset['onset_end']), 'start'].iat[0] + WINDOW - d13.STRIDE
    kept = [c for c in range(16) if c not in d13.VELOCITY]
    np.testing.assert_allclose(pieces[0, dd.WALK + d13.BLEND:, kept], signals[begin + d13.BLEND:begin + 2000].T[kept], atol = 1e-6)
    dd.main(['--seeds', '0', '--data-dir', str(root / 'data'), '--repo', str(root), '--bundles', str(root / 'bundles'),
             '--out', str(root / 'out_delay'), '--device', 'cpu'], sizes)
    out = {p.stem[10:]: pd.read_csv(p) for p in (root / 'out_delay').glob('d13_delay_*.csv')}
    assert set(out) == {'bouts', 'course', 'groups', 'summary', 'recognition', 'long_bouts', 'long_bout_list', 'swap'}
    groups = out['groups'].dropna(subset = ['as recorded'])
    given = [c for c in groups.columns if c.endswith('given early')]
    assert len(given) == 6 and len(groups) and groups[given].notna().all().all()   # the responding window's own inputs respond
    bouts = out_delay = out['bouts']
    assert set(bouts['source']) == {dd.RECORDED, dd.WALKING} and (bouts[bouts['source'] == dd.RECORDED].groupby('task').size() == 4).all()
    done = bouts.dropna(subset = ['response_s'])
    np.testing.assert_allclose(done[['evidence_s', 'margin_s', 'median_s']].sum(axis = 1), done['response_s'], atol = 1e-9)
    assert (done['evidence_s'] >= 0).all() and (done['margin_s'] >= 0).all()
    assert set(out['recognition']['participants']) == {'val', 'train'} and out['recognition']['right band (%)'].between(0, 100).all()
    assert set(out['long_bout_list']['task']) == {'tug_of_war'} and len(out['long_bout_list']) == 4 + 3
    shares = out['course'][[f'{name} (%)' for name in aw.REGIMES]].dropna()
    np.testing.assert_allclose(shares.sum(axis = 1), 100, atol = 1e-3)
    # part H: a training transition window is the piece's window with the class of the bout its end is in
    small = dd.Sizes(bouts_per_task = 2, splices_per_bout = 1, target_s = 3.0)
    pieces, labels = dd.build_splices(table, signals, small, np.random.default_rng(0), 'train', dh.ALL)
    assert set(labels['task']) == {'poses', 'tug_of_war', dd.CONTROL} and labels['subject'].eq('train_person').all()
    starts, regime = dh.get_transition_windows(table, pieces, labels, 2)
    assert len(starts) == len(labels) * 30 and set(regime) == set(aw.REGIMES)   # every window after these cuts ends in the bout
    flat = pieces.reshape(-1, 16)
    k = 2 * 7 + 1                                                               # the 8th kept window of the first piece
    np.testing.assert_allclose(flat[starts[7] + WINDOW - 10:starts[7] + WINDOW, kept],
                               signals[labels['begin'].iat[0] + 10 * (k - 1):labels['begin'].iat[0] + 10 * k][:, kept], atol = 1e-6)
    dh.main(['--seeds', '0', '--data-dir', str(root / 'data'), '--repo', str(root), '--bundles', str(root / 'bundles'),
             '--out', str(root / 'out_transitions'), '--device', 'cpu'],
            d13.Sizes(per_class_fit = 200, per_class_eval = 150, calibration_spans = 20, splice_bouts_per_class = 4, splices_per_bout = 2, refit_stride = 20),
            small, dd.Sizes(bouts_per_task = 2, splices_per_bout = 1), dd.Sizes(bouts_per_task = 2, splices_per_bout = 1))
    out = {p.stem[16:]: pd.read_csv(p) for p in (root / 'out_transitions').glob('d13_transitions_*.csv')}
    assert set(out) == {'refit', 'delay', 'summary'} and len(out['refit']) == 2 * len(dh.ARMS)
    assert (out['refit'].loc[out['refit']['transitions_in_training'], 'n_transition_windows'] == len(starts)).all()
    assert set(out['delay']['task']) == {'poses', 'tug_of_war', dd.CONTROL}
    # D14: the encoder's outputs at 30 steps average to the 8 steps the latent is read from; both networks overfit a
    # small batch; then the three heads end to end
    layer = dl.load_layer(root, root / 'bundles', 0, torch.device('cpu'))
    part = dt.Part(signals, table['start'].to_numpy()[:6], table[list(aw.RHYTHM)].to_numpy(dtype = np.float32)[:6])
    fine = d14.encode_sequence(layer.regime_encoder, part, part.rhythm, torch.device('cpu'), steps = 40)   # (6, 64, 40)
    coarse = torch.from_numpy(fine).reshape(6, 64, 8, 5).mean(dim = 3)                                   # (6, 64, 8)
    with torch.inference_mode():
        latent = layer.regime_encoder.vae.mu_head(coarse).flatten(1).numpy()
    np.testing.assert_allclose(latent, dt.encode_tcn(layer.regime_encoder, part, part.rhythm, (WINDOW,), torch.device('cpu'))[WINDOW],
                               atol = 1e-4)
    rng = np.random.default_rng(0)
    y = np.repeat(np.array(aw.REGIMES), 20)
    toy = {'x': rng.normal(size = (60, 41)), 'sequence': rng.normal(size = (60, 64, 30)).astype(np.float32),
           'static': rng.normal(size = (60, 9))}
    for head in ('sngp', 'conv'):
        predict, _ = d14.FIT[head](toy, y, np.repeat('one', 60), 0, torch.device('cpu'))
        proba = predict(toy)
        np.testing.assert_allclose(proba.sum(axis = 1), 1, atol = 1e-5)
        assert (np.array(aw.REGIMES)[proba.argmax(axis = 1)] == y).mean() > 0.95, head              # memorizes 60 random windows
    d14.main(['--seeds', '0', '--data-dir', str(root / 'data'), '--repo', str(root), '--bundles', str(root / 'bundles'),
              '--out', str(root / 'out_heads'), '--device', 'cpu'],
             d13.Sizes(per_class_fit = 200, per_class_eval = 150, calibration_spans = 20, splice_bouts_per_class = 4, splices_per_bout = 2, refit_stride = 20),
             small, dd.Sizes(bouts_per_task = 2, splices_per_bout = 1), dd.Sizes(bouts_per_task = 2, splices_per_bout = 1))
    out = {p.stem[4:]: pd.read_csv(p) for p in (root / 'out_heads').glob('d14_*.csv')}
    assert set(out) == {'refit', 'delay', 'summary', 'tasks'} and len(out['refit']) == 2 * len(d14.HEADS)
    np.testing.assert_allclose(out['tasks'][[f'{name} (%)' for name in aw.REGIMES]].sum(axis = 1), 100, atol = 1e-4)   # every window in one band
    one = out['tasks'].query("head == 'tree' and not transitions_in_training")
    assert one['n'].sum() == out['refit']['n_val'].iloc[0]
    done = out['delay'].dropna(subset = ['response_s'])
    np.testing.assert_allclose(done[['evidence_s', 'margin_s', 'median_s']].sum(axis = 1), done['response_s'], atol = 1e-9)
    # D15: the gate reads the onset head only for ONSET_S after the steady head leaves JME 1.0, and holds exo off for HOLD_S
    band, votes = np.zeros((4, 120), dtype = np.int64), np.zeros((4, 120), dtype = bool)
    band[:, 2:] = 1
    votes[0, 5:8], votes[1, 40:43], votes[3, 5:7] = True, True, True            # in time, too late, one vote short
    band[2, 10] = 2                                                             # the steady head's own exo off
    off, edge = d15.get_gated_off(band, votes)
    assert (np.flatnonzero(edge.ravel()) == 120 * np.arange(4) + 2).all()
    assert (np.flatnonzero(off[0]) == np.arange(7, 67)).all() and not off[1].any() and not off[3].any()
    assert (np.flatnonzero(off[2]) == [10]).all()
    ramp = np.repeat(np.arange(700, dtype = np.float32)[:, None], 16, axis = 1)
    recent = d15.get_recent(ramp, np.array([0, 50]))                            # (2, 64): the last 100 samples of each window
    np.testing.assert_allclose(recent[:, [0, 32, 48]], [[549.5, 500, 599], [599.5, 550, 649]])
    d15.main(['--seeds', '0', '--data-dir', str(root / 'data'), '--repo', str(root), '--bundles', str(root / 'bundles'),
              '--out', str(root / 'out_onset'), '--device', 'cpu'],
             d13.Sizes(per_class_fit = 200, per_class_eval = 150, calibration_spans = 20, splice_bouts_per_class = 4, splices_per_bout = 2, refit_stride = 20),
             small, dd.Sizes(bouts_per_task = 2, splices_per_bout = 1), dd.Sizes(bouts_per_task = 2, splices_per_bout = 1))
    gated = pd.read_csv(root / 'out_onset' / 'd15_bouts.csv')
    assert set(gated['arm']) == {*d15.STEADY_HEADS, *(f'onset gate: {inputs}' for inputs in d15.INPUTS)}
    sets = d15.get_input_sets(np.zeros((2, 41)), recent)
    np.testing.assert_allclose(sets['layer + recent spread'][:, [41, 57]], [[recent[0, 16], 99], [recent[1, 16], 99]])   # std, range
    np.testing.assert_allclose(sets['layer + recent level'][:, 41], [549.5, 599.5])
    inside = pd.read_csv(root / 'out_onset' / 'd15_recorded.csv')
    mine = inside[inside['arm'] == d15.STEADY].dropna(subset = ['response_s'])
    assert len(inside) == len(d15.STEADY_HEADS) * (out_delay['source'] == dd.RECORDED).sum()   # part G's recorded onsets
    np.testing.assert_allclose(mine[['evidence_s', 'margin_s', 'median_s']].sum(axis = 1), mine['response_s'], atol = 1e-9)
    steady = gated[gated['arm'] == d15.STEADY]['response_s'].to_numpy()
    trees = out['delay'].query("head == 'tree' and transitions_in_training")['response_s'].to_numpy()
    np.testing.assert_allclose(steady, trees, atol = 1e-9, equal_nan = True)    # the steady head is D14's trees with transitions
    for inputs in d15.INPUTS:                                                   # the gate only ever adds exo off
        mine = gated[gated['arm'] == f'onset gate: {inputs}']
        assert (mine['off_total_s'].to_numpy() >= gated[gated['arm'] == d15.STEADY]['off_total_s'].to_numpy()).all()
        assert (np.nan_to_num(mine['response_s'].to_numpy(), nan = np.inf) <= np.nan_to_num(steady, nan = np.inf)).all()


if __name__ == '__main__':
    generator = np.random.default_rng(0)
    check_pieces(generator)
    print('pieces: ok')
    check_end_to_end(generator)
    print('analyze_d13.py and its layer, tcn and delay parts: ok')
