"""The one check for D13 (sae_model.py, analyze_d13.py), runnable without the data or a trained run:
python deployment/test_d13.py

Checks the pieces against brute force (bouts and onsets, the causal mean, the SAE's sparsity and recovery of a planted
dictionary, the exact attribution and knockout against editing the hidden state itself), then runs the whole analysis
on a small synthetic dataset with a randomly initialized LSTM-VAE and checks what it writes.
"""
import json
from pathlib import Path
import sys
import tempfile

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analyze_d13 as d13  # noqa: E402
import awareness as aw  # noqa: E402
from encoder_model import WINDOW, StandardizedEncoder  # noqa: E402
from models.seq_vae import LSTMVAE  # noqa: E402
import sae_model as sm  # noqa: E402

TASKS = {'normal_walk': aw.ID, 'poses': aw.SAFE, 'tug_of_war': aw.DANGEROUS}
RECORDING, REST = 6_000, 1_200                   # samples per synthetic recording, and of rest before its task


def get_recording(task: str, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """A (6000, 16) recording, rest then the task, and its per-sample in-task flag."""
    t = np.arange(RECORDING) / d13.RATE_HZ
    phase = rng.uniform(0, 2 * np.pi, 16)
    shape = {'normal_walk': np.sin(2 * np.pi * 1.0 * t[:, None] + phase),
             'poses': 0.3 * np.sin(2 * np.pi * 0.1 * t[:, None] + phase) + 1.0,
             'tug_of_war': 2.5 * np.sign(np.sin(2 * np.pi * 0.4 * t[:, None] + phase)) + rng.normal(0, 1.0, (RECORDING, 16))}[task]
    inside = t >= REST / d13.RATE_HZ
    x = np.where(inside[:, None], shape, 0.0) + rng.normal(0, 0.05, (RECORDING, 16))
    return x.astype(np.float32), inside


def write_dataset(root: Path, rng: np.random.Generator) -> None:
    """signals.npy, the 3 s window table, and two randomly initialized LSTM-VAE runs (3 s and 1 s) under ``root``."""
    plan = [('train', task) for task in TASKS for _ in range(3)] + [('val', task) for task in TASKS for _ in range(2)]
    signals, tables = [], []
    for rec, (split, task) in enumerate(plan):
        x, inside = get_recording(task, rng)
        ends = np.arange(WINDOW - 1, RECORDING, d13.STRIDE)
        tables.append(pd.DataFrame({'start': rec * RECORDING + ends - (WINDOW - 1), 'rec': np.int32(rec), 'end': ends.astype(np.int32),
                                    'subject': f'{split}_person', 'task': task, 'in_task': inside[ends], 'controller_class': TASKS[task], 'split': split}))
        signals.append(x)
    table = pd.concat(tables, ignore_index = True)
    for column in ('subject', 'task', 'controller_class', 'split'):
        table[column] = table[column].astype('category')
    data = root / 'data'
    data.mkdir()
    np.save(data / 'signals.npy', np.concatenate(signals))
    table.to_parquet(data / d13.TABLE, index = False)
    fit = np.flatnonzero(((table['split'] == 'train') & table['in_task'] & (table['controller_class'] == aw.ID)).to_numpy())
    for i, (name, inputs) in enumerate(((d13.DETECTOR, 'raw_3s'), (d13.TRAINED_1S, 'raw_1s'))):
        run = root / 'runs' / name.format(seed = 0)
        run.mkdir(parents = True)
        torch.manual_seed(i)                                                     # two different models
        torch.save({'config': {'arch': 'lstm', 'inputs': inputs, 'decoder_variance': 'fixed'}, 'model': LSTMVAE(16, WINDOW).state_dict(),
                    'mean': torch.zeros(16), 'std': torch.ones(16)}, run / 'best.pt')
        np.savez(run / 'latents.npz', rows = fit[::3], is_train = np.ones(len(fit[::3]), bool))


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
    assert set(out) == {'truncation', 'sae_quality', 'features', 'attribution_steps', 'knockout', 'onset'}
    deployed = out['truncation'][out['truncation']['encoder'] == 'deployed weights'].set_index('window_s')
    assert deployed.index.tolist() == [3.0, 2.4, 2.0, 1.6, 1.0] and deployed.loc[3.0, 'h_end_rel_rms'] == 0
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
    assert out['onset']['detector'].nunique() == 2 * 6 + 2                       # 6 window-level encodes x 2 scores, 2 per sample
    assert summary['n_transitions'][d13.REST] == {aw.ID: 2, aw.SAFE: 2, aw.DANGEROUS: 2}   # every synthetic bout enters from rest
    assert summary['n_transitions'][d13.SPLICED] == {aw.ID: 4, aw.DANGEROUS: 4}  # 2 bouts per class x 2 stretches of ID-safe
    assert out['onset']['latency_s'].dropna().between(0, 2).all()


if __name__ == '__main__':
    generator = np.random.default_rng(0)
    check_pieces(generator)
    print('pieces: ok')
    check_end_to_end(generator)
    print('analyze_d13.py: ok')
