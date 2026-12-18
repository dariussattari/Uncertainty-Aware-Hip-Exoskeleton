"""The one check for E48's code: the supervised contrastive term and its wiring into train_vae.py, the SNGP and Gaussian
heads, the fitting of the arms, the open-set fallback's scoring, and the pilot rule. Synthetic data only."""
from dataclasses import replace
import json
from pathlib import Path
import tempfile

import numpy as np
import pandas as pd
import torch

import regime_heads as rh
import jme_probe as jp
import train_ae as ta
import train_vae as tv
import awareness as aw
from models.regime_head import SNGPHead, fit_gaussian_regimes, get_supcon_loss
from models.seq_vae import TCNVAE


def get_blobs(rng: np.random.Generator, n: int, dim: int, spread: float = 0.5):
    """n windows per regime around three well-separated centres. -> (3n, dim), (3n,) regime names."""
    centres = 4 * np.eye(3, dim)
    x = np.concatenate([c + spread * rng.standard_normal((n, dim)) for c in centres])
    return x, np.repeat(np.array(aw.REGIMES), n)


def check() -> None:
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    # --- SupCon: the formula, by hand; clustered embeddings score lower than mixed ones; no positive pair gives 0
    e = torch.randn(6, 5, requires_grad = True)
    labels = torch.tensor([0, 0, 1, 1, 1, 2])
    z = torch.nn.functional.normalize(e, dim = 1)
    want, anchors = 0.0, 0
    for i in range(6):
        pos = [p for p in range(6) if p != i and labels[p] == labels[i]]
        if pos:
            denom = torch.logsumexp(torch.stack([z[i] @ z[a] / 0.1 for a in range(6) if a != i]), 0)
            want, anchors = want + -sum(z[i] @ z[p] / 0.1 - denom for p in pos) / len(pos), anchors + 1
    loss = get_supcon_loss(e, labels, 0.1)
    torch.testing.assert_close(loss, want / anchors)
    loss.backward()
    assert e.grad.abs().sum() > 0
    xb, yb = get_blobs(rng, 40, 8)
    codes = torch.from_numpy(pd.Categorical(yb, categories = list(aw.REGIMES)).codes.astype(np.int64))
    clustered = get_supcon_loss(torch.from_numpy(xb), codes)
    mixed = get_supcon_loss(torch.from_numpy(xb), codes[torch.randperm(len(codes))])
    assert clustered < 0.5 * mixed, (clustered, mixed)
    assert get_supcon_loss(torch.randn(3, 4), torch.tensor([0, 1, 2])) == 0
    assert get_supcon_loss(torch.randn(4, 4, 8), torch.tensor([0, 0, 1, 1])).ndim == 0      # a (B, 4, 8) latent is flattened

    # --- train_vae wiring: run names, the class check, and two epochs of a small TCN-VAE with the SupCon term
    assert tv.get_run_name(tv.VaeConfig(arch = 'tcn', inputs = 'raw_3s_spectral', beta = 128.0, supcon = 100.0)) == 'tcn_vae_raw_3s_spectral_b128_fixed_sc100_s0'
    assert tv.get_run_name(tv.VaeConfig(arch = 'tcn', inputs = 'raw_3s_spectral', beta = 128.0)) == 'tcn_vae_raw_3s_spectral_b128_fixed_s0'
    assert rh.loto.ENCODERS['tcn_sup'][1] == f'tcn_vae_raw_3s_spectral_b128_fixed_sc{rh.loto.SUPCON:g}'
    assert f'--supcon {rh.loto.SUPCON:g}' in rh.loto.ENCODERS['tcn_sup'][0] and 'OOD-dangerous' in rh.loto.ENCODERS['tcn_sup'][0]
    assert 'ID-safe+OOD-safe+OOD-dangerous' in ta.TRAIN_CLASSES
    window, n_windows = 40, 96
    signals = torch.randn(n_windows * 10 + window, 3)
    windows = pd.DataFrame({'controller_class': np.tile(np.array(aw.REGIMES), n_windows // 3)})
    data = ta.AeData(signals = signals, features = None, starts = torch.arange(n_windows) * 10, windows = windows,
                     train = torch.arange(64), val = torch.arange(64, n_windows), mean = np.zeros(3, np.float32),
                     std = np.ones(3, np.float32), window = window, data_version = 'test')
    cfg = tv.VaeConfig(arch = 'tcn', beta = 2.0, supcon = 5.0, batch_size = 16, max_epochs = 2, patience = 2, bn_batches = 2,
                       train_class = 'ID-safe+OOD-safe+OOD-dangerous')
    regime = tv.get_regime_codes(data, cfg)
    assert regime.tolist()[:3] == [0, 2, 1] and tv.get_regime_codes(data, replace(cfg, supcon = 0.0)) is None   # sorted class names
    try:
        tv.get_regime_codes(data, replace(cfg, train_class = 'ID-safe'))
        raise AssertionError('SupCon on one class should raise')
    except ValueError:
        pass
    with tempfile.TemporaryDirectory() as tmp:
        history = tv.train(TCNVAE(3, window), data, cfg, Path(tmp), torch.Generator().manual_seed(0))
    h = history[-1]
    assert len(history) == 2 and h['train_supcon'] > 0 and h['val_supcon'] > 0 and np.isfinite(list(h.values())).all()
    assert abs(h['val_objective'] - (h['val_nll'] + cfg.beta * h['val_kl'])) < 1e-6 * abs(h['val_objective'])   # early stopping: ELBO only
    with tempfile.TemporaryDirectory() as tmp:                               # without the term: logged as 0, as before
        plain = tv.train(TCNVAE(3, window), data, replace(cfg, supcon = 0.0), Path(tmp), torch.Generator().manual_seed(0))
    assert plain[-1]['train_supcon'] == 0 and plain[-1]['val_supcon'] == 0

    # --- Gaussian regimes: distances at known answers, and the probabilities of equal-prior LDA
    x, y = get_blobs(rng, 400, 6)
    g = fit_gaussian_regimes(x, y, aw.REGIMES)
    d = g.get_distances(np.stack([4 * np.eye(3, 6)[0], np.zeros(6)]))
    assert d.shape == (2, 3) and d[0, 0] < 0.5 and abs(d[1, 0] - 16 / 0.25) < 12, d       # |4 e_0|^2 / 0.5^2
    from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
    lda = LinearDiscriminantAnalysis(solver = 'lsqr', priors = [1 / 3] * 3).fit(x, y)
    probe = x[::7] + rng.standard_normal(x[::7].shape)
    want = pd.DataFrame(lda.predict_proba(probe), columns = lda.classes_)[list(aw.REGIMES)].to_numpy()
    np.testing.assert_allclose(g.predict_proba(probe), want, atol = 2e-2)
    try:
        fit_gaussian_regimes(x[y != aw.DANGEROUS], y[y != aw.DANGEROUS], aw.REGIMES)
        raise AssertionError('a missing regime should raise')
    except ValueError:
        pass

    # --- SNGP head: spectral norms bounded, learns the blobs, and flattens away from them where the tree often does not
    head = SNGPHead(6, seed = 0, **rh.SNGP).train()
    for _ in range(30):                                                       # one power iteration per training forward
        head(torch.randn(8, 6))
    for layer in (head.input, *head.blocks):
        assert torch.linalg.matrix_norm(layer.weight, 2) < 1.05
    try:
        head.predict_proba(torch.randn(2, 6))
        raise AssertionError('predicting before fit_covariance should raise')
    except RuntimeError:
        pass
    x, y = get_blobs(rng, 3000, 6)                                             # enough windows for the weights' prior to matter little
    subject = np.tile(np.array([f'P{i}' for i in range(6)]), len(y) // 6)
    predict, epochs = rh.fit_sngp(x, y, subject, seed = 0)
    fresh, fresh_y = get_blobs(rng, 200, 6)
    near = predict(fresh)
    assert near.shape == (600, 3) and np.allclose(near.sum(axis = 1), 1, atol = 1e-5) and 1 <= epochs <= rh.HEAD_EPOCHS
    assert (np.array(aw.REGIMES)[near.argmax(axis = 1)] == fresh_y).mean() > 0.97
    far = predict(60 * rng.standard_normal((300, 6)))                         # nowhere near any training window
    assert near.max(axis = 1).mean() > 0.9 and far.max(axis = 1).mean() < 0.45, (near.max(axis = 1).mean(), far.max(axis = 1).mean())
    tree_far = rh.fit_tree(x, y, seed = 0)(60 * rng.standard_normal((2000, 6)))   # the tree: one regime at over 0.9 for many of them
    assert (tree_far.max(axis = 1) > 0.9).mean() > 0.25 and (far.max(axis = 1) > 0.9).mean() == 0
    np.testing.assert_allclose(rh.get_class_weights(np.array([0, 0, 0, 1]), 3), [4 / 9, 4 / 3, 0])

    # --- fit_arms: every arm's smoothed probabilities for the scored windows, and the fallback's novelty
    def get_split(n: int, first_rec: int):
        latent, labels = get_blobs(rng, n, 6)
        extra = rng.standard_normal((len(latent), 4))
        rows = pd.DataFrame({'rec': first_rec + np.repeat(np.arange(3), n), 'end': np.tile(199 + 10 * np.arange(n), 3)})
        return {'Z': latent, 'S': np.hstack([latent, extra])}, labels, rows
    fit_x, fit_y, _ = get_split(300, 0)
    parts = {s: get_split(60, r) for s, r in (('val', 10), ('test', 20))}
    features = {name: {'train': fit_x[name], **{s: parts[s][0][name] for s in parts}} for name in ('Z', 'S')}
    features['Z']['test'][:60] += 50.0                                         # one recording far from every regime
    subject = np.tile(np.array([f'P{i}' for i in range(6)]), len(fit_y) // 6)
    out = rh.fit_arms(('S-tree', 'S-sngp', 'Z-gauss'), features, 'Z', fit_y, subject, {s: parts[s][2] for s in parts}, seed = 0, smoke = True)
    truth = np.concatenate([parts[s][1] for s in parts])
    for arm in ('S-tree', 'S-sngp', 'Z-gauss'):
        p = out[f'proba_{arm}']
        assert p.shape == (360, 3) and p.dtype == np.float32
        usual = np.r_[np.ones(180, bool), np.zeros(60, bool), np.ones(120, bool)]            # not the displaced recording
        if arm != 'Z-gauss':                                                   # S's latent columns were not displaced
            usual[:] = True
        assert (np.array(aw.REGIMES)[p.argmax(axis = 1)] == truth)[usual].mean() > 0.95, arm
    assert out['distances'].shape == (360, 3) and out['novelty'].shape == (360,) and out['epochs_S-sngp'] == rh.SMOKE_EPOCHS
    assert out['novelty'][180:240].min() > 10 * np.quantile(out['novelty'][:180], 0.99)
    try:
        rh.fit_arms(('S-gauss',), features, 'Z', fit_y, subject, {s: parts[s][2] for s in parts}, seed = 0, smoke = True)
        raise AssertionError('a Gaussian head off the stage\'s latent should raise')
    except ValueError:
        pass

    # --- scoring: the fallback switches off windows far from both safe regimes; the plain arm is untouched
    n = 200
    people = np.repeat(np.array([f'P{i}' for i in range(4)]), 4 * n)
    task = np.tile(np.repeat(np.array(['walk', 'lift', 'lunge', 'new']), n), 4)
    regime = pd.Series(task).map({'walk': aw.ID, 'lift': aw.SAFE, 'lunge': aw.DANGEROUS, 'new': aw.DANGEROUS}).to_numpy()
    u = pd.Series(task).map({'walk': 0.05, 'lift': 0.5, 'lunge': 0.95, 'new': 0.05}).to_numpy() + 0.01 * rng.random(len(task))
    novelty = np.where(task == 'new', 100.0, rng.random(len(task)))             # the unseen dangerous task looks like walking to the head
    scored = pd.DataFrame({'subject': people, 'task': task, 'controller_class': regime})
    w = rh.get_arm_windows('X-tree', 'task_new', 0, ['new'], u, novelty, scored)
    assert set(w['arm']) == {'X-tree', 'X-tree+F'} and set(w['task']) == {'new'} and len(w) == 2 * 4 * n and set(w['kind']) == {'task'}
    plain, forced = w[w['arm'] == 'X-tree'], w[w['arm'] == 'X-tree+F']
    assert (plain['given'] == aw.ID).all() and (forced['given'] == aw.DANGEROUS).all() and (forced['u'] == 1).all()
    seen = rh.get_arm_windows('X-tree', 'none', 0, [], u, novelty, scored)      # nothing held out: every task scored
    assert len(seen) == 2 * len(u) and set(seen['kind']) == {'seen'}
    safe = seen[(seen['arm'] == 'X-tree+F') & seen['regime'].isin([aw.ID, aw.SAFE])]
    assert (safe['given'] == aw.DANGEROUS).mean() < 0.03                        # about 1 - FALLBACK_QUANTILE of safe windows
    metrics = jp.get_metrics(forced)
    assert metrics['dangerous to JME 1.0 (%)'] == 0 and metrics['dangerous switched off (%)'] == 100

    # --- the pass rule by arm name, and the pilot rule
    rows = [{'arm': a, 'kind': 'task', 'seed': s, jp.PRIMARY: v + 0.001 * s, **{m: 1.0 for m in jp.METRICS if m != jp.PRIMARY}}
            for a, v in (('B-tree', 0.75), ('SB-sngp', 0.80)) for s in range(3)]
    per_person = pd.DataFrame([{**r, 'subject': f'P{i}', jp.PRIMARY: r[jp.PRIMARY] - (0.2 if i == 0 and r['arm'] == 'SB-sngp' else 0)}
                               for r in rows for i in range(8)])
    verdict = jp.get_verdict(pd.DataFrame(rows), per_person, 'task', 'SB-sngp', 'B-tree')
    assert verdict['passes'] and verdict['people_better'] == 7 and abs(verdict['gain'] - 0.05) < 1e-9
    assert not jp.get_verdict(pd.DataFrame(rows), per_person, 'task', 'B-tree', 'SB-sngp')['passes']
    assert rh.COMPARISONS[rh.DECIDES] == ('SB-sngp', 'B-tree') and all(a.removesuffix(rh.FALLBACK) in rh.ARM_STAGE for pair in rh.COMPARISONS.values() for a in pair)
    assert rh.get_pilot_choice({0: 1.00, 10: 1.02, 100: 1.08, 1000: 1.30}) == 100
    for bad in ({10: 1.0}, {0: 1.0, 10: 2.0}):
        try:
            rh.get_pilot_choice(bad)
            raise AssertionError('the pilot rule should refuse this')
        except (KeyError, ValueError):
            pass
    check_files()
    print('ok')


def write_run(run: Path, table: pd.DataFrame, z: np.ndarray, rng: np.random.Generator) -> None:
    """A fake encoder run: the three exports ``train_vae.export_latents`` and ``encode_split`` write, latent ``z`` per row
    of ``table``."""
    run.mkdir(parents = True)
    split = table['split'].to_numpy()
    logvar = np.full_like(z, -1.0)
    def save(name: str, rows: np.ndarray, is_train: np.ndarray) -> None:
        np.savez(run / name, rows = rows, rec = table['rec'].to_numpy()[rows], end = table['end'].to_numpy()[rows],
                 is_train = is_train, z = z[rows], logvar = logvar[rows])
    test, train, val = (np.flatnonzero(split == s) for s in ('test', 'train', 'val'))
    sample = np.sort(rng.choice(train, 200, replace = False))                  # the exported training sample
    save('latents.npz', np.r_[test, sample], np.r_[np.zeros(len(test), bool), np.ones(len(sample), bool)])
    save('latents_val.npz', val, np.zeros(len(val), bool))
    save('latents_train.npz', train, np.zeros(len(train), bool))


def check_files() -> None:
    """E47's fit, both E48 stages, the summary and the pilot table on a small fake sweep folder (8 people, the real 26
    tasks and E45 labels, latents drawn around one centre per regime with a task offset)."""
    import relabel_data as rd
    rng = np.random.default_rng(1)
    regimes = rd.load_regimes(jp.JME)
    tasks = sorted(regimes)
    people = {f'P{i}': s for i, s in enumerate(['train'] * 4 + ['val'] * 2 + ['test'] * 2)}
    n = 12                                                                    # windows per recording
    frame = pd.DataFrame([{'subject': person, 'split': split, 'task': task} for person, split in people.items() for task in tasks])
    frame['rec'] = np.arange(len(frame))
    table = frame.loc[frame.index.repeat(n)].reset_index(drop = True)
    table['end'] = np.tile(599 + 10 * np.arange(n), len(frame))
    table['start'] = table['rec'] * 10_000 + table['end'] - 599
    table['in_task'], table['controller_class'] = True, table['task'].map(regimes)
    table['family'] = table['task'].map({t: f'family {i % 5}' for i, t in enumerate(tasks)})
    for name in aw.RHYTHM:
        table[name] = rng.random(len(table))
    tables = {'raw_3s': table, 'raw_3s_spectral': table}
    centre = {r: 3 * np.eye(3, 32)[i] for i, r in enumerate(aw.REGIMES)}
    offset = {t: 0.3 * rng.standard_normal(32) for t in tasks}
    z = (np.stack([centre[r] + offset[t] for r, t in zip(table['controller_class'], table['task'])])
         + 0.3 * rng.standard_normal((len(table), 32))).astype(np.float32)
    folds = rh.loto.get_folds(table)
    assert len(folds) == 1 + 26 + 5
    dangerous = next(t for t in tasks if regimes[t] == aw.DANGEROUS)
    used = {'none': [], f'task_{dangerous}': [dangerous]}
    saved = rh.loto.OUT_ROOT, jp.OUT_ROOT, jp.RESULTS, rh.PILOT_ROOT
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        rh.loto.OUT_ROOT, jp.OUT_ROOT, jp.RESULTS, rh.PILOT_ROOT = tmp / 'runs', tmp / 'probe', tmp / 'results', tmp / 'runs' / 'pilot_e48' / 'vae'
        try:
            (tmp / 'meta.json').write_text('{"data_version": "test"}')
            jp.OUT_ROOT.mkdir()
            np.savez(jp.OUT_ROOT / 'embedding_s0.npz', rec = table['rec'].to_numpy(), end = table['end'].to_numpy(),
                     emb = rng.standard_normal((len(table), 160)).astype(np.float32))
            id_tasks = rh.loto.get_id_tasks(table)
            for fold, held in used.items():
                for arch in ('tcn', 'tcn_sup', 'lstm'):
                    run = rh.loto.get_run(fold, arch, 0, held, id_tasks)
                    if not run.exists():                                       # the LSTM-VAE of a fold without an ID task is 'none''s
                        write_run(run, table, z + (0.5 if arch == 'tcn_sup' else 0), rng)
                assert rh.loto.get_run(fold, 'tcn_sup', 0, held, id_tasks).parent.parent.name == fold
                jp.run_fit('e47', fold, 0, held, tables, smoke = False)        # E47's probe file (arms A, B, E)
                rh.run_fit('heads', fold, 0, held, tables, smoke = False)
            fits = rh.get_fits()
            assert len(fits) == 2 and fits['heads'].notna().all() and fits['shaped'].isna().all()
            first = rh.summarize(tables, tmp)                                  # the heads stage alone can be scored
            assert set(first) == {'head', 'fallback on the tree'} and set(first['head']) == {'task'}   # no family fold here
            for fold, held in used.items():
                rh.run_fit('shaped', fold, 0, held, tables, smoke = False)
            d = np.load(rh.get_fit_path('shaped', f'task_{dangerous}', 0))
            n_scored = int((table['split'] != 'train').sum())
            assert d['held_out'].tolist() == [dangerous] and d['supcon'] == rh.loto.SUPCON and d['novelty'].shape == (n_scored,)
            assert {f'proba_{a}' for a in rh.STAGES['shaped'][1]} <= set(d.files) and d['proba_SB-sngp'].shape == (n_scored, 3)
            verdict = rh.summarize(tables, tmp)
            assert set(verdict) == set(rh.COMPARISONS)
            summary = pd.read_csv(jp.RESULTS / 'e48_summary.csv')
            arms = set(rh.ARM_STAGE) | {a + rh.FALLBACK for a in rh.ARM_STAGE}
            assert set(summary['arm']) == arms and set(summary['kind']) == {'seen', 'task'}
            seen = summary[summary['kind'] == 'seen'].set_index('arm')
            assert (seen.loc[list(rh.ARM_STAGE), jp.PRIMARY] > 0.95).all(), seen[jp.PRIMARY]   # well-separated regimes: every arm reads them
            per_task = pd.read_csv(jp.RESULTS / 'e48_per_task.csv')
            assert set(per_task.loc[per_task['kind'] == 'task', 'task']) == {dangerous}
            meta = json.loads((jp.RESULTS / 'e48_meta.json').read_text())
            assert meta['decides'] == 'replacement' and meta['supcon_weight'] == [rh.loto.SUPCON] and meta['fits_per_arm']['B-tree'] == 2
            # the pilot table: weight 0 from the pilot folder, the others from the 'none' fold's runs at each weight
            stem = rh.loto.ENCODERS['tcn'][1]
            for weight, mse, run in ((0, 1.00, rh.PILOT_ROOT / f'{stem}_s0'), (10, 1.05, rh.loto.OUT_ROOT / 'none' / 'vae' / f'{stem}_sc10_s0'),
                                     (1000, 1.5, rh.loto.OUT_ROOT / 'none' / 'vae' / f'{stem}_sc1000_s0')):
                run.mkdir(parents = True, exist_ok = True)
                (run / 'summary.json').write_text(json.dumps({'val_mse': mse, 'val_nll': 1.0, 'val_kl': 1.0, 'val_supcon': 1.0, 'best_epoch': 3, 'minutes': 1.0}))
            runs = rh.get_pilot_runs()
            assert runs['weight'].tolist() == [0, 10, 1000] and rh.get_pilot_choice(dict(zip(runs['weight'], runs['mse']))) == 10
        finally:
            rh.loto.OUT_ROOT, jp.OUT_ROOT, jp.RESULTS, rh.PILOT_ROOT = saved


if __name__ == '__main__':
    check()
