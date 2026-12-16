"""A copy of the awareness arrays whose regimes are E45's, for one JME (the raw arrays are not touched).

    python ml/nature/awareness/relabel_data.py --jme nature_bilateral_aug
        data/processed_nature/ae  ->  data/processed_nature/ae_e45_nature_bilateral_aug

Every stage reads ``controller_class`` from the window tables of its ``--data-dir`` (``train_ae.load_data``,
``encode_split``, ``loto.load_tables``), so pointing them at this copy retrains the whole pipeline under the new labels
with no other change. The copy holds the window tables with ``controller_class`` replaced by the task's regime in
``e45_jme_regime_labels.csv`` (``ml/nature/estimator/jme_regime_labels.py``), links to every other file, and a
``meta.json`` with the labels and a new ``data_version`` (the base version hashed with the labels), so a run trained on
one labelling is never encoded or scored against another.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
DATA_DIR = Path(os.environ.get('HIPEXO_NATURE_AE_DATA', REPO / 'data' / 'processed_nature' / 'ae'))
LABELS = Path(os.environ.get('HIPEXO_E45_LABELS', REPO / 'ml' / 'nature' / 'estimator' / 'results' / 'e45_jme_regime_labels.csv'))
ID = 'ID-safe'


def load_regimes(jme: str, labels: Path = LABELS) -> dict[str, str]:
    """Task -> regime for one JME, from E45's label table."""
    table = pd.read_csv(labels).set_index('task')
    if jme not in table.columns:
        raise KeyError(f'{labels.name} has no column {jme!r}; it has {list(table.columns)}')
    return table[jme].to_dict()


def get_relabelled(table: pd.DataFrame, regimes: dict[str, str]) -> pd.DataFrame:
    """A window table with ``controller_class`` replaced by each task's regime."""
    tasks = table['task'].astype(str)
    missing = sorted(set(tasks) - set(regimes))
    if missing:
        raise KeyError(f'no regime for {missing}')
    return table.assign(controller_class = tasks.map(regimes).astype('category'))


def get_version(base: str, regimes: dict[str, str]) -> str:
    """The copy's data version: the base arrays' version and the labels, hashed."""
    return hashlib.sha256(f'{base}|{json.dumps(regimes, sort_keys = True)}'.encode()).hexdigest()[:16]


def build(data_dir: Path, out: Path, jme: str, labels: Path) -> dict:
    """Write the relabelled copy; returns its meta."""
    regimes = load_regimes(jme, labels)
    meta = json.loads((data_dir / 'meta.json').read_text())
    tables = sorted({i['table'] for i in meta['inputs'].values()})
    out.mkdir(parents = True, exist_ok = True)
    for name in tables:
        tmp = out / f'{name}.tmp'
        get_relabelled(pd.read_parquet(data_dir / name), regimes).to_parquet(tmp, index = False)
        os.replace(tmp, out / name)
    for path in data_dir.iterdir():
        link = out / path.name
        if path.name not in (*tables, 'meta.json') and not link.exists():
            link.symlink_to(path.resolve())
    new = {**meta, 'base_data_version': meta['data_version'], 'data_version': get_version(meta['data_version'], regimes),
           'labels': {'experiment': 'E45', 'jme': jme, 'file': labels.name, 'regimes': regimes},
           'id_tasks': sorted(t for t, r in regimes.items() if r == ID)}
    (out / 'meta.json').write_text(json.dumps(new, indent = 1))
    return new


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description = __doc__, formatter_class = argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--jme', required = True, help = 'a column of the label table (a D08 run name)')
    parser.add_argument('--data-dir', type = Path, default = DATA_DIR)
    parser.add_argument('--labels', type = Path, default = LABELS)
    parser.add_argument('--out', type = Path, default = None, help = 'default: <data-dir>_e45_<jme>')
    a = parser.parse_args(argv)
    out = a.out or a.data_dir.with_name(f'{a.data_dir.name}_e45_{a.jme}')
    meta = build(a.data_dir, out, a.jme, a.labels)
    table = pd.read_parquet(out / meta['inputs']['raw_3s']['table'])
    in_task = table[table['in_task']]
    print(in_task.pivot_table(index = 'controller_class', columns = 'split', values = 'start', aggfunc = 'size', observed = True))
    print(in_task.groupby('controller_class', observed = True)['task'].nunique().rename('tasks'))
    print(f'{out}: data version {meta["data_version"]} (base {meta["base_data_version"]}), {len(meta["id_tasks"])} ID tasks')


if __name__ == '__main__':
    main()
