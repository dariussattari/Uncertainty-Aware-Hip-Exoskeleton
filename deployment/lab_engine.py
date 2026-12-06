"""On the Jetson: build the Lab Model's TensorRT engine for this TensorRT (the lab's own engine is for 10.7) and check
it against the PyTorch weights. PyTorch on the GPU takes ~8.8 ms per call, too close to the 10 ms tick.

    ~/venvs/hipexo/bin/python deployment/lab_engine.py      # -> deployment/artifacts/lab_model/lab.engine

Same export as ``moment_engine.py`` and its trtexec build plus ``--noTF32`` (``window`` (2, 14, 186) in, ``moment`` (2, 1) out, fp32, static shape),
so ``moment_engine.EngineRunner`` runs it. Fails unless the engine matches PyTorch on random scaled windows.
"""
import json
import subprocess
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import live_lab_model as lm  # noqa: E402
import moment_engine as me  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
CONFIG = REPO / 'deployment' / 'live_config.json'
TOLERANCE = 1e-3                                          # model output units (N m/kg); fp32 kernels differ ~1e-5


def main() -> None:
    entry = next(e for e in json.loads(CONFIG.read_text())['jmes'] if e.get('kind') == 'lab')
    model = lm.load_lab_model(REPO / entry['code'], REPO / entry['weights'], 'cpu')
    out = REPO / entry['weights']
    onnx_path, engine_path = out.with_name('lab.onnx'), out.with_name('lab.engine')
    me.export_onnx(model, lm.LAB_SEQ, lm.N_FEATURES, onnx_path)
    result = subprocess.run([me.TRTEXEC, f'--onnx={onnx_path}', f'--saveEngine={engine_path}', '--skipInference',
                             '--noTF32'], capture_output = True, text = True)   # TF32 alone gave 1.7e-3
    if result.returncode != 0:
        raise RuntimeError(f'trtexec failed ({result.returncode}):\n{result.stdout[-3000:]}\n{result.stderr[-3000:]}')
    runner = me.EngineRunner(engine_path)
    gen = torch.Generator().manual_seed(0)
    worst = 0.0
    with torch.inference_mode():
        for _ in range(32):
            x = torch.randn(me.BATCH, lm.N_FEATURES, lm.LAB_SEQ, generator = gen)          # scaled inputs ~ N(0, 1)
            worst = max(worst, float((runner(x.cuda()).cpu() - model(x)).abs().max()))
    if not worst <= TOLERANCE:
        raise AssertionError(f'lab.engine differs from PyTorch by {worst:.2e} > {TOLERANCE}')
    median, p99 = me.get_latency_ms(runner, torch.zeros(me.BATCH, lm.N_FEATURES, lm.LAB_SEQ, device = 'cuda'))
    print(f'{engine_path.relative_to(REPO)}: max |engine - PyTorch| {worst:.1e} on 32 windows; {median:.2f} ms median, '
          f'{p99:.2f} ms p99')


if __name__ == '__main__':
    main()
