"""Turn a trained TCN-VAE run (the regime latent) into a TensorRT engine on the Jetson, and check it against PyTorch.

    python deployment/encoder_engine.py notebooks/nature/model_exploration/runs_train_class/id_ood_safe/vae/tcn_vae_raw_3s_spectral_b128_fixed_s0
    python deployment/encoder_engine.py <run> --fp16

Run it on the device that will run the engine (an engine loads only under the TensorRT version and GPU that built it).
Writes into the run folder:

    encoder.onnx           the encoder with its standardization folded in (encoder_model.StandardizedEncoder):
                           signals (1, 16, 600) and features (1, 7) in raw units -> mu, logvar (1, 32)
    encoder[_fp16].engine  the TensorRT engine (trtexec)
    encoder[_fp16].json    the input contract, the check and the latency

and fails unless the engine matches PyTorch on the GPU (max abs error on mu and logvar, ``TOLERANCE``) on windows drawn
from the training standardization. Both sides are true fp32: TF32 is off in PyTorch (``set_fp32``) and in the engine
(``--noTF32``). With TF32 on, each side rounds its convolutions differently (1e-3 apart on random windows); without it the
engine matches PyTorch to 2e-6 and is no slower on the Orin (2.25 against 2.43 ms; D07). The real-data check is check_awareness_real.py. The LSTM-VAE (novelty) stays in
PyTorch: as an engine it is 4x slower (D05).
"""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import tensorrt as trt
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from encoder_model import FEATURES, SIGNALS, WINDOW, StandardizedEncoder, load_encoder  # noqa: E402
from moment_engine import TRTEXEC  # noqa: E402

TOLERANCE = {'fp32': 1e-3, 'fp16': 3e-2}                     # max abs on mu / logvar; the latent's SD across windows is ~1
N_CHECK = 64
N_WARMUP, N_TIMED = 50, 500


class EngineRunner:
    """A deserialized TensorRT engine with fixed GPU I/O buffers (torch tensors), any named inputs and outputs."""

    def __init__(self, engine_path: Path) -> None:
        self.engine = trt.Runtime(trt.Logger(trt.Logger.ERROR)).deserialize_cuda_engine(engine_path.read_bytes())
        if self.engine is None:
            raise RuntimeError(f'{engine_path} did not deserialize: built by another TensorRT version or GPU? Rebuild it here.')
        self.context = self.engine.create_execution_context()
        self.buffers, self.inputs, self.outputs = {}, [], []
        for i in range(self.engine.num_io_tensors):
            name = self.engine.get_tensor_name(i)
            dtype = torch.from_numpy(np.empty(0, trt.nptype(self.engine.get_tensor_dtype(name)))).dtype
            self.buffers[name] = torch.empty(tuple(self.engine.get_tensor_shape(name)), dtype = dtype, device = 'cuda')
            self.context.set_tensor_address(name, self.buffers[name].data_ptr())
            is_input = self.engine.get_tensor_mode(name) == trt.TensorIOMode.INPUT
            (self.inputs if is_input else self.outputs).append(name)

    def enqueue(self, *args: torch.Tensor) -> tuple[torch.Tensor, ...]:
        """Inputs in engine order, on the GPU -> the output buffers, filled once the current stream gets there (no wait;
        the next call overwrites them)."""
        for name, value in zip(self.inputs, args):
            self.buffers[name].copy_(value)
        if not self.context.execute_async_v3(torch.cuda.current_stream().cuda_stream):
            raise RuntimeError('TensorRT execution failed')
        return tuple(self.buffers[name] for name in self.outputs)

    def __call__(self, *args: torch.Tensor) -> tuple[torch.Tensor, ...]:
        """Inputs in engine order, on the GPU -> copies of the outputs in engine order, finished."""
        outputs = self.enqueue(*args)
        torch.cuda.current_stream().synchronize()
        return tuple(o.clone() for o in outputs)


def time_ms(fn) -> dict[str, float]:
    """Median, p99 and max wall time of one call (ms), CUDA synchronized."""
    for _ in range(N_WARMUP):
        fn()
    torch.cuda.synchronize()
    times = []
    for _ in range(N_TIMED):
        t0 = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        times.append(1e3 * (time.perf_counter() - t0))
    return summarize(np.array(times))


def summarize(times_ms: np.ndarray) -> dict[str, float]:
    return {'median': float(np.median(times_ms)), 'p99': float(np.percentile(times_ms, 99)), 'max': float(np.max(times_ms))}


def set_fp32() -> None:
    """True fp32 in PyTorch on the GPU: no TF32 in cuDNN convolutions / LSTMs or in matmuls (both default on for Ampere)."""
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False


def export_onnx(model: StandardizedEncoder, path: Path) -> None:
    """Static shapes, batch 1 (one window per awareness step): TensorRT needs no optimization profile."""
    dummy = (torch.zeros(1, len(SIGNALS), WINDOW), torch.zeros(1, len(FEATURES)))
    torch.onnx.export(model, dummy, str(path), input_names = ['signals', 'features'], output_names = ['mu', 'logvar'],
                      opset_version = 17, dynamo = False)


def build_engine(onnx_path: Path, engine_path: Path, fp16: bool) -> None:
    cmd = [TRTEXEC, f'--onnx={onnx_path}', f'--saveEngine={engine_path}', '--skipInference', '--noTF32'] + (['--fp16'] if fp16 else [])
    result = subprocess.run(cmd, capture_output = True, text = True)
    if result.returncode != 0:
        raise RuntimeError(f'trtexec failed ({result.returncode}):\n{result.stdout[-3000:]}\n{result.stderr[-3000:]}')


def main() -> None:
    parser = argparse.ArgumentParser(description = __doc__.split('\n')[0])
    parser.add_argument('run', type = Path, help = 'TCN-VAE run folder holding best.pt')
    parser.add_argument('--fp16', action = 'store_true', help = 'build an fp16 engine (looser tolerance)')
    parser.add_argument('--seed', type = int, default = 0, help = 'seed for the check windows')
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError('no CUDA device: run this on the Jetson')
    precision = 'fp16' if args.fp16 else 'fp32'
    set_fp32()

    model, config = load_encoder(args.run)
    if config['arch'] != 'tcn':
        raise ValueError(f"{args.run} is a {config['arch']} VAE; only the TCN-VAE is deployed as an engine (D05)")
    onnx_path = args.run / 'encoder.onnx'
    stem = 'encoder_fp16' if args.fp16 else 'encoder'
    engine_path = args.run / f'{stem}.engine'
    export_onnx(model, onnx_path)
    build_engine(onnx_path, engine_path, args.fp16)

    # check: raw windows drawn per channel from the training standardization, engine against PyTorch on the GPU
    model = model.cuda()
    runner = EngineRunner(engine_path)
    gen = torch.Generator(device = 'cuda').manual_seed(args.seed)
    errors = []
    with torch.inference_mode():
        for _ in range(N_CHECK):
            signals = torch.randn(1, len(SIGNALS), WINDOW, device = 'cuda', generator = gen) * model.signal_std + model.signal_mean
            features = torch.randn(1, len(FEATURES), device = 'cuda', generator = gen) * model.feature_std + model.feature_mean
            ref, out = model(signals, features), runner(signals, features)
            if not all(torch.isfinite(o).all() for o in out):
                raise FloatingPointError('non-finite engine output')
            errors.append(max((o - r).abs().max().item() for o, r in zip(out, ref)))
        max_err = max(errors)
        torch_ms = time_ms(lambda: model(signals, features))
        engine_ms = time_ms(lambda: runner(signals, features))
    if max_err > TOLERANCE[precision]:
        raise AssertionError(f'{precision} engine differs from PyTorch by {max_err:.3g} (> {TOLERANCE[precision]})')

    spec = {'source_run': str(args.run), 'engine': engine_path.name, 'onnx': onnx_path.name, 'precision': precision,
            'tensorrt': trt.__version__, 'torch': torch.__version__,
            'inputs': {'signals': {'shape': [1, len(SIGNALS), WINDOW], 'channels': list(SIGNALS), 'rate_hz': 200,
                                   'layout': '(window, channel, time), oldest first, raw Nature units, left leg not mirrored'},
                       'features': {'shape': [1, len(FEATURES)], 'names': list(FEATURES), 'source': 'features.py, per window'},
                       'standardization': 'inside the engine (raw units in)'},
            'outputs': {'mu': '(1, 32) posterior mean, 4 filters x 8 steps flattened filter-major: the classifier reads it',
                        'logvar': '(1, 32) posterior log variance'},
            'check': {'max_abs_error': max_err, 'tolerance': TOLERANCE[precision], 'windows': N_CHECK},
            'latency_ms': {'engine': engine_ms, 'torch': torch_ms}, 'train_config': config}
    (args.run / f'{stem}.json').write_text(json.dumps(spec, indent = 2))
    print(f'{engine_path}: max |engine - torch| {max_err:.2e}; latency per window: engine {engine_ms["median"]:.2f} ms '
          f'(p99 {engine_ms["p99"]:.2f}), torch {torch_ms["median"]:.2f} ms (p99 {torch_ms["p99"]:.2f})')


if __name__ == '__main__':
    main()
