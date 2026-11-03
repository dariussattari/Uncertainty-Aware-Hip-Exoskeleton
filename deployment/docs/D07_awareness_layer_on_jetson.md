# D07: The trained awareness layer on the Jetson, end to end (TCN-VAE as a TensorRT engine)

| Field | Value |
|---|---|
| ID | D07 |
| Date | 2026-10-29 |
| Dataset | Nature 2024: 1,024 in-task windows of the 4 validation participants (all 26 tasks; test participants untouched) |
| Status | Complete |
| Sources | D05 (TCN-VAE 5× faster as an engine, LSTM-VAE 4× slower; stand-in weights); E42 (the no-LOF bundles); D04 (fp16 autocast slows the LSTM-VAE) |
| Code / notebooks | `deployment/encoder_model.py`, `encoder_engine.py`, `awareness_runtime.py`, `export_awareness_check.py`, `check_awareness_real.py`, `send_awareness.sh`; results `deployment/artifacts/awareness_check_encoder.json`, `<TCN-VAE run>/encoder.json` on the Jetson |

## Hypothesis

From D05, written before this was measured: the trained TCN-VAE encoders (three seeds) convert to TensorRT engines that
are the trained models, and the whole awareness layer on the Jetson (LSTM-VAE in PyTorch, TCN-VAE engine, the E42
bundle) reproduces, window by window, what the same models give in fp32 on the Mac. Thresholds, fixed before the first
real-data run: every latent within 1e-2 of the Mac's fp32 PyTorch, and at least 99% of per-window regimes the same.
The layer takes about 6–7 ms per window (D05's estimate without LOF).

## Method

- **Encoders as the device sees them** (`encoder_model.py`): a run's `best.pt` with its training standardization
  folded in. Raw Nature units in (16 signals × 600 samples; the TCN-VAE also takes the 7 rhythm features held over the
  window), posterior mean and log variance out, flattened to 32 as in training. Checked on the Mac against the cluster's
  exported validation latents: relative RMS 0.01% (LSTM-VAE, fp32 on both sides), 0.56% (TCN-VAE; the cluster encoded
  under bf16), as E39 found.
- **TCN-VAE engine** (`encoder_engine.py`, on the Jetson): ONNX opset 17, static batch 1 → `trtexec` → fp32 engine,
  checked against PyTorch on the GPU on 64 windows drawn from the training standardization (tolerance 1e-3).
- **Runtime** (`awareness_runtime.py`): one class per seed and stream: LSTM-VAE (PyTorch, GPU), TCN-VAE engine,
  novelty scores, trees, 0.5 s causal median, *u*, regime. The encoder runs are read from the bundle's own metadata.
- **Real-data check** (`export_awareness_check.py` on the Mac, `check_awareness_real.py` on the Jetson): the 1,024
  windows through `AwarenessRuntime.encode` per seed, against (a) the same windows through the same code in fp32 PyTorch
  on the Mac, and (b) the cluster-export latents notebook 14 scored. Then `step` timed batch 1 as the device runs it
  (500 calls after 50 warm-up, CUDA synchronized), and its parts.
- One command runs all of it: `deployment/send_awareness.sh`.

## Result

**TF32 had to go.** The first fp32 engine missed the 1e-3 tolerance (1.1e-3). Both TensorRT and PyTorch use TF32 for
convolutions on the Orin by default, each rounding differently:

| PyTorch reference | Engine | Max abs, engine vs PyTorch | Engine latency |
|---|---|---|---|
| TF32 on | default (TF32) | 1.1e-3 | 2.43 ms |
| TF32 off | default (TF32) | 5.4e-4 | |
| TF32 on | `--noTF32` | 8.8e-4 | |
| TF32 off | `--noTF32` | **1.9e-6** | **2.25 ms** |

So the engines are built with `--noTF32` and the runtime turns TF32 off in PyTorch (`encoder_engine.set_fp32`): true
fp32 on both sides, no slower. (The novelty scores were also fitted on fp32 latents.)

**Engines** (seeds 0 / 1 / 2, TensorRT 10.3): max abs vs PyTorch 1.9e-6 / 2.4e-6 / 1.9e-6.

**Real windows**, device against the Mac's fp32 PyTorch:

| Seed | LSTM-VAE latent, max abs | TCN-VAE latent, max abs | Probabilities, max abs | Regime agreement | vs the cluster export |
|---|---|---|---|---|---|
| 0 | 9.1e-6 | 1.4e-6 | 6e-17 | **100%** | 99.90% |
| 1 | 1.1e-3 | 1.1e-6 | 7e-18 | **100%** | 99.71% |
| 2 | 2.0e-4 | 1.2e-6 | 7.9e-5 | **100%** | 99.71% |

- The device is the fp32 model. The 0.1–0.3% of windows that differ from the cluster export are the bf16 cluster
  encoding, not the device: the Mac's fp32 differs from the export on exactly the same windows.
- The LSTM-VAE's residual (up to 1.1e-3, seed 1) is cuDNN's LSTM against the CPU's; it changes no decision.

**Latency per window** (median, p99 in brackets, ms):

| | Seed 0 | Seed 1 | Seed 2 |
|---|---|---|---|
| **Whole step** | **12.7** (13.6) | **17.6** (19.1) | **14.9** (17.0) |
| LSTM-VAE encoder, PyTorch | 4.0 | 4.0 | 4.0 |
| TCN-VAE encoder, engine | 1.95 | 1.97 | 1.97 |
| Novelty scores | 0.19 | 0.18 | 0.19 |
| Regime classifier (183 / 900 / 426 trees) | 0.90 | 2.14 | 1.37 |

- The step costs about twice its timed parts. A profile of seed 0 (300 steps) puts the rest in many small items:
  waiting at three `.cpu()` copies, two small host-to-GPU copies (about 0.5 ms each, pageable memory), Python call
  overhead around the engine and the tree walk. Nothing dominates.
- The TCN-VAE engine timed 2.8–3.4 ms in `encoder_engine.py`'s own run against 1.95 ms here; the GPU clock was the
  likely difference. Either way it is 3–5× faster than PyTorch (10.3 ms).

**Other conversions:**

- fp16 is not used anywhere in the awareness layer: fp16 autocast slows the LSTM-VAE (5.9 against 3.4 ms, D04) and the
  fp16 TCN-VAE engine is no faster (D05).
- **The retrained JME deploys with the existing command.** `export_check_windows.py` now reads the channels from
  `best.pt` and accepts `finetune_moment.py`'s `nature_data_version`. A copy of B1 s2 with a fine-tune-style config went
  through `deployment/send_moment.sh` end to end (engine built and checked, the run's R² reproduced on real windows), then
  was deleted on both machines.
- **The lab's TCN engine (`current_best_tcn_new.trt`) cannot be rebuilt yet:** neither the Jetson nor the Mac has its
  weights or ONNX, and there is no lab Google Drive copy (an earlier note was wrong). The lab's training code (`Harvard-Slade-Lab/HipExoTraining`) saves checkpoints under `/n/holylabs/LABS/pslade_lab/Everyone/ppalanivelurajmohan/results/model/` on the cluster; with one, `export_onnx.py` and
  `trtexec` on the Jetson rebuild it.

## Conclusion

- The awareness layer runs on the Jetson as the trained models: 100% of per-window regimes match fp32 PyTorch on real
  validation windows for all three seeds, with the TCN-VAE as a true-fp32 TensorRT engine.
- **Hypothesis on time does not hold:** 12.7–17.6 ms per window, not 6–7. It still fits the 50 ms awareness cadence
  with room to spare, so the two-loop design (D04) stands. Seed 0 is the cheapest (fewest trees).
- Build fp32 engines with `--noTF32` on this device: exact, and no slower.

## Next steps

- When the retrained JME finishes: `deployment/send_moment.sh ml/nature/estimator/runs/<run>` builds and checks its
  engine on the Jetson.
- Choose the deployed seed (seed 0 is fastest; the seeds are within noise on test, E42).
- The two-loop runtime (plan step 11): JME every 10 ms tick, `AwarenessRuntime.step` every 50 ms in its own thread.
- **Done since (D04 update, same day):** `encode` now uses pinned buffers and one wait for both encoders (identical
  outputs; the real-data check above passes unchanged), and both loops were run together: see D04's update. The step
  times in this file were at the GPU's dynamic clock, which explains part of their spread.
- The live input pipeline (plan step 12) feeds `step`: 16 signals × 600 samples and the 7 rhythm features from the CAN
  stream.
