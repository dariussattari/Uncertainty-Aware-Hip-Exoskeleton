#!/bin/bash
# Where the E46 probe's inputs sit on the cluster (push_jme_probe.sh puts them there). Sourced after env.sh.
export HIPEXO_JME_NATURE="${HIPEXO_JME_NATURE:-$HOME/hipexo_data/jme22_nature}"
export HIPEXO_PROBE_TCN="${HIPEXO_PROBE_TCN:-$HOME/hipexo_data/jme_probe/tcn}"       # E42's TCN-VAE runs (latents*.npz)
export HIPEXO_PROBE_LSTM="${HIPEXO_PROBE_LSTM:-$HOME/hipexo_data/jme_probe/lstm}"    # E42's LSTM-VAE runs
