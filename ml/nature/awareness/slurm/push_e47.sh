#!/bin/bash
# Stage E47 on the cluster: the awareness code and arrays (push.sh), E45's labels, the relabelled copy of the arrays
# (built there by relabel_data.py from the arrays already on the cluster), and the two task lists. Run on the LAPTOP.
set -euo pipefail
HOST="${HIPEXO_HOST:-login.rc.fas.harvard.edu}"
REMOTE="${HIPEXO_REMOTE:-Uncertainty-Aware-Hip-Exoskeleton}"
JME=nature_bilateral_aug
cd "$(dirname "$0")/../../../.."
LOCAL="data/processed_nature/ae_e45_$JME"
bash ml/nature/awareness/slurm/push.sh
.venv/bin/python ml/nature/awareness/relabel_data.py --jme "$JME" > /dev/null
.venv/bin/python ml/nature/awareness/loto.py tasks --data-dir "$LOCAL" > ml/nature/awareness/slurm/e47_train_tasks.txt
.venv/bin/python ml/nature/awareness/jme_probe.py tasks --setup e47 --data-dir "$LOCAL" > ml/nature/awareness/slurm/e47_fit_tasks.txt
rsync -az --relative ml/nature/awareness/slurm/e47_train_tasks.txt ml/nature/awareness/slurm/e47_fit_tasks.txt \
  notebooks/nature/model_exploration/onboard/_loto_views.py ml/nature/estimator/results/e45_jme_regime_labels.csv "$HOST:~/$REMOTE/"
ssh "$HOST" "source ~/$REMOTE/ml/nature/awareness/slurm/env.sh > /dev/null && python ml/nature/awareness/relabel_data.py --jme $JME --data-dir \$HIPEXO_NATURE_AE_DATA | tail -1"
here=$(.venv/bin/python -c "import json; print(json.load(open('$LOCAL/meta.json'))['data_version'])")
there=$(ssh "$HOST" "python3 -c \"import json; print(json.load(open('\$HOME/hipexo_data/nature_ae_e45_$JME/meta.json'))['data_version'])\"" | tail -1)
[[ "$here" == "$there" ]] || { echo "relabelled arrays differ: laptop $here, cluster $there" >&2; exit 1; }
echo "pushed E47 (data version $here; $(wc -l < ml/nature/awareness/slurm/e47_train_tasks.txt | tr -d ' ') encoder runs, $(wc -l < ml/nature/awareness/slurm/e47_fit_tasks.txt | tr -d ' ') fits)"
