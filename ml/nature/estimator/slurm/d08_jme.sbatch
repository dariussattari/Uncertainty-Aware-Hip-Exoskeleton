#!/bin/bash
#SBATCH --job-name=d08-jme
#SBATCH --output=ml/nature/estimator/slurm/logs/d08_%A_%a.out
#SBATCH --error=ml/nature/estimator/slurm/logs/d08_%A_%a.out
#SBATCH --array=0-1                 # packed tasks; task t runs the cells of CELLS with index % N_TASKS == t, one after another
#SBATCH --time=12:00:00             # gpu_test ceiling; D06 cells took 4-13 min on a MIG slice, E41 Nature runs 22 min on an A100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1           # one single-threaded process; the GPU is the bottleneck (CLAUDE.md rule 1)
#SBATCH --gres=gpu:1
#SBATCH --mem=8G                    # Nature jme22 inputs 3.3 GB + Sci-Rob 1.0 GB read whole when fine-tuning; D06 peak 4.2 GB;
                                    # jobstats on jobs 57453012 / 57453043 (MIG 3g.20gb): 1.9 GB mid-run, CPU 37% of 1 core
# D08 (deployment/docs/D08_jme_dataset_ablation.md): the cells are the lines of d08_cells.txt. Order (CLAUDE.md rule 4):
#   sbatch --account pslade_lab --partition gpu_test --array=0 --export=ALL,CELLS=18,N_TASKS=1 ml/nature/estimator/slurm/d08_jme.sbatch
#   jobstats <jobid>; then the rest. The cells are GPU-bound (CPU 37%), so packing does not help (rule 6); for wall-clock
#   time run one cell per array task on gpu: --partition gpu --array=0-<n-1> --export=ALL,ONE_PER_TASK=1,CELLS="1 2 ...",
#   and 27-32 (fine-tunes of new Nature parents) with --dependency=afterany:<that job>.
set -euo pipefail
source "${HIPEXO_REPO:-$HOME/Uncertainty-Aware-Hip-Exoskeleton}/ml/nature/awareness/slurm/env.sh"
export HIPEXO_JME_NATURE="${HIPEXO_JME_NATURE:-$HOME/hipexo_data/jme22_nature}"
export HIPEXO_JME_SCIROB="${HIPEXO_JME_SCIROB:-$HOME/hipexo_data/jme22_scirob}"
t="${SLURM_ARRAY_TASK_ID:?run as an array}"
mapfile -t LINES < <(grep -v '^#' ml/nature/estimator/slurm/d08_cells.txt)
read -r -a LIST <<< "${CELLS:-$(seq -s ' ' 0 $(( ${#LINES[@]} - 1 )))}"
for k in "${!LIST[@]}"; do
  i="${LIST[$k]}"
  # ONE_PER_TASK=1: array task t runs the t-th cell of CELLS; otherwise cells are packed by index % N_TASKS
  if [[ "${ONE_PER_TASK:-0}" == 1 ]]; then mine=$(( k == t )); else mine=$(( i % ${N_TASKS:-2} == t )); fi
  if (( mine )); then
    # shellcheck disable=SC2086  # the cell line is a word list on purpose
    ( set -e; eval python ${LINES[$i]} ${D08_ARGS:-} ) && echo "D08 OK: cell $i" || echo "D08 FAILED: cell $i"
  fi
done
