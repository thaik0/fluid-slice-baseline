#!/bin/bash
#SBATCH --constraint=gpu
#SBATCH --qos=shared
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=1
#SBATCH --time=00:10:00
#SBATCH --job-name=slice-precond
#SBATCH --output=slice-precond-%j.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
if [[ "${PRECONDITIONED_DRY_RUN:-0}" == 1 ]]; then
  echo 'training_seeds=42,43,44 updates_each=5000 evaluations=1000,3000,5000 samples_each=32 gpus=1 max_job_minutes=10 max_job_gpu_hours=0.1666666667'
  exit 0
fi
: "${GPU_ACCOUNT:?Set GPU_ACCOUNT and pass same --account}"
: "${COARSE_DATA:?Set COARSE_DATA}"
: "${PRECONDITIONED_DATA:?Set PRECONDITIONED_DATA}"
if [[ "${SLURM_JOB_ACCOUNT:?}" != "$GPU_ACCOUNT" ]]; then echo 'Account mismatch' >&2;exit 2;fi
export CUBLAS_WORKSPACE_CONFIG=:4096:8
module load "${PYTORCH_MODULE:-pytorch/2.6.0}"
PYTHON_BIN="${PYTHON_BIN:-$PWD/.venv/bin/python3}"
OUT="${PRECONDITIONED_ROOT:-$PWD/runs/preconditioned-coarse-${SLURM_JOB_ID}}"
if [[ -e "$OUT" ]]; then echo 'Choose fresh output root' >&2;exit 2;fi
"$PYTHON_BIN" - <<'PY'
import os
from preconditioned_coarse import load
m,c=load(os.environ['COARSE_DATA'],os.environ['PRECONDITIONED_DATA'])
assert m['manifest']['shape']==[96,96]
PY
mkdir -p "$OUT"
export MPLCONFIGDIR="${MPLCONFIGDIR:-$OUT/matplotlib}"
"$PYTHON_BIN" -m pip freeze > "$OUT/environment.txt"
git rev-parse HEAD > "$OUT/source-commit.txt"
scontrol show job "$SLURM_JOB_ID" -o > "$OUT/slurm-job.txt"
PRECONDITIONED_OUTPUT="$OUT" "$PYTHON_BIN" - <<'PY'
import json,os
from pathlib import Path
(Path(os.environ['PRECONDITIONED_OUTPUT'])/'budget.json').write_text(json.dumps(dict(account=os.environ['GPU_ACCOUNT'],job_id=os.environ['SLURM_JOB_ID'],gpus=1,max_wall_minutes=10,max_gpu_hours=10/60,estimated_max_standard_shared_gpu_node_hours=10/60/4,scope='three seeds:5000 coarse preconditioned updates each;32 samples at1000/3000/5000 updates;no retries'),indent=2))
PY
for seed in 42 43 44; do
  srun "$PYTHON_BIN" preconditioned_coarse.py train --data "$COARSE_DATA" --prepared "$PRECONDITIONED_DATA" --out "$OUT/seed-$seed/train" --device cuda --seed "$seed" --updates 5000
  for step in 1000 3000 5000; do
    srun "$PYTHON_BIN" preconditioned_coarse.py evaluate --data "$COARSE_DATA" --prepared "$PRECONDITIONED_DATA" --checkpoint "$OUT/seed-$seed/train/checkpoint-$step.pt" --out "$OUT/seed-$seed/eval-$step" --device cuda --samples 32 --steps 64
  done
done
