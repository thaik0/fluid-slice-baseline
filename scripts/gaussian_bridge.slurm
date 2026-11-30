#!/bin/bash
#SBATCH --constraint=gpu
#SBATCH --qos=shared
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=1
#SBATCH --time=00:10:00
#SBATCH --job-name=slice-bridge
#SBATCH --output=slice-bridge-%j.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
if [[ "${BRIDGE_DRY_RUN:-0}" == 1 ]]; then
  echo 'arms=standard,zero-head,bridge-zero-head seeds=42,43,44 updates_each=1000 matched_draws=32 heun_steps=32 nfe=64 refit_prior=false reserved_test=false gpus=1 max_minutes=10 max_gpu_hours=0.1666666667 retries=none'
  exit 0
fi
: "${GPU_ACCOUNT:?Set explicit GPU_ACCOUNT}"
: "${COARSE_DATA:?Set original coarse data}"
: "${PRECONDITIONED_DATA:?Set frozen preconditioned codec}"
: "${FROZEN_PLAN:?Set previously frozen pipeline plan}"
[[ "${SLURM_JOB_ACCOUNT:?}" == "$GPU_ACCOUNT" ]] || exit 2
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 CUBLAS_WORKSPACE_CONFIG=:4096:8
module load "${PYTORCH_MODULE:-pytorch/2.6.0}"
PYTHON_BIN="${PYTHON_BIN:-$PWD/.venv/bin/python3}"
OUT="$PWD/runs/gaussian-bridge-${SLURM_JOB_ID}"
[[ ! -e "$OUT" ]] || exit 2
"$PYTHON_BIN" - <<'PYCHECK'
import os,json
from pathlib import Path
from preconditioned_coarse import load
m,_=load(os.environ['COARSE_DATA'],os.environ['PRECONDITIONED_DATA'])
f=json.loads(Path(os.environ['FROZEN_PLAN']).read_text())
assert m['manifest']['shape']==[96,96]
assert m['codec_sha256']==f['prepared_codec_sha256']
assert m['source_manifest_sha256']==f['coarse_manifest_sha256']
PYCHECK
mkdir -p "$OUT/provenance"
export MPLCONFIGDIR="$OUT/provenance/matplotlib"
git rev-parse HEAD > "$OUT/provenance/source-commit.txt"
scontrol show job "$SLURM_JOB_ID" -o > "$OUT/provenance/slurm-job.txt"
BRIDGE_OUT="$OUT" "$PYTHON_BIN" - <<'PY'
import json,os
from pathlib import Path
(Path(os.environ['BRIDGE_OUT'])/'provenance/budget.json').write_text(json.dumps(dict(job_id=os.environ['SLURM_JOB_ID'],gpus=1,max_wall_seconds=600,max_gpu_hours=1/6,retries='none',prior_fit='unchanged',updates_per_arm_seed=1000),indent=2))
PY
srun "$PYTHON_BIN" gaussian_bridge_screen.py --data "$COARSE_DATA" --prepared "$PRECONDITIONED_DATA" --out "$OUT/reports" --device cuda
