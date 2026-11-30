#!/bin/bash
#SBATCH --constraint=gpu
#SBATCH --qos=shared
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=1
#SBATCH --time=00:05:00
#SBATCH --job-name=slice-confirm
#SBATCH --output=slice-confirm-%j.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
if [[ "${CANDIDATE_PIPELINE_DRY_RUN:-0}" == 1 ]]; then
  echo 'evaluation_only=true methods=white,preconditioned coarse_models=6 coarse_samples_each=32 refined_samples_each=8 fresh_noise=10200,11200 preconditioned_update=1000 max_job_minutes=5 gpus=1 max_gpu_hours=0.0833333333'
  exit 0
fi
: "${GPU_ACCOUNT:?Set GPU_ACCOUNT and pass same --account}"
: "${FINE_DATA:?Set FINE_DATA}"
: "${COARSE_DATA:?Set COARSE_DATA}"
: "${PIPELINE_REFINER:?Set PIPELINE_REFINER}"
: "${PRECONDITIONED_DATA:?Set PRECONDITIONED_DATA}"
: "${PRECONDITIONED_RUN:?Set PRECONDITIONED_RUN}"
: "${COARSE_CKPT_42:?Set COARSE_CKPT_42}"
: "${COARSE_CKPT_43:?Set COARSE_CKPT_43}"
: "${COARSE_CKPT_44:?Set COARSE_CKPT_44}"
if [[ "${SLURM_JOB_ACCOUNT:?}" != "$GPU_ACCOUNT" ]]; then echo 'Account mismatch' >&2;exit 2;fi
export CUBLAS_WORKSPACE_CONFIG=:4096:8
module load "${PYTORCH_MODULE:-pytorch/2.6.0}"
PYTHON_BIN="${PYTHON_BIN:-$PWD/.venv/bin/python3}"
OUT="${CANDIDATE_PIPELINE_ROOT:-$PWD/runs/candidate-pipeline-${SLURM_JOB_ID}}"
if [[ -e "$OUT" ]]; then echo 'Choose fresh output root' >&2;exit 2;fi
"$PYTHON_BIN" - <<'PY'
import os,json
from pathlib import Path
from evaluate_pipeline import preflight
paths=[os.environ[f'COARSE_CKPT_{s}'] for s in [42,43,44]]+[str(Path(os.environ['PRECONDITIONED_RUN'])/f'seed-{s}/train/checkpoint-1000.pt') for s in [42,43,44]]
p=preflight(os.environ['FINE_DATA'],os.environ['COARSE_DATA'],os.environ['PIPELINE_REFINER'],paths,os.environ['PRECONDITIONED_DATA'])
r=json.loads(Path(os.environ.get('CANDIDATE_PIPELINE_CHECK','runs/pilot/candidate-pipeline-check.json')).read_text());assert r==p
assert [r['kind'] for r in p['coarse_checkpoints']]==['white_flow']*3+['centered_fourier_preconditioned_flow']*3
assert all(r['training_update']==1000 for r in p['coarse_checkpoints'][3:])
PY
mkdir -p "$OUT"
export MPLCONFIGDIR="${MPLCONFIGDIR:-$OUT/matplotlib}"
"$PYTHON_BIN" -m pip freeze > "$OUT/environment.txt"
git rev-parse HEAD > "$OUT/source-commit.txt"
scontrol show job "$SLURM_JOB_ID" -o > "$OUT/slurm-job.txt"
CANDIDATE_PIPELINE_OUTPUT="$OUT" "$PYTHON_BIN" - <<'PY'
import json,os
from pathlib import Path
(Path(os.environ['CANDIDATE_PIPELINE_OUTPUT'])/'budget.json').write_text(json.dumps(dict(account=os.environ['GPU_ACCOUNT'],job_id=os.environ['SLURM_JOB_ID'],gpus=1,max_wall_minutes=5,max_gpu_hours=5/60,estimated_max_standard_shared_gpu_node_hours=5/60/4,scope='fresh-noise saved-weight confirmation:three white and three preconditioned coarse models,32 coarse and8 refined samples each,all validation references,Euler64;no new training',retry='none'),indent=2))
PY
srun "$PYTHON_BIN" evaluate_pipeline.py evaluate --data "$FINE_DATA" --coarse "$COARSE_DATA" --refiner "$PIPELINE_REFINER" --preconditioned "$PRECONDITIONED_DATA" --coarse-checkpoints "$COARSE_CKPT_42" "$COARSE_CKPT_43" "$COARSE_CKPT_44" "$PRECONDITIONED_RUN/seed-42/train/checkpoint-1000.pt" "$PRECONDITIONED_RUN/seed-43/train/checkpoint-1000.pt" "$PRECONDITIONED_RUN/seed-44/train/checkpoint-1000.pt" --out "$OUT/reports" --device cuda --coarse-samples 32 --fine-samples 8 --reference-samples 0 --steps 64 --coarse-seed 10200 --residual-seed 11200
