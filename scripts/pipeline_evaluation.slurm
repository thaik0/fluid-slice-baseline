#!/bin/bash
#SBATCH --constraint=gpu
#SBATCH --qos=shared
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=1
#SBATCH --time=00:05:00
#SBATCH --job-name=slice-pipeline
#SBATCH --output=slice-pipeline-%j.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
if [[ "${PIPELINE_DRY_RUN:-0}" == 1 ]]; then
  echo 'evaluation_only=true coarse_models=3 coarse_samples_each=32 refined_samples_each=8 euler_steps=64 gpus=1 max_job_minutes=5 max_job_gpu_hours=0.0833333333'
  exit 0
fi
: "${GPU_ACCOUNT:?Set GPU_ACCOUNT and pass the same --account}"
: "${FINE_DATA:?Set FINE_DATA}"
: "${COARSE_DATA:?Set COARSE_DATA}"
: "${PIPELINE_REFINER:?Set PIPELINE_REFINER}"
: "${COARSE_CKPT_42:?Set COARSE_CKPT_42}"
: "${COARSE_CKPT_43:?Set COARSE_CKPT_43}"
: "${COARSE_CKPT_44:?Set COARSE_CKPT_44}"
if [[ "${SLURM_JOB_ACCOUNT:?}" != "$GPU_ACCOUNT" ]]; then echo 'Account mismatch' >&2;exit 2;fi
export CUBLAS_WORKSPACE_CONFIG=:4096:8
module load "${PYTORCH_MODULE:-pytorch/2.6.0}"
PYTHON_BIN="${PYTHON_BIN:-$PWD/.venv/bin/python3}"
OUT="${PIPELINE_OUTPUT_ROOT:-$PWD/runs/pipeline-evaluation-${SLURM_JOB_ID}}"
if [[ -e "$OUT" ]]; then echo 'Choose a fresh output root' >&2;exit 2;fi
"$PYTHON_BIN" - <<'PY'
import json,os
from pathlib import Path
from evaluate_pipeline import preflight
r=json.loads(Path(os.environ.get('PIPELINE_CHECK','runs/pilot/pipeline-check.json')).read_text())
p=preflight(os.environ['FINE_DATA'],os.environ['COARSE_DATA'],os.environ['PIPELINE_REFINER'],[os.environ[f'COARSE_CKPT_{s}'] for s in [42,43,44]])
assert r==p
assert [r['seed'] for r in p['coarse_checkpoints']]==[42,43,44]
PY
mkdir -p "$OUT"
export MPLCONFIGDIR="${MPLCONFIGDIR:-$OUT/matplotlib}"
"$PYTHON_BIN" -m pip freeze > "$OUT/environment.txt"
git rev-parse HEAD > "$OUT/source-commit.txt"
scontrol show job "$SLURM_JOB_ID" -o > "$OUT/slurm-job.txt"
PIPELINE_OUTPUT="$OUT" "$PYTHON_BIN" - <<'PY'
import json,os
from pathlib import Path
(Path(os.environ['PIPELINE_OUTPUT'])/'budget.json').write_text(json.dumps(dict(account=os.environ['GPU_ACCOUNT'],job_id=os.environ['SLURM_JOB_ID'],gpus=1,max_wall_minutes=5,max_gpu_hours=5/60,estimated_max_standard_shared_gpu_node_hours=5/60/4,scope='saved three coarse models:32 coarse samples each,8 refinements each,Euler64;no training',retry='none'),indent=2))
PY
srun "$PYTHON_BIN" evaluate_pipeline.py evaluate --data "$FINE_DATA" --coarse "$COARSE_DATA" --refiner "$PIPELINE_REFINER" --coarse-checkpoints "$COARSE_CKPT_42" "$COARSE_CKPT_43" "$COARSE_CKPT_44" --out "$OUT/reports" --device cuda --coarse-samples 32 --fine-samples 8 --reference-samples 32 --steps 64
