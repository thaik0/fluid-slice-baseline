#!/bin/bash
#SBATCH --constraint=cpu
#SBATCH --qos=shared
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=00:10:00
#SBATCH --job-name=slice-time-data
#SBATCH --output=slice-time-data-%j.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
if [[ "${TEMPORAL_PREP_DRY_RUN:-0}" == 1 ]]; then
  echo 'cpu_only=true gpus=0 windows=170-190,210-230 snapshots_each=16 planes_each=64 max_job_minutes=10 max_full_cpu_node_hours=0.1666666667'
  exit 0
fi
: "${CPU_ACCOUNT:?Set explicit CPU account and pass same --account}"
: "${FLUID_DATA_ROOT:?Set raw NetCDF source root}"
: "${ASSESSMENT_PLAN:?Set frozen assessment selection plan}"
if [[ "${SLURM_JOB_ACCOUNT:?}" != "$CPU_ACCOUNT" ]]; then echo 'Account mismatch' >&2;exit 2;fi
export CUDA_VISIBLE_DEVICES=""
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=4
module load "${PYTORCH_MODULE:-pytorch/2.6.0}"
PYTHON_BIN="${PYTHON_BIN:-$PWD/.venv/bin/python3}"
OUT="${TEMPORAL_PREP_ROOT:-$PWD/runs/temporal-assessment-${SLURM_JOB_ID}}"
if [[ -e "$OUT" ]]; then echo 'Use fresh preparation root' >&2;exit 2;fi
"$PYTHON_BIN" - <<'PY'
import json,os
from pathlib import Path
p=json.loads(Path(os.environ['ASSESSMENT_PLAN']).read_text())
assert p['kind']=='unused_temporal_assessment' and p['source_shape']==[384,384]
assert [w['requested_window'] for w in p['windows']]==[[170,190],[210,230]]
assert all(len(w['snapshots'])==16 and w['planes']==64 for w in p['windows'])
PY
mkdir -p "$OUT"
git rev-parse HEAD > "$OUT/source-commit.txt"
scontrol show job "$SLURM_JOB_ID" -o > "$OUT/slurm-job.txt"
TEMPORAL_PREP_OUTPUT="$OUT" "$PYTHON_BIN" - <<'PY'
import json,os
from pathlib import Path
(Path(os.environ['TEMPORAL_PREP_OUTPUT'])/'budget.json').write_text(json.dumps(dict(account=os.environ['CPU_ACCOUNT'],job_id=os.environ['SLURM_JOB_ID'],gpus=0,max_wall_minutes=10,max_gpu_hours=0,maximum_full_cpu_node_hours=10/60,requested_cpus=4,scope='CPU-only extraction of two frozen unused temporal windows;no training or normalization fit',retry='none'),indent=2))
PY
srun "$PYTHON_BIN" temporal_assessment.py prepare --plan "$ASSESSMENT_PLAN" --root "$FLUID_DATA_ROOT" --out "$OUT/data" --coarse-size 96
