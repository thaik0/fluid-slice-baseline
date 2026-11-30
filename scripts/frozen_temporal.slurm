#!/bin/bash
#SBATCH --constraint=gpu
#SBATCH --qos=shared
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=1
#SBATCH --time=00:10:00
#SBATCH --job-name=slice-future
#SBATCH --output=slice-future-%j.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
if [[ "${FROZEN_TEMPORAL_DRY_RUN:-0}" == 1 ]]; then
  echo 'frozen_weights=true refit_prior=false unused_windows=170-190,210-230 coarse_cases=primary42,43,44+diagnostic42_5000 euler=64,128,256 heun=32,64 matched_noise=16200 conditional_contexts=32 working_arrays=scratch gpus=1 max_job_minutes=10 max_gpu_hours=0.1666666667'
  exit 0
fi
: "${GPU_ACCOUNT:?Set explicit GPU account and pass same --account}"
: "${FLUID_DATA_ROOT:?Set raw NetCDF source root}"
: "${ASSESSMENT_PLAN:?Set frozen unused-window plan}"
: "${FROZEN_PLAN:?Set previously frozen pipeline plan}"
: "${BASELINE_REPORT:?Set original all-validation pipeline report}"
: "${COARSE_DATA:?Set original coarse training/validation data}"
: "${SEED42_FINAL:?Set saved seed42/5000 checkpoint}"
: "${SEED42_FINAL_SHA:?Set checksum from completed first-pass evaluation}"
if [[ "${SLURM_JOB_ACCOUNT:?}" != "$GPU_ACCOUNT" ]]; then echo 'Account mismatch' >&2;exit 2;fi
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=4
export CUBLAS_WORKSPACE_CONFIG=:4096:8
module load "${PYTORCH_MODULE:-pytorch/2.6.0}"
PYTHON_BIN="${PYTHON_BIN:-$PWD/.venv/bin/python3}"
OUT="${FROZEN_TEMPORAL_ROOT:-${SCRATCH:?Set SCRATCH for writable arrays}/fluid-slice-baseline/frozen-temporal-${SLURM_JOB_ID}}"
HOME_REPORT="$PWD/runs/frozen-temporal-${SLURM_JOB_ID}"
export FROZEN_TEMPORAL_OUTPUT="$OUT"
export FROZEN_TEMPORAL_HOME_REPORT="$HOME_REPORT"
if [[ -e "$OUT" ]]; then echo 'Use fresh assessment output root' >&2;exit 2;fi
"$PYTHON_BIN" - <<'PY'
import os,json
from pathlib import Path
from prepare_coarse import file_hash
p=json.loads(Path(os.environ['ASSESSMENT_PLAN']).read_text());f=json.loads(Path(os.environ['FROZEN_PLAN']).read_text())
assert p['source_manifest_sha256']==f['fine_manifest_sha256']
assert p['source_shape']==[384,384] and [w['requested_window'] for w in p['windows']]==[[170,190],[210,230]]
assert all(len(w['snapshots'])==16 and w['planes']==64 for w in p['windows'])
assert file_hash(os.environ['SEED42_FINAL'])==os.environ['SEED42_FINAL_SHA']
for r in f['coarse_checkpoints']:assert file_hash(r['path'])==r['sha256']
assert file_hash(f['refiner_checkpoint'])==f['refiner_sha256']
PY
mkdir -p "$OUT" "$HOME_REPORT"
# Probe on the allocated compute node before extracting any velocity fields.
"$PYTHON_BIN" - <<'PYPROBE'
import json,os
from pathlib import Path
import numpy as np
root=Path(os.environ['FROZEN_TEMPORAL_OUTPUT'])
p=root/'writable-map-probe.npy'
a=np.lib.format.open_memmap(p,mode='w+',dtype='float32',shape=(2,3))
a[:]=7;a.flush();del a
assert (np.load(p)==7).all()
p.unlink()
record=dict(working_root=str(root),writable_map_probe='passed',storage='scratch default; explicit root override permitted after probe')
for dest in (root,Path(os.environ['FROZEN_TEMPORAL_HOME_REPORT'])):
    (dest/'working-storage.json').write_text(json.dumps(record,indent=2))
print(json.dumps(record),flush=True)
PYPROBE
# Preserve small provenance and reports in home even if a later stage fails.
copy_reports() {
  for name in working-storage.json source-commit.txt slurm-job.txt budget.json timing.json; do
    if [[ -f "$OUT/$name" ]]; then cp "$OUT/$name" "$HOME_REPORT/$name"; fi
  done
  for relative in data/assessment-plan.json data/preparation.json reports/assessment.json reports/partial.json; do
    if [[ -f "$OUT/$relative" ]]; then mkdir -p "$HOME_REPORT/$(dirname "$relative")"; cp "$OUT/$relative" "$HOME_REPORT/$relative"; fi
  done
}
trap copy_reports EXIT
export MPLCONFIGDIR="${MPLCONFIGDIR:-$OUT/matplotlib}"
git rev-parse HEAD > "$OUT/source-commit.txt"
scontrol show job "$SLURM_JOB_ID" -o > "$OUT/slurm-job.txt"
FROZEN_TEMPORAL_OUTPUT="$OUT" "$PYTHON_BIN" - <<'PY'
import json,os
from pathlib import Path
(Path(os.environ['FROZEN_TEMPORAL_OUTPUT'])/'budget.json').write_text(json.dumps(dict(account=os.environ['GPU_ACCOUNT'],job_id=os.environ['SLURM_JOB_ID'],gpus=1,max_wall_minutes=10,max_gpu_hours=10/60,scope='combined bounded CPU extraction and frozen-model temporal/sampler diagnostics;no training or prior refit',retry='none'),indent=2))
PY
prep_start_epoch=$(date +%s)
srun "$PYTHON_BIN" temporal_assessment.py prepare --plan "$ASSESSMENT_PLAN" --root "$FLUID_DATA_ROOT" --out "$OUT/data" --coarse-size 96
prep_end_epoch=$(date +%s)
srun "$PYTHON_BIN" assess_frozen_temporal.py --assessment "$OUT/data" --frozen-plan "$FROZEN_PLAN" --baseline-report "$BASELINE_REPORT" --coarse-data "$COARSE_DATA" --seed42-final "$SEED42_FINAL" --seed42-final-sha "$SEED42_FINAL_SHA" --out "$OUT/reports" --device cuda --samples 32
assessment_end_epoch=$(date +%s)
FROZEN_TEMPORAL_OUTPUT="$OUT" PREP_SECONDS="$((prep_end_epoch-prep_start_epoch))" ASSESSMENT_SECONDS="$((assessment_end_epoch-prep_end_epoch))" "$PYTHON_BIN" - <<'PY'
import json,os
from pathlib import Path
(Path(os.environ['FROZEN_TEMPORAL_OUTPUT'])/'timing.json').write_text(json.dumps(dict(cpu_extraction_wall_seconds=int(os.environ['PREP_SECONDS']),mixed_reference_and_gpu_assessment_wall_seconds=int(os.environ['ASSESSMENT_SECONDS']),warning='The allocated GPU is reserved during CPU extraction;both stages count toward the resource cap.'),indent=2))
PY
