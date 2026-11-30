# Diagnose before changing the formulation

The first real-data pilot optimized but generated too little large-scale energy,
excess fine-scale variation, and consistent component-mean drift across sampling
seeds. Shifted patches greatly reduced seams while lowering energy. We need to
find which part of the pipeline causes these failures. No geometric or spectral
modification is introduced in this screen.

## Stage 1: existing checkpoint, ten sampling arms

`diagnose.py` runs these treatments with identical initial noise for each seed:

| Question | Treatments | Decision |
| --- | --- | --- |
| Is Euler integration too coarse? | fixed Euler 32,64,128 | If results converge but stay wrong, more steps will not repair this checkpoint. |
| Does solver order matter at matched network evaluations? | Heun32 vs Euler64; Heun64 vs Euler128 | Improvement at equal NFE supports changing the solver. Compare drift and spectra, not loss alone. |
| Does resolution of the shifted integration matter? | all-shift Euler32,64,128 | Separates integration refinement from the number of geometry changes. |
| When are shifts useful/harmful? | early-half, late-half, all, fixed at Euler64 | Look for a schedule that reduces seams without further large-scale energy loss. |

Shifts are piecewise constant on 32 physical-time bins. All integration grids
align with those boundaries. The 32-step all-shift arm reproduces the old
sampler. Refining to 64/128 does NOT increase the number of shifts. Heun uses
the same geometry for both function evaluations within an interval. Its endpoint
evaluation uses the left geometry at discontinuities, avoiding cross-boundary
averaging. Only fixed geometry gets the solver-order comparison in this screen.

Sixteen batches of random periodic crops from TRAIN and VALIDATION are probed
at t = 0,.01,.05,.1,.25,.5,.75,.9,.95,.99,1. The same crops/noise are reused across
times within each batch, with dedicated seeded RNGs. Report per-component MSE,
mean signed error, and squared error of spatial means. These diagnose errors on
the true noise/data interpolation path, not accumulated generated-state error.
Endpoint t=1 is an extrapolative diagnostic of a model trained at continuous
random t, not a separately trained endpoint. Integrated t-loss is not estimated
by naively averaging these deliberately uneven probe locations.

The sampler records physical component means, total energy, and plane-centered
energy at nine times. This locates when drift appears. Do not remove sample
means as an unreported fix: real slice means are allowed to vary. Grouped real
validation statistics preserve snapshot membership for future uncertainty work;
we do not claim generated seeds or correlated real planes give independent
training replicates.

Each arm reports NFE, warmed runtime, allocated CUDA memory, spectrum errors,
seams, energies, and paired per-seed differences against fixed Euler64. Timing
includes nine trace collections (with device synchronization effects) and is
not directly comparable to the previous sampler's uninstrumented runtime.
Ranges across generated seeds are descriptive, not confidence intervals.
Seam phase scanning uses a common 64-cell period on full 384-square planes,
including across window-size models; periodic wrap jumps are separately saved.
A low seam score alone cannot win a screen.

```bash
# On Perlmutter, from the repository, with module and virtual environment ready:
export PYTHON_BIN="$PWD/.venv/bin/python3"
export SLICE_RUN="$PWD/runs/pilot"
sbatch --account=YOUR_GPU_ACCOUNT --export=ALL scripts/diagnostics.slurm
```

Queue choice is left to the user. Command-line sbatch flags can override QOS and
time directives; the account and current queue rules must be checked for your
allocation. This script does not retrain or read test.npy. Output goes to a new
`diagnostics-JOBID` directory. Bring back diagnostics.json, diagnostics.png,
summary.md, source-commit.txt, environment.txt and the job log. Full fields are
optional via --save-fields; they are not required for this first screen.

## Stage 2: controlled training screen

A job array caps concurrency at one GPU job by default. All runs start from
scratch with the SAME training seed, batch size 8, optimizer, learning rate and
prepared dataset. Run directories include array ID, arm and training seed.

| Index | Name | Width / parameters (3 channels) | Training window | Updates |
| --- | --- | --- | --- | --- |
| 0 | baseline replication | 32 / 473,187 | 64 | 1,000 |
| 1 | longer | 32 / 473,187 | 64 | 5,000 |
| 2 | wider | 64 / 1,886,403 | 64 | 5,000 |
| 3 | context128 | 32 / 473,187 | 128 | 5,000 |
| 4 | wholeplane | 32 / 473,187 | 384 | 5,000 |
| 5 (optional) | large | 192 / 16,939,587 | 64 | 5,000 |

The default array is 0–4. Index 5 requires an explicit --array override and is
not needed to establish the small-model trend. Each run is followed by the same
checkpoint diagnostics (four generated seeds and eight probe batches for this
screen). Checkpoints are saved every 1,000 updates and at the end. Intermediate
checkpoints can be diagnosed separately. Exact interrupted-training resume is
not implemented; periodic saves preserve partial experimental value, not an
automatic restart guarantee. Longer/wider cases isolate duration/width against
the appropriate control. Compare their 1,000-update checkpoints if needed.

**Context caveats:** increasing crop area changes pixel exposure, compute,
padding effects and GroupNorm's spatial statistics, not just context. The
convolutional receptive field does not become the full plane simply by using a
larger window. The whole-plane case tests removal of internal inference tiling
under matched training/inference extent; it is not a global-attention model.
Sampling shifts for a whole-plane window roll the domain before applying the
network, so they still alter where zero-padding acts. Spectra remain comparable;
seam scores must also be interpreted relative to each model's real boundaries.

Window-size comparisons are matched on updates/images, NOT compute or pixels.
Report parameter counts, runtime, memory, window area and updates. If context
helps, follow with a pixel-/compute-budget control before claiming its cause.
Different widths do not share exactly the same initialization/noise draws;
training seeds are a blocking convention, not a claim of identical stochastic
paths across architectures.

```bash
export PYTHON_BIN="$PWD/.venv/bin/python3"
export SLICE_RUN="$PWD/runs/pilot"
sbatch --account=YOUR_GPU_ACCOUNT --array=0-4%1 --export=ALL scripts/training_screen.slurm
# Optional near-17M arm only:
# sbatch --account=YOUR_GPU_ACCOUNT --array=5 --export=ALL scripts/training_screen.slurm
```

Start stage 1 first. Then screen stage 2 (or a smaller array subset), using its
fixed solver/schedule as a common control across ALL models. Do not compare one
model's best schedule with another model's untuned control. Keep the held-out
test data untouched. Use the screen to choose a hypothesis, then repeat the
relevant comparison with TRAIN_SEED=43 and 44 and at least eight generated seeds.
Training and sampling seeds are different sources of uncertainty.

## How this changes the next decision

- Coarse solver causes drift/spectral errors: improve sampling before retraining.
- Low-noise or high-noise path errors dominate: test time embedding/objective
  changes only after confirming the pattern across batches and checkpoints.
- Longer training fixes the problem: establish duration and checkpoint selection
  first, rather than attributing an undertrained control to capacity.
- Wider training helps validation/path error AND generated statistics: pursue
  capacity with replicated seeds and measured compute budgets.
- Larger windows help while widening does not: prioritize cross-patch/global
  information, while isolating padding and normalization in follow-ups.
- All controls retain similar drift: investigate normalization layers, time
  representation and mean/low-mode prediction with a precise ablation.

No result here justifies assuming the proposed collaborator method, inventing a
geometric input, or adding a spectrum penalty without a defined hypothesis.

After the array finishes, collect completed arms with a common sampler:

```bash
python3 collect_screen.py runs/pilot/screen-ARRAY_JOBID
```

This writes screen-summary.json and screen-summary.md and refuses to combine
reports with different manifest hashes. Bring these plus per-run diagnostics.json,
diagnostics.png and training.json. Inspect failed array tasks in their logs;
the collector includes completed arms only and does not imply missing arms passed.

## Replicate the window comparison before redesigning the model

Submit `scripts/replicate_windows.slurm` to run six tasks, at most one at a time:

| Array task | Training seed | Training window | Screen arm |
| --- | --- | --- | --- |
| 0 | 43 | 64 | longer |
| 1 | 43 | 128 | context128 |
| 2 | 43 | 384 | wholeplane |
| 3 | 44 | 64 | longer |
| 4 | 44 | 128 | context128 |
| 5 | 44 | 384 | wholeplane |

Every task uses width 32 (473,187 parameters), 5,000 updates, batch 8 and the
existing dataset normalization/split. It invokes the existing screen script
without changing Slurm's array IDs. Four identical generation seeds and the
same ten sampler settings match the original seed-42 screen; generated seeds
are not additional independent training replicates. Time probes also retain
the original eight batches. A later larger generation ensemble can refine
sampling variability, but does not replace multiple training seeds.

```bash
export PYTHON_BIN="$PWD/.venv/bin/python3"
export SLICE_RUN="$PWD/runs/pilot"
sbatch --account=YOUR_GPU_ACCOUNT --export=ALL scripts/replicate_windows.slurm
# Once ALL SIX tasks finish, replace ARRAY_JOBID below:
python3 collect_screen.py runs/pilot/replication-ARRAY_JOBID
```

Outputs go under a new replication-ARRAY_JOBID directory, leaving prior screens
intact. Existing training seed 42 plus these runs gives three training seeds
per window. Use common sampler controls and compare each window contrast
within each training seed, not a different selected sampler per model. Three
training seeds remain a small exploratory sample, not a precise population
estimate. Do not change the held-out test set or tune new objectives on it.

Check all six Slurm task exit states: the collector only lists completed
reports. Package their training.json, diagnostics.json and diagnostics.png for
joint comparison with the earlier seed-42 archives. Queue overrides remain
user-specific, as with the original screen. A dry-run dispatch check is available
via REPLICATION_DRY_RUN=1 without allocating a GPU or loading a module.

## Whole-plane normalization × boundary factorial

The window replication found persistent seed-dependent component means and
spectral errors even without internal patch tiling. These observations motivate
a hypothesis test, not a conclusion about the cause. The next factorial trains:

| Treatment | Model normalization | 3×3 convolution padding |
| --- | --- | --- |
| Control | GroupNorm | Zero |
| Boundary only | GroupNorm | Circular |
| Normalization only | Identity (no normalization layer) | Zero |
| Combined | Identity | Circular |

All treatments use full 384-square planes, width 32, batch 8, 5,000 updates,
AdamW at 1e-4, the same prepared data and training-only data normalization.
Removing model GroupNorm does NOT remove dataset standardization. The control
has 473,187 parameters; identity variants have 471,907 because the GroupNorm
affine parameters are removed. Within a training seed, all convolution weights
start identically across the four treatments and training crops/noise/time draws
are matched. This is possible because GroupNorm/Identity initialization does not
consume random draws. Defaults and old checkpoint state-dict keys are preserved.

The array has twelve tasks, one at a time: tasks 0–3 run the four treatments in
table order with seed 42; tasks 4–7 use seed 43; tasks 8–11 use seed 44. Run names
include both factors and seed. Existing run directories are rejected to prevent
accidental overwrite. Checkpoints are saved every 1,000 updates and at the end.
Every run receives the same ten sampling diagnostic arms, four generation seeds
4242–4245, and eight training/validation probe batches. Test data remain untouched.

**Physical boundary guard:** circular padding is only allowed when the training
and inference patch is the entire square plane. Arbitrary local crops are not
periodic simulations. All 3×3 convolutions, including coarse feature maps, use
the selected padding; 1×1 output convolution needs no padding. Pooling and
upsampling remain unchanged. Two stride-two pooling layers mean arbitrary
one-cell rolls can still change the downsampling phase, even with circular
padding. Tests verify roll covariance for shifts divisible by four, not full
translation covariance. Thus shift-policy effects need not vanish in this arm.

Primary comparisons use FIXED Euler64, isolating the boundary treatment without
randomly rolling the domain. All-shift and late-shift Euler64 are secondary,
predefined comparisons with the same schedule across treatments. Effects on
mean drift, centered/uncentered energy, full spectra and scale bands matter
jointly. A reduction in pooled component mean alone can hide cancellation; we
also compare mean-flow energy `total energy - plane-centered energy` against the
same statistic on real planes. Nonzero real plane means are legitimate: this
is not a constraint forcing every sample's mean to zero.

`collect_factorial.py` requires all twelve completed runs, identical reference,
manifest, optimizer/training settings and generation-seed/sampler combinations.
It produces per-run outcomes, ranges over training seeds and within-seed main
effects/interaction contrasts. Main effects average each factor's change over
both settings of the other factor; interaction is the difference of the padding
effects. These are descriptive contrasts for three training seeds, not significance
claims. No automatic winner or new loss/mean correction is selected.

The same optimizer is held fixed to make a controlled screen. If removing
normalization destabilizes training, that does not establish its impossibility:
report the failure and separately plan optimization controls. Nonfinite training
loss fails explicitly instead of silently producing a successful report. Circular
CUDA training under the existing deterministic setting is not verified locally;
if it errors, retain the log rather than silently disabling reproducibility.

```bash
export PYTHON_BIN="$PWD/.venv/bin/python3"
export SLICE_RUN="$PWD/runs/pilot"
# Choose your account and queue explicitly. Example for an exhausted GPU project:
sbatch --account=YOUR_GPU_ACCOUNT --qos=shared_overrun \
  --time-min=00:15:00 --export=ALL scripts/norm_boundary.slurm
# After all twelve tasks finish:
python3 collect_factorial.py runs/pilot/factorial-ARRAY_JOBID
```

The job has a 15-minute requested maximum per task based on prior full-plane
runs of about six minutes. New treatments may run differently; timeout is an
execution failure, not a scientific result. If timeout occurs, inspect the log
and increase the next submission's time budget explicitly. Source/environment
records and per-treatment training time/memory are saved. Bring back
factorial-summary.json/md and each treatment's training.json, diagnostics.json,
and diagnostics.png. Existing screens remain available for control replication.

## Learned mean-flow branch (after the boundary factorial)

Use the GroupNorm + periodic whole-plane model as the control. The hypothesis is
that explicitly modeling the zero spatial Fourier mode can improve the
seed-dependent sample-mean distribution without sacrificing centered structure.
It does not itself add a mechanism for the other missing low-frequency modes.

Two architectures are trained at seeds 42,43,44:

- `implicit`: unchanged model, 473,187 parameters.
- `learned`: same backbone plus a 4→64→64→3 SiLU MLP (4,675 parameters), total
  477,862. Inputs are the three normalized component spatial means of x_t and
  scalar time t. Its output is the normalized mean of the flow velocity.

For learned mode, the output is `backbone(x,t) - spatial_mean(backbone(x,t)) +
mean_head(spatial_mean(x),t)`. The backbone still receives the original state;
only its output mean is separated. This is a learned branch, not a constraint
forcing generated fields to zero mean and not a postprocessing correction.
Whole-plane training and inference are enforced for this ablation. Local-patch
mean heads would predict a different quantity and are rejected by the CLI and
sampler guard.

Keep the ORIGINAL ordinary pixelwise MSE objective and optimizer. Algebraically,
its value is the sum of centered-field MSE and spatial-mean MSE. There is no new
loss weight, spectrum penalty or clipping. A new branch and output decomposition
change representation/optimization together; a successful result would motivate
further isolation rather than prove why GroupNorm failed. The extra parameter
count is reported. No exact reproduction of another fluid method is claimed.

Within each seed, backbone initialization AND the following training noise/time
RNG stream match. The new MLP is initialized in a forked CPU RNG scope; it does
not advance the parent state. It is still randomly initialized, not trained in
advance or manually fitted to validation data. Old checkpoints load with the
implicit default.

The six-task array maps 0/1 to implicit/learned seed 42, 2/3 to seed 43, 4/5 to
seed 44. Every run uses width 32, GroupNorm, circular padding, full 384-square planes,
batch 8, 5,000 updates, AdamW at 1e-4 and checkpointing every 1,000 updates. Standard
diagnostics remain ten arms × four generation seeds, with eight probe batches.
Fixed Euler64 is the primary comparison. Test data remain untouched.

Additionally, each run samples 64 fixed-Euler64 fields with seeds 4242–4305.
The four existing fields' means are reused, and only the remaining 60 need extra
sampling. No extra FFTs or field files are needed for this ensemble. Save all
per-component means and their mean/std/covariance, 5/50/95 percentiles and
mean-flow energy. Compare against all 128 validation plane means with their
snapshot-time and plane labels. Marginal one-dimensional Wasserstein distances
are reported in dataset velocity units and normalized by TRAINING component
std (avoiding division by near-zero reference mean variation). Distances are
descriptive: generated samples and real correlated planes have finite, unequal
sample counts. Marginal agreement cannot establish the correct joint law or
coupling to spatial structure. We do not give confidence intervals from planes
or force the reference distribution to zero mean.

Success requires repeatable improvement in the mean distribution across training
seeds while preserving centered spectra, large-scale energy and fine-scale
behavior. Correct mean-flow energy with collapsed sample means is not success.
If the head helps only one component/seed or worsens centered structure, report
the tradeoff. If it fails, possible explanations include limited head inputs,
time representation or optimization—not proof that explicit mean prediction
cannot work. Keep all comparisons against the same data and sampler.

```bash
export PYTHON_BIN="$PWD/.venv/bin/python3"
export SLICE_RUN="$PWD/runs/pilot"
sbatch --account=YOUR_GPU_ACCOUNT --qos=shared_overrun \
  --time-min=00:15:00 --export=ALL scripts/mean_branch.slurm
# After all six tasks finish:
python3 collect_mean_branch.py runs/pilot/mean-branch-ARRAY_JOBID
```

The requested maximum is 30 minutes per task, with a 15-minute minimum to leave
room for the larger generation ensemble. Actual assigned walltime and runtime
must be checked on Perlmutter. The collector requires all six completed models,
matching data/references, training settings and sampling seeds. It separates the
four-seed spectral screen from the 64-seed mean ensemble and reports per-seed
learned-minus-control contrasts. New outputs go under mean-branch-ARRAY_JOBID;
prior factorial outputs are preserved. Bring back mean-summary.json/md plus each
run's training.json, diagnostics.json and diagnostics.png.

## Budgeted coarse whole-domain pilot (low-k focus)

The mean-branch reports show strong underdispersion and a severe first-shell
energy deficit, partly hidden by excess in shells 3–6. The next question is
whether a small model can learn the longest structures when fine-scale generation
is removed from the task. This is a single-resolution coarse-stage diagnostic,
not yet a full pyramidal implementation or a reproduction of another method.

### CPU data preparation, no GPU allocation

```bash
python3 prepare_coarse.py --source runs/pilot/data \
  --out runs/pilot/coarse96-data --size 96
```

This reads the existing prepared train.npy and val.npy, undoes their source
normalization, applies a strict radial Fourier cutoff at integer radius 48,
then decimates by four. Modes at/above the target Nyquist radius are excluded;
this is intentional antialiasing, not unfiltered subsampling or image resizing.
DC, retained Fourier amplitudes and phases are preserved. The source sample-zero
location is retained; no half-cell recentering is applied. The physical box
length is unchanged and grid spacing is multiplied by four. The coarse arrays
are standardized with NEW coarse-training-only moments; all metrics undo that
standardization. The original split and snapshot/plane identities are retained.

The test array is neither read nor exported. Raw source arrays are not modified.
Fresh output directories are required. Source manifest, normalization and array
hashes are recorded. The derived manifest describes prepared coarse arrays; it
must not be passed back to the raw NetCDF slice loader as if it were native data.

Preparation streams planes with bounded memory, verifies aggregated physical
shell energy 1–16 before storage to relative tolerance 1e-8, reports plane-mean
preservation and normalized moments, and writes coarse-preparation.json. Tests
cover retained-mode amplitude/phase, DC preservation, removal of high modes and
Nyquist modes, spacing/domain extent, unchanged training statistics when only
validation values change, and isolation of the reserved test array. Float32
storage introduces small roundoff after the float64 filtering checks.

This uses CPU work and disk I/O rather than GPU training. For long-running
preparation use an appropriate CPU batch allocation; CPU and GPU allocation
pools are separate. Do not move a large preprocessing workload onto a login node
just to avoid GPU charging. Start with the bounded prepared subset above and
observe its runtime.

### Inspect preparation before one GPU pilot

Bring back coarse-preparation.json first. Confirm preserved shell energies,
physical spacing/domain and training normalization before submitting training.
Membership and a positive usable GPU quota must be confirmed for your chosen
funded account. No allocation is embedded in the repository.

```bash
# Only AFTER preparation review and allocation confirmation:
export PYTHON_BIN="$PWD/.venv/bin/python3"
export GPU_ACCOUNT=YOUR_APPROVED_GPU_ACCOUNT
export COARSE_DATA="$PWD/runs/pilot/coarse96-data"
sbatch --account="$GPU_ACCOUNT" --qos=shared --export=ALL scripts/coarse_pilot.slurm
```

The job requires GPU_ACCOUNT and verifies it matches SLURM_JOB_ACCOUNT before
training. It runs ONE seed 42, width 32, GroupNorm, circular padding, implicit mean,
batch 8, 5,000 updates and eight fixed-Euler64 samples. It does not launch an array
or additional seeds. Whole 96 planes cover the same physical box as the 384 planes.
The unchanged pixelwise MSE and model architecture are retained. Changing
resolution also changes pixel exposure, relative convolutional receptive field,
and the physical Fourier amplitudes of gridwise white noise. This is a task
simplification experiment, not a pure isolation of receptive field or a proof
about dimensionality.

The hard wall limit is 15 minutes on one GPU: maximum 0.25 GPU-hours and estimated
0.0625 standard shared GPU-node-hours, assuming the usual quarter-node footprint.
Additional CPU/memory requests or site/QOS rules can affect billing; budget.json
records the declared estimate and account. Actual usage must be taken from
Slurm/Iris. There is no automatic retry, replication or resubmission. If the job
hits the wall limit, report partial checkpoints and logs before requesting more.

Outputs under runs/coarse-pilot-JOBID include training history, checkpoint,
per-sample physical metrics, individual shell 1–16 ratios, grouped real snapshot
references, full fields for two generated examples, low-pass views of shells 1–2
with DC removed, and source/environment/budget records. Low-pass views use
shared color scales within each row; these are independent samples, not paired
reconstructions. Spectral uncertainty over eight generation seeds is descriptive;
one training seed cannot establish a robust architecture improvement.

Compare individual common PHYSICAL shells 1–16 to the filtered validation
reference AND the earlier full-resolution spectrum. Their wavenumber spacing
is the same because the box is unchanged. Do NOT compare the generic
high_band_energy numbers directly across resolutions: the cutoff becomes
shell 24 on 96 rather than shell 96 on 384. The coarse plot and summary focus on
common low shells; single-window seam statistics are not an internal-tiling test.

Decision: if first-shell recovery improves, follow with a budgeted replication
before investigating refinement that preserves those modes. If it stays poor,
inspect the coarse optimization and representation before adding stages or a
spectral loss. Keep mean distribution/k=0 separate from these nonzero modes.

## Coarse pilot replication within one capped allocation

After reviewing the seed-42 pilot, repeat ONLY training seeds 43 and 44, preserving
prepared 96 data, width 32, GroupNorm, circular padding, implicit means, 5,000
updates, batch 8, AdamW at 1e-4 and eight fixed-Euler64 generation seeds 4242–4249.
The existing seed 42 result is reused rather than retrained.

```bash
export PYTHON_BIN="$PWD/.venv/bin/python3"
export GPU_ACCOUNT=YOUR_AUTHORIZED_GPU_ACCOUNT
export COARSE_DATA="$PWD/runs/pilot/coarse96-data"
# Select an eligible QOS explicitly; use shared_overrun only if eligible.
sbatch --account="$GPU_ACCOUNT" --qos=shared_overrun \
  --time=00:15:00 --time-min=00:15:00 --export=ALL scripts/replicate_coarse.slurm
```

This is ONE job, NOT an array. It trains/evaluates seed 43, then seed 44, on one
GPU under a shared 15-minute hard wall limit. Total maximum resource use for BOTH
runs is 0.25 GPU-hours, estimated 0.0625 standard shared GPU-node-hours. Actual
allocation charges depend on QOS and footprint; overrun has zero allocation
charge. The root budget.json applies to the entire job and must not be counted
once per training seed. No automatic retries, extra seeds or refinement training
are launched. Failure stops the script and preserves partial outputs.

Outputs go to runs/coarse-replicate-JOBID/seed-43 and seed-44, leaving the seed 42
pilot untouched. The script verifies the explicit/submitted accounts match,
checks prepared-data provenance, rejects existing replication directories and
records environment, source commit and starting Slurm job details (including
actual QOS). Get actual elapsed/AllocTRES afterward for resource accounting.

After successful completion, combine with the existing pilot:

```bash
python3 collect_coarse.py --pilot runs/coarse-pilot-PILOT_JOBID \
  --replication runs/coarse-replicate-REPEAT_JOBID
```

The collector requires all three training seeds, identical coarse manifest,
model/training settings, fixed 64-step sampling and matched generation seeds. It
recomputes first-shell and shells 1–4 recovery plus relative L1 over COMMON
physical shells 1–16, retaining separate generated component means and their
spread. It refuses mixed references or incomplete runs. Ranges over three
training seeds are descriptive, not confidence intervals; eight generation
seeds per model are not additional independent training replicates.

Bring back coarse-replication-summary.json/md, each repeated training.json and
eval directory, and root budget.json/slurm-job-start.txt. If low-k recovery
repeats, discuss a refinement experiment that preserves coarse modes. If it
fails, investigate the seed dependence first. Successful coarse generation
still does not establish correct mean distributions, a working pyramid, or a
pure effect of resolution: receptive field, pixel exposure and gridwise-noise
Fourier amplitudes change with resolution.

## Next isolated test: real-coarse conditional residual refinement

The 96-square result replicated across training seeds42–44: first-shell energy
was60.6–71.4% of real, and common-shell1–16 spectrum relative L1 was0.217–0.233
with eight generation seeds. This motivates testing a second stage, while the
coarse model's mean bias and first-shell deficit remain unresolved.

`refinement.py` starts with a strict radial low-pass projector P retaining
integer |k|<48, including DC. In the original fine training normalization,
context c=P(x), target residual r=(I−P)x and initial residual noise
z=(I−P)epsilon. The conditional FlowNet receives residual state, time and c.
Training minimizes ordinary velocity MSE for (I−P)model against r−z on the
linear flow path. Every Euler update is projected back into the residual
subspace. Final output is c+residual. Circular padding is used on whole384
planes; no crops, shifts, learned mean branch or spectrum penalty are added.

This is a staged conditional flow experiment, not a reproduction of the original
3D pyramidal method. Real validation coarse fields are supplied at evaluation.
Low-mode/mean agreement is inherited by construction and is not a success metric
for generation. Evaluate residual energy, residual spectrum relative L1, and the
fine high band (shell>=96), using the same eight validation contexts for real
and generated statistics. Samples are stochastic conditional realizations,
not paired reconstructions; pixel error is not a quality criterion. Keep the
provisional temporal-split limitation and single-training-seed scope explicit.

CPU preflight verifies fine/coarse provenance and array hashes, physical box,
aligned Fourier interpolation, DC, round trips and residual orthogonality on
first/middle/last train and validation planes. It does not read test data.
Run on the Perlmutter login node before requesting a GPU:

```bash
cd ~/fluid-slice-baseline
git pull
module load pytorch/2.6.0
source .venv/bin/activate
export FINE_DATA="$PWD/runs/pilot/data"
export COARSE_DATA="$PWD/runs/pilot/coarse96-data"
python3 refinement.py check --data "$FINE_DATA" --coarse "$COARSE_DATA" --out runs/pilot/refinement-check.json
```

Then submit **one** pilot with an explicit permitted account/QoS. For the
previously working overrun route:

```bash
export GPU_ACCOUNT=m5401_g
sbatch --account="$GPU_ACCOUNT" --qos=shared_overrun --time-min=00:15:00 --export=ALL scripts/refinement_pilot.slurm
```

The launcher requests one GPU and15 minutes total (at most0.25 GPU-hours;
standard shared quarter-node estimate0.0625 node-hours), covering5,000 updates
and eight fixedEuler64 samples. It records account, submitted job settings,
source commit and environment, requires the matching CPU check, rejects reused
outputs, and never retries. This is a resource cap, not a measured CUDA runtime
guarantee. Periodic checkpoints/partial loss reports survive a time limit;
inspect them before authorizing any additional allocation.

Results: `runs/refinement-pilot-JOBID/train/{training.json,geometry-check.json}`
and `eval/{evaluation.json,summary.md,comparison.png,residual-spectrum.png}`.
Package reports without checkpoints or fields:

```bash
tar -czf refinement-pilot-JOBID-reports.tgz \
  runs/refinement-pilot-JOBID/budget.json \
  runs/refinement-pilot-JOBID/train/training.json \
  runs/refinement-pilot-JOBID/train/geometry-check.json \
  runs/refinement-pilot-JOBID/eval/evaluation.json \
  runs/refinement-pilot-JOBID/eval/summary.md \
  runs/refinement-pilot-JOBID/eval/comparison.png \
  runs/refinement-pilot-JOBID/eval/residual-spectrum.png
```

Decision: inspect the oracle-context residual spectrum and visual artifacts
before using generated coarse fields. A refiner that preserves coarse modes
will inherit the generator's low-mode deficit/mean bias; it cannot fix them.
Do not launch a multi-seed sweep or full pipeline from this pilot automatically.

## Evaluation-only refinement checkpoint/sampler comparison

Pilot61927554 completed5,000 updates in508.7 training seconds. With eight real
coarse validation contexts, residual energy was0.579 of real and residual
spectrum relative L1 was0.439. Shell-band ratios48–63,64–95,96–143,144–272 were
0.554,0.584,0.665,3.517. Maximum normalized coarse-mode error was2.4e-6.
The reference residual represented only0.339% of the matched full fluctuation
energy: visually similar full fields cannot establish learned detail quality.
The coarse generator's first-shell/mean errors remain a separate priority.

Before more training, `compare_refinement.py` evaluates existing checkpoints
at updates1,000/3,000/5,000 with fixedEuler64/128. All six arms use eight identical
validation indices and Gaussian noise seeds4242–4249. No optimizer is created;
no training or test data selection occurs. Real coarse context is supplied.
Reports separate residual energy, residual spectrum relative L1 and the four
bands above. This is a one-training-seed diagnostic, not a replication study or
a proof of conditional diversity/context use.

On the login node, preflight verifies all three checkpoint update numbers,
source/configuration compatibility, data provenance and filtering geometry.
Missing checkpoints stop the workflow; do not retrain to replace them.

```bash
cd ~/fluid-slice-baseline
git pull
module load pytorch/2.6.0
source .venv/bin/activate
export FINE_DATA="$PWD/runs/pilot/data"
export COARSE_DATA="$PWD/runs/pilot/coarse96-data"
export REFINEMENT_SOURCE_RUN="$PWD/runs/refinement-pilot-61927554"
python3 compare_refinement.py preflight \
  --data "$FINE_DATA" --coarse "$COARSE_DATA" \
  --run "$REFINEMENT_SOURCE_RUN" \
  --out runs/pilot/refinement-compare-check.json
```

After a successful check, the previously used overrun route is:

```bash
export GPU_ACCOUNT=m5401_g
sbatch --account="$GPU_ACCOUNT" --qos=shared_overrun \
  --time-min=00:05:00 --export=ALL scripts/refinement_compare.slurm
```

One GPU allocation, five minutes TOTAL, maximum0.0833 GPU-hours; estimated
standard shared quarter-node equivalent0.0208 node-hours. Actual wall usage and
charges require scheduler accounting. The launcher records budget, environment,
source commit and submitted job settings, verifies the CPU preflight and
checkpoint hashes, rejects reused outputs, and has no retries. A time limit
leaves completed arm reports/progress intact; do not resubmit automatically.
A five-minute runtime is a cap, not a CUDA runtime guarantee.

Outputs: `runs/refinement-compare-JOBID/reports/comparison.json`, `summary.md`,
`comparison.png` and six arm directories containing their detailed evaluations.
To return the reports (replace JOBID):

```bash
tar -czf refinement-compare-JOBID-reports.tgz \
  runs/refinement-compare-JOBID/budget.json \
  runs/refinement-compare-JOBID/reports/plan.json \
  runs/refinement-compare-JOBID/reports/comparison.json \
  runs/refinement-compare-JOBID/reports/summary.md \
  runs/refinement-compare-JOBID/reports/comparison.png \
  runs/refinement-compare-JOBID/reports/update-*/evaluation.json
```

Interpretation: a substantial64→128 change indicates remaining integration
sensitivity; agreement reduces that concern but does not prove convergence.
Improvement from1,000→5,000 updates suggests training progress, without proving
that further training will help. Stable mismatches across both axes motivate
checking residual representation/context use before any new training sweep.
No arm is automatically selected and no downstream job is submitted.

## Fresh-context confirmation and conditioning check (evaluation only)

The saved-checkpoint comparison61986835 found3,000 updates better than1,000 or
5,000 for residual spectra on the eight matched contexts. At3,000 updates,
Euler64/128 residual energy ratios were0.839/0.866 and relative spectral L1
errors0.176/0.156. Doubling sampling steps modestly improved overall error but
increased the finest-band excess3.13→3.96. This is selection on validation,
not evidence of generalization or a justification for more training.

`confirm_refinement.py` freezes checkpoint-3000.pt and Euler64. It selects32
additional validation plane indices spread across the remaining eligible set,
excluding the prior eight generated-context indices and the first eight planes
used by the fixed training-time validation-loss probe. Noise seeds6242–6273
replace4242–4249. These are new planes/noises within the same provisional split,
not independent snapshots, a new training seed, or reserved test evaluation.
The plan includes time, slice and snapshot-group labels for each context.

Eight contexts from the32 receive an extra matched evaluation with the context
input permuted cyclically by half the subset. Output coarse carrier and initial
noise remain identical in each pair. Only the context passed to the network
changes; the coarse carrier remains the original real field, so the comparison
cannot be explained by a trivial change in the output's large structures.
The report keeps all32 results separate from the matched-eight correct/shuffled
comparison, retaining per-context spectra and physical residual response RMS.
A teacher-forced t=.5 probe uses the same residual/noise state and target
velocity with correct versus shuffled conditioning. A response establishes
sensitivity; a lower correct-context prediction error is supporting evidence of
context usefulness at that state. Neither proves conditional distribution
fidelity or end-to-end generated-coarse performance. Aggregate spectrum
agreement alone cannot show that the model uses conditioning usefully.

Run the CPU data/checkpoint/geometry preflight before requesting a GPU:

```bash
cd ~/fluid-slice-baseline
git pull
module load pytorch/2.6.0
source .venv/bin/activate
export FINE_DATA="$PWD/runs/pilot/data"
export COARSE_DATA="$PWD/runs/pilot/coarse96-data"
export REFINEMENT_SOURCE_RUN="$PWD/runs/refinement-pilot-61927554"
python3 confirm_refinement.py preflight \
  --data "$FINE_DATA" --coarse "$COARSE_DATA" \
  --run "$REFINEMENT_SOURCE_RUN" \
  --out runs/pilot/refinement-confirm-check.json
```

After preflight passes, the previously working account/QoS route is:

```bash
export GPU_ACCOUNT=m5401_g
sbatch --account="$GPU_ACCOUNT" --qos=shared_overrun \
  --time-min=00:05:00 --export=ALL scripts/refinement_confirm.slurm
```

One GPU, five minutes TOTAL, maximum0.0833 GPU-hours, standard shared quarter-node
estimate0.0208 node-hours. It covers32 correctly conditioned samples plus eight
matched shuffled-conditioning samples and their teacher-forced probes. No
training, arrays of jobs, retries, or automatic downstream submissions. Actual
job wall time/charges require scheduler accounting. A cap is not a measured
runtime guarantee. Missing checkpoint/stale preflight/account mismatch stop the
workflow. Partial per-context results survive an interrupted evaluation.

Outputs: `runs/refinement-confirm-JOBID/reports/{confirmation.json,summary.md,
spectra.png,conditioning.png,plan.json}` plus top-level budget/provenance.
Return the compact report bundle (replace JOBID):

```bash
tar -czf refinement-confirm-JOBID-reports.tgz \
  runs/refinement-confirm-JOBID/budget.json \
  runs/refinement-confirm-JOBID/reports/plan.json \
  runs/refinement-confirm-JOBID/reports/confirmation.json \
  runs/refinement-confirm-JOBID/reports/summary.md \
  runs/refinement-confirm-JOBID/reports/spectra.png \
  runs/refinement-confirm-JOBID/reports/conditioning.png
```

Inspect fresh residual quality, band-specific excess/deficits, and the matched
conditioning response/probe before deciding on generated coarse context. No
threshold is retrospectively declared a pass, no extra training is authorized
by this script, and a positive confirmation cannot remove the coarse model's
first-shell and mean biases.

## Autonomous confirmation review and spatial coupling diagnostic

Job62000202 completed in63 scheduler seconds. On32 additional planes spanning29
snapshot rows, checkpoint3000/Euler64 produced residual energy0.932 of real and
relative spectral L1 error0.087. Band ratios48–63/64–95/96–143/144–272 were
0.914/0.987/0.689/2.801. Low-mode errors remained below2.7e-6 normalized units.
On the eight matched conditioning pairs, correct/shuffled spectral L1 was
0.0768/0.0803. Residual output changed by0.508 of correct residual RMS, but
teacher-forced shuffled/correct prediction MSE was only1.025, with correct
conditioning better in5/8 cases. Sensitivity is established in this sample;
useful conditioning/generalization is not yet established. The planes and
snapshot rows are not independence-validated.

The next diagnostic retains saved weights, the32 selected planes and new noise
seeds, and expands the shuffled subset to all32. It additionally measures the
spatial correlation of smoothed planar coarse-gradient energy and residual
energy. The envelope mask retains integer radius<16, and both gradient and
residual energy maps use that same mask. Correct, real, shuffled-to-original and
shuffled-to-donor alignments are reported separately. This is a descriptive
cross-scale organization check, not a full3D strain statistic or a conditional
likelihood. A shift of generated energy toward donor gradients would indicate
context-sensitive organization; correct-context agreement with real alignment
would be supporting evidence only. The teacher-forced probe is retained.

No training is added. The one-GPU/five-minute TOTAL cap (maximum0.0833 GPU-hours)
now covers32 correct and32 matched shuffled samples. CPU preflight:

```bash
python3 confirm_refinement.py preflight \
  --data "$FINE_DATA" --coarse "$COARSE_DATA" \
  --run "$REFINEMENT_SOURCE_RUN" --shuffle-samples 32 \
  --out runs/pilot/refinement-coupling-check.json
```

Submit with the same explicit account and permitted QoS using
`scripts/refinement_coupling.slurm`. Outputs are under
`runs/refinement-coupling-JOBID/reports`. Do not combine the32 correct samples
with the earlier confirmation as if they were independent: context/noise pairs
are intentionally reused to make the diagnostic reproducible. No automatic
training or generated-coarse experiment is triggered by completion.

## Training-fitted Gaussian cross-spectral null (CPU)

`coarse_null.py` fits the joint complex Fourier covariance of the three physical
velocity components using coarse training planes only. It draws a real
multichannel Gaussian fluctuation field with that covariance and independently
bootstraps a joint training plane-mean vector. Correlations between means and
fluctuations, non-Gaussian phase structure and temporal dynamics are not fitted.
This null is a reference for what spectra alone can establish: second-order
agreement is built into its training prior, not evidence of learned turbulence.

The report compares real validation and64 null fields using spectra, plane-mean
spread, marginal flatness and periodic increment flatness at several grid
separations in both planar directions. Flatness is computed componentwise from
pooled second/fourth moments, not an average of per-plane ratios. No test data
are opened and no neural model is trained. The diagnostic limits grid size and
sample count to keep CPU work bounded. Reserved test data stay unused.

```bash
python3 coarse_null.py --data "$COARSE_DATA" \
  --out runs/coarse-gaussian-null --samples 64
```

Interpret higher-order/phase-sensitive structure in addition to spectra before
calling the current2D combination a useful generator. Null agreement by itself
neither establishes turbulence fidelity nor invalidates flow matching.

## Spatial conditioning result and saved-weight end-to-end composition

Spatial diagnostic62267733 completed in90 scheduler seconds. Across32 matched
contexts, mean smoothed coarse-gradient/residual-energy correlation was0.750
for real detail and0.575 for correctly conditioned generated detail. Shuffling
reduced generated alignment with the original carrier to0.008 and produced
0.567 alignment with the donor context. Teacher-forced correct conditioning
improved MSE in26/32 pairs; shuffled/correct aggregate MSE was1.028. These
controlled results support context-dependent spatial organization in this
refiner; the weaker-than-real alignment and finest-scale spectral excess remain
limitations. The32-plane set reuses the fresh-context confirmation and is not
an independent replication.

The CPU Gaussian null matches fitted second-order structure by construction,
but real validation x-increment flatness at one coarse grid step was4.55/5.64/5.80
for u/v/w, versus3.02/3.00/3.02 for the null. Spectral agreement alone therefore
misses higher-order structure present in these planes. These are descriptive
sample statistics in the provisional split, not a test-set claim.

`evaluate_pipeline.py` composes each saved coarse model (training seeds42–44)
with the same saved3,000-update refiner. For each coarse model it draws32
Euler64 coarse fields, reports higher-order coarse features, and refines the
first eight using matched residual noise seeds8200–8207. Coarse noise seeds
7200–7231 match across models. Three coarse seeds sharing one refiner are not
three independently trained pipelines.

The composition decodes coarse normalization into physical units, applies the
same strict radial bandlimit as preparation during Fourier interpolation, then
encodes using fine training normalization. Removed coarse energy is reported.
The refiner adds only residual modes and must preserve the interpolated
carrier's plane means and common low-shell energies within numerical tolerance.
Reports retain matched carrier spectra, so inherited-mode checks do not confuse
different noise subsets or reference populations. Full fields are unpaired
samples, not reconstructions; no pixel-quality claim is made.

Reference full/residual spectra use32 declared validation planes. Coarse
higher-order features use all128 prepared coarse validation fields. All arrays,
normalizations, physical box and checkpoint manifests are checked; no reserved
test data or new training are used. CPU preflight takes explicit paths:

```bash
python3 evaluate_pipeline.py preflight \
  --data "$FINE_DATA" --coarse "$COARSE_DATA" \
  --refiner "$PIPELINE_REFINER" \
  --coarse-checkpoints "$COARSE_CKPT_42" "$COARSE_CKPT_43" "$COARSE_CKPT_44" \
  --out runs/pilot/pipeline-check.json
```

`scripts/pipeline_evaluation.slurm` records provenance and enforces the usual
explicit account, preflight and fresh-output guards. One GPU, five minutes
TOTAL (maximum0.0833 GPU-hours), no retries. Outputs:
`runs/pipeline-evaluation-JOBID/reports/{pipeline.json,summary.md,pipeline.png}`.
The Gaussian reference and new generated coarse features should be compared
alongside inherited low-mode deficits and residual quality before deciding
whether further training is justified.

Reference audit note for pipeline62268398: the original32 fine-reference indices
selected by `linspace` were not balanced over z/time. Their shell1 energy was
1.56265 versus1.21473 for the full128-plane reference (28.6% higher). The original
fine ratios must not be compared directly with coarse ratios from all128 planes;
the refined eight samples are also a subset of each32-sample coarse ensemble.
The matched generated carrier/refined spectra agree to roughly4.2e-11 absolute
in common shells, so no low-mode degradation occurred during refinement.
`audit_reference.py` recomputes the canonical full-validation fine/residual
reference with CPU work only. It agrees with coarse reference shells1–16 to
relative error5.2e-10. Future pipeline evaluations default to all validation
planes (`--reference-samples 0`); the original report remains unchanged and its
corrected metrics are reported separately. No additional GPU generation is
required for this correction.

`phase_surrogate.py` controls an additional statistical concern: pooled increment
flatness can include differences in energy between planes. The surrogate keeps
each real validation plane's means and full component auto/cross spectra, while
randomizing common Fourier mode phases. It reports pooled and per-plane
increment flatness. This tests whether higher-order discrepancies remain after
preserving per-plane second-order statistics, using CPU work only. No neural
training or test data are involved.

## Focused coarse preconditioning candidate

The baseline assessment isolated missing phase-dependent increment structure and
weak low-mode energy in coarse generation, while confirming useful conditional
refinement. `preconditioned_coarse.py` tests a specific representation bundle:
center each physical training plane; fit its joint Fourier covariance C(k)
using training planes only; whiten retained nonzero modes with the pseudoinverse
square root; train the same width32/GroupNorm/circular FlowNet in that centered
latent representation. The standard flow velocity MSE and Euler sampler remain,
but loss units differ from the original physical-normalized task and must not
be compared numerically. Noise, predicted velocity and sampling state are
projected to0<|integer k|<48 on the96 grid.

With A=FFT(x−plane_mean)/N² and L=sqrt(C), the latent field is
IFFT(N L⁺ A); decoding multiplies latent Fourier coefficients by N L.
Target latent modes and initial Gaussian modes have comparable second-order
scales. The codec is fixed before training. Per-plane means are sampled jointly
from the training empirical mean vectors and added independently of learned
fluctuations. Thus mean spread and much spectral structure are fitted-prior
properties, not learned successes; mean/fluctuation dependence is not modeled.
This bundle is not a single-factor causal attribution to one transform.

CPU preparation writes checksummed latent train/validation arrays and the codec,
checks physical retained-mode round trips, and never reads test data. Changing
validation values leaves fitted roots/training means unchanged. Evaluation
compares generated fields with the exact matched Gaussian prior using the same
initial latent noise and sampled mean vector. Increment flatness/phase-sensitive
structure must improve beyond that prior for learned progress to be credible.

One allocation runs training seeds42–44 sequentially for5,000 updates each and
screens saved updates1,000/3,000/5,000 using32 common Euler64 samples. The whole
job is capped at10 minutes/one GPU (maximum0.1667 GPU-hours), no retries. Together
with the two prior five-minute reservations, this reserves0.3333 of the0.5
GPU-hour autonomous-pass cap. Source/codec/data hashes and checkpoints are
recorded; the held-out test split remains unused.

```bash
python3 preconditioned_coarse.py prepare --data "$COARSE_DATA" \
  --out runs/pilot/preconditioned96-data
export PRECONDITIONED_DATA="$PWD/runs/pilot/preconditioned96-data"
# Explicit GPU_ACCOUNT and permitted account/QoS are still required.
sbatch --account="$GPU_ACCOUNT" --qos=shared_overrun \
  --time-min=00:10:00 --export=ALL scripts/preconditioned_coarse.slurm
```

Outputs: `runs/preconditioned-coarse-JOBID/seed-SEED/{train,eval-UPDATE}`.
Checkpoint selection remains exploratory validation selection. A successful
screen would require a separate fresh-noise confirmation and generated-context
composition; no such success is assumed or automatically scheduled here.

`collect_preconditioned.py` audits the complete three-seed/three-checkpoint
screen, requiring identical codec/reference/matched-Gaussian fields and unchanged
generated-array hashes. It checks that mean-prior statistics match the Gaussian
control, and reports average relative increment-flatness error over the declared
separations, both directions and all components. This descriptive score is
reported alongside spectra and the complete per-case features; it does not
select a checkpoint automatically or establish test-set performance.

The preconditioning screen62270226 completed in374 allocated GPU-seconds. All
three seeds produced stronger non-Gaussian increment statistics than their
matched Gaussian priors. At1,000 updates, increment-flatness error was
0.063/0.107/0.117 versus0.250 for the common Gaussian control; first-shell energy
ratios were0.803/0.994/0.995. At5,000 updates flatness error improved further,
but low-mode/spectral quality deteriorated for two seeds. This is a trade-off,
not evidence that the final checkpoint should be selected automatically.

For fresh-noise confirmation the common1,000-update checkpoint is frozen for
all three seeds, rather than choosing a different favorable checkpoint per
seed. `scripts/candidate_pipeline.slurm` compares these three models against
the three original white-noise models. Each draws32 new coarse samples with
seeds10200–10231 and refines eight with residual seeds11200–11207. All128
validation reference planes are used. This confirms new Monte Carlo draws,
not independent validation data or independent refiner training.

The pipeline evaluator requires the exact preconditioning codec when loading
these checkpoints, decodes latent states to physical fields before fine
normalization, records method/update tags, and saves checksummed coarse sample
arrays for phase-control audits. Legacy checkpoints still use their original
white-noise sampler. The confirmation is one GPU/five minutes total, no training
or retries. Total conservative reservations then reach0.4167 of the0.5 GPU-hour
pass cap. A positive screen is not assumed to transfer to generated-context
refinement or fresh noise.

Fresh-noise confirmation62273655 completed in133 allocated GPU-seconds. The
frozen1,000-update preconditioned candidate improved average increment-flatness
error0.206→0.097 versus the original three models and generated-context spatial
alignment0.306→0.507 (real full-validation0.745). Coarse first-shell ratios were
0.762/0.979/0.972 versus0.601/0.558/0.531. Phase-scrambling generated fields while
retaining exact spectra removes their enhanced per-plane increment flatness,
supporting a learned phase-dependent improvement beyond fitted Gaussian priors.
Seed42's spectral deficit and missing mean/fluctuation dependence remain. The
final assessment, resource accounting and limitations are in RESEARCH_STATUS.md.
No additional allocation or training was launched after this confirmation.

## Second autonomous pass: frozen-model temporal assessment

The candidate and priors are frozen before examining new reference fields.
Two unused windows170–190 and210–230 are selected from the existing inventory,
16 equal physical-time bins each, with all four original z planes per snapshot.
This gives64 planes per window and avoids the complete original train40–100,
validation110–130 and reserved test140–160 intervals, including their10-unit
engineering guard gap. New windows are assessment data, not a statistically
independence-validated test set. No original normalization or Fourier prior is
refitted. Seed42's deficit will first be diagnosed with saved weights and
matched sampler controls, not additional training.

`temporal_assessment.py` freezes snapshot identities before reading velocity
fields, verifies actual coordinates against the original training-file header,
reads a single contiguous variable/time volume at a time, retains the four
planned planes, and exports physical fine/coarse arrays with hashes. The256MB
component-buffer bound follows the384-cubed float32 source layout; all channels
are not cached as full volumes. Before-storage common-shell preservation is
checked in float64 with a tiny total-energy floor for empty synthetic shells.
Partial progress is retained; reused output roots are rejected.

Raw extraction uses one CPU-only allocation, four requested CPUs,8GB memory,
ten-minute maximum. It reserves no GPU. A shared CPU admission test is used
before submission; exhausted CPU allocation can use the permitted overrun QOS
instead. CPU and GPU pools are distinct and scheduler limits are documented in
[NERSC's queue policy](https://docs.nersc.gov/jobs/policy/). The pass ledger records
CPU preparation separately from the0.5 GPU-hour cap. No automatic job retries.

```bash
python3 temporal_assessment.py plan --inventory runs/pilot/inventory.json \
  --source-manifest runs/pilot/data/manifest.json \
  --out runs/pilot/temporal-assessment-plan-20261130.json
```

`ASSESSMENT_PLAN`, `FLUID_DATA_ROOT` and an explicit `CPU_ACCOUNT` are required by
`scripts/temporal_prepare.slurm`. The plan is selected from coordinate metadata,
not from measured energy or favorable model outcomes. Original reserved-test
velocity fields remain unopened.

The observed CPU admission estimates were impractical for this pass (overnight
for a whole CPU node and much later for the small shared pool). No CPU job was
submitted. The selected execution route is therefore a single shared GPU job
capped at ten minutes, combining bounded CPU extraction and saved-weight
assessment. The GPU is reserved during extraction; this is explicitly charged
against the pass's conservative GPU-hour cap and recorded separately in stage
timings. Future fields are cached for reuse, so extraction is not repeated for
each sampler or model.

`assess_frozen_temporal.py` verifies the frozen first-pass checkpoint/codec
checksums and the newly prepared field hashes. It compares primary coarse
seeds42–44 at1,000 updates, plus a clearly labeled seed42/5,000 diagnostic,
with matched Gaussian noise16200–16231. Samplers are Euler64/128/256 and
Heun32/64; Heun32 and Euler64 have the same number of model evaluations.
Batched evaluation uses the same batch size and noise across all solver arms.
Original-validation and both future references are reported separately.

First-shell linear gain relative to each draw's own Gaussian prior is a
transport diagnostic, not a fit against paired ground truth. It can distinguish
near-scalar low-mode gain changes from larger phase changes but does not
establish a causal architectural explanation. No post-hoc amplitude correction
is applied to generated fields.

Conditional transfer uses real coarse contexts from four evenly spaced
snapshots per future window, all four z planes (16 contexts/window), noise
14200–14231, and the frozen3,000-update refiner. Residual comparisons use exactly
those same16 reference contexts. Whole-window references and reused previous
unconditional pipeline spectra are separately labeled, preventing the prior
reference-population mismatch. No model/normalization/prior is fitted on these
windows, and no original reserved-test fields are read.

The execution script is `scripts/frozen_temporal.slurm`. It records CPU-extraction
and mixed assessment wall times, source commit, scheduler settings and the
full ten-minute/one-GPU reservation (maximum0.1667 GPU-hours). The original
CPU-only preparation script remains available for future workflows
with practical CPU admission; its configured bound is ten minutes. No automatic
retries or further training are triggered by completion.

Storage correction: job62306740 failed after22 allocated seconds because the
home filesystem rejected writable NumPy maps, before extracting velocity
fields. Working arrays now default to `$SCRATCH/fluid-slice-baseline/` and a
tiny writable-map round trip runs on the compute node before extraction.
Small provenance and JSON reports are copied to the home run folder on exit;
large arrays remain in scratch and are subject to scratch retention policy.
The failed attempt remains in the resource ledger. The corrected run keeps
the same frozen selection, weights, priors and ten-minute bound.

The frozen assessment completed as62308904 (source c2caf30). See
`RESEARCH_STATUS.md` and `results/temporal-assessment-20261130.json` for outcomes.
For a subsequent preconditioned coarse-only evaluation, use
`--method heun --steps 32`. For end-to-end evaluation using only preconditioned
coarse checkpoints, use `--coarse-method heun --coarse-steps 32 --steps 64`.
This keeps the refiner at64 Euler steps while the coarse stage uses64 model
evaluations. Historical defaults remain Euler64; the latest coarse comparison
does not claim a new Heun end-to-end confirmation.

## Analytic Gaussian bridge residual screen: predeclared November 30

The matched Heun study found persistent low-mode attenuation in the frozen
preconditioned generator. Test whether explicitly providing a known Gaussian
velocity reduces the burden on the learned field. For independent equal-
covariance Gaussian endpoints Z and Y, Xt=(1-t)Z+tY has variance factor
s(t)=(1-t)^2+t^2, and E[Y-Z|Xt]=((2t-1)/s(t))Xt. Integrating that Gaussian-only
velocity returns the initial distribution at t=1. This formula is derived
directly from Gaussian conditional moments and is covered by synthetic tests.
The general conditional vector-field regression framework is described in
[Lipman et al., Flow Matching for Generative Modeling](https://arxiv.org/abs/2210.02747).
This is an exploratory parameterization change, not a claim of a novel method
or a demonstrated variance-reduction result.

Three fixed arms: unchanged standard initialization; zero output head without
the analytic term; zero output head plus the analytic Gaussian velocity. The
last two share identical initial backbone weights. All arms use the same
training examples, translations, random noise/time draws, optimizer, 1,000
updates, width32 and training seeds42/43/44. The zero-head arm separates the
initialization effect from the analytic term. Compare generated statistics,
not falling loss alone; t=.5 validation is a limited diagnostic because the
analytic velocity vanishes at that time. Training schedule and final RNG hashes
must match within each seed.

Reuse the exact prior and original128-plane validation reference. Draw32 matched
generation seeds20200–20231 with Heun32,64 model evaluations. Record shell1
energy ratio, full spectrum L1, increment-flatness error, and per-plane flatness
before/after exact-spectrum phase scrambling. A Gaussian-only matched prior
remains the baseline; fitted spectra are not learned success. No future-window
selection, reserved-test access, refiner training, or automatic checkpoint
replacement. Report all nine arm/seed results even if negative. A screen result
would still require fresh-noise and later-window confirmation before adoption.

Use a single ten-minute one-A100 allocation, no automatic retries. Its0.1667
GPU-hour reservation plus the preceding two attempts'0.3333 reaches the same
November30 conservative0.5 GPU-hour cap. Actual completed usage is accounted
separately. Scripts: `gaussian_bridge_screen.py`, `scripts/gaussian_bridge.slurm`.

Screen decision rule: call an arm promising for confirmation only if its mean
spectral L1 is lower without a worse mean increment-flatness error than the
matched standard arm, with spectral improvement in at least two of three
training seeds. Examine all component-wise phase controls and seed-level
trade-offs regardless of this descriptive rule. Passing is not adoption or
statistical significance; a spectral gain achieved by reverting to Gaussian
structure does not resolve the research objective.

### Cached-data mean/fluctuation dependence audit

`audit_mean_dependence.py` verifies original coarse train/validation array hashes
and uses local CPU only. Compute M=0.5|plane mean velocity|² and
F=0.5 spatial mean|velocity-plane mean|². Record paired energy correlation,
snapshot-group averages, lag-one descriptive correlations, and the exact
product-marginal prediction Var(M+F)=Var(M)+Var(F). This is contrasted with the
observed paired total variance. Circular time shifts retain z grouping and are
descriptive controls, not calibrated null tests. A synthetic fixed-total-energy
example and enumeration of its independent product verify the decomposition.
No independent sampling claim, original test access, fit, or GPU allocation.

The screen completed as62310067 (0:0,166 one-A100 allocated seconds). Its
pending time limit was shortened to five minutes using previous measured
training rates, while retaining the full original ten-minute reservation in
the cap ledger. Neither alternative passes the predeclared criterion. The
Gaussian bridge is not adopted; the zero head's average improvement masks a
spectral gain in only one of three seeds. All nine results and phase controls
are retained in `results/gaussian-bridge-20261130.json`. No longer-training
sweep or end-to-end claim is made. Mean-conditioned coarse generation is the
next motivated comparison based on the separate cached-data dependence audit.
