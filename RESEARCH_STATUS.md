# Research update: November 30, 2026

**The coarse-to-fine prototype retains useful structure on two later simulation
windows. Keep this direction, use Heun32 as the next coarse sampling control,
and focus the next training comparison on the remaining lowest-mode deficit.**
There is no evidence here that the combination should be abandoned. There is
also a substantial remaining gap to the real statistics.

![Frozen temporal assessment](figures/assessment-20261130.png)

## Follow-up: initialization helps one seed, not a robust Gaussian-bridge fix

A paired three-arm comparison is now complete: standard initialization, a zero
output head, and a zero output head plus analytic Gaussian velocity. Each arm
used the same three training seeds, training examples/translations/noise/time
draws, frozen training-only Fourier prior, 1,000 updates and 32 new matched draws
with Heun32. Training schedule and final RNG hashes match within each seed.
Only the original validation reference was used; no later-window fields were
read for this screen. All nine models and their controls are reported.

| Training parameterization | Mean spectral L1 | Mean increment-flatness error | Seeds with lower spectral error than standard |
|---|---:|---:|---:|
| Standard |0.106|0.096|—|
| Zero output head |0.080|0.088|1/3|
| Gaussian velocity + zero output head |0.139|0.117|1/3|

The zero head improves both average scores, but its spectral improvement comes
from seed 42: first-shell energy/real rises from 0.757 to 0.947. For seed 43 it
falls from 1.042 to 0.841, and for seed 44 from 1.071 to 0.929; spectral L1 worsens
in both. The analytic term worsens spectral L1 relative to the zero-head control
in all three seeds. Thus neither alternative passes the predeclared requirement
of lower average spectral error, no worse average flatness error, and spectral
improvement in at least two seeds. This is a descriptive screening rule, not a
significance test. We retain the existing prototype and do not promote the
best-looking seed or the average alone.

All arms still show phase-dependent structure: mean per-plane one-cell increment
flatness is roughly 4.0–5.0 and falls near 3 after exact-spectrum phase scrambling.
The failed Gaussian-bridge screen does not imply that analytic baselines cannot
work with other training lengths or designs. It shows no robust benefit in this
fixed 1,000-update comparison. No longer-training sweep was launched.

[Paired comparison figure](figures/gaussian-bridge-20261130.png) ·
[All nine compact results](results/gaussian-bridge-20261130.json).
The scripts are `gaussian_bridge_screen.py` and `collect_gaussian_bridge.py`.
The data-dependence audit below now motivates mean-conditioned fluctuation
sampling as a concrete next experiment. It is a separate issue from the
centered low-mode deficit; that deficit remains unresolved.

Job 62310067 completed 0:0 in 166 one-A100 seconds. Its pending wall limit was
reduced from ten to five minutes using measured training runtimes; the original
ten-minute reservation is still counted conservatively. Including the two
earlier attempts, November 30 actual usage is 393 GPU-seconds, 0.1092 GPU-hours;
full original reservations total the 0.5 GPU-hour cap. No further GPU allocation
was submitted. The new CPU audit uses local prepared arrays with verified
source hashes. **All 93 tests pass.** Current evidence and ledger are under
`runs/bridge-screen-20261130/`; raw screen report SHA256 is recorded in the
committed compact results. Source commit for the GPU comparison: `4093b26`.

## Frozen temporal assessment

The models, normalization, Fourier prior and 1,000-update checkpoint choice were
frozen before reading fields from times 170–190 and 210–230. Each window contains
16 preselected snapshots with four z planes each,64 planes total. The original
reserved test interval 140–160 was not read in this pass. These new windows are
now assessment/validation data, rather than an untouched final test set.

| Reference | Mean increment-flatness error, three models | Matched Gaussian control |
|---|---:|---:|
| Original validation |0.101|0.250|
| Later170–190 |0.099|0.245|
| Later210–230 |0.105|0.254|

These use Euler64 with 32 new, matched generation seeds16200–16231. The prior and
models receive exactly the same latent noise and bootstrapped mean vectors.
Lower error is better. All three learned models beat the Gaussian control in
both later windows. The previous phase-randomization experiment remains the
separate evidence for phase-dependent structure; it was not repeated here.

## What the solver comparison resolves

| Frozen coarse training seed | Euler64: first shell / original val | Heun32 | Heun64 |
|---|---:|---:|---:|
|42|0.696|0.733|0.734|
|43|0.889|0.929|0.930|
|44|0.955|0.995|0.997|

Euler64 and Heun32 both use 64 model evaluations. Heun32 reduces spectrum L1 for
all three seeds, with almost unchanged increment-flatness error. Doubling Heun
steps has little additional effect. Recommend **Heun32 for subsequent coarse
sampling comparisons**, retaining Euler64 as the historical control. This is a
coarse-model result; a new complete Heun-sampled end-to-end confirmation has not
been run. The refiner stays at Euler64.

Seed 42's deficit survives solver convergence. Its first-shell real linear gain
relative to its own Gaussian initialization is 0.834 under Heun32; the scalar
projection accounts for 91.5% of its output first-shell energy. This describes
transport shrinkage, without proving a cause in the architecture or objective.
The matched prior itself has first-shell energy 0.965 of the original reference.
A saved 5,000-update seed 42 checkpoint reaches 0.772 under Heun32 and improves
spectrum L1 to 0.164, but still misses the energy. This exploratory diagnostic
does not replace the common frozen 1,000-update candidates. Longer training or
more sampling steps alone are not reliable fixes across seeds.

## Conditional transfer and data limits

The frozen 3,000-update refiner was supplied real coarse contexts from four
snapshots in each later window, 16 fields per window. Reference residuals use
those exact same fields.

| Later window | Generated / real residual energy | Residual spectrum L1 | Generated alignment | Real alignment |
|---|---:|---:|---:|---:|
|170–190|0.850|0.163|0.596|0.749|
|210–230|0.891|0.124|0.594|0.741|

Alignment is correlation between smoothed planar coarse-gradient energy and
detail energy. It is not a conditional likelihood or a full 3D strain statistic.
The maximum normalized low-mode change is 2.4e-6. Thus conditioning still organizes
detail at later times, while its strength and residual energy remain imperfect.
This experiment supplies real coarse fields; it does not establish new-window
end-to-end generation quality by itself. Comparisons of the previously saved
unconditional pipeline spectra to the new references are explicitly labeled
as reused draws in the full report.

The new window-mean first-shell energies are 0.980 and 1.058 times the original
validation value. This modest aggregate shift does not explain seed 42's much
larger persistent deficit. However, within-window snapshot energies vary
substantially. Descriptive lag-one correlations are 0.54 and 0.42 at the selected
roughly 1.25-unit time spacing, with only 16 snapshots per estimate. Four z planes
share each snapshot. These are correlated observations from one trajectory;
we have not established independence, stationarity, effective sample size or
confidence intervals. The original 10-unit guard gap is not validated by these
numbers. Snapshot-level results are retained for a future correlation audit.

A follow-up local CPU audit now measures a concrete limitation of the
independently bootstrapped mean prior. Mean-flow energy and centered fluctuation
energy have per-plane correlations of **-0.340 in training and -0.259 in
validation**. Holding both observed energy marginals fixed but making them
independent would increase total-energy standard deviation from 0.408 to 0.486
in training and from 0.420 to 0.466 in validation, approximately 19% and 11%. This
is an empirical product-marginal calculation, not a measurement of the current
generator's total-energy error. It establishes a joint statistic that the
factorized prior cannot reproduce while matching both marginals. It does not
explain seed 42's separate centered-fluctuation spectrum deficit.

![Real-data mean/fluctuation coupling](figures/mean-dependence-20261130.png)

The four-plane snapshot averages show stronger anticorrelation, but the current
generator samples individual planes and is not a joint multi-plane simulator.
Strong temporal autocorrelation also prevents treating the planes or snapshots
as independent observations. No calibrated significance claim is made. A
future mean-conditioned coarse flow, sampling a training mean first and
conditioning the fluctuation generator on it, is now a motivated comparison;
it has not been trained or validated. The audit code is
`audit_mean_dependence.py`; compact metrics and input hashes are in
`results/mean-dependence-20261130.json`. These remain XY velocity cuts of 3D
simulation fields, not a 2D fluid dynamics simulator or a 3D scalability result.

## Implemented next step and resource accounting

`preconditioned_coarse.py` now supports `--method heun --steps 32`, with Euler
still the default for historical reproducibility. `evaluate_pipeline.py` accepts
`--coarse-method heun --coarse-steps 32 --steps 64`, so the refiner retains its
own 64 steps. Coarse overrides are restricted to preconditioned checkpoints.
The assessment and evaluation tools share one projected sampler implementation.
Analytic Gaussian transport tests compare Heun32 with Euler64, and the pipeline
smoke test checks Heun coarse sampling with separate refinement steps and
preserved low modes.

No new training was needed. The next justified training experiment is one small,
matched comparison that explicitly targets lowest-mode learning while retaining
the Gaussian and phase controls. An analytic Gaussian bridge control variate
or low-mode loss balancing are hypotheses to compare, not demonstrated fixes.
Use the original validation window for selection, then predeclare a genuinely
new assessment block. Do not tune indefinitely on these newly opened windows.

Job 62308904 completed 0:0 in 205 allocated A100 seconds: 134 seconds extraction,
57 seconds mixed reference/GPU assessment, plus startup/teardown. Job 62306740
failed after 22 seconds when the home filesystem rejected writable arrays,
before velocity extraction. Moving the working arrays to scratch and checking
a tiny writable map on the compute node fixed that failure. Both attempts are
counted: **227 allocated GPU-seconds, 0.0631 GPU-hours**. Full requested
reservations total 0.3333 of the 0.5 GPU-hour cap. No CPU allocation was submitted,
no training ran, and no further GPU job was launched for this assessment.

Working arrays remain at
`/pscratch/sd/t/tak86/fluid-slice-baseline/frozen-temporal-62308904/`.
Small reports/provenance also reside at
`~/fluid-slice-baseline/runs/frozen-temporal-62308904/` on Perlmutter. Scratch
arrays are temporary working storage. Locally, full reports, preparation
checksums, timing and ledger are under `runs/autonomous-20261130/`.
The assessment source commit is `c2caf30`; assessment JSON SHA256 is
`6adb51a959502826641985fe5aaef656d2f34e5a7768cdb4bb9d53f0feff5eaa`.
Committed compact metrics are in
[`results/temporal-assessment-20261130.json`](results/temporal-assessment-20261130.json).
Rebuild the figure and summary with `collect_frozen_temporal.py` using the full
assessment JSON and ledger. The original first-pass results follow below.

---

# 2D fluid generation: autonomous research pass started November 29, 2026

**The 2D coarse-to-fine direction is viable as a research prototype.** A focused
coarse preconditioning candidate improved non-Gaussian structure in all three
training seeds, and the improvement survived fresh generation noise and
end-to-end refinement. The current result supports continuing this direction;
it does not establish a fully validated turbulence generator or 3D scalability.

![Confirmed validation results](figures/assessment-20261129.png)

## Confirmed improvement

The final confirmation froze the same 1,000-update candidate checkpoint for all
three coarse training seeds. It drew 32 new coarse samples per model and refined
eight per model, comparing against the original three white-noise models with
the same new noise seeds. All 128 validation planes supplied the common
reference. Three coarse seeds share one 3,000-update refiner; they are not three
independent pipeline replications.

| Fresh-noise metric | Original | Candidate |
|---|---:|---:|
| Mean relative increment-flatness error |0.206|0.097|
| Mean coarse/detail energy-envelope alignment, generated contexts |0.306|0.507|
| First-shell energy / real, coarse seed 42 |0.601|0.762|
| First-shell energy / real, coarse seed 43 |0.558|0.979|
| First-shell energy / real, coarse seed 44 |0.531|0.972|

Increment-flatness error averages relative errors across separations 1/2/4/8/16,
both planar directions and u/v/w. Its reduction is about 53%. Real full-validation
coarse/detail alignment is 0.745, so an important gap remains. These are
descriptive validation statistics, not confidence intervals or an independent
test result. Seed 42 also retains a substantial low-mode deficit.

| Coarse training seed | Original spectral L1 | Candidate spectral L1 | Original flatness error | Candidate flatness error |
|---|---:|---:|---:|---:|
|42|0.300|0.247|0.214|0.067|
|43|0.294|0.035|0.202|0.105|
|44|0.295|0.038|0.202|0.119|

## What changed and what was learned

The candidate keeps the small width 32/GroupNorm/circular FlowNet and the standard
flow-matching objective. A training-only joint Fourier covariance transforms
centered coarse fields into a whitened representation. Noise, velocity and
sampling state retain 0<|integer k|<48. The model learns centered fluctuations in
that representation; a fixed decoder returns physical fields. Joint plane-mean
vectors are independently bootstrapped from training planes.

This is a **representation/mean-prior bundle**, not an isolated causal test of
one factor. Spectral calibration and mean spread are partly supplied by the
fitted prior and must not be credited to neural learning. Mean/fluctuation
dependence is not modeled. Latent prediction loss has different units from the
original task and cannot be compared numerically with its loss.

The learned gain is supported by controls beyond fitted spectra. The matched
Gaussian prior uses exactly the same initial latent noise and sampled plane
means as the model. In the screen its increment-flatness error was 0.250;
the learned 1,000-update checkpoints achieved 0.063–0.117. Later training often
improved flatness further while damaging spectral quality, so the final
checkpoint was not automatically selected.

A separate fresh-noise phase audit preserves every generated plane's means and
full component auto/cross spectra while randomizing common Fourier mode phases.
Candidate mean per-plane one-cell increment flatness is approximately 4.0–4.7
across seeds/components and falls to about 3 after phase randomization. The
original models remain around 3.1–3.3. Real per-plane means are 4.44/5.54/5.62 for
u/v/w and fall to about 3 under the same control. Thus the improvement includes
learned phase-dependent structure, not just altered plane means, between-plane
energy variation or a fitted second-order spectrum.

## Why retain conditional refinement

A matched 32-pair ablation held the output coarse carrier and initial noise
fixed, changing only the context passed to the refiner:

| Spatial coarse-gradient/residual-energy alignment | Mean correlation |
|---|---:|
| Real coarse field with real detail |0.750|
| Correct coarse context with generated detail |0.575|
| Shuffled conditioning: detail against original carrier |0.008|
| Shuffled conditioning: detail against donor context |0.567|

Detail follows the donor when conditioning is shuffled. Correct conditioning
also improves teacher-forced t=.5 error in 26/32 cases, with an aggregate 2.8%
MSE advantage. This supports useful context-dependent organization, not full
conditional likelihood fidelity. The envelopes retain integer radius<16 and
use planar gradient energy, not full 3D strain.

With generated candidate contexts, the complete pipeline now reaches 0.507
alignment versus 0.306 with original contexts. Common low modes are preserved
numerically; refinement cannot repair deficient modes supplied by a coarse
model. Candidate residual energy on the fresh end-to-end samples is 0.884–0.909
of real, and residual spectral L1 is 0.100–0.128. Not every metric improves for
every seed; the finest-scale excess also remains.

## Reference audit and scope

The initial end-to-end report compared 32 `linspace`-selected fine-reference
planes with all 128 coarse-reference planes. The subset's first-shell energy
was 1.56265 versus 1.21473 for all 128. That comparison could falsely suggest
low-mode degradation during refinement. A CPU audit recomputed the canonical
full reference, matching fine/coarse shells 1–16 to relative 5.2e-10. Future
evaluations and the final confirmation use all 128 reference planes. Original
reports remain unchanged; corrected metrics are retained separately.

The eight refined outputs are a subset of each 32-sample coarse ensemble, so
coarse 32 and refined 8 ratios must not be treated as the same sample changing
energy. Matched carrier/refined spectra agree within numerical tolerance.

This remains exploratory validation on 2D XY fields from 3D turbulence, with
three coarse training seeds and one refiner seed. It is not 2D fluid dynamics,
a temporal simulator, an original 3D pyramid reproduction, or a conservation-law
validation. Temporal independence remains unvalidated; fresh noise is not
fresh independent data. The reserved test split was not read. Learned
mean/fluctuation coupling and memorization have not been established.

## Decision and next work

**Keep the preconditioned 96-grid candidate at 1,000 updates and the projected
3,000-update refiner as the current prototype.** Preserve the original model,
Gaussian prior and phase controls as baselines. The result argues against
abandoning the 2D combination based on the original generator's failures.

Before a larger pyramid or broad training campaign, validate on independently
chosen temporal blocks, investigate seed 42's spectral trade-off, and test the
factorized mean prior's missing dependence on fluctuations. Checkpoints should
be selected with generated spectra, mean spread and higher-order/phase-sensitive
statistics together. Falling prediction loss or attractive full images alone
are insufficient evidence. No further training was launched after confirmation.

## Reproduction and resources

- GPU jobs 62267733/62268398: saved-weight spatial diagnostic and initial pipeline,
 90/82 seconds; job 62270226: three-seed preconditioning screen,374 seconds;
  job 62273655: fresh-noise six-model confirmation,133 seconds. All exited 0:0.
- Scheduler `AllocTRES` confirms one A100 each:679 allocated GPU-seconds total,
  approximately 0.1886 GPU-hours. Full requested reservations totaled 0.4167 of
  the 0.5 GPU-hour pass cap. Queue time consumed no GPU allocation. No retries.
- Queue waiting used a sleeping SSH watcher with no AI/API calls in that script.
  Model/tool resumptions still use account quota; no exact quota or unlimited
  unattended-session guarantee is implied.
- Core code: `preconditioned_coarse.py`, `collect_preconditioned.py`,
  `evaluate_pipeline.py`, `confirm_refinement.py`, `coupling.py`, `coarse_null.py`,
  `phase_surrogate.py`, `audit_generated_phases.py`, `audit_reference.py`.
  Launchers and resource guards are in `scripts/`. All 82 tests pass.
- The checksummed local evidence bundle, verified summaries and resource ledger
  are under `runs/autonomous-20261129/`. Prepared codec:
  `runs/pilot/preconditioned96-20261129`; candidate checkpoints:
  `runs/preconditioned-coarse-62270226/seed-SEED/train/checkpoint-1000.pt`;
  refiner: `runs/refinement-pilot-61927554/train/checkpoint-3000.pt`.
