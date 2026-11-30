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
