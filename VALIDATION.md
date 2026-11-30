# Implementation validation

Local CPU validation on 2026-11-07:

- Eight tests passed: training-only normalization, split guards, coordinate
  mismatch rejection, exact periodic roll/tile/stitch identity, global sampler
  updates and seeded shifts, model gradients, spectrum Parseval normalization,
  and detection of relocated seams.
- Synthetic NetCDF smoke completed preparation, three training updates, and two
  fixed/shifted seed pairs. All four samples and their physical-unit metrics,
  per-plane reference diagnostics, paired changes and comparison PNG were saved.
- The smoke model had 30,171 parameters (width 8). Validation loss at t=0.5 was
  2.4543 initially and 2.4411 at update three. This is an execution check only;
  three updates on random data establish no learning or fluid-quality result.
- Shell syntax check passed for the Perlmutter job.
- Exact local Python packages are in requirements-local-tested.txt. Perlmutter
  PyTorch 2.6/CUDA compatibility is not yet tested; preserve its environment and
  rerun tests there before training.

Architecture counts with three velocity channels:

| Width | Parameters |
| --- | ---: |
| 16 | 119,091 |
| 32 | 473,187 |
| 64 | 1,886,403 |
| 128 | 7,532,931 |
| 192 | 16,939,587 |

No real turbulence data were available locally. Physical axis interpretation,
time-coordinate ordering/units, guard-gap adequacy, real-data input speed,
CUDA memory/runtime, and generated turbulence statistics remain unverified.
No real-data split or scientific conclusion is approved by this validation.

Follow-up validation on 2026-11-09:

- Ten tests pass, including deterministic time-coordinate deduplication/bin
  selection and a physically labeled x,y,z storage-to-y,x plane test with
  coordinate-spacing validation.
- Synthetic preparation/training/paired sampling smoke passes after adding
  preparation statistics. Normalized training means are near zero and standard
  deviations near one.
- Manifest construction was checked against a supplied inventory for both a
  small data check and a larger candidate pilot. This uses metadata only; no
  real velocity arrays were read locally. Dataset-specific manifests and the
  supplied inventory remain outside version control.

Diagnostic implementation validation on 2026-11-13:

- Fifteen tests pass. New coverage checks physical-time shift policies, exact
  compatibility with the original 32-step shifted sampler, known-ODE Heun
  accuracy, deterministic time probes and finite seam metrics for single windows.
- All ten diagnostic arms ran end to end on a synthetic-data checkpoint,
  including reports, paired differences, traces, time probes and PNG generation.
  Reports serialize with nonfinite JSON values forbidden in the verification.
- A two-step synthetic training run saved both periodic checkpoints. The screen
  collector consumed a completed synthetic report successfully.
- Both new Slurm scripts pass bash syntax validation. The five-arm training
  array and real-data diagnostic sweep have not been run on Perlmutter here.
  CUDA compatibility, resource requirements and scientific outcomes remain to
  be checked there. Synthetic execution is not evidence of turbulence fidelity.

Window replication launcher validation:

- All six dry-run dispatch tests verify the expected seed/window-arm pairing
  and the shared replication output root without invoking Slurm or training.
- The existing training launcher still defaults to its original array mapping;
  an explicit SCREEN_ARM override lets the replication array reuse it without
  rewriting Slurm environment identifiers.
- Bash syntax checks pass. GPU execution and scientific replication outcomes
  remain to be verified on Perlmutter.

Normalization/boundary factorial implementation validation:

- Forty-one tests pass, including all four forward/backward variants, legacy
  state-dict/default compatibility, identical convolution initialization across
  treatments, periodic edge impulse behavior and roll covariance on the
  four-cell downsampling sublattice, crop-domain guard, twelve array mappings,
  incomplete/mismatched factorial rejection and known interaction arithmetic.
- All four variants completed two synthetic training steps and the full ten-arm
  diagnostic pipeline with finite reports and correct saved model configurations.
- An existing pre-ablation local smoke checkpoint loads strictly in the updated
  model. New launcher shell syntax and Python compilation pass.
- Real 384-square training, 5,000-update stability, circular-padding CUDA backward
  behavior under deterministic mode, GPU memory/runtime and scientific treatment
  effects have not been validated here. No actual factorial was submitted locally.

Learned mean-branch implementation validation:

- Fifty-one tests pass, including legacy defaults/checkpoints, identical backbone
  initialization and parent RNG state across mean modes, exact predicted-output
  mean ownership, ordinary-MSE mean/centered decomposition, finite gradients,
  full-plane sampler guard, six array mappings and collector completeness/settings
  checks. A distribution test detects collapse even at correct mean-flow energy.
- Both implicit and learned variants completed three synthetic training updates,
  all ten sampling diagnostics and an eight-sample mean ensemble. Reports are
  finite, reference plane labels align, and saved configurations load strictly.
- Parameter counts verified: 473,187 control; 477,862 learned branch. Python
  compilation and launcher shell syntax pass.
- The 384-square 5,000-update GPU comparison and 64-sample real-data ensembles
  have not been run locally. Scientific effects, stability, CUDA behavior and
  runtime must be checked on Perlmutter. The synthetic smoke establishes execution
  only; it is not evidence of improved turbulence generation.

Budgeted coarse-pilot implementation validation:

- Fifty-four tests pass. New tests verify Fourier amplitude/phase and DC,
  high-frequency and target-Nyquist rejection, common-shell energy conservation,
  physical spacing/domain preservation, coarse training-only normalization,
  validation-change isolation, provenance, reserved-test isolation, overwrite
  rejection and DC-free low-pass visualization masks.
- A synthetic 384→96 preparation completed; common physical shells1–16 matched
  to relative error below6e-16 before float32 storage. A three-update width8
  training smoke and eight fixed64 samples completed with finite reports,
  two saved generated fields and both visualization artifacts.
- Launcher shell syntax/Python compilation pass. Execution without an explicit
  funded account, or with a different submitted account, fails before module
  loading/training. No job was submitted and no GPU allocation was used locally.
- Real source preparation,5,000-update CUDA execution, actual resource footprint
  and scientific low-k recovery remain to be checked on Perlmutter. This is a
  new coarse single-resolution task, not a validated pyramid or a pure
  resolution-only architectural attribution.

Coarse replication launcher validation:

- Fifty-six tests pass. The new dry-run test checks the two-seed sequential,
  one-GPU,15-minute TOTAL budget plan. Collector tests verify complete matched
  three-seed aggregation and refusal of mismatched manifests/incomplete outputs.
- Shell syntax and Python compilation pass. Missing/mismatched account checks
  fail before module loading or GPU work. No actual GPU job was submitted here.
- The launcher reuses the previously verified training/evaluation settings; real
  seed43/44 outcomes and total job runtime remain to be measured on Perlmutter.

Real-coarse conditional refinement validation:

- All59 tests pass, including analytic amplitude/phase/DC preservation,
  Fourier interpolation/decimation round trips, projector orthogonality and
  differentiability, forced low-mode removal during sampling even for an
  intentionally unsuitable velocity model, conditioning-shape errors, and an
  end-to-end synthetic train/evaluate run. Fine source tampering is rejected;
  the tests run without a reserved test array.
- A separate384→96 synthetic run completed CPU geometry checks, two width4
  training updates and fixedEuler sampling. Maximum stored-context error was
  below5e-8 dataset units; roundtrip/decomposition errors were below7e-16;
  normalized low-mode sampling error was below3e-7. These establish numerical
  geometry and execution only, not learned turbulence quality.
- Launcher shell syntax and Python compilation pass. One GPU, one seed,
  15-minute total cap; no automatic retries. No GPU job was submitted locally.
  CUDA runtime/memory at width32/batch8, convergence after5,000 updates, and
  scientific residual quality remain unverified until the remote pilot runs.

Evaluation-only refinement comparison validation:

- All62 tests pass. A six-arm synthetic comparison executes the same evaluation
  entry point on saved weights with short CPU sampling paths. Checkpoint hashes
  are unchanged afterward; no test array is present or opened.
- Aggregation tests reject incomplete arms, mismatched context/noise pairing
  and coarse-mode preservation failures; analytic fixture spectra verify band
  ratios and paired sampler-change calculations. Preflight rejects checkpoints
  from a different training configuration. Launcher tests verify the one-GPU,
  five-minute evaluation-only plan and account mismatch failure before work.
- Shell syntax, Python compilation and whitespace checks pass. No GPU job was
  submitted locally. The real1,000/3,000/5,000-checkpoint comparison and64/128-step
  CUDA results remain to be measured remotely; the five-minute cap is not a
  measured total runtime guarantee.

Fresh-context/conditioning confirmation validation:

- All66 tests pass. Selection tests exclude prior generated contexts and fixed
  validation-loss planes; verify32 distinct indices, reproducibility, and an
  eight-member derangement with different snapshot groups for the128-plane
  dataset layout. Too few eligible contexts is rejected.
- Analytic context-sensitive and context-ignoring models verify that the paired
  sampler changes only network conditioning while preserving original low modes
  and shared noise. The context-ignoring control produces exactly equal outputs.
- An end-to-end small-grid confirmation evaluates saved weights on fresh planes,
  verifies matched-subset reference spectra and low-mode preservation, leaves
  checkpoint hashes unchanged, runs without a reserved test array, and rejects
  a checkpoint with the wrong update number. These validate execution and
  bookkeeping, not real-data conditional generation quality.
- The launcher dry run verifies one saved3,000-update checkpoint, Euler64,
  32 correct plus8 shuffled samples, one GPU and five minutes total. Account
  mismatch fails before module loading/work. Shell syntax, Python compilation
  and whitespace checks pass. No GPU job was submitted locally; real CUDA
  runtime, fresh-context quality and conditioning effects remain unmeasured.

Spatial coupling diagnostic validation:

- Six focused tests pass across the alignment helper and confirmation workflow.
  Analytic fields with identical spectral content but shifted coarse structure
  produce opposite alignment correlations; constant coarse fields return an
  undefined correlation rather than NaN. Invalid fields are rejected.
- The existing saved-weight confirmation smoke still verifies matched spectra,
  unchanged checkpoints, preserved low modes and reserved-test isolation with
  the new per-context spatial diagnostics. The coupling launcher dry run checks
 32 correct/32 shuffled Euler64 evaluations and the five-minute total cap.
- Python compilation, shell syntax and whitespace checks pass. This validates
  implementation only; real-data spatial organization must be measured remotely.

Gaussian Fourier null validation:

- Two focused tests pass. A rank-one cross-channel Fourier covariance preserves
  exact component phase/amplitude relationships in sampled real fields, seeded
  draws are reproducible, and a400-draw check recovers the analytic variance.
- Increment-flatness diagnostics distinguish a Gaussian field from an
  intermittent synthetic field. No GPU allocation or neural training is used
  by this CPU reference. Real-data null features remain to be measured.

Saved-weight pipeline validation:

- Three focused tests pass. Analytic coarse fields retain physical phase and
  amplitude through interpolation and distinct coarse/fine normalizations.
  An end-to-end synthetic evaluation checks numeric low-mode preservation,
  checkpoint immutability, data/checkpoint mismatch/duplicate-seed rejection,
  and reserved-test isolation. The synthetic run establishes execution only.
- The launcher dry run verifies three saved coarse models,32 coarse samples and
  eight refinements each, Euler64, and one GPU/five-minute total budget. Shell
  syntax, Python compilation and whitespace checks pass. Real composition
  results remain to be measured; no additional training is part of this test.

Canonical-reference and phase-control validation:

- An analytic two-plane reference test verifies full-population averaging and
  exact separation of low/high physical Fourier modes. The remote128-plane
  canonical audit matches prepared coarse common shells to relative5.2e-10.
- The pipeline smoke now exercises the all-validation default explicitly.
  A phase-surrogate test checks exact means and all component cross spectra
  while detecting a change in higher-order spatial structure.
- Five focused pipeline/reference/phase tests pass. No new GPU generation was
  used for these audits. They correct reference bookkeeping, not model outputs.

Coarse preconditioning implementation validation:

- Three focused tests pass: physical codec scaling/phase round trips; training-
  only fit isolation under validation changes; a synthetic prepare/train/sample
  run with finite physical diagnostics and source-checksum rejection; and the
  one-allocation three-seed ten-minute budget plan. No reserved test data are
  present in the synthetic fixture.
- The matched Gaussian reference uses exactly the same latent noise and sampled
  training mean vector as the learned model. Spectral/mean calibration alone
  cannot establish a learned improvement. Real-data behavior remains unmeasured
  until the bounded screen completes.

Mixed-method fresh-noise pipeline validation:

- Four focused pipeline tests pass. The synthetic end-to-end test now composes
  both a legacy white-noise checkpoint and a preconditioned checkpoint sharing
  a training seed, requires the exact codec, verifies physical decoding and
  preserved low modes, and records the new coarse/residual seed ranges.
- The candidate launcher dry run freezes1,000 updates and10200/11200 noise bases,
  six coarse models and one five-minute GPU allocation. Shell syntax and Python
  compilation pass. No real confirmation result is inferred from these tests.

Completed autonomous-pass validation:

- All82 tests pass on the final implementation. Real GPU jobs exited0:0 and
  canonical references, generated-array hashes, frozen checkpoint versions,
  fresh noise ranges, phase-control spectra and physical low-mode preservation
  were audited. Four allocations used679 one-A100 seconds (0.1886 GPU-hours).
- Fresh-noise confirmation uses all128 validation references. This confirms the
  measured prototype gains, not statistical independence,3D dynamics, physical
  conservation, temporal fidelity or test-set generalization.

Unused temporal-window extraction validation:

- Three focused tests pass: exclusion of entire original windows and guard gaps,
  deterministic physical-time selection, traversal/count failures, raw NetCDF
  XY-axis mapping, coordinates, physical units, balanced z-plane counts and
  common-shell preservation. The original reference file in the fixture has
  coordinates but no velocity variables, demonstrating that old/train/test
  fields are not read during new-window extraction. No normalization is fitted.
- The CPU launcher dry run verifies zero GPUs and a ten-minute bound. Python
  compilation, shell syntax and whitespace checks pass. Actual extraction
  performance and later-window model results remain to be measured remotely.

Frozen temporal/sampler assessment validation:

- Seven focused tests pass across raw extraction and assessment. Euler/Heun
  samplers are checked against exact Gaussian transport; matched-cost Heun32
  has substantially smaller numerical error than Euler64. Invalid solvers,
  altered arrays/source manifests and incomplete metadata are rejected.
- A complete synthetic IO/provenance/conditional-inference smoke exercises
  20 declared coarse solver cases with mocked coarse trajectories (whose
  mathematics is tested separately), two future windows and unchanged frozen
  checkpoint hashes. It runs without a test array. Physical prediction quality
  is not established by this smoke.
- Launcher tests verify frozen weights, no prior refit, the declared new noise
  ranges, one GPU and a ten-minute total cap. Compilation, shell syntax and
  whitespace checks pass. Real later-window/sampler outcomes are unmeasured.

## November 30 frozen temporal and sampler assessment

All 89 tests pass after adding the unused-window selection/extraction and
frozen assessment checks. Analytic Gaussian transport checks Heun32 against
Euler64 at equal model evaluation counts; the shared sampler projects every
stage. The pipeline smoke test additionally runs Heun coarse sampling with a
separate refiner step count and verifies preservation of supplied low modes.

Completed job62308904 assessed two fixed later windows without refitting the
training prior, normalization or weights. Original reserved test fields were
not used. New windows are now validation/assessment data. Their16 selected
snapshots each are correlated, and four z planes share each snapshot. Results
are descriptive; neither independent test performance nor temporal stationarity
is established. Before-storage common-shell geometry errors were below1.3e-15.
See `RESEARCH_STATUS.md` for measured transfer, solver convergence, remaining
seed42 weakness, refiner limitations and the counted failed storage attempt.

## Follow-up bridge and energy-dependence checks

All 93 tests pass. Tests cover the analytic Gaussian conditional moment and
Gaussian-only identity transport, equal RNG/backbone initialization across
controls, paired training schedules in a small complete screen, rejection of
unmatched collector inputs, and energy decomposition on a deliberately coupled
example versus its full empirical product marginals. The real nine-model
comparison completed0:0 and neither alternative passes the predeclared screen
criterion. See `RESEARCH_STATUS.md` for seed-level trade-offs.
