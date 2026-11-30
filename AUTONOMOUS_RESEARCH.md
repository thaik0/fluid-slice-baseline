# Autonomous research workflow

Scope: fluid-slice baseline. Choose routine implementation and evaluation steps
without requiring the user to relay each command or approve each hypothesis.
Use evidence to decide the next experiment; report decisions and limitations.
A productive, falsifiable result is the objective, not a promised breakthrough.

Read RESEARCH_STATUS.md and the local resource ledger before continuing. The
November 29 pass retrieved and audited the existing results, verified conditional
spatial organization, tested a training-only Fourier-preconditioned coarse
candidate, and confirmed it on fresh noise with end-to-end refinement. The
current prototype is the preconditioned 96-grid 1,000-update candidate plus the
projected 3,000-update refiner; original white-noise models remain controls.

Do not equate fitted spectral/mean priors with learned success. Retain Gaussian
and exact-spectrum phase controls. The independent temporal-block validation,
seed 42 trade-off and missing mean/fluctuation dependence are the next research
questions. The provisional split and untouched reserved test remain explicit.
No jobs remain active at completion of this bounded pass.

Resource discipline:

- The November 29 autonomous pass has a 0.5 GPU-hour total cap, one active job
  at a time, and five-minute evaluation allocations. Small additional training
  requires diagnostic justification within that cap; no broad sweep or
  automatic retries. Record full requested wall time conservatively before
  submitting. Completed evidence and the next candidate are in RESEARCH_STATUS.md.
- Record the concrete job plan, provenance, resource bound and results. Submit
  at most one job at a time, and stop on errors or an exhausted approved budget.
- Use local scripts for collection, accounting and timed waiting. The
  `scripts/watch_job.py` watcher polls every five minutes, emits only state
  changes, records terminal failures as well as success, and calls no AI API.
  It never submits/cancels a job or retries authentication.
- Use the model for experimental decisions and interpretation when evidence
  changes, rather than repeatedly asking it to check an unchanged queue. Avoid
  unnecessary subagents and repeated full-context analysis. No exact account
  percentage or zero-cost-wait guarantee is implied; model calls still use
  account usage. A local watcher also depends on the host staying awake.

Remote access requires user authentication. The agent must not request passwords,
MFA codes or private keys in chat. A short-lived SSH multiplexing connection lets
commands reuse a login the user establishes normally. From a Mac terminal:

```bash
ssh -M -S /tmp/fluid-baseline-ssh \
  -o ControlPersist=4h -o ServerAliveInterval=60 \
  -N -f tak86@perlmutter.nersc.gov
```

This intentionally keeps an authenticated connection available for up to four
hours after its last client disconnects. Check/revoke it with:

```bash
ssh -S /tmp/fluid-baseline-ssh -O check tak86@perlmutter.nersc.gov
ssh -S /tmp/fluid-baseline-ssh -O exit tak86@perlmutter.nersc.gov
```

After authentication, the agent can reuse the connection with `ssh -S`/`scp -o
ControlPath=...`, retrieve reports, and continue the work in the active chat.
Do not claim that scripts keep the model thinking or resume the chat after it
has ended. Connection loss/expiration requires another user login.
