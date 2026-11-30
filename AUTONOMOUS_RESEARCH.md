# Autonomous research workflow

Scope: fluid-slice baseline. Choose routine implementation and evaluation steps
without requiring the user to relay each command or approve each hypothesis.
Use evidence to decide the next experiment; report decisions and limitations.
A productive, falsifiable result is the objective, not a promised breakthrough.

Start by retrieving the completed fresh-context/conditioning check62000202.
Verify data/checkpoint hashes, context exclusions, matched noise/carrier, residual
bands and per-context conditioning probes before interpreting the aggregates.
The provisional reference is saved checkpoint3000/Euler64. Validation indices
are additional planes in the same provisional split, not independent test data.

If fresh results support residual quality and context usefulness, the next
candidate is a small evaluation of generated coarse context through the saved
refiner, reporting coarse deficits separately from added residual detail. If
conditioning fails or residual quality does not transfer, diagnose using saved
weights before proposing further training. The coarse generator's first-shell
and mean biases remain central; preserved modes cannot be repaired by refinement.

Resource discipline:

- Existing GPU permissions cover the specified evaluation workflow, not an
  open-ended training campaign. Keep the existing one-GPU/five-minute evaluation
  cap and do not infer a larger allocation budget from permission to use
  reasonable ChatGPT/Codex usage. No new training sweep or automatic retries.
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
  -o ControlPersist=2h -o ServerAliveInterval=60 \
  -N -f tak86@perlmutter.nersc.gov
```

This intentionally keeps an authenticated connection available for up to two
hours after its last client disconnects. Check/revoke it with:

```bash
ssh -S /tmp/fluid-baseline-ssh -O check tak86@perlmutter.nersc.gov
ssh -S /tmp/fluid-baseline-ssh -O exit tak86@perlmutter.nersc.gov
```

After authentication, the agent can reuse the connection with `ssh -S`/`scp -o
ControlPath=...`, retrieve reports, and continue the work in the active chat.
Do not claim that scripts keep the model thinking or resume the chat after it
has ended. Connection loss/expiration requires another user login.
