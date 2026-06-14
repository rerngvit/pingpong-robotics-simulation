# Real-serve geometry + 70M PPO from scratch — negative result (2026-06-13)

After the imitation-continue-clamped run on the original "throw" geometry
hit a 23.4% return ceiling at 100M steps (slope flat past 35M; root cause
diagnosed as a reward-shape ceiling, not a compute ceiling), we tried
**three changes simultaneously**:

1. **Real ping-pong serve geometry**: table shifted 30 cm back (more
   robot standoff), serve trajectory tuned to bounce on opponent's half →
   clear net → bounce on robot's half → reach paddle. New SERVE_HARD =
   `(x=-3.10, z=0.60, vx=3.0, vz=0.5)`.
2. **Reward shaping** (Candidate B): `K_EVENT_DIRECTION` 2.0 → 8.0 to
   make the aim signal denser relative to the contact stream.
3. **70M PPO steps from scratch** via the imitation pipeline (scripted
   policy → BC → PPO from BC seed) — 2× the prior 35M budget.

**Result: catastrophic regression.** The trained policy ended at:

| | Value |
|---|---|
| Contact rate | **16.6% ± 5.2pp** (multi-seed) |
| Return rate | **0.0% ± 0.0pp** |
| Final `log_std` mean | **+6.83** (σ ≈ 925) |
| Final `log_std` max | **+17.07** |

For comparison:
- Scripted policy on this geometry: 78% contact / 0% return
- BC network (deterministic, before PPO): 73% contact / 0% return
- Prior best (different geometry, 100M with clamp): 84.6% / 23.4%

PPO **destroyed** the BC seed: started at 73% contact and ended at 16.6%.

## Diagnosis

The same `log_std` runaway failure we hit on the unclamped continue
experiment, but stretched over 70M steps. SB3 nominally clamps log_std
to `[-20, +2]` internally, but the actual checkpoint shows mean=+6.83,
max=+17.07 — well outside that nominal range. Either the internal clamp
is more permissive than documented or it's not applied to the same
parameter we're reading.

`σ = exp(6.83) ≈ 925`. Action samples are essentially pure noise drowning
out any signal from the network. The fact that contact rate is non-zero
(16.6%) is just random-flailing-sometimes-touches-the-ball.

The cause: **`seed_ppo_from_bc.py` lacks the `LogStdClampCallback`**
that we added to `continue_ppo.py` after the unclamped continue
disaster. The callback was never wired into the from-scratch path. So
this 70M run had no safety rail against the runaway dynamic the
unclamped continue established was real.

## What this run *does* and *doesn't* tell us

- **Does** confirm: the log_std runaway is the dominant failure mode for
  imitation-warm-started PPO at high compute on this stack. Two
  independent runs (continue-unclamped, this 70M-from-scratch) both
  failed the same way.
- **Does** confirm: the real-serve geometry is functional in the env
  (scripted policy still produces 78% contact). The geometry change
  itself didn't cause the regression.
- **Doesn't** tell us: whether the real-serve geometry + Candidate B
  reward + clamped 70M would produce a useful return rate. That's the
  experiment we needed to run; we ran a confounded version of it
  instead.

## Why the smoke didn't catch this before submission

The smoke test (50k steps) ran cleanly and showed `std = 0.373` —
the BC-seeded log_std init held. At 50k steps, log_std hadn't started
drifting yet. The smoke didn't reveal what 70M of unconstrained training
would do because the time horizon to runaway is much longer than the
smoke ran.

Lesson: when reusing a script (`seed_ppo_from_bc.py`) that has a known
failure mode (log_std runaway) without its known fix (LogStdClampCallback),
the smoke test must run long enough to see that failure mode bite — at
minimum to the point where log_std exceeds the safe envelope that worked
before. For this stack, that's ≥ 5M steps, not 50k.

## Next steps

1. **Re-run with the clamp applied to `seed_ppo_from_bc.py`** — same
   experiment as intended, ~3h GPU wall-clock. Most informative single
   experiment.

2. **Ship the project at the prior best.** The
   [`phase4a-best-clamped-100m`](../../) tag's 84.6%/23.4% multi-seed
   result on the original geometry stands. Document this run as a
   negative result. Move to Phase 5 (ROS 2 integration).

3. **Keep the real-serve geometry but use the scripted policy as the
   deliverable.** Trade learned-policy claim for physical-realism claim.
