# Imitation warm-start, real (contact-detectable) net, 100M PPO — 97.2% contact / 90.4% return (2026-06-17)

This is the project's headline result **on physically-correct net contact**.
It supersedes the earlier 84.8%-return number, which was inflated by a
simulator bug.

## The bug it fixed

A visual inspection of the prior best policy's video raised a question:
sometimes the ball appeared to pass *through* the net. Instrumenting the
ball's z-height at the moment it crossed the net plane (x = NET_X) on 42
"successful returns" showed:

- 41 / 42 crossed at z between 0.27 m and 0.41 m — **inside the net's
  physical volume** (net spans z = 0.26 to 0.41).
- Only 1 / 42 cleanly cleared the net top.

The net geom was both too soft (`solref="-1500 -10"`, `solimp="0.7 0.9
0.001"`) and too thin (1 cm) for MuJoCo's contact detection at ball
speeds of ~3 m/s with a 2 ms timestep. The ball tunneled through the net
in a single substep, and the policy had learned to exploit this: the
"return" was a low, flat shot that punched through where the net should
have stopped it.

**Fix:** stiffened the net to match the ball geom (`solref="-30000 -10"`,
`solimp="0.99 0.999 0.0001"`) AND thickened it from 1 cm to 8 cm so the
contact solver gets multiple substeps to register the collision. Both
changes were needed — stiffening alone did not stop the tunneling.

Re-evaluating the *prior* best checkpoint (the soft-net "Option C" run)
on the fixed net dropped its return rate from 84.8% to **1.4%** —
confirming the old number was almost entirely the tunneling artifact.

## This run

Retrained the full pipeline (scripted demos → BC → PPO 100M) on the
fixed-net physics. Reward stack unchanged from the Option C run
(`B_EVENT_RETURN=200`, `K_EVENT_DIRECTION=5`, post-contact dense terms
gated on `_scored`, `LogStdClampCallback` in [-3, -0.5]).

Multi-seed eval (5 banks × 100 deterministic-policy episodes at d=1.0):

| Metric | Mean | Std | Range |
|---|---|---|---|
| **Contact rate** | **97.2%** | ±2.05pp | 94.0–99.0% |
| **Return rate** | **90.4%** | ±1.14pp | 89.0–92.0% |
| Mean reward | +202.2 | ±3.1 | +198.8 to +207.1 |
| n_returns / 500 | **452** | — | — |
| Final `log_std` mean | -0.490 (at clamp) | — | — |

Demo video: 15 deterministic-policy episodes, **15/15 returns**, each
shown for 0.5 s past the opponent-half bounce so the cross-net trajectory
is visually verifiable. `videos/phase4a-realnet-100m-best.mp4`.

## The punchline

**The bug fix made the result better, not worse.** Real return rate
(90.4%) is *higher* than the buggy-net number was reporting (84.8%), and
the std is tighter (±1.14 vs ±2.28). Forcing the policy to clear a real
net removed a degenerate low-flat-shot strategy and pushed PPO toward a
cleaner arc-over-the-net trajectory that is both physically valid and
more reliable.

## Lessons (both are about not trusting a proxy)

1. **Reward hacking** (documented in the 200M and 100M-almost-return
   negative results): the policy maximised dense proxy rewards instead of
   the sparse true objective. Fixed by gating post-contact rewards on the
   actual return (`_scored`).
2. **Simulator hacking** (this writeup): the policy exploited a contact-
   detection gap in the net geom. Fixed by stiffening + thickening the
   net. Caught only by visually inspecting the demo video and then
   instrumenting the ball's net-crossing height — the aggregate metric
   (return rate) looked great the whole time.

Both failures shared a signature: a headline number that looked
excellent while the underlying behaviour was wrong. The fix in both
cases was to make the measured quantity match the thing we actually
cared about.

## Caveat

One training run, eval-multi-seed only. Training-procedure variance
(network init, rollout seeds) is unmeasured; the ±1.14pp is eval-time
noise (env seed bank). Multi-seed training is the remaining rigour pass.

## Reproduction

`scripts/train_imitation_full.py` orchestrates demos → BC → PPO. Clamp in
`scripts/seed_ppo_from_bc.py`. Reward + `_scored` gate + net geom in
`src/pingpong/tt_env.py` and `models/table_tennis.xml`. Serve
`SERVE_HARD = (x=-3.10, z=0.60, vx=3.0, vz=0.5)`.

Wall-clock ~4.5 h on a single RTX PRO 6000 Blackwell GPU. Trained
checkpoint shipped at `runs/realnet-100m/ppo/model.zip`.
