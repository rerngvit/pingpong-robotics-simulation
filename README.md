# Robotic table tennis — RL-trained Franka Panda paddle in MuJoCo

A 7-DoF Franka Panda arm that returns a served ping-pong ball, simulated
end-to-end in [MuJoCo](https://mujoco.org/) with
[Stable-Baselines3](https://github.com/DLR-RM/stable-baselines3) PPO.
Trained from scratch on a single GPU; achieves **97.2% contact rate and
90.4% return rate** on physically-realistic ITTF-style serves
(bounce-bounce-paddle, ball must clear a contact-detectable net).

[![Watch the demo](https://img.youtube.com/vi/-BhLSYmB3ws/maxresdefault.jpg)](https://youtu.be/-BhLSYmB3ws)

▶ **[Watch the demo on YouTube](https://youtu.be/-BhLSYmB3ws)**

---

## Headline result

5 evaluation seed banks × 100 deterministic-policy episodes at full
serve speed = 500 total episodes:

| Metric | Mean | Std | n / 500 |
|---|---|---|---|
| **Contact rate** | **97.2%** | ±2.05pp | — |
| **Return rate**  | **90.4%** | ±1.14pp | 452 returns |
| Mean episode reward | +202.2 | ±3.1 | — |

A "return" means: the policy strikes the served ball, sends it back over
the net (which is a solid, contact-detectable obstacle — the ball cannot
pass through it), and the ball bounces on the opponent's half of the
table. Each return is a full ITTF-style rally point.

The training pipeline reaches this level in ~4.5 hours on a single
RTX PRO 6000 Blackwell GPU.

---

## What this project demonstrates

- **End-to-end MuJoCo physics**: a hand-authored MJCF scene with the
  Franka Panda (from [`mujoco_menagerie`](https://github.com/google-deepmind/mujoco_menagerie)),
  an ITTF-spec table, net, and 40 mm 2.7 g ball with calibrated
  restitution. Real bounce-bounce-paddle serve trajectory.
- **A reinforcement-learning pipeline that actually closes**:
  - Start with a hand-coded analytic return policy (forward-sim ball
    under gravity → strike-pose math via elastic-collision kinematics
    → damped-least-squares IK on the Panda's end-effector).
  - Behavior-clone its actions into a `[256, 256]` MLP via supervised
    MSE regression.
  - Seed PPO from those weights and fine-tune for 100M environment steps.
  Each step is justified empirically; the documented stack survived
  several failed precursors (flat PPO from random init, hierarchical
  RL, joint-torque action-space) before reaching the headline number.
- **Two debugging lessons, both about not trusting a proxy.** The
  headline number looked excellent more than once while the underlying
  behaviour was quietly wrong:
  - *Reward hacking.* PPO learned to maximise dense post-contact shaping
    rewards ("push the ball generally toward the opponent's half")
    without ever landing a real return. Fixed by gating the post-contact
    rewards on the actual `_scored` outcome so the proxy can't be farmed.
  - *Simulator hacking.* A later policy scored 84.8% "returns" — but
    inspecting the demo video showed the ball passing **through** the
    net. The net geom was too soft and too thin for MuJoCo's contact
    detection at ~3 m/s, and the policy exploited the tunnelling. Fixed
    by stiffening and thickening the net; the legitimate return rate on
    the corrected physics is **higher** (90.4%), because forcing the
    policy to clear a real net removed a degenerate flat-shot strategy.
    Both post-mortems are in [`docs/phase4a/`](docs/phase4a/).
- **A single-line stability fix that mattered**:
  [`LogStdClampCallback`](scripts/seed_ppo_from_bc.py) clamps PPO's
  exploration parameter into a stable range. Without it, runs regressed
  catastrophically as PPO's entropy bonus drove the action-distribution
  `log_std` to noise-saturation.
- **Reproducible single-script pipeline**:
  [`scripts/train_imitation_full.py`](scripts/train_imitation_full.py)
  runs demos → behavior cloning → PPO fine-tune in one job.

---

## Pipeline at a glance

```
+----------------------+   +----------------+   +-----------------+
| scripted_policy      |   | BC network     |   | PPO fine-tune   |
| (hand-coded:         |-->| (supervised    |-->| (100M steps,    |
|  forward-sim + IK)   |   |  MSE on demos) |   |  log_std clamp) |
+----------------------+   +----------------+   +-----------------+
        ~75% contact            ~72% contact        97.2% contact
        ~0%  return             ~0%  return         90.4% return
```

The scripted policy alone gets contact reliably but never aim — its job
is to give PPO a useful starting region in policy space, not to be the
final controller. PPO inherits "make contact" from the BC seed and
**learns to aim from scratch** under the post-contact reward gradients.

---

## Repository layout

```
.
├── README.md                       (this file)
├── docs/phase4a/
│   ├── imitation-realnet-100m-result.md    headline result writeup +
│   │                                       the net contact-detection bug
│   └── realserve-70m-negative.md           the log_std-runaway failure
│                                           that motivated the clamp
├── models/
│   ├── table_tennis.xml            MJCF scene (Panda + table + net + ball)
│   └── menagerie/franka_emika_panda/ (cloned at install; gitignored)
├── src/pingpong/
│   ├── tt_env.py                   Gymnasium env (63-dim obs, 7-dim action)
│   └── tt_scripted.py              Hand-coded analytic return policy
└── scripts/
    ├── train_imitation_full.py     Top-level training orchestrator
    ├── collect_demos.py            Stage 1 — scripted-policy rollouts
    ├── train_bc.py                 Stage 2 — supervised behavior cloning
    ├── seed_ppo_from_bc.py         Stage 3 — PPO from BC weights
    ├── eval_scripted_policy.py     Multi-seed eval of the hand-coded policy
    ├── eval_bc_policy.py           Multi-seed eval of the BC network
    ├── play_tt.py                  Replay a trained policy in the viewer
    ├── record_policy_video.py      Offline mp4 render (used for the demo)
    └── fetch_menagerie.sh          Vendor mujoco_menagerie locally
```

---

## Quickstart (macOS / Linux)

### Install

```bash
# Python 3.12 + RL stack via uv (https://docs.astral.sh/uv/)
uv venv .venv --python 3.12
uv pip install --python .venv/bin/python \
    mujoco==3.9.0 numpy gymnasium==1.2.3 \
    "stable-baselines3[extra]>=2.3" tensorboard \
    torch==2.7.0 --index-url https://download.pytorch.org/whl/cu128 \
    imageio imageio-ffmpeg

# Vendor the Panda model (gitignored).
./scripts/fetch_menagerie.sh
```

(On macOS the standard `torch` wheel is fine — drop the `--index-url`
flag. On Apple Silicon the env runs entirely on CPU at acceptable speed
for development.)

### Watch the trained policy

A trained checkpoint lives at
`runs/realnet-100m/ppo/model.zip` (included with the repo for
reproducibility — 2 MB).

```bash
# Interactive viewer (macOS requires mjpython; on Linux just python)
PYTHONPATH=src .venv/bin/mjpython scripts/play_tt.py

# Or render an mp4 from 15 deterministic episodes (each successful
# return plays 0.5s past the opponent-half bounce so the cross-net
# trajectory is visually verifiable)
PYTHONPATH=src .venv/bin/python scripts/record_policy_video.py \
    --model runs/realnet-100m/ppo/model.zip \
    --out videos/demo.mp4 \
    --episodes 15
```

### Reproduce training (from scratch)

```bash
PINGPONG_LOG_ROOT=runs/imitation \
PINGPONG_DEVICE=cuda \
PYTHONPATH=src \
.venv/bin/python scripts/train_imitation_full.py
```

Defaults: 5,000 demonstration episodes → 50 BC epochs → 100M PPO steps.
About 4.5 hours on a Blackwell-class GPU; longer on older hardware.

### Multi-seed evaluation

```bash
PYTHONPATH=src .venv/bin/python -c "
import numpy as np
from stable_baselines3 import PPO
from pingpong.tt_env import TableTennisEnv

model = PPO.load('runs/.../model.zip', device='cpu')
for seed_off in [100_000, 200_000, 300_000, 400_000, 500_000]:
    env = TableTennisEnv(difficulty=1.0)
    contacts = scores = 0
    for ep in range(100):
        obs, _ = env.reset(seed=seed_off + ep)
        while True:
            action, _ = model.predict(obs, deterministic=True)
            obs, _, term, trunc, info = env.step(action)
            if term or trunc:
                contacts += int(info['made_contact'])
                scores += int(info['scored'])
                break
    env.close()
    print(f'seed_off={seed_off}: contact={contacts}%, return={scores}%')
"
```

---

## Key design choices

**Action space — joint position deltas.** Each control step the policy
emits a 7-vector in `[-1, 1]^7` which is scaled to ±0.05 rad/step joint
deltas, integrated into a setpoint, and tracked by the Panda's PD
position actuators. We tried direct joint-torque control as well; it
collapsed to 0% contact (PPO's Gaussian init × the Panda's ±87 Nm
forcerange = full-saturation random rollouts; no gravity comp; double
integration from action → position broke the credit-assignment
chain). Position deltas are the right abstraction for this task.

**Observation — 63-dim, all proprioceptive + ball state.** Joint
positions and velocities (14), ball position and velocity (6), paddle
pose and velocity (13), plus 9 dims of ball-position history and 21
dims of joint-position history for implicit velocity/acceleration
estimation. No vision; ball state is provided by the environment as an
oracle. Adding a learned ball tracker is the natural next phase.

**Reward stack — phase-keyed dense + sparse events.** Pre-contact
distance penalty gates on the own-court bounce. Sparse events fire once
per episode for first contact (+20), well-aimed strike
(`K_EVENT_DIRECTION` × outgoing-velocity · direction-to-target), net
clearance, and successful return (+200). The post-contact dense terms
(position toward the opponent's half + ball velocity in that direction)
are **gated on the actual return** (`_scored`): they pay out only after
the ball has bounced on the opponent's half. This gating was the fix for
a reward-hacking failure where PPO learned to farm the dense terms by
pushing the ball gently mid-court without ever completing a return — see
the writeup for the before/after.

**Geometry — real ITTF serves.** The serve trajectory bounces on the
opponent's half, clears the net, bounces on the robot's half, and
arrives at the paddle just past the robot's baseline. The robot is
mounted with 30 cm of standoff so its arm has room to swing back into
a strike pose without hitting the table. The net is a solid,
contact-detectable obstacle (stiffened and thickened so the ball cannot
tunnel through it at speed) — a real return must clear it.

**`log_std` clamp on PPO.** SB3's PPO uses a Gaussian policy whose
`log_std` is a learnable parameter. The entropy bonus in the loss
pushes it up by `ent_coef × lr` per step regardless of the policy
gradient. At our reward shape, that drift runs `log_std` past 0 within
millions of steps, the action distribution saturates noise, and
training collapses. We clamp `log_std ∈ [-3, -0.5]` (σ ∈ [0.05, 0.61])
after every gradient step. The
[implementation](scripts/seed_ppo_from_bc.py) is ~15 lines.

---

## Caveats (honest reporting)

- **One training run, eval-multi-seed only.** The 90.4% ± 1.14pp std
  reflects evaluation-time noise (different env reset seeds), not
  training-procedure noise (different network init, different rollout
  seed). Training-seed variance is unmeasured. Re-running the pipeline
  could land anywhere within a wider band; the literature commonly
  shows training-seed variance ≥2× the eval variance.
- **Oracle ball state.** The policy sees ground-truth ball xyz and
  velocity. A real-world deployment needs a learned ball tracker
  (RGB camera + detector). Re-evaluating the policy under
  perception-noise is the obvious robustness study.
- **Fixed physics.** No domain randomization on ball mass, restitution,
  table friction, or gravity. The policy will degrade under
  parameter variation.
- **No hardware transfer.** Sim-only.

---

## Tech stack

- **MuJoCo 3.9** physics
- **Gymnasium 1.2** env interface
- **Stable-Baselines3 2.x** PPO
- **PyTorch 2.7 / CUDA 12.8** for the policy network
- Python 3.12

---

## Result writeup

The full result writeup, including the net contact-detection bug and how
fixing it raised the legitimate return rate, is at
[**docs/phase4a/imitation-realnet-100m-result.md**](docs/phase4a/imitation-realnet-100m-result.md).
The `log_std`-runaway post-mortem that motivated the clamp is at
[**docs/phase4a/realserve-70m-negative.md**](docs/phase4a/realserve-70m-negative.md).
