"""Seed an SB3 PPO from BC-trained weights, then optionally fine-tune.

Builds a fresh PPO("MlpPolicy", env, ...) and copies the BC network's
three Linear-layer weights into:
    Linear 0 → policy.mlp_extractor.policy_net[0]   (63→256)
    Linear 2 → policy.mlp_extractor.policy_net[2]   (256→256)
    Linear 4 → policy.action_net                    (256→7)
The value-function MLP is left at random init — BC has no value targets,
and PPO will learn the value function from the first batch of rollouts
(it converges within ~50k steps).

Two modes:
    --mode smoke   :  copy weights, train 50k steps, eval 100 eps. Quick
                      sanity check that PPO doesn't immediately destroy
                      the BC head start.
    --mode full    :  copy weights, train --steps steps. Same as the T4
                      pipeline but parameterised.

Usage (local M2 smoke):
    .venv/bin/python scripts/seed_ppo_from_bc.py --mode smoke
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np  # noqa: E402
import torch  # noqa: E402
from stable_baselines3 import PPO  # noqa: E402
from stable_baselines3.common.callbacks import BaseCallback  # noqa: E402
from stable_baselines3.common.monitor import Monitor  # noqa: E402
from stable_baselines3.common.vec_env import SubprocVecEnv  # noqa: E402

from pingpong.tt_env import TableTennisEnv  # noqa: E402
from train_bc import build_mlp  # noqa: E402

# log_std clamp bounds. PPO's entropy bonus drives log_std up monotonically
# at strength ent_coef per step; the only restoring force is the policy
# gradient pulling it down at low σ where reward signal is reliable. At
# higher σ that restoring force weakens (rewards are noisier) so log_std
# runs to whatever equilibrium the entropy/policy-gradient balance
# dictates -- which for this reward shape is the saturated-noise regime.
# Short runs survive (they finish before reaching equilibrium); longer
# unclamped runs ran past it and regressed catastrophically (log_std ~+7,
# σ ≈ 925, action distribution all noise). Clamping keeps PPO in the
# stable regime for the full run.
LOG_STD_LOW: float = -3.0   # σ ≈ 0.05 (very tight)
LOG_STD_HIGH: float = -0.5  # σ ≈ 0.61 (still some exploration)


class StatsCallback(BaseCallback):
    """Per-rollout contact / return logger; same shape as other trainers."""

    def __init__(self) -> None:
        super().__init__()
        self._c = self._s = self._n = 0

    def _on_step(self) -> bool:
        for done, info in zip(self.locals["dones"], self.locals["infos"]):
            if done:
                self._n += 1
                self._c += int(info.get("made_contact", False))
                self._s += int(info.get("scored", False))
        return True

    def _on_rollout_end(self) -> None:
        if self._n > 0:
            self.logger.record("rollout/contact_rate", self._c / self._n)
            self.logger.record("rollout/return_rate", self._s / self._n)
        self._c = self._s = self._n = 0


class LogStdClampCallback(BaseCallback):
    """Clamp policy.log_std into [LOG_STD_LOW, LOG_STD_HIGH] after every step.

    Required to prevent the catastrophic noise-saturation regression
    documented in docs/phase4a/realserve-70m-negative.md.
    """

    def __init__(self, low: float = LOG_STD_LOW, high: float = LOG_STD_HIGH) -> None:
        super().__init__()
        self.low = float(low)
        self.high = float(high)
        self._clip_count = 0
        self._step_count = 0

    def _on_step(self) -> bool:
        ls = self.model.policy.log_std
        with torch.no_grad():
            before = ls.detach().clone()
            ls.data.clamp_(min=self.low, max=self.high)
            if not torch.equal(before, ls.detach()):
                self._clip_count += 1
        self._step_count += 1
        return True

    def _on_rollout_end(self) -> None:
        ls = self.model.policy.log_std.detach()
        self.logger.record("rollout/log_std_mean", float(ls.mean().cpu()))
        self.logger.record("rollout/log_std_max", float(ls.max().cpu()))
        self.logger.record(
            "rollout/log_std_clip_frac",
            self._clip_count / max(1, self._step_count),
        )
        self._clip_count = 0
        self._step_count = 0


def make_env(seed: int, difficulty: float):
    """SubprocVecEnv thunk."""

    def _f():
        env = TableTennisEnv(difficulty=difficulty)
        env = Monitor(env)
        env.reset(seed=seed)
        return env

    return _f


def copy_bc_into_ppo(bc_path: Path, ppo_model: PPO) -> None:
    """Load BC weights and write them into PPO's policy MLP + action head.

    The BC net was built by `train_bc.build_mlp` as
        Sequential(Linear(63,256), Tanh(), Linear(256,256), Tanh(), Linear(256,7))
    SB3's MlpPolicy with net_arch=[256,256] and Tanh activation produces
    `policy.mlp_extractor.policy_net = Sequential(Linear(63,256), Tanh(),
    Linear(256,256), Tanh())` and a separate `policy.action_net = Linear(256,7)`.
    Copy three Linear layers across.
    """
    ckpt = torch.load(bc_path, weights_only=True)
    bc_state = ckpt["state_dict"]
    # BC keys: '0.weight', '0.bias' (Linear 63→256),
    #         '2.weight', '2.bias' (Linear 256→256),
    #         '4.weight', '4.bias' (Linear 256→7).
    pn = ppo_model.policy.mlp_extractor.policy_net
    an = ppo_model.policy.action_net
    with torch.no_grad():
        pn[0].weight.copy_(bc_state["0.weight"])
        pn[0].bias.copy_(bc_state["0.bias"])
        pn[2].weight.copy_(bc_state["2.weight"])
        pn[2].bias.copy_(bc_state["2.bias"])
        an.weight.copy_(bc_state["4.weight"])
        an.bias.copy_(bc_state["4.bias"])
        # Shrink the Gaussian log_std from default 0 (σ=1) to -1 (σ≈0.37)
        # so on-policy rollouts cluster around the BC mean rather than
        # exploring through pure noise. SB3's StateDependentNoiseDistribution
        # / DiagGaussianDistribution exposes log_std as a Parameter on the
        # ActionDistribution; the mlp policy stores it on policy.log_std.
        if hasattr(ppo_model.policy, "log_std"):
            ppo_model.policy.log_std.fill_(-1.0)
    print(f"  copied BC weights from {bc_path}; log_std initialised to -1.0")


def evaluate(model: PPO, difficulty: float, episodes: int, seed: int) -> dict:
    """Standard deterministic eval, same shape as other trainers."""
    env = TableTennisEnv(difficulty=difficulty)
    contacts = scores = 0
    rewards = []
    for ep in range(episodes):
        obs, _ = env.reset(seed=seed + ep)
        ep_ret = 0.0
        while True:
            action, _ = model.predict(obs, deterministic=True)
            obs, r, term, trunc, info = env.step(action)
            ep_ret += r
            if term or trunc:
                contacts += int(info["made_contact"])
                scores += int(info["scored"])
                rewards.append(ep_ret)
                break
    env.close()
    return dict(
        episodes=episodes,
        difficulty=difficulty,
        contact_rate=contacts / episodes,
        return_rate=scores / episodes,
        mean_reward=float(np.mean(rewards)),
        std_reward=float(np.std(rewards)),
    )


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["smoke", "full"], default="smoke")
    p.add_argument("--steps", type=int, default=None,
                   help="default 50k for smoke, 11.75M for full")
    p.add_argument(
        "--bc-model",
        type=Path,
        default=ROOT / "runs" / "phase4a" / "imitation" / "bc_model.pt",
    )
    p.add_argument("--difficulty", type=float, default=1.0)
    p.add_argument("--n-envs", type=int, default=8)
    p.add_argument(
        "--log-root",
        type=Path,
        default=Path(
            os.environ.get(
                "PINGPONG_LOG_ROOT",
                str(ROOT / "runs" / "phase4a" / "imitation" / "ppo-smoke"),
            )
        ),
    )
    p.add_argument("--device", default=os.environ.get("PINGPONG_DEVICE", "cpu"))
    p.add_argument("--lr", type=float, default=3e-4)
    args = p.parse_args()

    if args.steps is None:
        args.steps = 50_000 if args.mode == "smoke" else 11_750_000

    args.log_root.mkdir(parents=True, exist_ok=True)
    print(f"PPO seeded from BC: mode={args.mode}, steps={args.steps:,}, "
          f"log_root={args.log_root}")

    vec = SubprocVecEnv(
        [make_env(seed=i, difficulty=args.difficulty) for i in range(args.n_envs)]
    )
    model = PPO(
        "MlpPolicy",
        vec,
        n_steps=2048,
        batch_size=512,
        gamma=0.99,
        gae_lambda=0.95,
        clip_range=0.2,
        ent_coef=0.005,
        n_epochs=10,
        policy_kwargs=dict(net_arch=[256, 256]),
        verbose=1,
        tensorboard_log=str(args.log_root),
        device=args.device,
        seed=0,
        learning_rate=args.lr,
    )
    copy_bc_into_ppo(args.bc_model, model)

    # Quick "before-training" eval to confirm the BC seed transferred to PPO.
    print("\nBefore-training eval (PPO with BC weights, no PPO updates yet):")
    pre = evaluate(model, difficulty=args.difficulty, episodes=100, seed=20000)
    print(
        f"  contact={pre['contact_rate']:.2%}  return={pre['return_rate']:.2%}  "
        f"reward={pre['mean_reward']:+.2f}±{pre['std_reward']:.2f}"
    )

    print(f"\nTraining for {args.steps:,} steps...")
    t0 = time.time()
    model.learn(
        total_timesteps=args.steps,
        callback=[StatsCallback(), LogStdClampCallback()],
        tb_log_name=f"ppo_from_bc_{args.mode}",
        progress_bar=False,
        reset_num_timesteps=True,
    )
    dt = time.time() - t0
    model.save(args.log_root / "model")
    vec.close()

    print(f"\nTraining done in {dt:.1f}s. Final eval (100 eps)...")
    post = evaluate(model, difficulty=args.difficulty, episodes=100, seed=30000)
    print(
        f"  contact={post['contact_rate']:.2%}  return={post['return_rate']:.2%}  "
        f"reward={post['mean_reward']:+.2f}±{post['std_reward']:.2f}"
    )

    summary = dict(
        mode=args.mode,
        steps=args.steps,
        wall_seconds=dt,
        before=pre,
        after=post,
    )
    (args.log_root / "summary.json").write_text(json.dumps(summary, indent=2))
    print(f"\nWrote {args.log_root}/summary.json")


if __name__ == "__main__":
    main()
