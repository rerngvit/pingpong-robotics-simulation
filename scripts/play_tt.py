"""Visually replay a trained table-tennis policy in the MuJoCo viewer.

Usage (macOS requires mjpython; on Linux just python):
    .venv/bin/mjpython scripts/play_tt.py
    .venv/bin/mjpython scripts/play_tt.py --episodes 20 --deterministic
    .venv/bin/mjpython scripts/play_tt.py --model path/to/model.zip

Defaults to the trained checkpoint shipped with the repo. Auto-resets
between episodes; prints per-episode contact / score and a summary line.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from stable_baselines3 import PPO  # noqa: E402

from pingpong.tt_env import TableTennisEnv  # noqa: E402


def main() -> None:
    """CLI entry point: load a saved table-tennis PPO policy and replay it in the viewer."""
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model",
        default=str(ROOT / "runs" / "realnet-100m" / "ppo" / "model.zip"),
        help="path to a SB3 PPO model.zip (default: shipped checkpoint)",
    )
    parser.add_argument("--episodes", type=int, default=10)
    parser.add_argument(
        "--deterministic", action="store_true",
        help="use deterministic action; default is stochastic for variety",
    )
    args = parser.parse_args()

    model_path = Path(args.model)
    if not model_path.exists():
        raise SystemExit(
            f"No model at {model_path}. Train one with scripts/train_imitation_full.py."
        )

    env = TableTennisEnv()
    model = PPO.load(str(model_path), env=env)

    from mujoco import viewer as mj_viewer

    print(f"Loaded model from {model_path}")
    print(f"Watching {args.episodes} episodes (deterministic={args.deterministic})\n")

    obs, _ = env.reset()
    ep, ep_ret, ep_len = 0, 0.0, 0
    contacts, scores = 0, 0
    with mj_viewer.launch_passive(env.model, env.data) as v:
        while v.is_running() and ep < args.episodes:
            action, _ = model.predict(obs, deterministic=args.deterministic)
            obs, r, term, trunc, info = env.step(action)
            ep_ret += r
            ep_len += 1
            v.sync()
            time.sleep(env.model.opt.timestep * env.frame_skip)
            if term or trunc:
                ep += 1
                contacts += int(info["made_contact"])
                scores += int(info["scored"])
                print(
                    f"  ep {ep:2d}: return={ep_ret:+7.1f}  len={ep_len:3d}  "
                    f"contact={info['made_contact']}  scored={info['scored']}"
                )
                obs, _ = env.reset()
                ep_ret, ep_len = 0.0, 0
    print(f"\nSummary: {contacts}/{ep} contacts, {scores}/{ep} returns")


if __name__ == "__main__":
    main()
