"""Collect (obs, action) demonstrations from the scripted policy for BC.

Runs the scripted policy in TableTennisEnv at d=1.0 for N episodes and
saves every (obs, action) pair to a single .npz file. The output is the
input to scripts/train_bc.py.

Default: 5,000 episodes at d=1.0 → ~1.5M (obs, action) pairs (each episode
is ~300 control steps, but most end early on contact / pass / floor).
~5 minutes wall-clock on M2.

Usage:
    .venv/bin/python scripts/collect_demos.py
    .venv/bin/python scripts/collect_demos.py --episodes 10000 --difficulty 1.0
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402

from pingpong.tt_env import TableTennisEnv  # noqa: E402
from pingpong.tt_scripted import ScriptedPolicy  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--episodes", type=int, default=5000)
    p.add_argument("--difficulty", type=float, default=1.0)
    p.add_argument(
        "--out",
        type=Path,
        default=ROOT / "runs" / "phase4a" / "imitation" / "demos.npz",
    )
    p.add_argument("--seed-base", type=int, default=10_000_000)
    args = p.parse_args()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    print(f"Collecting demos: {args.episodes} eps at d={args.difficulty}")
    print(f"Out: {args.out}")

    env = TableTennisEnv(difficulty=args.difficulty)
    policy = ScriptedPolicy(env)

    obs_buf: list[np.ndarray] = []
    act_buf: list[np.ndarray] = []
    contacts = scores = 0
    t0 = time.time()
    for ep in range(args.episodes):
        obs, _ = env.reset(seed=args.seed_base + ep)
        policy.reset()
        while True:
            action = policy.act(env)
            obs_buf.append(obs.astype(np.float32))
            act_buf.append(action.astype(np.float32))
            obs, _, term, trunc, info = env.step(action)
            if term or trunc:
                contacts += int(info["made_contact"])
                scores += int(info["scored"])
                break
        if (ep + 1) % 500 == 0:
            elapsed = time.time() - t0
            print(
                f"  ep {ep + 1}/{args.episodes}  "
                f"contact_so_far={contacts / (ep + 1):.2%}  "
                f"return_so_far={scores / (ep + 1):.2%}  "
                f"pairs={len(obs_buf):,}  "
                f"elapsed={elapsed:.1f}s"
            )
    env.close()
    obs_arr = np.stack(obs_buf, axis=0)
    act_arr = np.stack(act_buf, axis=0)
    print()
    print(f"Done. {len(obs_buf):,} (obs, action) pairs from {args.episodes} eps.")
    print(f"Final scripted-policy stats: "
          f"contact={contacts}/{args.episodes}={contacts/args.episodes:.2%}, "
          f"return={scores}/{args.episodes}={scores/args.episodes:.2%}")
    print(f"Saving to {args.out}...")
    np.savez_compressed(
        args.out,
        obs=obs_arr,
        action=act_arr,
        contact_rate=np.float32(contacts / args.episodes),
        return_rate=np.float32(scores / args.episodes),
        difficulty=np.float32(args.difficulty),
        episodes=np.int32(args.episodes),
    )
    sz = args.out.stat().st_size / 1e6
    print(f"  saved {sz:.1f} MB")


if __name__ == "__main__":
    main()
