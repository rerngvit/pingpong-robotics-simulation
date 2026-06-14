"""Stage-gate eval for the scripted return policy (M1 of imitation warm-start).

Runs the hand-coded policy in TableTennisEnv at a chosen difficulty for
N episodes, reports contact / return rate. The kill criterion for the
imitation warm-start path is that this scripted policy should achieve
return rate ≥3% multi-seed (5×100) at d=1.0 — if it can't, BC has
nothing useful to imitate and we have to fix the scripted policy first.

Usage:
    .venv/bin/python scripts/eval_scripted_policy.py
    .venv/bin/python scripts/eval_scripted_policy.py --difficulty 0.5 --episodes 200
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


def evaluate_one_seed(
    difficulty: float, episodes: int, seed_offset: int
) -> dict[str, float]:
    """Run `episodes` scripted-policy episodes; report contact/return."""
    env = TableTennisEnv(difficulty=difficulty)
    policy = ScriptedPolicy(env)
    contacts = scores = 0
    for ep in range(episodes):
        obs, _ = env.reset(seed=seed_offset + ep)
        policy.reset()
        while True:
            action = policy.act(env)
            obs, _, term, trunc, info = env.step(action)
            if term or trunc:
                contacts += int(info["made_contact"])
                scores += int(info["scored"])
                break
    env.close()
    return {
        "episodes": episodes,
        "difficulty": difficulty,
        "contact_rate": contacts / episodes,
        "return_rate": scores / episodes,
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--difficulty", type=float, default=1.0)
    p.add_argument("--episodes", type=int, default=100)
    p.add_argument("--seeds", type=int, default=5)
    p.add_argument("--seed-stride", type=int, default=100_000)
    args = p.parse_args()

    print(f"Scripted policy eval: difficulty={args.difficulty}, "
          f"{args.seeds}×{args.episodes} eps")
    t0 = time.time()
    results = []
    for i in range(args.seeds):
        seed_off = (i + 1) * args.seed_stride
        t = time.time()
        r = evaluate_one_seed(args.difficulty, args.episodes, seed_off)
        results.append(r)
        print(
            f"seed[{i}] off={seed_off:>7d}  "
            f"contact={r['contact_rate']:.2%}  return={r['return_rate']:.2%}  "
            f"({time.time() - t:.1f}s)"
        )
    c = np.array([r["contact_rate"] for r in results])
    s = np.array([r["return_rate"] for r in results])
    print()
    print(f"contact_rate  mean={c.mean():.2%}  std={c.std(ddof=1):.2%}  "
          f"range=[{c.min():.2%}, {c.max():.2%}]")
    print(f"return_rate   mean={s.mean():.2%}  std={s.std(ddof=1):.2%}  "
          f"range=[{s.min():.2%}, {s.max():.2%}]")
    print(f"wall: {time.time() - t0:.1f}s")
    if s.mean() >= 0.03:
        print("\nM1 stage gate PASSED (return >= 3%). Proceed to demo collection.")
    else:
        print(f"\nM1 stage gate FAILED (return = {s.mean():.2%} < 3%). "
              "Fix scripted policy before running BC.")


if __name__ == "__main__":
    main()
