"""Evaluate the BC-trained network as a deterministic policy.

The output we care about: how close does the BC-trained network get to
the scripted policy's contact_rate / return_rate? If it's close (within
~1-2pp), BC has imitated the demonstrator faithfully and the seeded PPO
will start near scripted-policy quality. If it's far (e.g. <1% return),
BC didn't fit and we need more epochs / more demos / different arch.

Usage:
    .venv/bin/python scripts/eval_bc_policy.py
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from pingpong.tt_env import TableTennisEnv  # noqa: E402
from train_bc import build_mlp  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument(
        "--model",
        type=Path,
        default=ROOT / "runs" / "phase4a" / "imitation" / "bc_model.pt",
    )
    p.add_argument("--difficulty", type=float, default=1.0)
    p.add_argument("--episodes", type=int, default=100)
    p.add_argument("--seeds", type=int, default=5)
    p.add_argument("--seed-stride", type=int, default=100_000)
    args = p.parse_args()

    ckpt = torch.load(args.model, weights_only=True)
    net = build_mlp(ckpt["obs_dim"], ckpt["action_dim"])
    net.load_state_dict(ckpt["state_dict"])
    net.eval()

    print(f"BC eval: {args.seeds}×{args.episodes} eps at d={args.difficulty}")
    print(f"  train_mse={ckpt['final_train_mse']:.5f}  "
          f"val_mse={ckpt['final_val_mse']:.5f}")

    results = []
    t0 = time.time()
    for i in range(args.seeds):
        seed_off = (i + 1) * args.seed_stride
        env = TableTennisEnv(difficulty=args.difficulty)
        contacts = scores = 0
        for ep in range(args.episodes):
            obs, _ = env.reset(seed=seed_off + ep)
            while True:
                with torch.no_grad():
                    action = net(torch.from_numpy(obs).unsqueeze(0)).squeeze(0).numpy()
                action = np.clip(action, -1.0, 1.0).astype(np.float32)
                obs, _, term, trunc, info = env.step(action)
                if term or trunc:
                    contacts += int(info["made_contact"])
                    scores += int(info["scored"])
                    break
        env.close()
        r = dict(contact=contacts / args.episodes, ret=scores / args.episodes)
        results.append(r)
        print(
            f"  seed[{i}] off={seed_off:>7d}  "
            f"contact={r['contact']:.2%}  return={r['ret']:.2%}"
        )

    c = np.array([r["contact"] for r in results])
    s = np.array([r["ret"] for r in results])
    print()
    print(f"contact_rate  mean={c.mean():.2%}  std={c.std(ddof=1):.2%}  "
          f"range=[{c.min():.2%}, {c.max():.2%}]")
    print(f"return_rate   mean={s.mean():.2%}  std={s.std(ddof=1):.2%}  "
          f"range=[{s.min():.2%}, {s.max():.2%}]")
    print(f"wall: {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
