"""Behavior cloning: train a [256,256] MLP to predict scripted-policy
actions from observations.

Loads scripts/collect_demos.py output, fits a network via MSE regression,
saves the trained weights as a .pt file. The output is the input to
scripts/seed_ppo_from_bc.py.

The MLP layout (Linear-Tanh-Linear-Tanh-Linear) and dimensions match SB3
PPO's MlpPolicy with policy_kwargs=dict(net_arch=[256, 256]) and Tanh
activations. After BC training, the weights from this network's three
Linear layers map directly to:
    Linear 0 → mlp_extractor.policy_net[0]   (63→256)
    Linear 2 → mlp_extractor.policy_net[2]   (256→256)
    Linear 4 → action_net                    (256→7)

Usage:
    .venv/bin/python scripts/train_bc.py
    .venv/bin/python scripts/train_bc.py --epochs 100 --batch 512
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
from torch.utils.data import DataLoader, TensorDataset  # noqa: E402


def build_mlp(obs_dim: int, action_dim: int) -> nn.Sequential:
    """Build the policy MLP. SB3 default activation is Tanh; matching it
    here means no activation-mismatch surprises when we copy weights."""
    return nn.Sequential(
        nn.Linear(obs_dim, 256),
        nn.Tanh(),
        nn.Linear(256, 256),
        nn.Tanh(),
        nn.Linear(256, action_dim),
    )


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument(
        "--demos",
        type=Path,
        default=ROOT / "runs" / "phase4a" / "imitation" / "demos.npz",
    )
    p.add_argument(
        "--out",
        type=Path,
        default=ROOT / "runs" / "phase4a" / "imitation" / "bc_model.pt",
    )
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--batch", type=int, default=512)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--val-split", type=float, default=0.1)
    p.add_argument("--device", default="cpu")
    args = p.parse_args()

    print(f"Loading demos from {args.demos}")
    data = np.load(args.demos)
    obs = data["obs"].astype(np.float32)
    actions = data["action"].astype(np.float32)
    print(f"  {len(obs):,} pairs, obs_dim={obs.shape[1]}, action_dim={actions.shape[1]}")
    print(f"  source policy: contact={data['contact_rate']:.2%}, "
          f"return={data['return_rate']:.2%}")

    # 90/10 train/val split.
    n = len(obs)
    perm = np.random.RandomState(0).permutation(n)
    n_val = int(args.val_split * n)
    val_idx = perm[:n_val]
    train_idx = perm[n_val:]

    obs_train = torch.from_numpy(obs[train_idx])
    act_train = torch.from_numpy(actions[train_idx])
    obs_val = torch.from_numpy(obs[val_idx]).to(args.device)
    act_val = torch.from_numpy(actions[val_idx]).to(args.device)
    train_ds = TensorDataset(obs_train, act_train)
    train_loader = DataLoader(
        train_ds, batch_size=args.batch, shuffle=True, num_workers=0
    )

    net = build_mlp(obs.shape[1], actions.shape[1]).to(args.device)
    optim = torch.optim.Adam(net.parameters(), lr=args.lr)
    print(f"\nTraining: {args.epochs} epochs, batch={args.batch}, "
          f"lr={args.lr}, train_n={len(train_idx):,}, val_n={n_val:,}, "
          f"device={args.device}")

    t0 = time.time()
    for epoch in range(args.epochs):
        net.train()
        train_loss = 0.0
        n_batches = 0
        for obs_b, act_b in train_loader:
            obs_b = obs_b.to(args.device)
            act_b = act_b.to(args.device)
            pred = net(obs_b)
            loss = ((pred - act_b) ** 2).mean()
            optim.zero_grad()
            loss.backward()
            optim.step()
            train_loss += loss.item()
            n_batches += 1
        train_loss /= n_batches

        net.eval()
        with torch.no_grad():
            val_pred = net(obs_val)
            val_loss = ((val_pred - act_val) ** 2).mean().item()

        print(
            f"  epoch {epoch + 1:>3d}/{args.epochs}  "
            f"train_mse={train_loss:.5f}  val_mse={val_loss:.5f}  "
            f"elapsed={time.time() - t0:.1f}s"
        )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": net.state_dict(),
            "obs_dim": int(obs.shape[1]),
            "action_dim": int(actions.shape[1]),
            "final_train_mse": float(train_loss),
            "final_val_mse": float(val_loss),
        },
        args.out,
    )
    print(f"\nSaved to {args.out}")


if __name__ == "__main__":
    main()
