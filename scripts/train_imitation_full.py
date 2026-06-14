"""Imitation warm-start full pipeline for T4: demos + BC + seeded PPO.

Single-job orchestrator that runs:
    1. scripts/collect_demos.py       (5000 eps, ~5 min)
    2. scripts/train_bc.py            (50 epochs, ~3 min on CPU; faster on T4)
    3. scripts/seed_ppo_from_bc.py    (PPO_STEPS, default 11.75M)

All artefacts under PINGPONG_LOG_ROOT:
    <root>/demos.npz
    <root>/bc_model.pt
    <root>/ppo/model.zip
    <root>/ppo/summary.json
    <root>/summary.json   (combined)

Env-var overrides for budgets:
    DEMO_EPISODES   default 5000
    BC_EPOCHS       default 50
    PPO_STEPS       default 11_750_000

Usage:
    PINGPONG_DEVICE=cuda PINGPONG_LOG_ROOT=/workspace/runs/... \
        python scripts/train_imitation_full.py
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LOG_ROOT = Path(
    os.environ.get(
        "PINGPONG_LOG_ROOT",
        str(ROOT / "runs" / "phase4a" / "imitation-full"),
    )
)


def run(cmd: list[str], env: dict[str, str] | None = None) -> None:
    """Run cmd, raising on failure."""
    print(f"\n+ {' '.join(cmd)}")
    sys.stdout.flush()
    e = os.environ.copy()
    if env:
        e.update(env)
    res = subprocess.run(cmd, env=e)
    if res.returncode != 0:
        sys.exit(f"FAILED ({res.returncode}): {' '.join(cmd)}")


def main() -> None:
    """Orchestrate demos -> BC -> seeded PPO."""
    LOG_ROOT.mkdir(parents=True, exist_ok=True)
    print(f"Imitation full pipeline. log_root = {LOG_ROOT}")

    demo_eps = int(os.environ.get("DEMO_EPISODES", 5000))
    bc_epochs = int(os.environ.get("BC_EPOCHS", 50))
    ppo_steps = int(os.environ.get("PPO_STEPS", 11_750_000))
    print(f"  demo_eps   = {demo_eps:,}")
    print(f"  bc_epochs  = {bc_epochs}")
    print(f"  ppo_steps  = {ppo_steps:,}")

    py = sys.executable
    demos_path = LOG_ROOT / "demos.npz"
    bc_path = LOG_ROOT / "bc_model.pt"
    ppo_dir = LOG_ROOT / "ppo"

    # ---- 1. Collect demos (CPU) ----
    if not demos_path.exists():
        run([
            py, str(ROOT / "scripts" / "collect_demos.py"),
            "--episodes", str(demo_eps),
            "--out", str(demos_path),
        ])
    else:
        print(f"  reusing existing {demos_path}")

    # ---- 2. BC training ----
    if not bc_path.exists():
        run([
            py, str(ROOT / "scripts" / "train_bc.py"),
            "--demos", str(demos_path),
            "--out", str(bc_path),
            "--epochs", str(bc_epochs),
            "--device", os.environ.get("PINGPONG_DEVICE", "cpu"),
        ])
    else:
        print(f"  reusing existing {bc_path}")

    # ---- 3. PPO from BC seed ----
    run([
        py, str(ROOT / "scripts" / "seed_ppo_from_bc.py"),
        "--mode", "full",
        "--steps", str(ppo_steps),
        "--bc-model", str(bc_path),
        "--log-root", str(ppo_dir),
    ])

    # ---- combined summary ----
    ppo_summary = json.loads((ppo_dir / "summary.json").read_text())
    combined = {
        "demo_eps": demo_eps,
        "bc_epochs": bc_epochs,
        "ppo_steps": ppo_steps,
        "ppo": ppo_summary,
    }
    (LOG_ROOT / "summary.json").write_text(json.dumps(combined, indent=2))
    print(f"\nWrote {LOG_ROOT}/summary.json")
    print(
        f"  PPO before: contact={ppo_summary['before']['contact_rate']:.2%}  "
        f"return={ppo_summary['before']['return_rate']:.2%}"
    )
    print(
        f"  PPO after:  contact={ppo_summary['after']['contact_rate']:.2%}  "
        f"return={ppo_summary['after']['return_rate']:.2%}"
    )


if __name__ == "__main__":
    main()
