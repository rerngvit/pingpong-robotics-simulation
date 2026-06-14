"""Record an offline mp4 of the scripted (hand-coded) return policy.

Mirrors record_policy_video.py but for the scripted policy from
src/pingpong/tt_scripted.py. Useful for visualising the geometry of the
task without needing a trained PPO checkpoint.

Usage:
    .venv/bin/python scripts/record_scripted_video.py --out videos/scripted.mp4 --episodes 15
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--episodes", type=int, default=15)
    p.add_argument("--difficulty", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=20000)
    p.add_argument("--width", type=int, default=640)
    p.add_argument("--height", type=int, default=480)
    p.add_argument("--gl", default=os.environ.get("MUJOCO_GL", "glfw"))
    args = p.parse_args()

    os.environ["MUJOCO_GL"] = args.gl

    import imageio  # noqa: E402
    import mujoco  # noqa: E402
    import numpy as np  # noqa: E402

    from pingpong.tt_env import TableTennisEnv  # noqa: E402
    from pingpong.tt_scripted import ScriptedPolicy  # noqa: E402

    args.out.parent.mkdir(parents=True, exist_ok=True)

    env = TableTennisEnv(difficulty=args.difficulty)
    policy = ScriptedPolicy(env)

    renderer = mujoco.Renderer(env.model, width=args.width, height=args.height)
    cam = mujoco.MjvCamera()
    mujoco.mjv_defaultCamera(cam)
    cam.distance = 4.5
    cam.azimuth = 110.0
    cam.elevation = -25.0
    cam.lookat[:] = [-1.7, 0.0, 0.4]   # mid-table, just above table top

    print(f"Recording {args.episodes} scripted-policy episodes at d={args.difficulty} -> {args.out}")
    contacts = scores = 0
    fps = 100
    with imageio.get_writer(args.out, fps=fps, codec="libx264", quality=8) as writer:
        for ep in range(args.episodes):
            obs, _ = env.reset(seed=args.seed + ep)
            policy.reset()
            had_contact = had_score = False
            ep_len = 0
            while True:
                action = policy.act(env)
                obs, _, term, trunc, info = env.step(action)
                ep_len += 1
                renderer.update_scene(env.data, camera=cam)
                writer.append_data(renderer.render())
                if term or trunc:
                    had_contact = bool(info["made_contact"])
                    had_score = bool(info["scored"])
                    break
            contacts += int(had_contact)
            scores += int(had_score)
            tag = "RETURN" if had_score else "CONTACT" if had_contact else "MISS"
            print(f"  ep {ep + 1}/{args.episodes}: {tag} (len={ep_len})")
            if ep + 1 < args.episodes:
                blank = np.zeros((args.height, args.width, 3), dtype=np.uint8)
                for _ in range(20):
                    writer.append_data(blank)
    env.close()

    sz = args.out.stat().st_size / 1e6
    print(
        f"\nWrote {args.out} ({sz:.1f} MB)  "
        f"contacts={contacts}/{args.episodes}  returns={scores}/{args.episodes}"
    )


if __name__ == "__main__":
    main()
