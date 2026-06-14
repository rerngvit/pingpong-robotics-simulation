"""Record an offline mp4 of a trained policy.

Renders deterministic-policy episodes via mujoco.Renderer (offscreen
EGL/OSMesa, no viewer required) and writes a single mp4 file via
imageio. By default records 5 episodes (a mix of contacts, returns,
and misses) at 100 Hz, which yields ~15 seconds of video.

Usage:
    .venv/bin/python scripts/record_policy_video.py \\
        --model runs/realnet-100m/ppo/model.zip \\
        --out videos/best.mp4 \\
        --episodes 5

Notes:
    * Uses MUJOCO_GL=glfw on macOS by default (matches the interactive
      viewer's backend; no special setup needed). Override with --gl
      if you want offscreen-headless on a server.
    * 480p output to keep file size down. Bump --height/--width if you
      want sharper.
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
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--episodes", type=int, default=5)
    p.add_argument("--difficulty", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=20000)
    p.add_argument("--width", type=int, default=640)
    p.add_argument("--height", type=int, default=480)
    p.add_argument(
        "--gl",
        default=os.environ.get("MUJOCO_GL", "glfw"),
        help="OpenGL backend (glfw=visible/macos default, egl/osmesa=headless)",
    )
    p.add_argument(
        "--continuation-steps",
        type=int,
        default=50,
        help="On a successful return the env terminates the moment the ball "
        "bounces on the opponent's half. We then keep simulating physics "
        "for this many extra control steps (default 50 = 0.5s) so the "
        "video shows the post-bounce arc -- ball rolling/bouncing on the "
        "opponent's side after the return is locked in. Holds the last "
        "commanded paddle setpoint.",
    )
    args = p.parse_args()

    # Set MUJOCO_GL before importing mujoco so the renderer picks the right
    # backend.
    os.environ["MUJOCO_GL"] = args.gl

    import imageio  # noqa: E402
    import mujoco  # noqa: E402
    import numpy as np  # noqa: E402
    from stable_baselines3 import PPO  # noqa: E402

    from pingpong.tt_env import TableTennisEnv  # noqa: E402

    if not args.model.exists():
        sys.exit(f"model not found: {args.model}")
    args.out.parent.mkdir(parents=True, exist_ok=True)

    print(f"Loading {args.model}")
    model = PPO.load(str(args.model), device="cpu")
    env = TableTennisEnv(difficulty=args.difficulty)

    renderer = mujoco.Renderer(env.model, width=args.width, height=args.height)
    # Camera: angled side view (the original quarter-back angle). Restored
    # after a brief experiment with a pure-side view -- the angled view
    # reads better as a portfolio demo even though it has slight depth
    # parallax around the net plane.
    cam = mujoco.MjvCamera()
    mujoco.mjv_defaultCamera(cam)
    cam.distance = 4.5
    cam.azimuth = 110.0   # angle around the world z-axis
    cam.elevation = -25.0
    cam.lookat[:] = [-1.4, 0.0, 0.4]   # mid-table, just above table top

    print(
        f"Recording {args.episodes} episodes at d={args.difficulty} -> {args.out}"
    )
    contacts = scores = 0
    # We write frames to a single mp4 spanning all episodes; insert ~5
    # blank frames as separators for legibility.
    fps = 100
    with imageio.get_writer(args.out, fps=fps, codec="libx264", quality=8) as writer:
        for ep in range(args.episodes):
            obs, _ = env.reset(seed=args.seed + ep)
            had_contact = had_score = False
            ep_len = 0
            while True:
                action, _ = model.predict(obs, deterministic=True)
                obs, _, term, trunc, info = env.step(action)
                ep_len += 1
                renderer.update_scene(env.data, camera=cam)
                frame = renderer.render()
                writer.append_data(frame)
                if term or trunc:
                    had_contact = bool(info["made_contact"])
                    had_score = bool(info["scored"])
                    break

            # Continuation: step the physics directly past the env's
            # termination so the post-return arc (ball clearing the net,
            # second bounce, rolling) is visible. Hold the most recent
            # action's setpoint; don't call env.step (it would auto-reset
            # via Gymnasium semantics). We use mj_step against env.model
            # and env.data, which are still alive after termination.
            if had_score and args.continuation_steps > 0:
                for _ in range(args.continuation_steps):
                    for _sub in range(env.frame_skip):
                        mujoco.mj_step(env.model, env.data)
                    renderer.update_scene(env.data, camera=cam)
                    writer.append_data(renderer.render())

            contacts += int(had_contact)
            scores += int(had_score)
            tag = (
                "RETURN" if had_score
                else "CONTACT" if had_contact
                else "MISS"
            )
            print(f"  ep {ep + 1}/{args.episodes}: {tag} (len={ep_len})")
            # Black separator frames between episodes.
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
