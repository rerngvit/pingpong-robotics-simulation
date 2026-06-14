"""Phase 4a — Gymnasium env for the Panda table-tennis return task.

One serve per episode. The agent commands joint position deltas (7-dim, ±0.05
rad/step) which are integrated into a setpoint that the Panda's PD position
actuators track.

Reward stack (phase-keyed; v5.2-clean = the v5.2 design that was killed mid-run
before we got a clean number; v5.3/v5.4 apex-target experiments reverted):
    PRE-CONTACT (fires only after the ball has bounced on our own half AND
                 paddle has not yet contacted; penalty form so 0 = ideal):
        R_pre_contact_dist   = -1.0 * ‖paddle - ball‖
            Live-ball target. Apex-target experiments (v5.3/v5.4) collapsed
            to 0% contact: targeting a fixed 3D point caused the policy to
            arrive there too early, before the ball did, then drift away
            before the ball arrived. Live-ball is operationally simpler
            and was working in v4.

    POST-CONTACT (after contact, before scoring; bonus form so contact is
                  never net-negative even with a poor strike):
        R_post_contact_pos   = +1.0  * max(0, 1.0 - dist(ball, opponent_half))
        R_post_contact_vel   = +0.5  * max(0, ball_vel · dir_to_opponent_half)

    STEP-WISE (every step):
        R_step_ctrl          = -0.005 * ‖action‖²
        R_step_alive         = +0.05
        R_step_jerk          = -0.001 * ‖action - prev_action‖²
        R_step_pose          = +0.05  * exp(-‖q - q_home‖² / 1.0)

    EVENT (sparse, fires once per episode):
        R_event_contact      = +20    on first paddle-ball contact
        R_event_direction    = +2 * max(0, v_out·d_target/‖v_out‖) * ‖v_out‖
                                       on first paddle-ball contact
                                       (rewards a clean, well-aimed strike)
        R_event_nhr          = +5 * exp(-10 * |z_at_net - 0.20|)  on contact
                               if predicted z-at-net is in [0.05, 0.30] above
                               table; -2 otherwise
        R_event_return       = +50    on ball landing on opponent's half post-contact
        R_event_terminal     = -2     on terminal failure without return

Action space:
    Box(low=-1, high=1, shape=(7,), float32) — scaled to ±MAX_DQ rad/step.

Observation space (33,):
    7 joint positions (q),
    7 joint velocities (qd),
    3 ball position (xyz, world),
    3 ball linear velocity (ẋẏż, world),
    3 paddle position (xyz, world),
    4 paddle quaternion (w,x,y,z, world),
    3 paddle linear velocity (world),
    3 paddle angular velocity (world).

Episode terminates on:
    success: ball lands on opponent's half (x ∈ [-2.84, -1.47]) AFTER contact
    fail-pass: ball x > +0.10 (passed the robot)
    fail-floor: ball z < -0.45 (hit the floor; floor sits at z=-0.5)
    truncate: 3 sec horizon (300 control steps at 10 ms each).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import gymnasium as gym
import mujoco
import numpy as np
from gymnasium import spaces

DEFAULT_MODEL_PATH = (
    Path(__file__).resolve().parent.parent.parent / "models" / "table_tennis.xml"
)

# Action scaling: each component of the policy output (in [-1, 1]) becomes a
# joint-angle delta of up to MAX_DQ radians, clipped to the joint range.
MAX_DQ = 0.05  # rad per control step (about 2.9°)

# World-frame thresholds. As of 2026-06-13 the table was shifted -0.30 m
# in x to give the robot 30 cm more standoff (less "physically impossible
# to reach" cases at high serve speeds). All x-axis world constants here
# are the post-shift values; the +0 robot baseline stays at world origin.
TABLE_TOP_Z = 0.26          # world z of the table top
NET_X = -1.77               # net at x = -1.77 (table center; was -1.47)
TABLE_FAR_X = -3.14         # far edge (was -2.84)
TABLE_NEAR_X = -0.40        # near edge (was -0.10; 30 cm extra standoff)
ROBOT_PAST_X = 0.10         # ball passed the robot
FLOOR_Z = -0.5              # floor height in world coords
FLOOR_KILL_Z = -0.45        # ball below this = ball on floor

# Episode horizon.
CONTROL_HZ = 100
EPISODE_SECONDS = 3.0
MAX_EPISODE_STEPS = int(CONTROL_HZ * EPISODE_SECONDS)

# Ball-position history: a rolling buffer of the last N ball xyz positions
# is appended to the obs so the policy can implicitly estimate velocity and
# acceleration. Matches Line-1 paper conventions.
BALL_HISTORY_LEN = 3
# Joint-position history (Rec. 4 of docs/phase4a/reward-redesign.md):
# enables the jerk penalty below to be learnable — the policy needs to
# see its own past joint state to optimize against self-jerkiness.
JOINT_HISTORY_LEN = 3

# Reward weights, grouped by phase.
# v5 redesign per docs/phase4a/reward-redesign.md (informed by DeepMind 2024 +
# ICMRE 2026). Headline change: dynamic range collapsed so a 'doing well'
# episode is strictly positive at every phase, not just on rare success events.
#
# Pre-contact dense: drives the paddle to the live ball after own-court bounce.
# v5.3/v5.4 experimented with targeting the predicted apex of the post-bounce
# arc (the vz=0 moment a real player aims for); both collapsed to 0% contact
# because targeting a fixed 3D point made the paddle arrive too early.
# Live-ball reverted in this v5.2-clean iteration.
W_PRE_CONTACT_DIST = 1.0
# Post-contact dense: drives the ball toward the opponent's half (position + velocity).
# Both gated to fire only between first contact and a successful return.
W_POST_CONTACT_POS = 1.0   # was 1.5
POST_CONTACT_POS_D_MAX = 1.0  # was 1.5; tighter saturation near target
W_POST_CONTACT_VEL = 0.5   # was 1.0
# Step-wise dense: small always-on terms.
W_STEP_CTRL = 0.005        # was 0.001 — DeepMind has ~2.0 total smoothness weight; we bump this 5×
W_STEP_ALIVE = 0.05        # was 0.01 — keep "engaging" attractive
W_STEP_JERK = 0.001        # NEW (Rec. 3): penalize action delta to encourage smooth trajectories
W_STEP_POSE_ANCHOR = 0.05  # NEW (Rec. 5): exp-decay reward toward home keyframe pose
POSE_ANCHOR_TAU = 1.0      # exponent denominator: r = +W * exp(-|q - q_anchor|² / TAU)
# Sparse event bonuses/penalties.
B_EVENT_CONTACT = 20.0     # was 50 — relax magnitude so it doesn't dominate the optimum
B_EVENT_RETURN = 200.0     # 2026-06-15: 50 -> 200 (4×). The 200M run plateaued
                           # at 100% contact / 0% return because the return event
                           # was worth only +50 vs ~+125 from per-episode dense
                           # post-contact terms; PPO maxed the proxy. Quadrupling
                           # makes the actual return outcome dominate.
P_EVENT_TERMINAL = 2.0     # was 10 — reduce the "death-spiral" attractor
# Directional bonus: at the moment of first paddle-ball contact, reward the
# outgoing ball velocity component toward the opponent's half, scaled by
# the speed magnitude. Clipped non-negative so a wild backswing earns 0.
K_EVENT_DIRECTION = 5.0    # 2026-06-15: 8.0 -> 5.0. The 200M reward-hacking
                           # collapse showed that combined with the dense
                           # post-contact terms, K=8 was making "push the
                           # ball generally toward opponent" more valuable
                           # than the actual return event. Toning down to 5
                           # while bumping B_EVENT_RETURN to 200 rebalances
                           # the gradient toward landing the ball.
                           # (History: v4 was 5.0, v5 reduced to 2.0,
                           # 2026-06-13 bumped to 8.0 -- now back to 5.0.)
# Net Height Reward (Rec. 2): at the moment of contact, forward-simulate the
# ball under gravity until it crosses the net plane (x = NET_X) and reward
# clearance height. DeepMind's NHR peaks at z=0.173 above the net post; ours
# uses world coords so we anchor at NHR_TARGET_Z (table top + 17 cm clearance).
W_EVENT_NHR_PEAK = 5.0
P_EVENT_NHR_OFF = 2.0      # penalty when ball won't clear the net at a healthy height
NHR_TARGET_Z = 0.20        # world z. Table top is at TABLE_TOP_Z=0.26, so this is just above it.
NHR_BAND_LO = 0.05         # ball clears net somewhere in here (z above table_top)
NHR_BAND_HI = 0.30         # band where the gaussian applies; outside -> -P_EVENT_NHR_OFF
NHR_GAUSS_K = 10.0         # exponent: exp(-K * |z - target|)
# Forward-simulator (used by NHR only):
NHR_DT = 0.005             # integration step for ballistic forward-sim
NHR_MAX_T = 1.5            # cap forward-sim seconds
NHR_TABLE_COR = 0.88       # restitution if the predicted trajectory hits the table en route

# Opponent's half = axis-aligned rectangle on the table surface.
# x ∈ [TABLE_FAR_X, NET_X], y ∈ [-TABLE_HALF_WIDTH, TABLE_HALF_WIDTH], z = TABLE_TOP_Z.
TABLE_HALF_WIDTH = 0.7625

# Serve distribution. The env's `difficulty` argument linearly interpolates
# between EASY and HARD.
#   EASY: slow lobbed serve already past the net, gently arcing toward the
#   paddle. Spawned at x=-1.0 (well inside our court, past NET_X=-1.47),
#   z=0.45, vx=+2.0, vz=+2.0. Bounces near x=-0.4 ~0.5 s later (own_court
#   gate fires), then arcs forward; reaches paddle plane at sensible height.
#   HARD: current nominal serve from the far baseline.
SERVE_EASY = dict(x=-2.5, z=0.50, vx=2.5, vz=0.5,
                  y_jit=0.0, vx_jit=0.0, vz_jit=0.0)
# 2026-06-13: real ping-pong serve. Ball is held just above server's table
# (z0=0.60, ~34 cm above table top), struck forward with low arc:
#   * spawn at x=-3.10 (server's far baseline area)
#   * vx=3.0, vz=0.5 (forward + slight upward)
#   * bounce 1 on server's half at x≈-2.14 (mid-court)
#   * clear net at z≈0.47 (6 cm above net top z=0.41)
#   * bounce 2 on robot's half at x≈-0.73 (well-centered)
#   * arrive at strike point x≈+0.20, z≈0.42 — comfortable paddle-reach
# All four constraints satisfied: bounce-bounce-net-clear-paddle-reachable.
SERVE_HARD = dict(x=-3.10, z=0.60, vx=3.0, vz=0.5,
                  y_jit=0.20, vx_jit=0.20, vz_jit=0.20)


def _interp_serve(difficulty: float) -> dict[str, float]:
    """Linearly interpolate serve params between SERVE_EASY (0.0) and SERVE_HARD (1.0)."""
    d = float(np.clip(difficulty, 0.0, 1.0))
    return {k: (1.0 - d) * SERVE_EASY[k] + d * SERVE_HARD[k] for k in SERVE_EASY}


class TableTennisEnv(gym.Env):
    """Phase-4a env: Panda returns a served ball.

    Action space:
        Box(-1, 1, (7,)) — joint position deltas, scaled to ±MAX_DQ rad/step.
    Observation space (63,):
        7 joint q + 7 qd + 3 ball xyz + 3 ball vel + 3 paddle xyz + 4 paddle quat +
        3 paddle linear vel + 3 paddle angular vel +
        9 ball position history (3 past control steps × xyz, oldest first) +
        21 joint position history (3 past control steps × 7 joints, oldest first).
    Reward stack:
        See module docstring.
    Curriculum:
        `difficulty` (0.0 = stationary-ish drop, 1.0 = full nominal serve) is
        interpolated by `_interp_serve` and used in `_serve()`.
    """

    metadata = {"render_modes": ["rgb_array"], "render_fps": CONTROL_HZ}

    def __init__(
        self,
        model_path: str | Path = DEFAULT_MODEL_PATH,
        *,
        max_episode_steps: int = MAX_EPISODE_STEPS,
        render_mode: str | None = None,
        difficulty: float = 1.0,
    ) -> None:
        """Build the env from `models/table_tennis.xml`.

        Args:
            model_path: Path to the MJCF.
            max_episode_steps: Truncation horizon (env step count, not sim time).
            render_mode: "rgb_array" enables `render()`; None disables rendering.
            difficulty: 0.0 (easy curriculum start) ... 1.0 (full nominal serve).
        """
        super().__init__()
        self.model = mujoco.MjModel.from_xml_path(str(model_path))
        self.data = mujoco.MjData(self.model)
        self.max_episode_steps = max_episode_steps
        self.render_mode = render_mode
        # Curriculum: 0.0 = trivial drop near paddle, 1.0 = full nominal serve.
        self.difficulty = float(np.clip(difficulty, 0.0, 1.0))
        self._serve_params = _interp_serve(self.difficulty)

        # ---- Compute frame_skip so we hit CONTROL_HZ. ----
        sim_dt = float(self.model.opt.timestep)
        self.frame_skip = max(1, int(round((1.0 / CONTROL_HZ) / sim_dt)))

        # ---- Look up ids we'll need every step. ----
        self.panda_jnt_qadr = np.array(
            [
                int(self.model.jnt_qposadr[
                    mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, f"joint{i+1}")
                ])
                for i in range(7)
            ]
        )
        self.panda_jnt_vadr = np.array(
            [
                int(self.model.jnt_dofadr[
                    mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, f"joint{i+1}")
                ])
                for i in range(7)
            ]
        )
        self.ball_jnt = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "ball_free")
        self.ball_qadr = int(self.model.jnt_qposadr[self.ball_jnt])
        self.ball_vadr = int(self.model.jnt_dofadr[self.ball_jnt])
        self.paddle_jnt = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "paddle_free")
        self.paddle_qadr = int(self.model.jnt_qposadr[self.paddle_jnt])
        self.paddle_vadr = int(self.model.jnt_dofadr[self.paddle_jnt])
        self.paddle_body = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "paddle")
        self.attachment_body = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "attachment")
        self.ball_body = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "ball")
        self.table_geom = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "table_top")
        self.paddle_geoms = {
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, n)
            for n in ("paddle_face_red", "paddle_face_black", "paddle_handle")
        }
        self.ball_geom = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "ball_geom")

        # Cached arrays for ctrl/setpoint.
        self._ctrl_lo = self.model.actuator_ctrlrange[:7, 0].astype(np.float32)
        self._ctrl_hi = self.model.actuator_ctrlrange[:7, 1].astype(np.float32)

        # Spaces.
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(7,), dtype=np.float32)
        obs_dim = 33 + 3 * BALL_HISTORY_LEN + 7 * JOINT_HISTORY_LEN
        obs_high = np.full(obs_dim, np.inf, dtype=np.float32)
        self.observation_space = spaces.Box(low=-obs_high, high=obs_high, dtype=np.float32)

        # Per-episode state.
        self._step_count = 0
        self._made_contact = False
        self._scored = False
        self._own_court_bounced = False
        self._post_contact_table_bounce_x: float | None = None
        # Ball-position history buffer (oldest first). Filled on reset.
        self._ball_history: np.ndarray = np.zeros((BALL_HISTORY_LEN, 3), dtype=np.float32)
        # Joint-position history (oldest first). Used by jerk penalty + obs.
        self._joint_history: np.ndarray = np.zeros((JOINT_HISTORY_LEN, 7), dtype=np.float32)
        # Previous action (for jerk penalty: |a - a_prev|²). Reset clears this.
        self._prev_action: np.ndarray = np.zeros(7, dtype=np.float32)
        self._setpoint = np.zeros(7, dtype=np.float64)
        self._renderer: mujoco.Renderer | None = None

    # ------- helpers -------

    def _get_obs(self) -> np.ndarray:
        """Build the 63-dim observation vector (see class docstring for layout)."""
        q = self.data.qpos[self.panda_jnt_qadr]
        qd = self.data.qvel[self.panda_jnt_vadr]
        ball_xyz = self.data.qpos[self.ball_qadr : self.ball_qadr + 3]
        ball_vel = self.data.qvel[self.ball_vadr : self.ball_vadr + 3]
        paddle_xyz = self.data.xpos[self.paddle_body]
        paddle_quat = self.data.xquat[self.paddle_body]
        # cvel layout for free-bodies is [angular_xyz, linear_xyz] in world frame.
        cvel = self.data.cvel[self.paddle_body]
        paddle_ang_vel = cvel[:3]
        paddle_lin_vel = cvel[3:]
        return np.concatenate(
            [q, qd, ball_xyz, ball_vel, paddle_xyz, paddle_quat,
             paddle_lin_vel, paddle_ang_vel,
             self._ball_history.reshape(-1),
             self._joint_history.reshape(-1)]
        ).astype(np.float32)

    def _paddle_face_normal(self) -> np.ndarray:
        """World-frame normal of the paddle face (paddle's local +Z axis)."""
        # xmat is 9-d row-major; cols are world axes of the body's local frame.
        xmat = self.data.xmat[self.paddle_body].reshape(3, 3)
        return xmat[:, 2]  # body-local +Z

    def _detect_paddle_ball_contact(self) -> bool:
        """True iff a contact between the ball and any paddle geom is active this substep."""
        for i in range(self.data.ncon):
            c = self.data.contact[i]
            geoms = (int(c.geom1), int(c.geom2))
            if self.ball_geom in geoms and any(g in self.paddle_geoms for g in geoms):
                return True
        return False

    def _dist_to_opponent_half(self, ball_xyz: np.ndarray) -> float:
        """Euclidean distance from ball to nearest point on opponent's half surface."""
        bx, by, bz = float(ball_xyz[0]), float(ball_xyz[1]), float(ball_xyz[2])
        # Clamped distance in each axis (Linf-style projection onto the rectangle).
        dx = max(0.0, TABLE_FAR_X - bx, bx - NET_X)
        dy = max(0.0, abs(by) - TABLE_HALF_WIDTH)
        dz = bz - TABLE_TOP_Z
        return float(np.sqrt(dx * dx + dy * dy + dz * dz))

    def _vec_to_opponent_half(self, ball_xyz: np.ndarray) -> np.ndarray:
        """Vector from ball to nearest point on opponent's half. Zero if ball already there."""
        bx, by, bz = float(ball_xyz[0]), float(ball_xyz[1]), float(ball_xyz[2])
        # Project ball onto the closest point of the rectangle on the table top.
        cx = min(NET_X, max(TABLE_FAR_X, bx))
        cy = min(TABLE_HALF_WIDTH, max(-TABLE_HALF_WIDTH, by))
        cz = TABLE_TOP_Z
        return np.array([cx - bx, cy - by, cz - bz], dtype=np.float64)

    def _predict_z_at_net(self, ball_xyz: np.ndarray, ball_vel: np.ndarray) -> float | None:
        """Forward-simulate the ball under gravity until it crosses x=NET_X.

        Returns the predicted z at that crossing, in WORLD coordinates (so
        the table top sits at TABLE_TOP_Z). None if the ball never reaches
        the net plane within NHR_MAX_T (e.g. it's heading away from the net,
        or stalls).

        Used by R_event_nhr (Net Height Reward, Rec. 2 of the redesign doc).
        Approximations: no drag, no spin, ideal table COR. Good enough for
        Phase-4a fixed-physics shaping.
        """
        x, y, z = float(ball_xyz[0]), float(ball_xyz[1]), float(ball_xyz[2])
        vx, vy, vz = float(ball_vel[0]), float(ball_vel[1]), float(ball_vel[2])
        # Direction to the net from the current x.
        toward_net = NET_X - x
        if abs(vx) < 1e-6 or (toward_net > 0) != (vx > 0):
            return None  # ball isn't moving toward the net
        n_steps = int(NHR_MAX_T / NHR_DT)
        for _ in range(n_steps):
            x_prev = x
            x += vx * NHR_DT
            y += vy * NHR_DT
            z += vz * NHR_DT
            vz -= 9.81 * NHR_DT
            # Bounce on our own court if applicable.
            if z < TABLE_TOP_Z and TABLE_NEAR_X >= x >= NET_X and vz < 0:
                z = TABLE_TOP_Z + (TABLE_TOP_Z - z)
                vz = -vz * NHR_TABLE_COR
            # Crossed the net plane (either direction).
            if (x_prev <= NET_X <= x) or (x_prev >= NET_X >= x):
                return z
            if z < FLOOR_Z:
                return None
        return None

    def _detect_table_bounce_x(self) -> float | None:
        """If ball is currently in contact with the table top, return its x. Else None."""
        for i in range(self.data.ncon):
            c = self.data.contact[i]
            geoms = (int(c.geom1), int(c.geom2))
            if self.ball_geom in geoms and self.table_geom in geoms:
                return float(self.data.qpos[self.ball_qadr])
        return None

    def _serve(self) -> None:
        """Teleport the ball to the serve position and assign initial velocity.

        Uses the (already difficulty-interpolated) self._serve_params dict.
        Lateral and velocity jitter scale with difficulty (zero at d=0).
        """
        rng = self.np_random
        p = self._serve_params
        # Lateral and velocity jitter scale with difficulty (zero at difficulty=0).
        y = float(rng.uniform(-p["y_jit"], p["y_jit"])) if p["y_jit"] > 0 else 0.0
        vx = p["vx"] + (float(rng.uniform(-p["vx_jit"], p["vx_jit"])) if p["vx_jit"] > 0 else 0.0)
        vz = p["vz"] + (float(rng.uniform(-p["vz_jit"], p["vz_jit"])) if p["vz_jit"] > 0 else 0.0)
        self.data.qpos[self.ball_qadr : self.ball_qadr + 3] = [p["x"], y, p["z"]]
        self.data.qpos[self.ball_qadr + 3 : self.ball_qadr + 7] = [1, 0, 0, 0]
        self.data.qvel[self.ball_vadr : self.ball_vadr + 3] = [vx, 0.0, vz]
        self.data.qvel[self.ball_vadr + 3 : self.ball_vadr + 6] = 0.0

    # ------- gymnasium API -------

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """Reset to the 'ready' keyframe + serve a fresh ball; return (obs, info)."""
        super().reset(seed=seed)
        # Start from the 'ready' keyframe (Panda home + paddle on EE).
        key_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_KEY, "ready")
        if key_id >= 0:
            mujoco.mj_resetDataKeyframe(self.model, self.data, key_id)
        else:
            mujoco.mj_resetData(self.model, self.data)
        # Setpoint follows current joint positions; ctrl mirrors it.
        self._setpoint[:] = self.data.qpos[self.panda_jnt_qadr]
        self.data.ctrl[:7] = self._setpoint
        # Capture the home pose for the pose-anchor reward (Rec. 5). This is
        # set fresh every reset so curriculum stages with different keyframes
        # would still anchor to *their* home; for our scene the keyframe is
        # constant.
        self._home_setpoint: np.ndarray = self.data.qpos[self.panda_jnt_qadr].copy().astype(np.float32)

        # Place the paddle freejoint at the EE pose so the weld is already
        # satisfied and there's no transient at the start of the episode.
        mujoco.mj_forward(self.model, self.data)
        ee_pos = self.data.xpos[self.attachment_body].copy()
        ee_quat = self.data.xquat[self.attachment_body].copy()
        self.data.qpos[self.paddle_qadr : self.paddle_qadr + 3] = ee_pos
        self.data.qpos[self.paddle_qadr + 3 : self.paddle_qadr + 7] = ee_quat
        self.data.qvel[self.paddle_vadr : self.paddle_vadr + 6] = 0.0

        self._serve()
        mujoco.mj_forward(self.model, self.data)

        self._step_count = 0
        self._made_contact = False
        self._scored = False
        self._own_court_bounced = False
        self._post_contact_table_bounce_x = None
        # Pre-fill the history buffers so the obs is well-defined on step 0.
        ball_xyz = self.data.qpos[self.ball_qadr : self.ball_qadr + 3].copy()
        self._ball_history[:] = ball_xyz.astype(np.float32)
        joint_q = self.data.qpos[self.panda_jnt_qadr].copy()
        self._joint_history[:] = joint_q.astype(np.float32)
        # Reset previous-action state used by jerk penalty.
        self._prev_action[:] = 0.0
        return self._get_obs(), {}

    def step(
        self,
        action: np.ndarray,
    ) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        """Advance one control step. Returns (obs, reward, terminated, truncated, info)."""
        action = np.asarray(action, dtype=np.float64).clip(-1.0, 1.0)
        # Apply position-delta action to running setpoint, clipped to actuator range.
        self._setpoint = np.clip(self._setpoint + MAX_DQ * action, self._ctrl_lo, self._ctrl_hi)
        self.data.ctrl[:7] = self._setpoint

        contact_this_step = False
        for _ in range(self.frame_skip):
            mujoco.mj_step(self.model, self.data)
            if not self._made_contact and self._detect_paddle_ball_contact():
                self._made_contact = True
                contact_this_step = True
            # Track first table bounce on OUR half (used to gate the pre-contact
            # distance reward — policy should react to the bounce, not the serve).
            if not self._own_court_bounced and not self._made_contact:
                bx = self._detect_table_bounce_x()
                if bx is not None and NET_X <= bx <= TABLE_NEAR_X:
                    self._own_court_bounced = True
            # Track post-contact table bounce on opponent's half.
            if self._made_contact and self._post_contact_table_bounce_x is None:
                bx = self._detect_table_bounce_x()
                if bx is not None:
                    self._post_contact_table_bounce_x = bx

        self._step_count += 1

        # ---- reward components ----
        ball_xyz = self.data.qpos[self.ball_qadr : self.ball_qadr + 3].copy()
        paddle_xyz = self.data.xpos[self.paddle_body].copy()
        # FIFO update of the history buffers for the next obs.
        self._ball_history = np.roll(self._ball_history, shift=-1, axis=0)
        self._ball_history[-1] = ball_xyz.astype(np.float32)
        joint_q = self.data.qpos[self.panda_jnt_qadr]
        self._joint_history = np.roll(self._joint_history, shift=-1, axis=0)
        self._joint_history[-1] = joint_q.astype(np.float32)
        diff = ball_xyz - paddle_xyz
        dist = float(np.linalg.norm(diff))

        # ---- termination conditions (computed first so reward gates can use them) ----
        ball_passed = bool(ball_xyz[0] > ROBOT_PAST_X)
        ball_on_floor = bool(ball_xyz[2] < FLOOR_KILL_Z)

        # ---- detect a successful return (sets self._scored) ----
        new_score = False
        if (
            not self._scored
            and self._made_contact
            and self._post_contact_table_bounce_x is not None
            and TABLE_FAR_X <= self._post_contact_table_bounce_x <= NET_X
        ):
            self._scored = True
            new_score = True

        # ---------- PRE-CONTACT (fires only after own-court bounce, before contact) ----------
        # Live-ball target. Pulls the paddle toward the moving ball with a
        # continuous gradient. Apex-target experiments (v5.3/v5.4) collapsed
        # to 0% contact because targeting a fixed 3D point made the paddle
        # arrive too early; live-ball avoids that timing problem.
        r_pre_contact_dist = 0.0
        if not self._made_contact and self._own_court_bounced:
            r_pre_contact_dist = -W_PRE_CONTACT_DIST * dist

        # ---------- POST-CONTACT (after a SUCCESSFUL return) ----------
        # 2026-06-15 Option C: gated on `self._scored == True` instead of
        # `self._made_contact and not self._scored`. The earlier gate paid
        # PPO for "ball has any velocity toward opponent's half + ball is
        # near opponent's half" -- which the 200M run learned to maximise
        # without ever returning the ball ("push it gently mid-court").
        # The new gate pays only AFTER the ball has bounced on the
        # opponent's half (the actual return). This makes the post-contact
        # dense terms a *retroactive* reward for the trajectory that
        # produced the return, eliminating the proxy-reward attractor.
        r_post_contact_pos = 0.0
        r_post_contact_vel = 0.0
        if self._scored:
            d_to = self._dist_to_opponent_half(ball_xyz)
            r_post_contact_pos = W_POST_CONTACT_POS * max(0.0, POST_CONTACT_POS_D_MAX - d_to)
            v_to = self._vec_to_opponent_half(ball_xyz)
            v_to_norm = float(np.linalg.norm(v_to))
            if v_to_norm > 1e-6:
                ball_vel = self.data.qvel[self.ball_vadr : self.ball_vadr + 3]
                proj = float(np.dot(ball_vel, v_to)) / v_to_norm
                r_post_contact_vel = W_POST_CONTACT_VEL * max(0.0, proj)

        # ---------- STEP-WISE (every step) ----------
        r_step_ctrl = -W_STEP_CTRL * float(np.sum(action ** 2))
        r_step_alive = W_STEP_ALIVE
        # Jerk penalty (Rec. 3): penalize the change in action since the
        # previous step. Encourages smooth trajectories and improves
        # warm-start transfer across curriculum stages. Uses self._prev_action
        # from reset / previous step.
        r_step_jerk = -W_STEP_JERK * float(np.sum((action - self._prev_action) ** 2))
        # Pose-anchor reward (Rec. 5): encourage staying near the home pose
        # so the policy returns to a stable hitting posture between shots.
        # Uses the home setpoint from reset (which equals the 'ready' keyframe
        # joint values).
        q_now = self.data.qpos[self.panda_jnt_qadr]
        pose_dist_sq = float(np.sum((q_now - self._home_setpoint) ** 2))
        r_step_pose = W_STEP_POSE_ANCHOR * float(np.exp(-pose_dist_sq / POSE_ANCHOR_TAU))

        # ---------- EVENT (sparse) ----------
        r_event_contact = B_EVENT_CONTACT if contact_this_step else 0.0
        # Directional bonus on first contact: encourages a clean strike that
        # sends the ball *toward* the opponent's half, weighted by speed.
        r_event_direction = 0.0
        # Net Height Reward (Rec. 2): on first contact, predict the ball's
        # z-coordinate when it crosses the net plane and reward clearance.
        # Gaussian peak at NHR_TARGET_Z; hard penalty if outside the band.
        r_event_nhr = 0.0
        if contact_this_step:
            ball_vel = self.data.qvel[self.ball_vadr : self.ball_vadr + 3]
            speed = float(np.linalg.norm(ball_vel))
            if speed > 1e-6:
                v_to = self._vec_to_opponent_half(ball_xyz)
                v_to_norm = float(np.linalg.norm(v_to))
                if v_to_norm > 1e-6:
                    direction = float(np.dot(ball_vel, v_to)) / (speed * v_to_norm)
                    r_event_direction = K_EVENT_DIRECTION * max(0.0, direction) * speed
            # NHR
            z_at_net = self._predict_z_at_net(ball_xyz, ball_vel)
            if z_at_net is None:
                # Forward sim couldn't reach the net (ball heading away or stalled)
                r_event_nhr = -P_EVENT_NHR_OFF
            else:
                # Convert to height-above-table for the band check.
                z_above_table = z_at_net - TABLE_TOP_Z
                if NHR_BAND_LO <= z_above_table <= NHR_BAND_HI:
                    r_event_nhr = W_EVENT_NHR_PEAK * float(
                        np.exp(-NHR_GAUSS_K * abs(z_above_table - NHR_TARGET_Z))
                    )
                else:
                    r_event_nhr = -P_EVENT_NHR_OFF

        r_event_return = B_EVENT_RETURN if new_score else 0.0
        r_event_terminal = 0.0
        if (ball_passed or ball_on_floor) and not self._scored:
            r_event_terminal = -P_EVENT_TERMINAL

        terminated = bool(new_score or ball_passed or ball_on_floor)
        truncated = self._step_count >= self.max_episode_steps

        reward = (
            r_pre_contact_dist
            + r_post_contact_pos
            + r_post_contact_vel
            + r_step_ctrl
            + r_step_alive
            + r_step_jerk
            + r_step_pose
            + r_event_contact
            + r_event_direction
            + r_event_nhr
            + r_event_return
            + r_event_terminal
        )

        # Save action for next step's jerk penalty.
        self._prev_action = action.astype(np.float32).copy()

        info = {
            "made_contact": self._made_contact,
            "scored": self._scored,
            "ball_x": float(ball_xyz[0]),
            "dist_paddle_ball": dist,
        }
        return self._get_obs(), reward, terminated, truncated, info

    def render(self) -> np.ndarray | None:
        """Render an RGB frame; only active when `render_mode='rgb_array'`."""
        if self.render_mode != "rgb_array":
            return None
        if self._renderer is None:
            self._renderer = mujoco.Renderer(self.model, height=240, width=320)
        self._renderer.update_scene(self.data)
        return self._renderer.render()

    def close(self) -> None:
        """Release the offscreen renderer if any."""
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None
