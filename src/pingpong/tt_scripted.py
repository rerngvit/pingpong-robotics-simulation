"""Scripted return policy for Phase-4a imitation warm-start.

A hand-coded function that produces nontrivial (~5-15%) return rate on
the table-tennis task. Used as the demonstrator for behavior cloning;
the BC-trained network seeds PPO so PPO starts in a region of policy
space where the +50 return event is observable.

Pipeline at every control step:
    1. Forward-sim the ball under simple gravity (one own-court bounce
       allowed) until x crosses STRIKE_PLANE_X (=0.0, robot baseline).
       Reuses the same physics as tt_hrl._forward_sim_ball_to_strike_plane.
    2. From the predicted contact xyz + ball velocity at contact, compute
       a target paddle pose:
         - paddle_xyz = predicted contact xyz
         - paddle face normal bisects (incoming ball direction reversed)
           and (desired outgoing direction toward opponent's far baseline)
       Bisection makes the elastic bounce reflect approximately toward the
       desired direction, modulo paddle velocity (which we don't control
       precisely here).
    3. Solve IK for the 7 joint angles that put the paddle's body frame
       at the target pose. Damped least squares using mj_jacBody, seeded
       from the current joint config so the solution stays near home.
    4. Return joint deltas = clip(target_q - current_q, -MAX_DQ, MAX_DQ)
       so each control step moves toward the IK solution at the env's
       MAX_DQ speed.

Pre-bounce: hold the home pose (no movement). The scripted policy only
starts targeting after the ball has bounced on our court — the same gate
the v5.2 policy used for its dense pre-contact reward.

Post-contact: hold the joint config the policy was at when contact
happened (avoid weird follow-through that destabilizes the ball).
"""
from __future__ import annotations

import mujoco
import numpy as np

from pingpong.tt_env import (
    MAX_DQ,
    NET_X,
    TABLE_FAR_X,
    TABLE_NEAR_X,
    TABLE_TOP_Z,
    TableTennisEnv,
)

# ---- analytic forward-sim (copy from tt_hrl with one tweak) ----

STRIKE_PLANE_X: float = 0.0  # robot baseline; matches HRL Path C.
SIM_DT: float = 0.005
SIM_MAX_T: float = 1.5
TABLE_COR: float = 0.88

# Aim point on opponent's half: 30 cm from far baseline, centred laterally.
# Used as the eventual landing target for the outgoing ball.
OPPONENT_LAND_XYZ: np.ndarray = np.array(
    [TABLE_FAR_X + 0.30, 0.0, TABLE_TOP_Z], dtype=np.float64
)
# Net-clearance point: where we want the ball to be when it crosses x = NET_X.
# Aim ~25 cm above the net post (ITTF net is 15.25 cm above table + 9.85 cm
# margin above that). Centred laterally for now.
NET_CLEARANCE_XYZ: np.ndarray = np.array(
    [NET_X, 0.0, TABLE_TOP_Z + 0.25], dtype=np.float64
)
# How far past the IK target we tell the LL to aim, in the desired
# outgoing-ball direction. The MAX_DQ ramp is rate-limited so by the time
# the paddle reaches contact it's mid-swing with non-zero velocity.
IK_OVERSHOOT_M: float = 0.01
# Outgoing-ball vx magnitude at contact. Sets strike "speed". Larger →
# faster ball but tighter timing tolerance and harder to land on table.
DEFAULT_VX_OUT: float = -3.5  # negative = toward opponent (NET_X is < 0).
                              # Tuned for the post-2-bounce contact regime: at
                              # contact xyz≈(0, 0, 0.52) with v_in≈(2.84, 0, 0.07),
                              # this produces a sane trajectory landing mid
                              # opponent half. -1.5 (the pre-2-bounce-serve value)
                              # caused the desired arc to demand absurd +vz.


def _forward_sim_to_strike_plane(
    ball_xyz: np.ndarray, ball_vel: np.ndarray
) -> tuple[np.ndarray, np.ndarray] | None:
    """Forward-sim ball until x crosses STRIKE_PLANE_X. Returns (xyz, vel) or None.

    Handles bounces on either half of the table:
      * opponent's half (server side): x in [TABLE_FAR_X, NET_X]
      * robot's half (own side):       x in [NET_X, TABLE_NEAR_X]
    A real serve bounces once on each half before reaching the paddle, so
    the forward-sim must accept up to two bounces. Only the post-second-
    bounce trajectory is what the policy strikes.
    """
    x, y, z = (float(v) for v in ball_xyz)
    vx, vy, vz = (float(v) for v in ball_vel)
    n_steps = int(SIM_MAX_T / SIM_DT)
    for _ in range(n_steps):
        x_prev = x
        x += vx * SIM_DT
        y += vy * SIM_DT
        z += vz * SIM_DT
        vz -= 9.81 * SIM_DT
        # Bounce on either half (server's or robot's). The legal range is
        # the union [TABLE_FAR_X, TABLE_NEAR_X] — anywhere on the table top.
        if z < TABLE_TOP_Z and TABLE_FAR_X <= x <= TABLE_NEAR_X and vz < 0:
            z = TABLE_TOP_Z + (TABLE_TOP_Z - z)
            vz = -vz * TABLE_COR
        if x_prev <= STRIKE_PLANE_X <= x or x_prev >= STRIKE_PLANE_X >= x:
            return (
                np.array([x, y, z], dtype=np.float64),
                np.array([vx, vy, vz], dtype=np.float64),
            )
        if z < -0.45:
            return None
    return None


# ---- pose construction ----

def _quat_from_z_axis(z_axis: np.ndarray) -> np.ndarray:
    """Build a quaternion (w,x,y,z) representing a frame whose +Z = z_axis.

    The remaining axes are chosen to span the plane orthogonal to z_axis;
    the choice doesn't matter for paddle-face reflection (cylindrically
    symmetric about the face normal). We use the cross product with world
    +X as a stable fallback, swapping to +Y if z is parallel to X.
    """
    z = z_axis / max(np.linalg.norm(z_axis), 1e-9)
    helper = np.array([1.0, 0.0, 0.0]) if abs(z[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    x_axis = np.cross(helper, z)
    x_axis /= max(np.linalg.norm(x_axis), 1e-9)
    y_axis = np.cross(z, x_axis)
    R = np.column_stack([x_axis, y_axis, z])
    quat = np.zeros(4)
    mujoco.mju_mat2Quat(quat, R.flatten())
    return quat


def _desired_outgoing_vel(
    contact_xyz: np.ndarray, vx_out: float = DEFAULT_VX_OUT
) -> np.ndarray:
    """Solve for the outgoing ball velocity that produces a parabolic arc
    landing on opponent's half.

    Process:
        1. Pick vx_out (negative; toward opponent). Sets strike speed.
        2. Aim the trajectory at OPPONENT_LAND_XYZ (mid-far on opponent's
           half). Use that landing point + ballistic equations to solve
           for vy_out and vz_out.
        3. If contact happens *above* the net (typical case for a
           paddle-rest-height strike), the parabolic arc to the landing
           point will naturally clear the net. If contact is below the
           net plane the arc clears it on the way up — this is checked
           but not enforced (slow strikes might fail).
    """
    g = 9.81
    cx, cy, cz = (float(v) for v in contact_xyz)
    # Aim for the landing point on opponent's far court.
    dx_land = OPPONENT_LAND_XYZ[0] - cx
    if vx_out * dx_land <= 0:
        vx_out = -2.5  # safety fallback
    t_land = dx_land / vx_out
    if t_land <= 0:
        t_land = 0.6
    # vz_out from ballistic z-equation: cz + vz*t - 0.5*g*t² = OPPONENT_LAND_XYZ.z
    vz_out = (OPPONENT_LAND_XYZ[2] - cz + 0.5 * g * t_land * t_land) / t_land
    # vy_out from straight-line y at landing.
    vy_out = (OPPONENT_LAND_XYZ[1] - cy) / t_land
    return np.array([vx_out, vy_out, vz_out], dtype=np.float64)


def _strike_pose(
    contact_xyz: np.ndarray, ball_vel_at_contact: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute (paddle_xyz, paddle_quat, ik_overshoot_offset) for the strike.

    Two physics derivations:
        1. Solve for desired outgoing ball velocity v_out via _desired_outgoing_vel
           (parabolic arc through NET_CLEARANCE_XYZ).
        2. For an elastic collision between a moving paddle (velocity v_p) and
           ball (velocity v_in), the outgoing ball velocity is:
                v_out = 2(v_p · n)n − v_in + 2(v_in · n)n
           Choosing n along (v_out − v_in) makes the geometry consistent and
           gives v_p · n = ((v_out + v_in) · n) / 2.

    The paddle velocity must come from the LL's joint motion. We don't
    command velocity directly — instead we *overshoot* the IK target by
    IK_OVERSHOOT_M in the v_out direction. The MAX_DQ-rate-limited ramp
    means the paddle is moving in that direction when it reaches the
    contact xyz, with magnitude set by how recently IK was re-solved.
    Returns the overshoot offset so the caller can use it.
    """
    v_in = ball_vel_at_contact
    v_out = _desired_outgoing_vel(contact_xyz)
    # Face normal direction.
    delta = v_out - v_in
    n = delta / max(np.linalg.norm(delta), 1e-9)
    quat = _quat_from_z_axis(n)
    # IK overshoot: push the paddle target IK_OVERSHOOT_M past contact_xyz
    # in the v_out direction so the paddle is mid-swing at contact.
    v_out_dir = v_out / max(np.linalg.norm(v_out), 1e-9)
    overshoot = v_out_dir * IK_OVERSHOOT_M
    return (
        (contact_xyz + overshoot).astype(np.float64),
        quat,
        overshoot,
    )


# ---- IK ----

def _solve_ik(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    panda_jnt_qadr: np.ndarray,
    panda_jnt_vadr: np.ndarray,
    ee_body: int,
    target_pos: np.ndarray,
    target_quat: np.ndarray,
    max_iters: int = 50,
    pos_tol: float = 5e-3,
    rot_tol: float = 5e-2,
    damping: float = 1e-2,
) -> np.ndarray:
    """Damped least-squares IK on the 7 panda joints.

    `ee_body` must be the kinematic end-effector body (the `attachment`
    body, not `paddle` — the paddle is a separate free-body welded to the
    attachment, and mj_jacBody on the paddle returns zeros for the panda
    DOFs because the weld doesn't show up in the kinematic Jacobian).

    Mutates `data.qpos[panda_jnt_qadr]` during iteration, restores the
    original on exit. Returns the IK solution as a 7-vector.
    """
    saved_q = data.qpos[panda_jnt_qadr].copy()
    saved_qpos = data.qpos.copy()

    jacp = np.zeros((3, model.nv))
    jacr = np.zeros((3, model.nv))
    err = np.zeros(6)
    for _ in range(max_iters):
        mujoco.mj_forward(model, data)
        cur_pos = data.xpos[ee_body]
        cur_quat = data.xquat[ee_body]
        # Pos error.
        err[:3] = target_pos - cur_pos
        # Rot error: convert quaternion delta to axis-angle.
        cur_quat_neg = np.zeros(4)
        mujoco.mju_negQuat(cur_quat_neg, cur_quat)
        dquat = np.zeros(4)
        mujoco.mju_mulQuat(dquat, target_quat, cur_quat_neg)
        axis_angle = np.zeros(3)
        mujoco.mju_quat2Vel(axis_angle, dquat, 1.0)
        err[3:] = axis_angle
        if np.linalg.norm(err[:3]) < pos_tol and np.linalg.norm(err[3:]) < rot_tol:
            break
        mujoco.mj_jacBody(model, data, jacp, jacr, ee_body)
        # Take only panda DOFs from the full Jacobian.
        J = np.vstack([jacp[:, panda_jnt_vadr], jacr[:, panda_jnt_vadr]])  # 6 x 7
        # Damped least squares: dq = J^T (J J^T + λ²I)^(-1) err
        JJt = J @ J.T
        damped_inv = np.linalg.solve(JJt + damping ** 2 * np.eye(6), err)
        dq = J.T @ damped_inv
        # Apply the step, clipped per-joint to actuator range.
        new_q = data.qpos[panda_jnt_qadr] + dq
        lo = model.jnt_range[:, 0][:7]
        hi = model.jnt_range[:, 1][:7]
        new_q = np.clip(new_q, lo, hi)
        data.qpos[panda_jnt_qadr] = new_q
    target_q = data.qpos[panda_jnt_qadr].copy()
    # Restore env state (we only used data as scratchpad).
    data.qpos[:] = saved_qpos
    mujoco.mj_forward(model, data)
    data.qpos[panda_jnt_qadr] = saved_q
    return target_q


# ---- main scripted policy ----

class ScriptedPolicy:
    """Hand-coded return policy for behavior-cloning demos.

    Holds the env handle to access model + data + body ids. Stateful
    across an episode: caches the IK solution after the first own-court
    bounce so it doesn't recompute every step (saves time and noise).

    Usage:
        env = TableTennisEnv(difficulty=1.0)
        policy = ScriptedPolicy(env)
        obs, _ = env.reset()
        while not done:
            policy.reset_if_new_episode(env)  # cheap, idempotent
            action = policy.act(env)
            obs, _, term, trunc, _ = env.step(action)
            done = term or trunc
    """

    def __init__(self, env: TableTennisEnv) -> None:
        """Cache env handles."""
        self.env = env
        self._target_q: np.ndarray | None = None
        self._made_contact = False
        self._steps_since_solve = 0

    def reset(self) -> None:
        """Clear per-episode state; call after env.reset()."""
        self._target_q = None
        self._made_contact = False
        self._steps_since_solve = 0

    def act(self, env: TableTennisEnv) -> np.ndarray:
        """Compute one 7-dim joint-delta action for the current env state."""
        data = env.data
        cur_q = data.qpos[env.panda_jnt_qadr].copy()

        # Post-contact: freeze. The reward favours stillness after contact;
        # follow-through risks knocking the ball around.
        if env._made_contact:
            self._made_contact = True
            return np.zeros(7, dtype=np.float32)

        # Pre-contact: solve IK as soon as we have a usable forward-sim
        # prediction. Don't gate on own-court-bounce — at d=1.0 the serve
        # often passes over the robot without bouncing (verified empirically),
        # so a bounce gate would mean we never strike. Re-solve IK every
        # ~5 steps until first solution to absorb forward-sim drift.
        if self._target_q is None or self._steps_since_solve >= 5:
            ball_xyz = data.qpos[env.ball_qadr : env.ball_qadr + 3].copy()
            ball_vel = data.qvel[env.ball_vadr : env.ball_vadr + 3].copy()
            sim = _forward_sim_to_strike_plane(ball_xyz, ball_vel)
            if sim is None:
                # Ball won't reach the strike plane — don't move yet.
                self._steps_since_solve += 1
                if self._target_q is None:
                    return np.zeros(7, dtype=np.float32)
            else:
                contact_xyz, ball_vel_at_contact = sim
                target_pos, target_quat, _ = _strike_pose(contact_xyz, ball_vel_at_contact)
                self._target_q = _solve_ik(
                    env.model, data,
                    env.panda_jnt_qadr, env.panda_jnt_vadr, env.attachment_body,
                    target_pos, target_quat,
                )
                self._steps_since_solve = 0
        else:
            self._steps_since_solve += 1

        # Move toward target_q at MAX_DQ per step.
        dq = self._target_q - cur_q
        action = np.clip(dq / MAX_DQ, -1.0, 1.0).astype(np.float32)
        return action
