"""Integrated autonomy stack:
DP global plan -> MPC local tracking -> MRAC ->
Command smoothing -> Trot + RL gait -> Go1.

mode='dp_mpc':
    Terrain-weighted DP path + MPC with obstacle constraints.

mode='greedy':
    Straight-line waypoint following without obstacle awareness.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from adaptive_control.mrac import (
    MRACConfig,
    MRACVelocityController,
)
from planning.dynamic_programming import DPPlanner
from planning.terrain_cost import CostWeights
from predictive_control.mpc import MPCConfig, MPCController
from predictive_control.trajectory_tracker import (
    PathTracker,
    velocity_to_body_command,
)
from simulation.obstacle_generator import obstacle_circles
from integration.adaptive_residual import AdaptiveConfig, AdaptiveResidual
from integration.adaptive_speed import reference_speed


# ==========================================================
# Navigation configuration
# ==========================================================

@dataclass
class NavConfig:

    mode: str = "dp_mpc"

    v_ref: float = 0.3
    max_forward: float = 0.35
    fast: bool = False
    planner_weights: CostWeights = field(default_factory=CostWeights)

    use_mrac: bool = False

    max_time: float = 40.0

    goal_tol: float = 0.3

    # Measured velocity filtering
    vel_filter_alpha: float = 0.08

    mpc: MPCConfig = field(default_factory=MPCConfig)

    mrac: MRACConfig = field(default_factory=MRACConfig)

    plan_spacing: float = 0.2
    residual_gain: float = 1.0
    residual_alpha: float = 1.0
    fresh_policy_obs: bool = True
    adaptive: AdaptiveConfig = field(default_factory=AdaptiveConfig)

    # ------------------------------------------------------
    # NEW: Outgoing command smoothing
    # ------------------------------------------------------

    cmd_filter_tau: float = 0.12

    # Maximum command acceleration:
    # vx: m/s²
    # vy: m/s²
    # wz: rad/s²

    cmd_accel_limits: tuple = (
        0.60,
        0.40,
        1.20,
    )


# ==========================================================
# Integrated navigation stack
# ==========================================================

class NavigationStack:

    def __init__(
        self,
        env,
        scenario,
        cfg: NavConfig | None = None,
        policy=None,
    ):

        self.env = env
        self.sc = scenario
        self.cfg = cfg or NavConfig()
        self.policy = policy
        if not 0 <= self.cfg.residual_gain <= 1 or not 0 < self.cfg.residual_alpha <= 1:
            raise ValueError("Invalid residual gain or alpha")

        # Obstacle representation
        self.circles = obstacle_circles(
            scenario.terrain.obstacles
        )

        # Global DP planner
        self.planner = (
            DPPlanner(scenario.terrain, weights=self.cfg.planner_weights)
            if self.cfg.mode == "dp_mpc"
            else None
        )

        # Local MPC controller
        self.mpc = (
            MPCController(self.cfg.mpc)
            if self.cfg.mode == "dp_mpc"
            else None
        )

        # Adaptive velocity controller
        self.mrac = (
            MRACVelocityController(
                self.cfg.mrac,
                limits=(
                    (-0.10, self.cfg.max_forward),
                    (-0.10, 0.10),
                    (-0.40, 0.40),
                ),
            )
            if self.cfg.use_mrac
            else None
        )

    # ======================================================
    # Main navigation loop
    # ======================================================

    def run(self, frame_callback=None) -> dict:

        env = self.env
        sc = self.sc
        cfg = self.cfg

        # --------------------------------------------------
        # Reset environment
        # --------------------------------------------------

        obs, _ = env.reset(
            options={"start": sc.start}
        )

        st = env.last_state

        start_xy = np.array(sc.start[:2], dtype=float)

        goal = np.array(sc.goal, dtype=float)

        # --------------------------------------------------
        # Global path planning
        # --------------------------------------------------

        if self.planner is not None:

            path = self.planner.plan(
                start_xy,
                goal,
                cfg.plan_spacing,
            )

        else:

            path = np.array([
                start_xy,
                goal,
            ])

        tracker = PathTracker(
            path,
            cfg.v_ref,
            cfg.goal_tol,
        )

        # Reset controllers

        if self.mpc is not None:
            self.mpc.reset()

        if self.mrac is not None:
            self.mrac.reset()

        # --------------------------------------------------
        # Timing
        # --------------------------------------------------

        dt = float(env.cfg.policy_dt)

        n_mpc = max(
            1,
            int(round(cfg.mpc.dt / dt)),
        )

        # --------------------------------------------------
        # Measured velocity initialization
        # --------------------------------------------------

        vel_w = st.lin_vel_w[:2].copy()

        vel_b = np.array([
            st.lin_vel_b[0],
            st.lin_vel_b[1],
            st.ang_vel_b[2],
        ], dtype=float)

        # Raw reference command

        r_cmd = np.zeros(3, dtype=float)

        # --------------------------------------------------
        # NEW: Command smoothing initialization
        # --------------------------------------------------

        cmd_prev = np.zeros(3, dtype=float)
        action_prev = np.zeros(env.act_dim, dtype=float)
        supervisor = AdaptiveResidual(cfg.adaptive)

        accel_limits = np.asarray(
            cfg.cmd_accel_limits,
            dtype=float,
        )

        # Feasible locomotion command bounds

        cmd_min = np.array([
            -0.10,
            -0.10,
            -0.40,
        ], dtype=float)

        cmd_max = np.array([
            cfg.max_forward,
            0.10,
            0.40,
        ], dtype=float)

        # First-order low-pass filter coefficient

        alpha_cmd = 1.0 - np.exp(
            -dt / max(cfg.cmd_filter_tau, 1e-6)
        )

        # Maximum command change per control step

        delta_max = accel_limits * dt

        # --------------------------------------------------
        # Logging
        # --------------------------------------------------

        keys = [
            "t",
            "pos",
            "yaw",
            "vel_b",
            "vel_des",
            "cmd",
            "power",
            "slip",
            "n_contact",
            "push",
            "obs_dist",
            "cross_track",
            "rpy",
            "rl_raw",
            "rl_applied",
            "rl_gain",
            "stability_risk",
            "safety_scale",
            "ang_vel_b",
        ]

        log = {
            k: [] for k in keys
        }

        if cfg.fast:
            log["speed_ref"] = []

        mpc_times = []

        success = False
        fell = False

        windows = (
            sc.disturbances.push_windows()
            if sc.disturbances
            else []
        )

        step = 0

        # ==================================================
        # Main control loop
        # ==================================================

        while True:

            st = env.last_state

            # ----------------------------------------------
            # 1. Filter measured velocities
            # ----------------------------------------------

            a = cfg.vel_filter_alpha

            vel_w = (
                (1.0 - a) * vel_w
                + a * st.lin_vel_w[:2]
            )

            measured_vel_b = np.array([
                st.lin_vel_b[0],
                st.lin_vel_b[1],
                st.ang_vel_b[2],
            ])

            vel_b = (
                (1.0 - a) * vel_b
                + a * measured_vel_b
            )

            # ----------------------------------------------
            # 2. Local navigation command
            # ----------------------------------------------

            if step % n_mpc == 0:

                if cfg.fast:
                    tracker.v_ref = reference_speed(sc.terrain, tracker, st.pos[:2], st.yaw, cfg.v_ref)

                if self.mpc is not None:

                    pref, vref = tracker.reference(
                        st.pos[:2],
                        cfg.mpc.N,
                        cfg.mpc.dt,
                    )

                    u_w, info = self.mpc.solve(
                        [
                            *st.pos[:2],
                            *vel_w,
                        ],
                        pref,
                        vref,
                        self.circles,
                    )

                    mpc_times.append(
                        info["time"]
                    )

                else:

                    # Greedy baseline navigation

                    d = goal - st.pos[:2]

                    dist = np.linalg.norm(d)

                    u_w = (
                        cfg.v_ref
                        * d
                        / max(dist, 1e-6)
                        * min(
                            1.0,
                            dist / 0.8 + 0.15,
                        )
                    )

                # World-frame velocity to body-frame command

                r_cmd = velocity_to_body_command(
                    u_w,
                    st.yaw,
                    vx_lim=(-0.10, cfg.max_forward),
                )

            # ----------------------------------------------
            # 3. Restrict reference command
            # ----------------------------------------------

            r_safe = np.clip(
                np.asarray(r_cmd, dtype=float),
                cmd_min,
                cmd_max,
            )

            # ----------------------------------------------
            # 4. MRAC adaptive velocity correction
            # ----------------------------------------------

            if self.mrac is not None:

                u_adaptive = self.mrac.step(
                    r_safe,
                    vel_b,
                    dt,
                )

                cmd_target = np.clip(
                    u_adaptive,
                    cmd_min,
                    cmd_max,
                )

            else:

                cmd_target = r_safe.copy()

            # ----------------------------------------------
            # 5. NEW: Low-pass command filtering
            # ----------------------------------------------

            if cfg.fast:
                cmd_target[0] = min(cmd_target[0], tracker.v_ref + 0.05)
                log["speed_ref"].append(tracker.v_ref)

            gain = cfg.residual_gain
            scale = np.ones(3)
            risk = 0.0
            if cfg.adaptive.enabled or cfg.adaptive.safety:
                adaptive_gain, scale, risk = supervisor.update(st, cmd_target, dt)
                if cfg.adaptive.enabled and self.policy is not None:
                    gain = adaptive_gain
                cmd_target = cmd_target * scale

            cmd_filtered = (
                cmd_prev
                + alpha_cmd
                * (cmd_target - cmd_prev)
            )

            # ----------------------------------------------
            # 6. NEW: Acceleration limiting
            # ----------------------------------------------

            delta_cmd = np.clip(
                cmd_filtered - cmd_prev,
                -delta_max,
                delta_max,
            )

            cmd = cmd_prev + delta_cmd

            # Final safety clipping

            cmd = np.clip(
                cmd,
                cmd_min,
                cmd_max,
            )

            # Store command for next iteration

            cmd_prev = cmd.copy()

            # ----------------------------------------------
            # 7. Send smooth command to locomotion
            # ----------------------------------------------

            env.set_command(cmd)

            # ----------------------------------------------
            # 8. RL policy or baseline gait
            # ----------------------------------------------

            if self.policy is not None:
                policy_obs = env._obs(st) if cfg.fresh_policy_obs else obs
                raw_action = np.asarray(self.policy(policy_obs), dtype=float)
                if raw_action.shape != (env.act_dim,) or not np.all(np.isfinite(raw_action)):
                    raise ValueError("Invalid policy action")
                raw_action = np.clip(raw_action, -1.0, 1.0)
            else:
                raw_action = np.zeros(env.act_dim)
            action = (1.0 - cfg.residual_alpha) * action_prev + cfg.residual_alpha * gain * raw_action
            action_prev = action.copy()
            log["rl_gain"].append(gain if self.policy is not None else 0.0)
            log["stability_risk"].append(risk)
            log["safety_scale"].append(scale.copy())
            log["rl_raw"].append(raw_action.copy())
            log["rl_applied"].append(action.copy())

            # ----------------------------------------------
            # 9. Execute simulation step
            # ----------------------------------------------

            obs, _, term, trunc, info = env.step(
                action
            )

            st = env.last_state

            # ----------------------------------------------
            # 10. Record experiment data
            # ----------------------------------------------

            log["t"].append(st.t)
            log["ang_vel_b"].append(st.ang_vel_b.copy())

            log["pos"].append(
                st.pos.copy()
            )

            log["yaw"].append(st.yaw)

            log["vel_b"].append(
                info["lin_vel_b"][:2].tolist()
                + [info["ang_vel_b"][2]]
            )

            # Preserve original reference for evaluation

            log["vel_des"].append(
                r_cmd.copy()
            )

            # Record actual smoothed command

            log["cmd"].append(
                cmd.copy()
            )

            log["power"].append(
                info["power"]
            )

            log["slip"].append(
                info["slip"]
            )

            log["n_contact"].append(
                info["n_contact"]
            )

            log["push"].append(
                float(
                    any(
                        a0 <= st.t < b0
                        for a0, b0 in windows
                    )
                )
            )

            log["obs_dist"].append(
                float(
                    sc.terrain.map_at(
                        "dist",
                        st.pos[0],
                        st.pos[1],
                    )
                )
            )

            log["cross_track"].append(
                tracker.cross_track(
                    st.pos[:2]
                )
            )

            log["rpy"].append(
                st.rpy.copy()
            )

            # ----------------------------------------------
            # 11. Video recording
            # ----------------------------------------------

            if frame_callback is not None:

                if hasattr(frame_callback, "set_telemetry"):
                    frame_callback.set_telemetry(risk, log["push"][-1])
                frame_callback(env, path, step)

            step += 1

            # ----------------------------------------------
            # 12. Termination conditions
            # ----------------------------------------------

            goal_distance = np.linalg.norm(
                st.pos[:2] - goal
            )

            # Check fall before declaring success

            if term:

                fell = True

                break

            # Goal reached

            if goal_distance < cfg.goal_tol:

                success = True

                break

            # Timeout or arena boundary violation

            if trunc or st.t > cfg.max_time:

                print(
                    f"[STOP DEBUG] "
                    f"time={st.t:.2f}, "
                    f"pos={st.pos.round(3)}, "
                    f"goal={goal}, "
                    f"goal_distance={goal_distance:.3f}, "
                    f"out_of_bounds={info['out_of_bounds']}, "
                    f"truncated={trunc}, "
                    f"command={cmd.round(3)}"
                )

                break

        # ==================================================
        # Return experiment results
        # ==================================================

        out = {
            k: np.asarray(v)
            for k, v in log.items()
        }

        out.update(
            path=path,
            success=success,
            fell=fell,
            mpc_times=np.asarray(mpc_times),
            windows=windows,
            goal=goal,
            mass=env.sim.total_mass,
            dt=dt,
        )

        return out


