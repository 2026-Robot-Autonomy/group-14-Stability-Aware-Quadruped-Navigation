
"""Phase-based trot gait with Raibert foot placement, terrain-height adaptation and
optional foothold selection. All foot targets are expressed in the BASE frame.

Leg order: FR, FL, RR, RL. Diagonal pairs (FR,RL) and (FL,RR) are in phase.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class GaitParams:
    freq: float = 2.0
    duty: float = 0.6
    step_height: float = 0.07
    body_height: float = 0.27
    raibert_gain: float = 0.12
    max_step_xy: float = 0.14

    # Proportional attitude gains
    level_roll_gain: float = 0.8
    level_pitch_gain: float = 0.8

    # Derivative attitude gains
    level_roll_damping: float = 0.08
    level_pitch_damping: float = 0.08

    # Maximum foot-height correction
    max_level_correction: float = 0.04

    # Stance foot ground search
    search_rate: float = 0.15
    search_max: float = 0.04

    # Attitude and desired foot velocity smoothing
    level_filter_tau: float = 0.04
    velocity_filter_tau: float = 0.025
    max_foot_velocity: float = 2.0


def rot2(a: float) -> np.ndarray:
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s], [s, c]])


class TrotGait:

    OFFSETS = np.array([0.0, 0.5, 0.5, 0.0])

    def __init__(
        self,
        nominal_xy,
        hip_xy,
        params: GaitParams | None = None
    ):
        self.nominal_xy = np.asarray(nominal_xy, float)
        self.hip_xy = np.asarray(hip_xy, float)
        self.params = params or GaitParams()

        # Residual touchdown shifts from RL, in base frame
        self.foot_offsets = np.zeros((4, 2))

        self.reset()

    def reset(self) -> None:
        pr = self.params

        self.phase = 0.0

        self.p = np.zeros((4, 3))
        self.p[:, :2] = self.nominal_xy
        self.p[:, 2] = -pr.body_height

        self.p_prev = self.p.copy()

        self.in_swing = np.zeros(4, bool)

        self.swing_start = self.p.copy()
        self.swing_goal = self.p.copy()

        self.search = np.zeros(4)
        self.out_prev = self.p.copy()
        self.vel_filtered = np.zeros((4, 3))
        self.level_filtered = np.zeros(4)

    # ----------------------------------------------------------
    # Helper functions
    # ----------------------------------------------------------

    def _stance_velocity(self, i: int, cmd) -> np.ndarray:
        nx, ny = self.nominal_xy[i]

        return -np.array([
            cmd[0] - cmd[2] * ny,
            cmd[1] + cmd[2] * nx
        ])

    def _terrain_z(
        self,
        xy_base,
        ctx,
        base_xy,
        Rz,
        href
    ) -> float:

        if ctx is None or ctx.mode == "none":
            return 0.0

        xy_w = base_xy + Rz @ xy_base

        return float(
            ctx.height(xy_w[None, :])[0]
        ) - href

    def _touchdown(
        self,
        i,
        cmd,
        state,
        ctx,
        href,
        base_xy,
        yaw
    ) -> np.ndarray:

        pr = self.params

        t_st = pr.duty / pr.freq
        t_sw = (1 - pr.duty) / pr.freq

        nom = self.nominal_xy[i]

        # Desired velocity at the nominal foot position
        vb = np.array([
            cmd[0] - cmd[2] * nom[1],
            cmd[1] + cmd[2] * nom[0]
        ])

        # Raibert nominal touchdown position
        xy = nom + 0.5 * t_st * vb

        # Velocity feedback
        if state is not None:
            xy = xy + pr.raibert_gain * (
                state.lin_vel_b[:2]
                - np.asarray(cmd[:2])
            )

        # Limit step displacement and add RL residual
        xy = (
            nom
            + np.clip(
                xy - nom,
                -pr.max_step_xy,
                pr.max_step_xy
            )
            + self.foot_offsets[i]
        )

        # Flat-ground touchdown
        if ctx is None or ctx.mode == "none":
            return np.array([
                xy[0],
                xy[1],
                -pr.body_height
            ])

        # Predict base pose at touchdown
        yaw_td = yaw + cmd[2] * t_sw

        pos_td = (
            base_xy
            + rot2(yaw) @ (
                np.asarray(cmd[:2]) * t_sw
            )
        )

        Rtd = rot2(yaw_td)

        # Terrain-aware foothold selection
        if ctx.mode == "foothold":

            xy_w = pos_td + Rtd @ xy

            xy_w2, _ = ctx.touchdown(
                i,
                xy_w,
                pos_td + Rtd @ self.hip_xy[i]
            )

            xy = Rtd.T @ (xy_w2 - pos_td)

        # Terrain height at predicted touchdown
        z_w = float(
            ctx.height(
                (pos_td + Rtd @ xy)[None, :]
            )[0]
        )

        return np.array([
            xy[0],
            xy[1],
            -pr.body_height + z_w - href
        ])

    # ----------------------------------------------------------
    # Main gait update
    # ----------------------------------------------------------

    def update(self, dt: float, cmd, state=None, ctx=None):

        pr = self.params

        cmd = np.asarray(cmd, float)

        # Advance gait phase
        self.phase = (
            self.phase + pr.freq * dt
        ) % 1.0

        # Read robot state
        if state is None:

            yaw = 0.0
            base_xy = np.zeros(2)
            contacts = np.ones(4, bool)

        else:

            yaw = state.yaw
            base_xy = state.pos[:2]
            contacts = state.foot_contact

        Rz = rot2(yaw)

        # Reference terrain height
        href = 0.0

        if ctx is not None and ctx.mode != "none":

            href = float(
                np.mean(
                    ctx.height(
                        base_xy
                        + (Rz @ self.nominal_xy.T).T
                    )
                )
            )

        # ------------------------------------------------------
        # Generate trajectories for all four legs
        # ------------------------------------------------------

        for i in range(4):

            ph = (
                self.phase + self.OFFSETS[i]
            ) % 1.0

            # --------------------------------------------------
            # SWING PHASE
            # --------------------------------------------------

            if ph >= pr.duty:

                s = (
                    ph - pr.duty
                ) / (1 - pr.duty)

                # Beginning of swing
                if not self.in_swing[i]:

                    self.in_swing[i] = True

                    self.swing_start[i] = self.p[i]

                    self.swing_goal[i] = self._touchdown(
                        i,
                        cmd,
                        state,
                        ctx,
                        href,
                        base_xy,
                        yaw
                    )

                    self.search[i] = 0.0

                # Early touchdown
                if contacts[i] and s > 0.8:
                    continue

                # Smooth cycloidal interpolation
                sig = (
                    s
                    - np.sin(2 * np.pi * s)
                    / (2 * np.pi)
                )

                a = self.swing_start[i]
                b = self.swing_goal[i]

                # Horizontal foot trajectory
                xy = (
                    a[:2]
                    + (b[:2] - a[:2]) * sig
                )

                # Swing clearance
                apex = (
                    pr.step_height
                    + max(0.0, b[2] - a[2])
                )

                # Vertical foot trajectory
                z = (
                    a[2]
                    + (b[2] - a[2]) * sig
                    + apex * np.sin(np.pi * s) ** 2
                )

                self.p[i] = (
                    xy[0],
                    xy[1],
                    z
                )

            # --------------------------------------------------
            # STANCE PHASE
            # --------------------------------------------------

            else:

                self.in_swing[i] = False

                # Move stance foot relative to the base
                self.p[i, :2] += (
                    self._stance_velocity(i, cmd) * dt
                )

                # Terrain-height adaptation
                z = (
                    -pr.body_height
                    + self._terrain_z(
                        self.p[i, :2],
                        ctx,
                        base_xy,
                        Rz,
                        href
                    )
                )

                # Search for ground if contact is missing
                if state is not None and not contacts[i]:

                    self.search[i] = min(
                        self.search[i]
                        + pr.search_rate * dt,
                        pr.search_max
                    )

                else:

                    self.search[i] = max(
                        self.search[i] - 0.3 * dt,
                        0.0
                    )

                self.p[i, 2] = z - self.search[i]

        # ------------------------------------------------------
        # ACTIVE ATTITUDE STABILIZATION
        # ------------------------------------------------------

        out = self.p.copy()
        dz = np.zeros(4)

        if state is not None:

            roll, pitch = state.rpy[:2]

            roll_rate, pitch_rate = state.ang_vel_b[:2]

            # Roll proportional + derivative feedback
            roll_feedback = (
                pr.level_roll_gain * roll
                + pr.level_roll_damping * roll_rate
            )

            # Pitch proportional + derivative feedback
            pitch_feedback = (
                pr.level_pitch_gain * pitch
                + pr.level_pitch_damping * pitch_rate
            )

            # Convert attitude feedback into
            # individual foot-height corrections
            dz = (
                roll_feedback * self.nominal_xy[:, 1]
                - pitch_feedback * self.nominal_xy[:, 0]
            )

            # Limit correction to avoid excessive
            # leg extension or compression
            dz = np.clip(
                dz,
                -pr.max_level_correction,
                pr.max_level_correction
            )

        # Smooth attitude corrections
        alpha_level = 1.0 - np.exp(
            -dt / max(pr.level_filter_tau, 1e-6)
        )
        self.level_filtered += alpha_level * (dz - self.level_filtered)
        out[:, 2] += self.level_filtered

        # Desired foot velocity from corrected positions
        vel_raw = (out - self.out_prev) / max(dt, 1e-6)
        vel_raw = np.clip(
            vel_raw, -pr.max_foot_velocity, pr.max_foot_velocity
        )
        alpha_vel = 1.0 - np.exp(
            -dt / max(pr.velocity_filter_tau, 1e-6)
        )
        self.vel_filtered += alpha_vel * (vel_raw - self.vel_filtered)

        self.out_prev = out.copy()
        self.p_prev = self.p.copy()

        return out, ~self.in_swing, self.vel_filtered.copy()
