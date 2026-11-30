"""Gymnasium environment: the RL agent adapts GAIT PARAMETERS of the trot controller.

action (in [-1,1]):  [d_freq, d_step_height, d_body_height]  (+ 8 foothold residuals if enabled)
The low-level trot + IK + PD controller does the actual joint control, so the policy only learns a
small, safe correction (policy output 0 == baseline fixed trot).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import gymnasium as gym
import numpy as np

from adaptive_control.disturbance import DisturbanceSchedule, random_push_schedule
from config import (ASSET_DIR, DEFAULT_JOINT_POS, IK_DECIMATION, NOMINAL_BODY_HEIGHT, POLICY_DT)
from locomotion.controller import LocomotionController
from locomotion.kinematics import QuadKinematics
from locomotion.trot_gait import GaitParams
from planning.foothold_planner import FootholdPlanner, TerrainContext
from planning.heightmap import default_height_offsets, local_height_samples
from reinforcement_learning.domain_randomization import DomainRandomizer, DRConfig
from reinforcement_learning.reward import RewardWeights, compute_reward
from simulation.mujoco_env import Go1Sim
from simulation.terrain_generator import Terrain, TerrainGenerator


@dataclass
class EnvConfig:
    policy_dt: float = POLICY_DT
    ik_decimation: int = IK_DECIMATION
    episode_seconds: float = 8.0
    terrain_mode: str = "height"          # none | height | foothold
    randomize_physics: bool = True
    random_pushes: bool = True
    difficulty: float = 0.5
    foothold_residual: bool = False
    external_command: bool = False        # True: caller sets env.cmd (navigation / evaluation)
    command_range: tuple = (
    (0.0, 0.35),
    (-0.10, 0.10),
    (-0.40, 0.40)
)
    command_resample_s: float = 4.0
    arena: tuple = (6.0, 6.0, 0.05)       # rx, ry, res of the training arena
    adaptive_gait_frequency: bool = False
    base_freq: float = 2.0
    base_step_height: float = 0.10
    base_body_height: float = NOMINAL_BODY_HEIGHT
    d_freq: float = 0.20
    d_step: float = 0.015
    d_height: float = 0.010
    d_foot: float = 0.03
    settle_steps: int = 15
    reward: RewardWeights = field(default_factory=RewardWeights)
    dr: DRConfig = field(default_factory=DRConfig)


class Go1LocomotionEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, terrain: Terrain | None = None,
             config: EnvConfig | None = None,
             asset_dir=ASSET_DIR, seed: int = 0,
             start=None):
        super().__init__()
        self.cfg = config or EnvConfig()
        self.fixed_terrain = terrain is not None
        self._gen = None
        if terrain is None:
            rx, ry, res = self.cfg.arena
            self._gen = TerrainGenerator(rx, ry, res)
            terrain = self._gen.flat()
        self.terrain = terrain
        self.sim = Go1Sim(terrain, asset_dir)
        self.kin = QuadKinematics.from_model(self.sim.model)
        planner = FootholdPlanner(terrain) if self.cfg.terrain_mode == "foothold" else None
        self.ctx = TerrainContext(terrain, self.cfg.terrain_mode, planner)
        self.controller = LocomotionController(
            self.kin, self.sim.total_mass,
            GaitParams(freq=self.cfg.base_freq, step_height=self.cfg.base_step_height,
                       body_height=self.cfg.base_body_height), ctx=self.ctx)
        self.dr = DomainRandomizer(self.cfg.dr)
        self.disturbances: DisturbanceSchedule | None = None
        self._h_offsets = default_height_offsets()
        self.decim = int(round(self.cfg.policy_dt / self.sim.dt))
        self.act_dim = 3 + (8 if self.cfg.foothold_residual else 0)
        self.action_space = gym.spaces.Box(-1.0, 1.0, (self.act_dim,), np.float32)
        self.cmd = np.zeros(3)
        self.prev_action = np.zeros(self.act_dim)
        self.step_count = 0
        self.max_steps = int(self.cfg.episode_seconds / self.cfg.policy_dt)
        self.last_state = None
        self.dr_params: dict = {}
        self.np_random = np.random.default_rng(seed)
        self._scenario_dist = None
        self._settling = False
        obs0 = self._reset_internal(seed=None,options={"start": start} if start is not None else None)
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, obs0.shape, np.float32)

    # ------------------------------------------------------------------ public API
    def set_command(self, cmd) -> None:
        self.cmd = np.asarray(cmd, float).copy()

    def set_disturbances(self, sched: DisturbanceSchedule | None) -> None:
        """Fixed disturbance schedule (used for scenarios); overrides random pushes."""
        self._scenario_dist = sched

    def reset(self, *, seed=None, options=None):
        if seed is not None:
            self.np_random = np.random.default_rng(seed)
        return self._reset_internal(seed, options), {}

    def step(self, action):
        cfg = self.cfg
        a = np.clip(np.asarray(action, float).reshape(-1), -1.0, 1.0)
        self._apply_action(a)
        if self.disturbances is not None:
            self.disturbances.apply(self.sim, self.last_state.t, self.last_state.pos[:2])
        if (not self._settling) and not cfg.external_command and (self.step_count % max(1, int(cfg.command_resample_s / cfg.policy_dt)) == 0):
            self._sample_command()
        tau_sq, power = 0.0, 0.0
        for k in range(self.decim):
            if k % cfg.ik_decimation == 0:
                self.controller.update(self.sim.get_state(), self.cmd, cfg.ik_decimation * self.sim.dt)
            q, dq = self.sim.joint_state()
            tau = self.sim.step(self.controller.torques(q, dq))
            tau_sq += float(np.sum(tau * tau)) / self.decim
            power += float(np.sum(np.abs(tau * dq))) / self.decim
        st = self.sim.get_state()
        self.last_state = st
        self.step_count += 1

        base_h = float(self.terrain.height_at(st.pos[0], st.pos[1]))
        h_above = st.pos[2] - base_h
        out_of_bounds = not self.terrain.in_bounds(st.pos[0], st.pos[1], 0.4)
        terminated = bool(st.trunk_contact or abs(st.rpy[0]) > 1.0 or abs(st.rpy[1]) > 1.0 or h_above < 0.10)
        if terminated:
            print(
                f"\n[FALL DEBUG] "
                f"time={st.t:.2f}, "
                f"pos={st.pos.round(3)}, "
                f"roll={st.rpy[0]:.3f}, "
                f"pitch={st.rpy[1]:.3f}, "
                f"clearance={h_above:.3f}, "
                f"terrain_height={base_h:.3f}, "
                f"trunk_contact={st.trunk_contact}, "
                f"command={self.cmd.round(3)}"
                )
        truncated = bool(self.step_count >= self.max_steps or out_of_bounds)
        contact = st.foot_contact
        slip = float(np.sum(np.hypot(st.foot_vel_w[:, 0], st.foot_vel_w[:, 1]) * contact))
        h_target = self.controller.gait.params.body_height + 0.023
        reward, terms = compute_reward(cfg.reward, st, self.cmd, tau_sq, a, self.prev_action,
                                       h_above - h_target, slip, terminated)
        self.prev_action = a
        info = dict(cmd=self.cmd.copy(), lin_vel_b=st.lin_vel_b.copy(), ang_vel_b=st.ang_vel_b.copy(),
                    pos=st.pos.copy(), yaw=st.yaw, tau_sq=tau_sq, power=power, slip=slip,
                    n_contact=int(contact.sum()), fell=terminated, out_of_bounds=out_of_bounds, time=st.t,
                    reward_terms=terms)
        return self._obs(st), reward, terminated, truncated, info

    # ------------------------------------------------------------------ internals
    def _apply_action(self, a) -> None:
        c = self.cfg
        base_freq = c.base_freq
        if c.adaptive_gait_frequency and c.external_command and not self._settling:
            target = c.base_freq + 2.0 * np.clip(float(self.cmd[0]) - 0.30, 0.0, 0.30)
            alpha = 1.0 - np.exp(-c.policy_dt / 0.25)
            self._scheduled_freq += alpha * (target - self._scheduled_freq)
            base_freq = self._scheduled_freq
        self.controller.set_gait_params(base_freq + c.d_freq * a[0], c.base_step_height + c.d_step * a[1],
                                        c.base_body_height + c.d_height * a[2])
        if c.foothold_residual:
            self.controller.gait.foot_offsets = a[3:11].reshape(4, 2) * c.d_foot

    def _sample_command(self) -> None:
        r = self.cfg.command_range
        self.cmd = np.array([self.np_random.uniform(*r[0]), self.np_random.uniform(*r[1]),
                             self.np_random.uniform(*r[2])])
        if self.np_random.random() < 0.1:
            self.cmd[:] = 0.0

    def _reset_internal(self, seed, options) -> np.ndarray:
        cfg, options = self.cfg, options or {}
        self._scheduled_freq = cfg.base_freq
        if not self.fixed_terrain:
            self.terrain = self._gen.random_training(self.np_random, cfg.difficulty)
            self.sim.terrain.set_heights(self.terrain.heights)
            self.sim.set_heightfield(self.terrain.heights)
            self.terrain = self.sim.terrain
            self.ctx.set_terrain(self.terrain)
        if cfg.randomize_physics:
            self.dr_params = self.dr.apply(self.sim, self.np_random)
        else:
            self.sim.reset_randomization()
            self.dr_params = {}
        if self._scenario_dist is not None:
            self.disturbances = self._scenario_dist
        elif cfg.random_pushes:
            self.disturbances = random_push_schedule(self.np_random, cfg.episode_seconds)
        else:
            self.disturbances = None
        x, y, yaw = options.get("start", (0.0, 0.0, self.np_random.uniform(-np.pi, np.pi)
                                          if not self.fixed_terrain else 0.0))
        self.sim.reset((x, y), yaw)
        self.controller.mass = self.sim.total_mass
        self.controller.set_gait_params(cfg.base_freq, cfg.base_step_height, cfg.base_body_height)
        self.controller.gait.foot_offsets[:] = 0.0
        st = self.sim.get_state()
        self.controller.reset(st)
        self.last_state = st
        self.cmd = np.zeros(3)
        self.prev_action = np.zeros(self.act_dim)
        self.step_count = 0
        dist = self.disturbances
        self.disturbances = None                       # no pushes / random commands while settling
        self._settling = True
        for _ in range(cfg.settle_steps):
            self.step(np.zeros(self.act_dim))
        self._settling = False
        self.disturbances = dist
        self.step_count = 0
        self.sim.data.time = 0.0
        self.last_state = self.sim.get_state()
        self.last_state.t = 0.0
        if "command" in options:
            self.cmd = np.asarray(options["command"], float).copy()
        elif not cfg.external_command:
            self._sample_command()
        return self._obs(self.last_state)

    def _obs(self, st) -> np.ndarray:
        h_ref = float(self.terrain.height_at(st.pos[0], st.pos[1]))
        hs = (local_height_samples(self.terrain, st.pos[:2], st.yaw, self._h_offsets) - h_ref) * 5.0
        ph = 2 * np.pi * self.controller.gait.phase
        return np.concatenate([
            st.gravity_body, st.lin_vel_b * 2.0, st.ang_vel_b * 0.25, self.cmd * np.array([2.0, 2.0, 0.25]),
            st.q - DEFAULT_JOINT_POS, st.dq * 0.05, self.prev_action, [np.sin(ph), np.cos(ph)],
            st.foot_contact.astype(float), hs]).astype(np.float32)
