"""Common MuJoCo interface for all team members: Go1 + terrain + obstacles, torque control.

The Menagerie position actuators are neutralised (gain = bias = 0); joint torques are applied
through qfrc_applied so that our own PD law (locomotion/pd_controller.py) is the only controller.
"""
from __future__ import annotations

import os
from pathlib import Path

import mujoco
import numpy as np

from config import (ASSET_DIR, DEFAULT_JOINT_POS, HFIELD_ZMAX, JOINT_NAMES, LEG_NAMES, SIM_DT,
                    TORQUE_LIMITS)
from simulation.contact_sensor import ContactSensor
from simulation.robot_state import RobotState
from simulation.terrain_generator import Terrain


def build_scene_xml(terrain: Terrain, go1_file: str = "go1.xml") -> str:
    obst = "\n    ".join(ob.to_xml(f"obstacle_{i}", float(terrain.height_at(ob.cx, ob.cy)))
                         for i, ob in enumerate(terrain.obstacles))
    return f"""<mujoco model="quadai_scene">
  <include file="{go1_file}"/>
  <statistic center="0 0 0.1" extent="0.8"/>
  <visual>
    <headlight diffuse="0.6 0.6 0.6" ambient="0.3 0.3 0.3" specular="0 0 0"/>
    <rgba haze="0.15 0.25 0.35 1"/>
    <global azimuth="-130" elevation="-20"
        offwidth="1280" offheight="720"/>
  </visual>
  <asset>
    <texture type="skybox" builtin="gradient" rgb1="0.3 0.5 0.7" rgb2="0 0 0" width="512" height="3072"/>
    <texture type="2d" name="groundplane" builtin="checker" mark="edge" rgb1="0.2 0.3 0.4"
             rgb2="0.1 0.2 0.3" markrgb="0.8 0.8 0.8" width="300" height="300"/>
    <material name="groundplane" texture="groundplane" texuniform="true" texrepeat="5 5" reflectance="0.1"/>
    <hfield name="terrain" nrow="{terrain.ny}" ncol="{terrain.nx}" size="{terrain.rx} {terrain.ry} {HFIELD_ZMAX} 0.1"/>
  </asset>
  <worldbody>
    <light pos="0 0 4" dir="0 0 -1" directional="true"/>
    <geom name="terrain" type="hfield" hfield="terrain" material="groundplane" friction="1.0 0.005 0.0001"/>
    {obst}
  </worldbody>
</mujoco>"""


class Go1Sim:
    def __init__(self, terrain: Terrain, asset_dir: Path = ASSET_DIR, sim_dt: float = SIM_DT):
        asset_dir = Path(asset_dir)
        if not (asset_dir / "go1.xml").exists():
            raise FileNotFoundError(f"{asset_dir}/go1.xml missing - run ./setup_assets.sh first")
        self.terrain = terrain
        tmp = asset_dir / f"_quadai_scene_{os.getpid()}_{id(self)}.xml"
        tmp.write_text(build_scene_xml(terrain))
        try:
            self.model = mujoco.MjModel.from_xml_path(str(tmp))
        finally:
            tmp.unlink(missing_ok=True)
        self.model.opt.timestep = sim_dt
        self.dt = sim_dt
        self.data = mujoco.MjData(self.model)
        m = self.model

        # neutralise built-in actuators: torque goes through qfrc_applied
        m.actuator_gainprm[:, :] = 0.0
        m.actuator_biasprm[:, :] = 0.0

        self.trunk_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "trunk")
        if self.trunk_id < 0:
            raise RuntimeError("body 'trunk' not found in go1.xml")
        jids = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n) for n in JOINT_NAMES]
        if min(jids) < 0:
            raise RuntimeError("Go1 joint names not found")
        self.joint_ids = np.array(jids)
        self.qpos_adr = m.jnt_qposadr[self.joint_ids].copy()
        self.dof_adr = m.jnt_dofadr[self.joint_ids].copy()
        self.joint_range = m.jnt_range[self.joint_ids].copy()
        self.terrain_geom_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "terrain")
        self.contacts = ContactSensor(m, self.trunk_id)
        self.foot_geoms = self.contacts.foot_geoms
        self.total_mass = float(np.sum(m.body_mass))

        self._mass0 = m.body_mass.copy()
        self._inertia0 = m.body_inertia.copy()
        self._fric0 = m.geom_friction.copy()
        self.torque_scale = 1.0
        self.nominal_mu = 1.0
        self.current_mu = 1.0
        self._push = np.zeros(3)
        self._jacp = np.zeros((3, m.nv))
        self._vel6 = np.zeros(6)
        self.set_heightfield(self.terrain.heights)

    # ------------------------------------------------------------------ terrain
    def set_heightfield(self, heights: np.ndarray) -> None:
        t = self.terrain
        data = np.clip(np.asarray(heights, float) / HFIELD_ZMAX, 0.0, 1.0).astype(np.float32)
        if data.shape != (t.ny, t.nx):
            raise ValueError("heightfield shape mismatch")
        adr = int(self.model.hfield_adr[0])
        self.model.hfield_data[adr:adr + t.nx * t.ny] = data.ravel()
        t.set_heights(heights)

    def verify_terrain_alignment(self, n: int = 40, seed: int = 0) -> float:
        """Max |ray-cast height - Terrain.height_at| over random points away from the robot [m]."""
        rng = np.random.default_rng(seed)
        t = self.terrain
        mujoco.mj_forward(self.model, self.data)
        base = self.data.qpos[:2].copy()
        gid = np.zeros(1, dtype=np.int32)
        err = 0.0
        for _ in range(n):
            x, y = rng.uniform(-t.rx + 0.5, t.rx - 0.5), rng.uniform(-t.ry + 0.5, t.ry - 0.5)
            if np.hypot(x - base[0], y - base[1]) < 0.7:
                continue
            pnt = np.array([x, y, 2.0])
            d = mujoco.mj_ray(self.model, self.data, pnt, np.array([0.0, 0.0, -1.0]), None, 1, -1, gid)
            if d < 0 or gid[0] != self.terrain_geom_id:
                continue
            err = max(err, abs((2.0 - d) - float(t.height_at(x, y))))
        return err

    # ------------------------------------------------------------------ reset / step
    def reset(self, xy=(0.0, 0.0), yaw: float = 0.0, joint_pos=None, clearance: float = 0.33) -> None:
        m, d = self.model, self.data
        mujoco.mj_resetData(m, d)
        q0 = DEFAULT_JOINT_POS if joint_pos is None else np.asarray(joint_pos)
        gx, gy = np.meshgrid(np.linspace(-0.3, 0.3, 5), np.linspace(-0.2, 0.2, 3))
        h = float(np.max(self.terrain.height_at(xy[0] + gx, xy[1] + gy)))
        d.qpos[0:3] = [xy[0], xy[1], h + clearance]
        d.qpos[3:7] = [np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2)]
        d.qpos[self.qpos_adr] = q0
        d.qvel[:] = 0.0
        d.ctrl[:] = 0.0
        d.xfrc_applied[:] = 0.0
        self._push[:] = 0.0
        mujoco.mj_forward(m, d)

    def step(self, tau: np.ndarray) -> np.ndarray:
        tau = np.clip(np.asarray(tau, float) * self.torque_scale, -TORQUE_LIMITS, TORQUE_LIMITS)
        self.data.qfrc_applied[self.dof_adr] = tau
        self.data.xfrc_applied[self.trunk_id, 0:3] = self._push
        mujoco.mj_step(self.model, self.data)
        return tau

    def joint_state(self):
        return self.data.qpos[self.qpos_adr].copy(), self.data.qvel[self.dof_adr].copy()

    def get_state(self) -> RobotState:
        m, d = self.model, self.data
        mujoco.mj_forward(m, d)                       # fresh kinematics / contacts
        pos = d.xpos[self.trunk_id].copy()
        R = d.xmat[self.trunk_id].reshape(3, 3).copy()
        rpy = np.array([np.arctan2(R[2, 1], R[2, 2]), -np.arcsin(np.clip(R[2, 0], -1, 1)),
                        np.arctan2(R[1, 0], R[0, 0])])
        lin_w, ang_b = d.qvel[0:3].copy(), d.qvel[3:6].copy()
        foot_w = d.geom_xpos[self.foot_geoms].copy()
        foot_v = np.zeros((4, 3))
        for i, g in enumerate(self.foot_geoms):
            mujoco.mj_objectVelocity(m, d, mujoco.mjtObj.mjOBJ_GEOM, g, self._vel6, 0)
            foot_v[i] = self._vel6[3:]
        contact, force, trunk = self.contacts.read(d)
        q, dq = self.joint_state()
        return RobotState(t=float(d.time), pos=pos, R=R, rpy=rpy, lin_vel_w=lin_w, lin_vel_b=R.T @ lin_w,
                          ang_vel_b=ang_b, q=q, dq=dq, foot_pos_w=foot_w, foot_pos_b=(foot_w - pos) @ R,
                          foot_vel_w=foot_v, foot_contact=contact, foot_force=force, trunk_contact=trunk)

    # ------------------------------------------------------------------ disturbances / randomisation
    def set_push(self, force_w) -> None:
        self._push = np.asarray(force_w, float).copy()

    def set_friction(self, mu: float, nominal: bool = False) -> None:
        for g in [self.terrain_geom_id, *self.foot_geoms]:
            self.model.geom_friction[g, 0] = mu
        self.current_mu = mu
        if nominal:
            self.nominal_mu = mu

    def restore_friction(self) -> None:
        self.set_friction(self.nominal_mu)

    def set_trunk_mass_scale(self, s: float) -> None:
        self.model.body_mass[self.trunk_id] = self._mass0[self.trunk_id] * s
        self.model.body_inertia[self.trunk_id] = self._inertia0[self.trunk_id] * s
        self.total_mass = float(np.sum(self.model.body_mass))

    def reset_randomization(self) -> None:
        self.model.body_mass[:] = self._mass0
        self.model.body_inertia[:] = self._inertia0
        self.model.geom_friction[:] = self._fric0
        self.torque_scale, self.nominal_mu, self.current_mu = 1.0, 1.0, 1.0
        self.total_mass = float(np.sum(self.model.body_mass))
