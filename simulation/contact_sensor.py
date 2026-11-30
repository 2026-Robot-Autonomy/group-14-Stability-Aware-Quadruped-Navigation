"""Foot / trunk contact detection from MuJoCo contacts."""
from __future__ import annotations

import mujoco
import numpy as np

from config import LEG_NAMES


def find_foot_geom(model, leg: str) -> int:
    gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, leg)
    if gid >= 0:
        return gid
    bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"{leg}_calf")
    if bid < 0:
        raise RuntimeError(f"Cannot find calf body for leg {leg}")
    geoms = [g for g in range(model.ngeom) if model.geom_bodyid[g] == bid]
    spheres = [g for g in geoms if model.geom_type[g] == mujoco.mjtGeom.mjGEOM_SPHERE]
    return min(spheres or geoms, key=lambda g: model.geom_pos[g][2])


class ContactSensor:
    def __init__(self, model, trunk_id: int):
        self.model = model
        self.foot_geoms = [find_foot_geom(model, leg) for leg in LEG_NAMES]
        self._foot_index = {g: i for i, g in enumerate(self.foot_geoms)}
        root = model.body_rootid[model.geom_bodyid]
        self.robot_geom = root == trunk_id
        self.trunk_geom = model.geom_bodyid == trunk_id
        self._f6 = np.zeros(6)

    def read(self, data, force_threshold: float = 1.0):
        force = np.zeros(4)
        trunk = False
        for i in range(data.ncon):
            c = data.contact[i]
            r1, r2 = bool(self.robot_geom[c.geom1]), bool(self.robot_geom[c.geom2])
            if r1 == r2:
                continue
            g = c.geom1 if r1 else c.geom2
            mujoco.mj_contactForce(self.model, data, i, self._f6)
            if g in self._foot_index:
                force[self._foot_index[g]] += abs(self._f6[0])
            elif self.trunk_geom[g]:
                trunk = True
        return force > force_threshold, force, trunk
