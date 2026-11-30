"""Run FIRST. Verifies model geometry, terrain alignment and that the baseline trot stands/walks.

python -m scripts.self_check
"""
from __future__ import annotations

import numpy as np

from locomotion.controller import LocomotionController
from locomotion.kinematics import QuadKinematics
from planning.foothold_planner import TerrainContext
from simulation.mujoco_env import Go1Sim
from simulation.scenarios import scenario_B


def main():
    sc = scenario_B(0)
    sim = Go1Sim(sc.terrain)
    sim.reset((-5.0, 0.0), 0.0)
    kin = QuadKinematics.from_model(sim.model)

    # 1. FK vs simulator
    st = sim.get_state()
    err = np.abs(kin.foot_positions(st.q) - st.foot_pos_b).max()
    print(f"[1] FK vs MuJoCo foot position, max error: {err * 1000:.2f} mm  (expect < 1 mm)")
    # 2. IK round trip
    q_rt = kin.inverse(kin.foot_positions(st.q))
    print(f"[2] IK round trip max joint error: {np.abs(q_rt - st.q).max():.2e} rad")
    # 3. Jacobian vs finite differences
    J = kin.foot_jacobians(st.q)[0]
    Jn = np.zeros((3, 3)); h = 1e-6
    for k in range(3):
        dq = np.zeros(12); dq[k] = h
        Jn[:, k] = (kin.foot_positions(st.q + dq)[0] - kin.foot_positions(st.q - dq)[0]) / (2 * h)
    print(f"[3] Jacobian vs finite differences: {np.abs(J - Jn).max():.2e}")
    # 4. terrain alignment (hfield row/col convention!)
    e = sim.verify_terrain_alignment()
    print(f"[4] ray-cast vs Terrain.height_at max error: {e * 1000:.1f} mm  (expect < 20 mm)")
    if e > 0.02:
        print("    !! hfield orientation mismatch - transpose/flip heights in Go1Sim.set_heightfield and build_scene_xml")

    # 5. stand + walk with the baseline controller
    ctx = TerrainContext(sc.terrain, "none")
    ctl = LocomotionController(kin, sim.total_mass, ctx=ctx)
    sim.reset((-5.0, 0.0), 0.0)
    ctl.reset()
    for label, cmd, secs in (("stand", (0, 0, 0), 2.0), ("walk 0.4 m/s", (0.4, 0, 0), 6.0)):
        for k in range(int(secs / sim.dt)):
            if k % 5 == 0:
                ctl.update(sim.get_state(), cmd, 5 * sim.dt)
            q, dq = sim.joint_state()
            sim.step(ctl.torques(q, dq))
        s = sim.get_state()
        print(f"[5] {label}: x={s.pos[0]:.2f} z={s.pos[2]:.2f} roll={s.rpy[0]:.2f} pitch={s.rpy[1]:.2f} "
              f"vx_b={s.lin_vel_b[0]:.2f} trunk_contact={s.trunk_contact}")


if __name__ == "__main__":
    main()
