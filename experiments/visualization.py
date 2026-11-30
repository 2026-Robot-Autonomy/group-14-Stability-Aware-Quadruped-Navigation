"""Plots and video recording (planned path, footholds, trajectory, obstacles)."""
from __future__ import annotations

import numpy as np

from config import RESULTS_DIR, ensure_results_dirs


def plot_navigation(scenario, logs: dict, fname: str) -> None:
    """logs: {label: log dict from NavigationStack.run()} -> top-down figure."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    ensure_results_dirs()
    t = scenario.terrain
    fig, ax = plt.subplots(figsize=(11, 5))
    ax.imshow(t.heights, extent=[-t.rx, t.rx, -t.ry, t.ry], origin="lower", cmap="terrain", alpha=0.6)
    for ob in t.obstacles:
        ax.add_patch(Rectangle((ob.cx - ob.hx, ob.cy - ob.hy), 2 * ob.hx, 2 * ob.hy, color="tab:red", alpha=0.7))
    for label, lg in logs.items():
        ax.plot(*lg["pos"][:, :2].T, label=label)
        if label == "dp_mpc":
            ax.plot(*lg["path"].T, "k--", lw=1, label="DP path")
    ax.plot(*scenario.goal, "r*", ms=14)
    ax.legend(); ax.set_aspect("equal"); ax.set_title(scenario.name)
    fig.savefig(RESULTS_DIR / "graphs" / fname, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_velocity_tracking(logs: dict, fname: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ensure_results_dirs()
    fig, ax = plt.subplots(figsize=(10, 4))
    for label, lg in logs.items():
        ax.plot(lg["t"], lg["vel_b"][:, 0], label=f"{label}: vx")
    first = next(iter(logs.values()))
    ax.plot(first["t"], first["vel_des"][:, 0], "k:", label="desired vx")
    for a, b in first["windows"]:
        ax.axvspan(a, b, color="orange", alpha=0.3)
    ax.set_xlabel("t [s]"); ax.set_ylabel("m/s"); ax.legend()
    fig.savefig(RESULTS_DIR / "graphs" / fname, dpi=150, bbox_inches="tight")
    plt.close(fig)


class VideoRecorder:
    """Callback for NavigationStack.run(frame_callback=...). Draws the DP path as green spheres."""

    def __init__(self, env, fname: str, every: int = 2, size=(720, 480), demo=False):
        import mujoco
        self.mujoco, self.fname, self.every = mujoco, fname, every
        self.renderer = mujoco.Renderer(env.sim.model, height=size[1], width=size[0])
        self.cam = mujoco.MjvCamera()
        self.cam.distance, self.cam.elevation, self.cam.azimuth = 2.5, -25, 140
        self.frames = []
        self.demo = demo
        if demo:
            self.cam.distance, self.cam.elevation, self.cam.azimuth = 4.2, -38, 135

    def __call__(self, env, path, step) -> None:
        if step % self.every:
            return
        mj = self.mujoco
        d = env.sim.data
        self.cam.lookat[:] = d.qpos[:3]
        if self.demo:
            self.cam.lookat[0] += 0.65
        self.renderer.update_scene(d, self.cam)
        sc = self.renderer.scene
        for p in path[::2]:
            if sc.ngeom >= sc.maxgeom:
                break
            z = float(env.terrain.height_at(p[0], p[1])) + 0.02
            mj.mjv_initGeom(sc.geoms[sc.ngeom], mj.mjtGeom.mjGEOM_SPHERE, np.array([0.03, 0, 0]),
                            np.array([p[0], p[1], z]), np.eye(3).flatten(), np.array([0.1, 0.9, 0.2, 1], np.float32))
            sc.ngeom += 1
        if self.demo:
            for p, color in ((path[0], [0.1, 0.5, 1, 1]), (path[-1], [1, 0.85, 0.1, 1])):
                if sc.ngeom >= sc.maxgeom:
                    break
                z = float(env.terrain.height_at(*p)) + 0.10
                mj.mjv_initGeom(sc.geoms[sc.ngeom], mj.mjtGeom.mjGEOM_SPHERE,
                                np.array([0.10, 0, 0]), np.array([*p, z]),
                                np.eye(3).flatten(), np.array(color, np.float32))
                sc.ngeom += 1
        self.frames.append(self.renderer.render().copy())

    def save(self, fps: int = 25) -> str:
        import imageio
        ensure_results_dirs()
        path = str(RESULTS_DIR / "videos" / self.fname)
        imageio.mimsave(path, self.frames, fps=fps)
        return path
