
"""Boundary-aware terrain-weighted Dynamic Programming.

V(s) = min_a [c(s,a) + V(T(s,a))]
"""
from __future__ import annotations

import numpy as np

from config import ROBOT_RADIUS
from planning.terrain_cost import CostWeights, build_cost_maps
from simulation.terrain_generator import Terrain


ACTIONS = [
    (-1, -1), (-1, 0), (-1, 1),
    (0, -1),           (0, 1),
    (1, -1),  (1, 0),  (1, 1)
]


class DPPlanner:

    def __init__(
        self,
        terrain: Terrain,
        weights: CostWeights | None = None,
        ds: int = 2,
        robot_radius: float = ROBOT_RADIUS,
        boundary_margin: float = 0.60
    ):
        self.terrain = terrain
        self.robot_radius = robot_radius
        self.boundary_margin = boundary_margin

        self.m = build_cost_maps(
            terrain, ds, weights, robot_radius
        )

        self.w = self.m["weights"]
        self.ny, self.nx = self.m["H"].shape
        self.res = self.m["res"]

        self._apply_boundary_constraints()
        self._build_action_costs()

    # ----------------------------------------------------------
    # Arena boundary constraints
    # ----------------------------------------------------------

    def _apply_boundary_constraints(self) -> None:

        X, Y = np.meshgrid(
            self.m["xs"],
            self.m["ys"]
        )

        self.x_limit = (
            self.terrain.rx - self.boundary_margin
        )

        self.y_limit = (
            self.terrain.ry - self.boundary_margin
        )

        if self.x_limit <= 0 or self.y_limit <= 0:
            raise ValueError("Invalid boundary margin")

        boundary_blocked = (
            (np.abs(X) > self.x_limit + 1e-9)
            |
            (np.abs(Y) > self.y_limit + 1e-9)
        )

        self.m["blocked"] = (
            np.asarray(self.m["blocked"], dtype=bool)
            | boundary_blocked
        )

    # ----------------------------------------------------------
    # Terrain-aware action costs
    # ----------------------------------------------------------

    def _build_action_costs(self) -> None:

        m, w = self.m, self.w
        ny, nx = self.ny, self.nx

        def pad(A, value):
            return np.pad(
                A, 1, constant_values=value
            )

        Hp = pad(m["H"], 0.0)
        Sp = pad(m["slope"], 0.0)
        Pp = pad(m["pen"], 0.0)
        Mp = pad(m["mu"], 1.0)

        Bp = pad(
            m["blocked"].astype(float), 1.0
        ) > 0.5

        self.costs = []

        for di, dj in ACTIONS:

            sl = (
                slice(1 + di, 1 + di + ny),
                slice(1 + dj, 1 + dj + nx)
            )

            length = np.hypot(di, dj) * self.res

            dh = np.abs(
                Hp[sl] - m["H"]
            )

            c = (
                w.w_d * length
                + w.w_h * dh
                + w.w_s * Sp[sl] * length
                + Pp[sl]
                + w.w_mu * (1 - Mp[sl]) * length
            )

            invalid = (
                Bp[sl]
                | m["blocked"]
                | (dh > w.max_step_up)
            )

            # Prevent diagonal corner cutting
            if di != 0 and dj != 0:

                side1 = Bp[
                    1 + di:1 + di + ny,
                    1:1 + nx
                ]

                side2 = Bp[
                    1:1 + ny,
                    1 + dj:1 + dj + nx
                ]

                invalid |= side1 | side2

            c = np.where(
                invalid,
                np.inf,
                c
            )

            self.costs.append(c)

    # ----------------------------------------------------------
    # Grid indexing
    # ----------------------------------------------------------

    def to_cell(self, xy):

        j = int(np.clip(
            round(
                (xy[0] - self.m["xs"][0])
                / self.res
            ),
            0,
            self.nx - 1
        ))

        i = int(np.clip(
            round(
                (xy[1] - self.m["ys"][0])
                / self.res
            ),
            0,
            self.ny - 1
        ))

        return i, j

    def to_world(self, i, j):

        return np.array([
            self.m["xs"][0] + j * self.res,
            self.m["ys"][0] + i * self.res
        ])

    def _nearest_free(self, i, j):

        if not self.m["blocked"][i, j]:
            return i, j

        free = np.argwhere(
            ~self.m["blocked"]
        )

        if len(free) == 0:
            raise RuntimeError(
                "DP planner: no free cells"
            )

        k = np.argmin(
            (free[:, 0] - i) ** 2
            + (free[:, 1] - j) ** 2
        )

        return int(free[k, 0]), int(free[k, 1])

    # ----------------------------------------------------------
    # Path safety validation
    # ----------------------------------------------------------

    def _inside_boundary(self, pts):

        pts = np.asarray(pts, float)

        return bool(
            np.all(
                np.abs(pts[:, 0])
                <= self.x_limit + 1e-9
            )
            and np.all(
                np.abs(pts[:, 1])
                <= self.y_limit + 1e-9
            )
        )

    def _path_is_safe(self, pts):

        pts = np.asarray(pts, float)

        if len(pts) == 0:
            return False

        if not np.all(np.isfinite(pts)):
            return False

        if not self._inside_boundary(pts):
            return False

        # Sample every segment, not just waypoints
        samples = [pts[:1]]

        for a, b in zip(pts[:-1], pts[1:]):

            length = np.linalg.norm(b - a)

            n = max(
                2,
                int(np.ceil(
                    length / (0.5 * self.res)
                )) + 1
            )

            t = np.linspace(0.0, 1.0, n)

            samples.append(
                a + t[:, None] * (b - a)
            )

        samples = np.vstack(samples)

        # Check obstacle clearance
        d = self.terrain.map_at(
            "dist",
            samples[:, 0],
            samples[:, 1]
        )

        if np.any(d < self.robot_radius):
            return False

        # Check blocked planner cells
        ix = np.clip(
            np.rint(
                (samples[:, 0] - self.m["xs"][0])
                / self.res
            ).astype(int),
            0,
            self.nx - 1
        )

        iy = np.clip(
            np.rint(
                (samples[:, 1] - self.m["ys"][0])
                / self.res
            ).astype(int),
            0,
            self.ny - 1
        )

        if np.any(self.m["blocked"][iy, ix]):
            return False

        # Check terrain height changes
        h = self.terrain.height_at(
            samples[:, 0],
            samples[:, 1]
        )

        if np.any(
            np.abs(np.diff(h)) > self.w.max_step_up
        ):
            return False

        return True

    # ----------------------------------------------------------
    # Dynamic Programming / Value Iteration
    # ----------------------------------------------------------

    def solve(
        self,
        goal_xy,
        max_iter: int = 2000
    ) -> np.ndarray:

        gi, gj = self._nearest_free(
            *self.to_cell(goal_xy)
        )

        V = np.full(
            (self.ny, self.nx),
            np.inf
        )

        V[gi, gj] = 0.0

        for _ in range(max_iter):

            Vp = np.pad(
                V, 1,
                constant_values=np.inf
            )

            best = V.copy()

            for (di, dj), C in zip(
                ACTIONS, self.costs
            ):

                Vn = Vp[
                    1 + di:1 + di + self.ny,
                    1 + dj:1 + dj + self.nx
                ]

                best = np.minimum(
                    best,
                    C + Vn
                )

            changed = bool(
                np.any(best < V - 1e-9)
            )

            V = best

            if not changed:
                break

        self.V = V
        self.goal_cell = (gi, gj)

        return V

    # ----------------------------------------------------------
    # Extract optimal path
    # ----------------------------------------------------------

    def plan(
        self,
        start_xy,
        goal_xy,
        spacing: float = 0.2,
        smooth: bool = True
    ) -> np.ndarray:

        start_xy = np.asarray(start_xy, float)
        goal_xy = np.asarray(goal_xy, float)

        if spacing <= 0:
            raise ValueError(
                "Path spacing must be positive"
            )

        if not self._inside_boundary(
            np.vstack([start_xy, goal_xy])
        ):
            raise RuntimeError(
                "Start or goal outside safe planning region"
            )

        V = self.solve(goal_xy)

        i, j = self._nearest_free(
            *self.to_cell(start_xy)
        )

        if not np.isfinite(V[i, j]):
            raise RuntimeError(
                "DP planner: no feasible path from start to goal"
            )

        cells = [(i, j)]
        visited = {(i, j)}

        for _ in range(self.nx * self.ny):

            if (i, j) == self.goal_cell:
                break

            best = np.inf
            arg = None

            for (di, dj), C in zip(
                ACTIONS, self.costs
            ):

                ni, nj = i + di, j + dj

                if (
                    0 <= ni < self.ny
                    and 0 <= nj < self.nx
                ):

                    v = C[i, j] + V[ni, nj]

                    if v < best:
                        best = v
                        arg = (ni, nj)

            if arg is None or arg in visited:
                raise RuntimeError(
                    "DP planner: path extraction failed"
                )

            i, j = arg
            cells.append(arg)
            visited.add(arg)

        if (i, j) != self.goal_cell:
            raise RuntimeError(
                "DP planner: goal cell not reached"
            )

        pts = np.array([
            self.to_world(a, b)
            for a, b in cells
        ])

        pts = np.vstack([
            start_xy,
            pts,
            goal_xy
        ])

        # Remove consecutive duplicate points
        keep = np.concatenate([
            [True],
            np.linalg.norm(
                np.diff(pts, axis=0),
                axis=1
            ) > 1e-9
        ])

        pts = pts[keep]

        if not self._path_is_safe(pts):
            raise RuntimeError(
                "DP planner: raw path failed safety validation"
            )

        raw_path = pts.copy()

        if smooth:
            pts = self._smooth(pts)

        path = self._resample(pts, spacing)

        # Smoothing or resampling must not introduce
        # unsafe shortcuts
        if not self._path_is_safe(path):

            path = self._resample(
                raw_path, spacing
            )

            if not self._path_is_safe(path):
                path = raw_path

        clearance = np.min(
            np.minimum(
                self.terrain.rx - np.abs(path[:, 0]),
                self.terrain.ry - np.abs(path[:, 1])
            )
        )

        length = np.sum(
            np.linalg.norm(
                np.diff(path, axis=0),
                axis=1
            )
        )

        print(
            f"[DP PLAN] "
            f"waypoints={len(path)}, "
            f"length={length:.2f} m, "
            f"x_range=({path[:, 0].min():.3f}, "
            f"{path[:, 0].max():.3f}), "
            f"y_range=({path[:, 1].min():.3f}, "
            f"{path[:, 1].max():.3f}), "
            f"boundary_clearance={clearance:.3f} m"
        )

        return path

    # ----------------------------------------------------------
    # Safe path smoothing
    # ----------------------------------------------------------

    def _smooth(
        self,
        pts,
        window: int = 5
    ) -> np.ndarray:

        if len(pts) < window + 2:
            return pts

        k = window // 2

        padded = np.vstack([
            np.repeat(pts[:1], k, axis=0),
            pts,
            np.repeat(pts[-1:], k, axis=0)
        ])

        sm = np.array([
            padded[i:i + window].mean(axis=0)
            for i in range(len(pts))
        ])

        sm[0] = pts[0]
        sm[-1] = pts[-1]

        if self._path_is_safe(sm):
            return sm

        return pts

    # ----------------------------------------------------------
    # Arc-length resampling
    # ----------------------------------------------------------

    @staticmethod
    def _resample(pts, spacing):

        seg = np.hypot(
            *np.diff(pts, axis=0).T
        )

        s = np.concatenate([
            [0.0],
            np.cumsum(seg)
        ])

        if s[-1] < 1e-9:
            return pts[:1]

        grid = np.append(
            np.arange(0.0, s[-1], spacing),
            s[-1]
        )

        return np.stack([
            np.interp(grid, s, pts[:, 0]),
            np.interp(grid, s, pts[:, 1])
        ], axis=1)
