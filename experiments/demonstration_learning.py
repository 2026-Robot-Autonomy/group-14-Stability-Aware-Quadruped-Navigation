"""Experiment 5: demonstration vs GMM/GMR vs SEDS reproduction (separate from the walking loop)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from config import RESULTS_DIR, ensure_results_dirs
from experiments.common import save_table
from motion_learning.demonstrations import stack_demos, synthetic_demos
from motion_learning.gmm import GMM
from motion_learning.gmr import GMR
from motion_learning.mle import gaussian_mle
from motion_learning.seds import SEDS


def rmse_to_demos(traj, demos):
    d = np.concatenate([dm.x for dm in demos])
    return float(np.sqrt(np.mean(np.min(((traj[:, None, :] - d[None]) ** 2).sum(-1), axis=1))))


def main(seed: int = 0, goal=(5.0, 0.0)):
    ensure_results_dirs()
    demos = synthetic_demos(8, goal, seed)
    X, Xd = stack_demos(demos)
    mu, S = gaussian_mle(X)
    print("MLE of demonstrated positions: mean", mu, "cov diag", np.diag(S))
    joint = np.hstack([X - np.asarray(goal), Xd])                  # goal-centred, [pos | vel]
    best = min((GMM(K, seed=seed).fit(joint) for K in (3, 4, 5, 6)), key=lambda g: g.bic(joint))
    gmr = GMR(best, [0, 1], [2, 3])
    seds = SEDS(K=4, seed=seed).fit(X, Xd, goal, iters=3000)
    rows, g = [], np.asarray(goal)
    rng = np.random.default_rng(1)
    starts = [d.x[0] for d in demos] + [np.array([-5.0, 0.0]) + rng.normal(0, 0.5, 2) for _ in range(8)]
    trajs = {"gmr": [], "seds": []}
    for i, x0 in enumerate(starts):
        tg = gmr.simulate(x0 - g, 0.05, 400) + g
        ts = seds.simulate(x0, 0.05, 400)
        trajs["gmr"].append(tg); trajs["seds"].append(ts)
        for name, tr in (("gmr", tg), ("seds", ts)):
            rows.append(dict(method=name, start=i, seen=float(i < len(demos)), final_err=float(np.linalg.norm(tr[-1] - g)),
                             dist_to_demos=rmse_to_demos(tr, demos)))
    save_table(pd.DataFrame(rows).groupby(["method", "seen"]).mean(numeric_only=True).reset_index().drop(columns="start"),
               "exp5_demonstrations")
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
        for a, name in zip(ax, ("gmr", "seds")):
            for d in demos:
                a.plot(*d.x.T, "k", alpha=0.25)
            for tr in trajs[name]:
                a.plot(*tr.T, lw=1)
            a.plot(*goal, "r*", ms=12); a.set_title(name.upper() + " reproductions"); a.axis("equal")
        fig.savefig(RESULTS_DIR / "graphs" / "exp5_demonstrations.png", dpi=150, bbox_inches="tight")
    except ImportError:
        pass


if __name__ == "__main__":
    main()
