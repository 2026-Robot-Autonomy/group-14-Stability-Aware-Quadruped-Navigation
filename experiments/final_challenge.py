"""Final integrated mission with diagnostic options."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from datetime import datetime
import numpy as np

from config import RESULTS_DIR
from experiments.common import load_policy, make_env
from experiments.metrics import compute_metrics
from experiments.visualization import (
    VideoRecorder,
    plot_navigation,
    plot_velocity_tracking,
)
from integration.nav_stack import NavConfig, NavigationStack
from planning.terrain_cost import CostWeights
from integration.adaptive_residual import AdaptiveConfig
from simulation.scenarios import scenario_challenge, scenario_demo


def main():
    ap = argparse.ArgumentParser()

    ap.add_argument("--policy", default=None)
    ap.add_argument("--no-video", action="store_true")
    ap.add_argument("--no-mrac", action="store_true")
    ap.add_argument("--no-push", action="store_true")
    ap.add_argument("--no-policy", action="store_true")

    ap.add_argument("--residual-gain", type=float, default=1.0)
    ap.add_argument("--residual-alpha", type=float, default=1.0)
    ap.add_argument("--legacy-obs", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--adaptive-rl", action="store_true")
    ap.add_argument("--safety-supervisor", action="store_true")
    ap.add_argument("--gain-min", type=float, default=0.25)
    ap.add_argument("--gain-max", type=float, default=0.5)
    ap.add_argument("--tilt-warn", type=float, default=8.0)
    ap.add_argument("--tilt-high", type=float, default=15.0)
    ap.add_argument("--rate-warn", type=float, default=40.0)
    ap.add_argument("--rate-high", type=float, default=100.0)
    ap.add_argument("--optimized", action="store_true", help="Faster reference and reduced soft obstacle penalty")
    ap.add_argument("--demo", action="store_true")
    ap.add_argument("--fast", action="store_true", help="Terrain-aware forward speed scheduling")
    ap.add_argument("--adaptive-gait", action="store_true", help="Speed-dependent base gait frequency")
    ap.add_argument("--presentation", action="store_true", help="Annotated demonstration video")
    args = ap.parse_args()
    if args.adaptive_rl and args.no_policy:
        ap.error("Adaptive RL requires a policy")
    adaptive = AdaptiveConfig(enabled=args.adaptive_rl, safety=args.safety_supervisor,
        gain_min=args.gain_min, gain_max=args.gain_max, tilt_warn=args.tilt_warn,
        tilt_high=args.tilt_high, rate_warn=args.rate_warn, rate_high=args.rate_high)
    if not 0 <= args.residual_gain <= 1 or not 0 < args.residual_alpha <= 1:
        ap.error("Gain must be in [0,1], alpha in (0,1]")

    sc = (scenario_demo if args.demo else scenario_challenge)(args.seed)

    # Disable external pushes but retain friction zones
    if args.no_push and sc.disturbances is not None:
        sc.disturbances.pushes.clear()

    if sc.disturbances is not None:
        print("Push windows:", sc.disturbances.push_windows())

    env = make_env(
        sc,
        "foothold",
        randomize=False,
        max_time=80.0,
        seed=args.seed,
    )

    env.cfg.adaptive_gait_frequency = args.adaptive_gait

    cfg = NavConfig(
        mode="dp_mpc",
        v_ref=0.55 if args.fast else (0.38 if args.optimized else 0.30),
        fast=args.fast,
        max_forward=0.65 if args.fast else (0.45 if args.optimized else 0.35),
        planner_weights=CostWeights(w_o=0.75, obstacle_sigma=0.30) if args.optimized else CostWeights(),
        use_mrac=not args.no_mrac,
        max_time=70.0,
        residual_gain=args.residual_gain,
        residual_alpha=args.residual_alpha,
        fresh_policy_obs=not args.legacy_obs,
        adaptive=adaptive,
    )

    policy = None if args.no_policy else load_policy(args.policy)

    if args.adaptive_rl and policy is None:
        ap.error("Adaptive RL checkpoint not found; supply --policy")
    if policy is not None:
        if policy.act_dim != env.act_dim or policy.rms.mean.shape != env.observation_space.shape:
            raise ValueError("Checkpoint dimensions do not match environment")
    tag = (
        ("no_push" if args.no_push else "push")
        + ("_no_mrac" if args.no_mrac else "_mrac")
        + ("_no_policy" if args.no_policy else "_policy_auto")
    )

    tag += f"_g{args.residual_gain}_a{args.residual_alpha}_s{args.seed}_" + ("legacy" if args.legacy_obs else "fresh")
    if args.adaptive_rl or args.safety_supervisor:
        tag += f"_adaptive{int(args.adaptive_rl)}_safety{int(args.safety_supervisor)}"
    if args.demo:
        tag += "_demo"
    if args.optimized:
        tag += "_optimized"
    if args.fast:
        tag += "_fast"
    if args.adaptive_gait:
        tag += "_adaptivegait"
    tag += "_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f")

    if args.presentation:
        from experiments.presentation_video import PresentationRecorder
        tag += "_presentation"

    rec = (
        None if args.no_video
        else (PresentationRecorder(env, f"challenge_{tag}.mp4", sc) if args.presentation
              else VideoRecorder(env, f"challenge_{tag}.mp4", demo=args.demo))
    )

    log = NavigationStack(
        env, sc, cfg, policy
    ).run(frame_callback=rec)

    log["metrics"] = compute_metrics(log)

    print(log["metrics"])

    rpy = np.asarray(log["rpy"])

    if len(rpy):
        print(
            "Maximum absolute roll (deg):",
            np.degrees(np.max(np.abs(rpy[:, 0])))
        )

        print(
            "Maximum absolute pitch (deg):",
            np.degrees(np.max(np.abs(rpy[:, 1])))
        )

    log_dir = RESULTS_DIR / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)

    np.savez(
        log_dir / f"challenge_{tag}.npz",
        t=log["t"],
        rpy=log["rpy"],
        pos=log["pos"],
        cmd=log["cmd"],
        push=log["push"],
        vel_b=log["vel_b"],
        n_contact=log["n_contact"],
        rl_raw=log["rl_raw"],
        rl_applied=log["rl_applied"],
        power=log["power"],
        slip=log["slip"],
        rl_gain=log["rl_gain"],
        stability_risk=log["stability_risk"],
        safety_scale=log["safety_scale"],
        ang_vel_b=log["ang_vel_b"],
        vel_des=log["vel_des"],
        cross_track=log["cross_track"],
        **({"speed_ref": log["speed_ref"]} if args.fast else {}),
    )

    with open(log_dir / f"challenge_{tag}.json", "w") as fh:
        json.dump({"args": vars(args), "metrics": log["metrics"], "max_roll_deg": float(np.degrees(np.max(np.abs(rpy[:, 0])))) if len(rpy) else None, "max_pitch_deg": float(np.degrees(np.max(np.abs(rpy[:, 1])))) if len(rpy) else None}, fh, indent=2, default=lambda x: x.item() if isinstance(x, np.generic) else str(x))

    plot_navigation(
        sc, {"dp_mpc": log},
        f"challenge_{tag}_map.png"
    )

    plot_velocity_tracking(
        {"final": log},
        f"challenge_{tag}_velocity.png"
    )

    if rec:
        print("video:", rec.save(metrics=log["metrics"]) if args.presentation else rec.save())


if __name__ == "__main__":
    main()
