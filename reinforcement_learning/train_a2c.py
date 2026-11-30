"""A2C training with GAE for Go1 gait adaptation."""

from __future__ import annotations

import argparse
import csv
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from config import RESULTS_DIR, ensure_results_dirs
from reinforcement_learning.actor_critic import (
    ActorCritic,
    RunningMeanStd,
    save_checkpoint,
)
from reinforcement_learning.go1_env import (
    EnvConfig,
    Go1LocomotionEnv,
)


def main() -> None:

    ap = argparse.ArgumentParser()

    ap.add_argument("--num-envs", type=int, default=8)
    ap.add_argument("--n-steps", type=int, default=32)
    ap.add_argument("--updates", type=int, default=1500)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--gamma", type=float, default=0.99)
    ap.add_argument("--lam", type=float, default=0.95)
    ap.add_argument("--ent", type=float, default=1e-3)
    ap.add_argument("--vf", type=float, default=0.5)
    ap.add_argument("--seed", type=int, default=0)

    ap.add_argument(
        "--terrain-mode",
        default="height",
        choices=["none", "height", "foothold"],
    )

    ap.add_argument(
        "--foothold-residual",
        action="store_true",
    )

    ap.add_argument("--out", default="a2c_go1.pt")
    ap.add_argument("--log", default=None)

    ap.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")

    args = ap.parse_args()

    if args.device == "cuda" and not torch.cuda.is_available():
        ap.error("CUDA requested but unavailable")
    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available() else "cpu" if args.device == "auto" else args.device)

    if min(args.num_envs, args.n_steps, args.updates) < 1:
        ap.error("Training dimensions must be positive")

    ensure_results_dirs()

    torch.manual_seed(args.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(args.seed)
    np.random.seed(args.seed)

    N = args.num_envs
    T = args.n_steps

    # Independent configuration for each environment.
    envs = [
        Go1LocomotionEnv(
            config=EnvConfig(
                terrain_mode=args.terrain_mode,
                foothold_residual=args.foothold_residual,
                difficulty=0.0,
                randomize_physics=False,
                random_pushes=False,
            ),
            seed=args.seed + i,
        )
        for i in range(N)
    ]

    obs = np.stack([
        e.reset(seed=args.seed + i)[0]
        for i, e in enumerate(envs)
    ])

    obs_dim = obs.shape[1]
    act_dim = envs[0].act_dim

    ac = ActorCritic(obs_dim, act_dim).to(device)

    opt = torch.optim.Adam(
        ac.parameters(),
        lr=args.lr,
    )

    rms = RunningMeanStd((obs_dim,))
    rms.update(obs)

    ep_ret = np.zeros(N)
    ep_len = np.zeros(N)

    done_returns = []
    done_lens = []
    falls = []
    boundary_failures = []

    log_dir = RESULTS_DIR / "logs"

    log_name = (
        args.log
        if args.log is not None
        else f"{Path(args.out).stem}_training.csv"
    )

    log_path = log_dir / log_name
    checkpoint_path = log_dir / args.out

    t_start = time.time()

    print("\n========== A2C TRAINING ==========")
    print("Device:", device)
    if device.type == "cuda":
        print("GPU:", torch.cuda.get_device_name(device))
    print("Environments:", N)
    print("Observation dimension:", obs_dim)
    print("Action dimension:", act_dim)
    print("Updates:", args.updates)
    print("Total steps:", N * T * args.updates)
    print("Checkpoint:", checkpoint_path)
    print("Training log:", log_path)
    print("==================================\n", flush=True)

    with open(log_path, "w", newline="") as fh:

        wr = csv.writer(fh)

        wr.writerow([
            "update",
            "mean_return",
            "mean_len",
            "fall_rate",
            "policy_loss",
            "value_loss",
            "entropy",
            "difficulty",
            "episodes",
            "new_episodes",
            "boundary_rate",
            "mean_step_reward",
            "total_steps",
            "elapsed_seconds",
        ])

        for upd in range(args.updates):

            # -----------------------------------------
            # Curriculum
            # -----------------------------------------

            progress = upd / max(1, args.updates - 1)

            difficulty = float(
                np.clip(progress / 0.6, 0.0, 1.0)
            )

            for e in envs:

                e.cfg.difficulty = difficulty

                # Introduce physics variations gradually.
                e.cfg.randomize_physics = progress >= 0.25

                # Introduce pushes after initial training.
                e.cfg.random_pushes = progress >= 0.50

            O, A, R, D, V = [], [], [], [], []

            raw_batch = []
            actual_rewards = []

            episodes_before = len(done_returns)

            # -----------------------------------------
            # Collect rollout
            # -----------------------------------------

            for t in range(T):

                o = torch.as_tensor(
                    rms.normalize(obs),
                    dtype=torch.float32,
                    device=device,
                )

                with torch.no_grad():
                    dist, v = ac(o)
                    a = dist.sample()

                a_np = a.detach().cpu().numpy()

                next_obs = np.zeros_like(obs)

                rew = np.zeros(N)
                done = np.zeros(N)

                for i, e in enumerate(envs):

                    ob, r, term, trunc, info = e.step(
                        a_np[i]
                    )

                    actual_rewards.append(float(r))

                    ep_ret[i] += r
                    ep_len[i] += 1

                    out_of_bounds = bool(
                        info.get("out_of_bounds", False)
                    )

                    # Bootstrap only genuine time limits.
                    # Never bootstrap falls or boundary
                    # failures.

                    if trunc and not term and not out_of_bounds:

                        with torch.no_grad():

                            terminal_obs = torch.as_tensor(
                                rms.normalize(ob),
                                dtype=torch.float32,
                                device=device,
                            )

                            terminal_value = ac.value(
                                terminal_obs
                            ).item()

                        r += args.gamma * terminal_value

                    # End of episode.
                    if term or trunc:

                        done_returns.append(
                            float(ep_ret[i])
                        )

                        done_lens.append(
                            float(ep_len[i])
                        )

                        falls.append(float(term))

                        boundary_failures.append(
                            float(out_of_bounds)
                        )

                        ep_ret[i] = 0.0
                        ep_len[i] = 0.0

                        ob, _ = e.reset()

                    next_obs[i] = ob
                    rew[i] = r
                    done[i] = float(term or trunc)

                O.append(o)
                A.append(a)
                V.append(v)

                R.append(
                    torch.as_tensor(
                        rew,
                        dtype=torch.float32,
                        device=device,
                    )
                )

                D.append(
                    torch.as_tensor(
                        done,
                        dtype=torch.float32,
                        device=device,
                    )
                )

                raw_batch.append(next_obs.copy())

                obs = next_obs

            # -----------------------------------------
            # Bootstrap final rollout state
            # -----------------------------------------

            with torch.no_grad():

                last_v = ac.value(
                    torch.as_tensor(
                        rms.normalize(obs),
                        dtype=torch.float32,
                        device=device,
                    )
                )

            # -----------------------------------------
            # Generalized Advantage Estimation
            # -----------------------------------------

            adv = torch.zeros(T, N, device=device)
            gae = torch.zeros(N, device=device)

            for t in reversed(range(T)):

                nv = (
                    last_v
                    if t == T - 1
                    else V[t + 1]
                )

                mask = 1.0 - D[t]

                delta = (
                    R[t]
                    + args.gamma * mask * nv
                    - V[t]
                )

                gae = (
                    delta
                    + args.gamma
                    * args.lam
                    * mask
                    * gae
                )

                adv[t] = gae

            Vt = torch.stack(V)

            ret = (adv + Vt).reshape(-1)

            Ot = torch.stack(O).reshape(T * N, -1)
            At = torch.stack(A).reshape(T * N, -1)

            adv_n = adv.reshape(-1)

            adv_n = (
                adv_n - adv_n.mean()
            ) / (
                adv_n.std(unbiased=False) + 1e-8
            )

            # -----------------------------------------
            # Actor and critic optimization
            # -----------------------------------------

            dist, val = ac(Ot)

            logp = dist.log_prob(At).sum(-1)

            pl = -(logp * adv_n).mean()

            vl = F.mse_loss(val, ret)

            ent = dist.entropy().sum(-1).mean()

            loss = (
                pl
                + args.vf * vl
                - args.ent * ent
            )

            if not torch.isfinite(loss).item():

                raise RuntimeError(
                    f"Non-finite loss at update {upd}"
                )

            opt.zero_grad()

            loss.backward()

            torch.nn.utils.clip_grad_norm_(
                ac.parameters(),
                max_norm=0.5,
                error_if_nonfinite=True,
            )

            opt.step()

            rms.update(
                np.concatenate(raw_batch, axis=0)
            )

            # -----------------------------------------
            # Training statistics
            # -----------------------------------------

            episodes = len(done_returns)

            new_episodes = (
                episodes - episodes_before
            )

            if episodes > 0:

                k = min(episodes, 50)

                mean_return = float(
                    np.mean(done_returns[-k:])
                )

                mean_len = float(
                    np.mean(done_lens[-k:])
                )

                fall_rate = float(
                    np.mean(falls[-k:])
                )

                boundary_rate = float(
                    np.mean(boundary_failures[-k:])
                )

            else:

                mean_return = float("nan")
                mean_len = float("nan")
                fall_rate = float("nan")
                boundary_rate = float("nan")

            mean_step_reward = float(
                np.mean(actual_rewards)
            )

            elapsed = time.time() - t_start

            total_steps = (upd + 1) * N * T

            row = [
                upd + 1,
                mean_return,
                mean_len,
                fall_rate,
                pl.item(),
                vl.item(),
                ent.item(),
                difficulty,
                episodes,
                new_episodes,
                boundary_rate,
                mean_step_reward,
                total_steps,
                elapsed,
            ]

            wr.writerow(row)
            fh.flush()

            # Progress reporting.
            if (
                upd == 0
                or (upd + 1) % 10 == 0
                or upd == args.updates - 1
            ):

                print(
                    f"[{upd + 1:4d}/{args.updates}] "
                    f"reward={mean_return:.2f} | "
                    f"step_reward={mean_step_reward:.3f} | "
                    f"fall={fall_rate:.2%} | "
                    f"boundary={boundary_rate:.2%} | "
                    f"episodes={episodes} | "
                    f"value_loss={vl.item():.3f} | "
                    f"entropy={ent.item():.3f} | "
                    f"difficulty={difficulty:.2f} | "
                    f"time={elapsed:.1f}s",
                    flush=True,
                )

            # Periodic checkpoint.
            if (
                (upd + 1) % 100 == 0
                or upd == args.updates - 1
            ):

                save_checkpoint(
                    checkpoint_path,
                    ac,
                    rms,
                    dict(
                        args=vars(args),
                        update=upd + 1,
                        total_steps=total_steps,
                        gait_config={
                            name: getattr(envs[0].cfg, name)
                            for name in (
                                "base_freq",
                                "base_step_height",
                                "base_body_height",
                                "d_freq",
                                "d_step",
                                "d_height",
                                "d_foot",
                            )
                        },
                    ),
                )

                print(
                    f"Checkpoint saved: {checkpoint_path}",
                    flush=True,
                )

    for e in envs:
        e.close()

    print("\n========== TRAINING COMPLETE ==========")
    print("Episodes:", len(done_returns))
    print("Total steps:", args.updates * N * T)
    print("Training time:", round(time.time() - t_start, 2))
    print("Model:", checkpoint_path)
    print("CSV:", log_path)
    print("=======================================\n")


if __name__ == "__main__":
    main()
