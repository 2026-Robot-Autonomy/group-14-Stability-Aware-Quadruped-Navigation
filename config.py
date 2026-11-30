"""Global constants shared by every QUAD-AI module (Unitree Go1 + MuJoCo)."""
from __future__ import annotations

from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent
ASSET_DIR = REPO_ROOT / "assets" / "unitree_go1"   # copy of mujoco_menagerie/unitree_go1
RESULTS_DIR = REPO_ROOT / "results"

LEG_NAMES = ("FR", "FL", "RR", "RL")
JOINT_SUFFIXES = ("hip_joint", "thigh_joint", "calf_joint")
JOINT_NAMES = tuple(f"{leg}_{s}" for leg in LEG_NAMES for s in JOINT_SUFFIXES)
N_LEGS = 4
N_JOINTS = 12

DEFAULT_JOINT_POS = np.tile([0.0, 0.9, -1.8], N_LEGS)
TORQUE_LIMITS = np.tile([23.7, 23.7, 35.55], N_LEGS)

# Fallback leg geometry (overridden by values read from the MJCF model when available)
HIP_OFFSETS = {"FR": (0.1881, -0.04675, 0.0), "FL": (0.1881, 0.04675, 0.0),
               "RR": (-0.1881, -0.04675, 0.0), "RL": (-0.1881, 0.04675, 0.0)}
ABAD_Y0 = {"FR": -0.08, "FL": 0.08, "RR": -0.08, "RL": 0.08}
THIGH_LENGTH = 0.213
CALF_LENGTH = 0.213
FOOT_RADIUS = 0.023
JOINT_LIMITS = np.array([[-0.863, 0.863], [-0.686, 4.501], [-2.818, -0.888]])

SIM_DT = 0.002          # physics step [s]
POLICY_DT = 0.02        # RL / navigation step [s]  (10 physics steps)
IK_DECIMATION = 5       # gait + IK refresh every 5 physics steps (100 Hz)
GRAVITY = 9.81
HFIELD_ZMAX = 0.35      # maximum representable terrain height [m]
NOMINAL_BODY_HEIGHT = 0.27
ROBOT_RADIUS = 0.30     # planning footprint radius [m]


def ensure_results_dirs() -> None:
    for sub in ("graphs", "logs", "videos"):
        (RESULTS_DIR / sub).mkdir(parents=True, exist_ok=True)
