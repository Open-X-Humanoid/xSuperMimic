"""Robot articulation and actuator model (Tiangong3)."""

from __future__ import annotations

import os

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
ROBOT_NAME = os.environ.get("SUPERMIMIC_ROBOT", "tiangong3")
if ROBOT_NAME != "tiangong3":
    raise ValueError(f"Unknown robot: {ROBOT_NAME} (only 'tiangong3' is supported)")

from .tiangong3 import (  # noqa: E402, F401
    DEFAULT_JOINT_POS,
    DEFAULT_MOTION,
    FRICTION_RANGE,
    JOINT_NAMES,
    MJCF_PATH,
    ROBOT_CFG,
    SELF_COLLISION_PAIRS,
    TORSO_BODY,
    TRACKED_BODIES,
    URDF_PATH,
    USD_DIR,
    USD_PATH,
    action_scale,
    default_joint_pos_list,
    drive_params,
    get_dynamics,
    set_dynamics,
)
