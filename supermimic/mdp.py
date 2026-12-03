"""Analytic MDP heads shared by the simulator and the world model (paper Appendix A).

State tuple ``S = (p, R, v, w, q, qd)``: pelvis position, rotation matrix, world linear/angular
velocity of the pelvis link frame, joint positions and velocities.

The reward terms, terminations and their weights are set per task in supermimic/train_cfg.py; :class:`RewardCfg`
holds them for the MDP, and :data:`TRACKING` the profiles of runs from before train_cfg.py.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass, fields, replace

import torch

from .control import clipped_action
from .kinematics import RobotKinematics
from .motion import CONTROL_DT, MotionLib
from .robot import JOINT_NAMES, TRACKED_BODIES, action_scale, default_joint_pos_list, drive_params
from .rotations import mat_mul, mat_to_6d, mat_vec, quat_to_mat, mat_to_quat, rot_angle, rot_angle_sq, yaw_mat

STATE_DIM = 71
OBS_DIM = 29 + 29 + 3 + 3 + 29 + 6
OBS_A_PREV = 29 + 29 + 3 + 3
XI_DIM = 33
NUM_J = 29
ACTION_CLIP = 20.0
ACTION_SOFT = 15.0


def soft_clip(a: torch.Tensor) -> torch.Tensor:
    """Identity for |a| <= ACTION_SOFT, beyond it a C1 tanh saturation towards ACTION_CLIP."""
    k, w = ACTION_SOFT, ACTION_CLIP - ACTION_SOFT
    m = a.abs()
    return torch.where(m <= k, a, a.sign() * (k + w * torch.tanh((m - k) / w)))

OBS_NOISE = torch.cat(
    (
        torch.full((29,), 0.01),
        torch.full((29,), 0.5),
        torch.full((3,), 0.2),
        torch.full((3,), 0.05),
        torch.zeros(29),
        torch.full((6,), 0.05),
    )
)
OBS_SCALE = torch.cat(
    (torch.ones(29), torch.full((29,), 0.1), torch.full((3,), 0.25), torch.ones(3), torch.ones(29), torch.ones(6))
)
MAX_STEP_REWARD = (4 * 1.0 + 2 * 0.5) * CONTROL_DT
FEET_CLOSE = 0.02

UPPER_BODY_LINKS = (r".*waist.*link", r".*shoulder.*link", r".*elbow.*link", r".*wrist.*link")
ARM_JOINTS = (r".*shoulder.*joint", r".*elbow.*joint", r".*wrist.*joint")
UPPER_BODY_JOINTS = (r".*waist.*joint", r".*shoulder.*joint", r".*elbow.*joint", r".*wrist.*joint")


@dataclass(frozen=True)
class RewardCfg:
    """Tracking reward and termination; the defaults are the paper's, and a weight or threshold of 0 turns a term
    off. A run builds it from its task in supermimic/train_cfg.py (:meth:`from_task`) and stores it in its args."""

    body_pos_std: float = 0.3
    body_ori_std: float = 0.4
    body_linvel_std: float = 1.0
    body_angvel_std: float = 3.14
    root_pos_std: float = 0.3
    root_ori_std: float = 0.4
    w_body_pos: float = 1.0
    w_body_ori: float = 1.0
    w_body_linvel: float = 1.0
    w_body_angvel: float = 1.0
    w_root_pos: float = 0.5
    w_root_ori: float = 0.5
    w_root_xy: float = 0.0
    root_xy_std: float = 0.3
    w_root_z: float = 0.0
    root_z_std: float = 0.1
    w_root_z_vel: float = 0.0
    root_z_vel_std: float = 0.8
    w_arm_joint_pos: float = 0.0
    arm_joint_pos_std: float = 0.35
    w_arm_point_pos: float = 0.0
    arm_point_pos_std: float = 0.15
    arm_points: tuple = ()
    w_root_angvel: float = 0.0
    root_angvel_std: float = 2.5
    w_root_xy_vel: float = 0.0
    root_xy_vel_std: float = 0.3
    w_joint_pos: float = 0.0
    joint_pos_max: float = 2.0
    w_upper_joint_pos: float = 0.0
    upper_joint_pos_max: float = 2.0
    w_wrist_joint_pos: float = 0.0
    wrist_joint_pos_max: float = 0.3
    w_leg_joint_pos: float = 0.0
    leg_joint_pos_std: float = 0.2
    w_leg_joint_vel: float = 0.0
    leg_joint_vel_std: float = 1.5
    w_feet_rel_pos: float = 0.0
    feet_rel_pos_std: float = 0.05
    w_upper_linvel: float = 0.0
    upper_linvel_std: float = 1.0
    w_upper_angvel: float = 0.0
    upper_angvel_std: float = 3.14
    w_action_rate: float = -0.1
    w_joint_acc: float = 0.0
    w_feet_acc: float = 0.0
    w_joint_limit: float = -2.0
    soft_limit_factor: float = 0.9
    w_joint_vel_limit: float = 0.0
    vel_soft_ratio: float = 0.95
    w_torque: float = 0.0
    w_torque_limit: float = 0.0
    torque_soft_ratio: float = 0.7
    w_ankle_target_limit: float = 0.0
    ankle_target_margin: float = 0.05
    w_feet_slide: float = 0.0
    feet_ground_z: float = 0.08
    feet_ground_temp: float = 0.005
    w_feet_clearance: float = 0.0
    feet_clear_margin: float = 0.02
    feet_clear_min: float = 0.02
    feet_clear_max: float = 0.05
    w_support_lift: float = 0.0
    w_support_slide: float = 0.0
    support_ref_height: float = 0.02
    support_ref_speed: float = 0.25
    support_transition: float = 0.1
    support_lift_tol: float = 0.015
    support_lift_scale: float = 0.05
    support_double_lift_scale: float = 0.25
    support_slide_tol: float = 0.05
    support_slide_scale: float = 0.5
    w_support_flat: float = 0.0
    support_flat_tol: float = 0.05
    support_flat_scale: float = 0.1
    w_support_com: float = 0.0
    support_com_std: float = 0.03
    w_hand_leg_clearance: float = 0.0
    hand_leg_margin: float = 0.20
    w_hand_leg_vel: float = 0.0
    hand_leg_vel_margin: float = 0.25
    penalty_start: tuple[float, float, float] = (1.0, 1.0, 1.0)
    term_height: float = 0.25
    term_height_temp: float = 0.02
    term_tilt: float = 0.8
    term_tilt_temp: float = 0.04
    tilt_vector: bool = False
    term_feet_z: float = 0.0
    term_feet_z_temp: float = 0.02
    term_ori: float = 0.0
    term_ori_temp: float = 0.05
    trunc_root_xy: float = 0.0
    trunc_root_xy_min_steps: int = 25
    anchor_root_z: bool = False
    relative_height_term: bool = False
    reset_ground_feet: bool = False

    @property
    def positive_weight(self) -> float:
        return (self.w_body_pos + self.w_body_ori + self.w_body_linvel + self.w_body_angvel + self.w_root_pos + self.w_root_ori
                + self.w_root_xy + self.w_root_z + self.w_root_angvel + self.w_root_xy_vel + self.w_joint_pos
                + self.w_upper_joint_pos + self.w_wrist_joint_pos + self.w_upper_linvel + self.w_upper_angvel
                + self.w_leg_joint_pos + self.w_leg_joint_vel + self.w_root_z_vel + self.w_arm_joint_pos + self.w_arm_point_pos
                + self.w_feet_rel_pos + self.w_support_com)  # fmt: skip

    @classmethod
    def from_task(cls, task) -> "RewardCfg":
        """The rewards, terminations and penalty-curriculum start of a supermimic/train_cfg.py TaskCfg."""
        out = {}

        def put(group: str, name: str, term, params: dict):
            if unknown := set(term.params) - set(params):
                raise ValueError(f"train_cfg {group}.{name}: unknown params {sorted(unknown)}; it takes {sorted(params)}")
            for k, v in term.params.items():
                if params[k] in out and out[params[k]] != v:
                    raise ValueError(f"train_cfg {group}.{name}: {k}={v!r} disagrees with {out[params[k]]!r} "
                                     f"set by another term for {params[k]}")
                out[params[k]] = v

        for group, table in (("rewards", REWARD_TERMS), ("terminations", DONE_TERMS)):
            names = {f.name for f in fields(getattr(task, group))}
            if names != set(table):
                raise ValueError(f"train_cfg {group} terms {sorted(names ^ set(table))} have no RewardCfg fields")
        for name, (w, params) in REWARD_TERMS.items():
            t = getattr(task.rewards, name)
            out[w] = float(t.weight) if t.on else 0.0
            put("rewards", name, t, params)
        for name, (thr, temp, params) in DONE_TERMS.items():
            t = getattr(task.terminations, name)
            out[thr], out[temp] = (float(t.threshold) if t.on else 0.0), float(t.temp)
            put("terminations", name, t, params)
        pc = task.curriculum.penalty
        tc = task.truncations
        if tc.root_xy_threshold <= 0 or not isinstance(tc.root_xy_min_steps, int) or tc.root_xy_min_steps < 1:
            raise ValueError("root XY truncation needs threshold > 0 and integer min_steps >= 1")
        out["trunc_root_xy"] = float(tc.root_xy_threshold) if tc.root_xy else 0.0
        out["trunc_root_xy_min_steps"] = tc.root_xy_min_steps
        out["penalty_start"] = tuple(float(x) for x in pc.start) if pc.on else (1.0, 1.0, 1.0)
        out["anchor_root_z"] = bool(getattr(task, "anchor_root_z", False))
        out["relative_height_term"] = bool(getattr(task, "relative_height_term", False))
        out["reset_ground_feet"] = bool(getattr(task, "reset_ground_feet", False))
        return cls(**out)


REWARD_TERMS = {
    "body_pos": ("w_body_pos", {"std": "body_pos_std"}),
    "body_ori": ("w_body_ori", {"std": "body_ori_std"}),
    "body_lin_vel": ("w_body_linvel", {"std": "body_linvel_std"}),
    "body_ang_vel": ("w_body_angvel", {"std": "body_angvel_std"}),
    "root_pos": ("w_root_pos", {"std": "root_pos_std"}),
    "root_ori": ("w_root_ori", {"std": "root_ori_std"}),
    "root_xy": ("w_root_xy", {"std": "root_xy_std"}),
    "root_z": ("w_root_z", {"std": "root_z_std"}),
    "root_z_vel": ("w_root_z_vel", {"std": "root_z_vel_std"}),
    "arm_joint_pos": ("w_arm_joint_pos", {"std": "arm_joint_pos_std"}),
    "arm_point_pos": ("w_arm_point_pos", {"std": "arm_point_pos_std", "points": "arm_points"}),
    "root_ang_vel": ("w_root_angvel", {"std": "root_angvel_std"}),
    "root_xy_vel": ("w_root_xy_vel", {"std": "root_xy_vel_std"}),
    "joint_pos": ("w_joint_pos", {"max_error": "joint_pos_max"}),
    "upper_joint_pos": ("w_upper_joint_pos", {"max_error": "upper_joint_pos_max"}),
    "wrist_joint_pos": ("w_wrist_joint_pos", {"max_error": "wrist_joint_pos_max"}),
    "leg_joint_pos": ("w_leg_joint_pos", {"std": "leg_joint_pos_std"}),
    "leg_joint_vel": ("w_leg_joint_vel", {"std": "leg_joint_vel_std"}),
    "feet_rel_pos": ("w_feet_rel_pos", {"std": "feet_rel_pos_std"}),
    "upper_lin_vel": ("w_upper_linvel", {"std": "upper_linvel_std"}),
    "upper_ang_vel": ("w_upper_angvel", {"std": "upper_angvel_std"}),
    "action_rate": ("w_action_rate", {}),
    "joint_acc": ("w_joint_acc", {}),
    "feet_acc": ("w_feet_acc", {}),
    "joint_limit": ("w_joint_limit", {"soft_factor": "soft_limit_factor"}),
    "joint_vel_limit": ("w_joint_vel_limit", {"soft_ratio": "vel_soft_ratio"}),
    "torque": ("w_torque", {}),
    "torque_limit": ("w_torque_limit", {"soft_ratio": "torque_soft_ratio"}),
    "ankle_target_limit": ("w_ankle_target_limit", {"margin": "ankle_target_margin"}),
    "feet_slide": ("w_feet_slide", {"ground_z": "feet_ground_z", "temp": "feet_ground_temp"}),
    "feet_clearance": ("w_feet_clearance", {"margin": "feet_clear_margin", "min": "feet_clear_min", "max": "feet_clear_max"}),
    "support_lift": ("w_support_lift", {"ref_height": "support_ref_height", "ref_speed": "support_ref_speed",
                                        "transition": "support_transition", "tolerance": "support_lift_tol",
                                        "scale": "support_lift_scale", "double_support_scale": "support_double_lift_scale"}),
    "support_slide": ("w_support_slide", {"ref_height": "support_ref_height", "ref_speed": "support_ref_speed",
                                          "transition": "support_transition", "tolerance": "support_slide_tol",
                                          "scale": "support_slide_scale"}),
    "support_flat": ("w_support_flat", {"ref_height": "support_ref_height", "transition": "support_transition",
                                        "double_support_scale": "support_double_lift_scale",
                                        "tolerance": "support_flat_tol", "scale": "support_flat_scale"}),
    "support_com": ("w_support_com", {"ref_height": "support_ref_height", "transition": "support_transition",
                                      "std": "support_com_std"}),
    "hand_leg_clearance": ("w_hand_leg_clearance", {"margin": "hand_leg_margin"}),
    "hand_leg_approach_vel": ("w_hand_leg_vel", {"margin": "hand_leg_vel_margin"}),
}
DONE_TERMS = {
    "root_height": ("term_height", "term_height_temp", {}),
    "tilt": ("term_tilt", "term_tilt_temp", {"vector": "tilt_vector"}),
    "feet_z": ("term_feet_z", "term_feet_z_temp", {}),
    "root_ori": ("term_ori", "term_ori_temp", {}),
}


@dataclass(frozen=True)
class Tracking:
    reward: RewardCfg = RewardCfg()
    all_bodies: bool = False
    goal_height: bool = False
    actor_no_root: bool = False
    actor_root_xy: bool = False

    @classmethod
    def from_task(cls, task) -> "Tracking":
        return cls(RewardCfg.from_task(task), task.all_bodies, task.goal_height, task.actor_no_root, task.actor_root_xy)

    def to_args(self) -> dict:
        """The entries of a run's args (and so of its checkpoints) that :func:`tracking_from_args` reads."""
        return {"reward_cfg": asdict(self.reward), "all_bodies": self.all_bodies, "goal_height": self.goal_height,
                "actor_no_root": self.actor_no_root, "actor_root_xy": self.actor_root_xy}


DANCE_REWARD = RewardCfg(
    w_root_pos=0.0, w_root_xy=1.0, w_root_z=1.0, w_root_angvel=0.5,
    w_joint_pos=1.0, w_upper_joint_pos=1.0, w_wrist_joint_pos=1.5, w_upper_linvel=1.0, w_upper_angvel=1.0,
    w_action_rate=-0.04, w_joint_acc=-5e-6, w_joint_limit=-10.0, w_joint_vel_limit=-0.1, w_torque=-1e-5, w_torque_limit=-1.0,
    penalty_start=(0.5, 0.5, 0.0), tilt_vector=True, term_feet_z=0.25, term_ori=1.2,
)  # fmt: skip
DANCE_NOSLIP_REWARD = replace(DANCE_REWARD, w_root_xy_vel=0.5, w_feet_slide=-0.5)
TRACKING = {
    "paper": Tracking(),
    "dance": Tracking(DANCE_REWARD, all_bodies=True, goal_height=True),
    "dance_noslip": Tracking(DANCE_NOSLIP_REWARD, all_bodies=True, goal_height=True),
}


def _tuples(x):
    return tuple(_tuples(v) for v in x) if isinstance(x, (list, tuple)) else x


def tracking_from_args(a: dict) -> Tracking:
    """The tracking profile of a run from its args (args.json, or a checkpoint's "args"): its stored RewardCfg, or
    for runs from before supermimic/train_cfg.py the profile named by their --tracking."""
    if "reward_cfg" not in a:
        return TRACKING[a.get("tracking", "paper")]
    known = {f.name for f in fields(RewardCfg)}
    reward = RewardCfg(**{k: _tuples(v) for k, v in a["reward_cfg"].items() if k in known})
    return Tracking(reward, bool(a["all_bodies"]), bool(a["goal_height"]),
                    bool(a.get("actor_no_root", False)), bool(a.get("actor_root_xy", False)))


def build_tracking(t: Tracking | str, device: str, motion_path: str, rank: int = 0, world: int = 1, exclude: str | None = None):
    """Kinematics, reference library and MDP of a tracking profile (or of the old profile of that name)."""
    t = TRACKING[t] if isinstance(t, str) else t
    kin = RobotKinematics(device, tracked=None if t.all_bodies else TRACKED_BODIES)
    motion = MotionLib.from_dir(motion_path, kin, device, rank, world, exclude=exclude, goal_height=t.goal_height,
                                actor_no_root=t.actor_no_root, actor_root_xy=t.actor_root_xy)
    return kin, motion, MDP(kin, motion, torch.tensor(default_joint_pos_list(), device=device), t.reward)


def torque_speed_limit(speed: torch.Tensor, limit: torch.Tensor, qd: torch.Tensor) -> torch.Tensor:
    """Effort limits (..., J) at the joint speeds |qd|: linear between the knots ``speed``, ``limit`` (J, K) in
    rad/s and N*m, ascending in speed, and flat beyond them."""
    x = qd.abs().reshape(-1, qd.shape[-1]).T.contiguous()
    i = torch.searchsorted(speed, x).clamp(1, speed.shape[1] - 1)
    x0, x1 = speed.gather(1, i - 1), speed.gather(1, i)
    y0, y1 = limit.gather(1, i - 1), limit.gather(1, i)
    w = ((x - x0) / (x1 - x0).clamp(min=1e-6)).clamp(0.0, 1.0)
    return (y0 + w * (y1 - y0)).T.reshape(qd.shape)


def _norm(x: torch.Tensor) -> torch.Tensor:
    """Euclidean norm over the last dim with a finite gradient at 0."""
    return torch.sqrt((x * x).sum(-1) + 1e-12)


def flatten_state(S) -> torch.Tensor:
    p, R, v, w, q, qd = S
    return torch.cat((p, mat_to_quat(R), v, w, q, qd), -1)


def unflatten_state(x: torch.Tensor):
    return x[..., 0:3], quat_to_mat(x[..., 3:7]), x[..., 7:10], x[..., 10:13], x[..., 13:42], x[..., 42:71]


def invariant_features(S) -> torch.Tensor:
    """Heading- and position-invariant state features: height, tilt (6D), body-frame velocities, joints."""
    p, R, v, w, q, qd = S
    H = yaw_mat(R)
    Rt = R.transpose(-1, -2)
    return torch.cat(
        (
            p[..., 2:3],
            mat_to_6d(mat_mul(H.transpose(-1, -2), R)),
            mat_vec(Rt, v),
            mat_vec(Rt, w),
            q,
            qd,
        ),
        -1,
    )


INV_DIM = 1 + 6 + 3 + 3 + 29 + 29


class MDP:
    def __init__(self, kin: RobotKinematics, motion: MotionLib, default_q: torch.Tensor, cfg: RewardCfg = RewardCfg()):
        self.kin, self.motion, self.cfg = kin, motion, cfg
        self.default_q = default_q
        mid, half = (kin.q_lo + kin.q_hi) / 2, (kin.q_hi - kin.q_lo) / 2
        self.soft_lo, self.soft_hi = mid - half * cfg.soft_limit_factor, mid + half * cfg.soft_limit_factor
        dev = default_q.device
        self.obs_noise = OBS_NOISE.to(dev)
        self.obs_scale = OBS_SCALE.to(dev)
        self.effort, self.vel_limit, self.kp, self.kd = (
            torch.tensor([drive_params(n)[i] for n in JOINT_NAMES], device=dev) for i in range(4))  # fmt: skip
        self.alpha = torch.tensor([action_scale(n) for n in JOINT_NAMES], device=dev)

        def select(patterns, names, need: bool, what: str) -> torch.Tensor:
            ids = [i for i, n in enumerate(names) if any(re.fullmatch(p, n) for p in patterns)]
            if need and not ids:
                raise ValueError(f"no {what} match {patterns}")
            return torch.tensor(ids, dtype=torch.long, device=dev)

        self.upper_bodies = select(UPPER_BODY_LINKS, kin.tracked_names, bool(cfg.w_upper_linvel or cfg.w_upper_angvel), "tracked bodies")
        self.feet = select((r".*ankle_roll.*link",), kin.tracked_names,
                           bool(cfg.term_feet_z or cfg.w_feet_slide or cfg.w_feet_clearance or cfg.w_feet_rel_pos), "tracked bodies")
        need_hl = bool(cfg.w_hand_leg_clearance or cfg.w_hand_leg_vel)
        self.hand_links = select((r".*wrist_roll.*link",), kin.tracked_names, need_hl, "hand links")
        self.leg_seg_a = select((r".*hip_roll.*link", r".*knee.*link"), kin.tracked_names, need_hl, "leg seg start")
        self.leg_seg_b = select((r".*knee.*link", r".*ankle_roll.*link"), kin.tracked_names, need_hl, "leg seg end")
        boxes = [kin.mesh_box.get(kin.tracked_names[i]) for i in self.feet.tolist()]
        self.foot_pts = self.feet_gap_ref = None
        if len(boxes) == 2 and all(b is not None for b in boxes):
            lo, hi = torch.stack(boxes).unbind(1)
            self.foot_ctr, self.foot_half = (lo + hi) / 2, (hi - lo) / 2
            u = torch.cartesian_prod(torch.linspace(0, 1, 5), torch.linspace(0, 1, 3), torch.linspace(0, 1, 3)).to(dev)
            self.foot_pts = lo.unsqueeze(1) + u * (hi - lo).unsqueeze(1)
            with torch.no_grad():
                gaps = []
                for s in range(0, motion.num_frames, 65536):
                    ref_p, ref_R, _, _ = motion.ref_bodies(torch.arange(s, min(s + 65536, motion.num_frames), device=dev))
                    gaps.append(self.feet_gap(ref_p[:, self.feet], ref_R[:, self.feet]))
                self.feet_gap_ref = torch.cat(gaps)
        elif cfg.w_feet_clearance:
            raise ValueError(f"w_feet_clearance needs two tracked ankle-roll links with meshes, got {len(boxes)} feet")
        if not 0.0 <= cfg.feet_clear_min <= cfg.feet_clear_max:
            raise ValueError("RewardCfg needs 0 <= feet_clear_min <= feet_clear_max")
        self.upper_joints = select(UPPER_BODY_JOINTS, JOINT_NAMES, bool(cfg.w_upper_joint_pos), "joints")
        self.wrist_joints = select((r".*wrist.*joint",), JOINT_NAMES, bool(cfg.w_wrist_joint_pos), "joints")
        self.arm_joints = select(ARM_JOINTS, JOINT_NAMES, bool(cfg.w_arm_joint_pos), "arm joints")
        self.arm_point_ids = torch.empty(0, dtype=torch.long, device=dev)
        self.arm_point_offsets = torch.empty(0, 3, device=dev)
        if cfg.w_arm_point_pos:
            if not cfg.arm_points:
                raise ValueError("arm_point_pos needs nonempty points=(link, local XYZ offset)")
            ids, offsets = [], []
            for name, xyz in cfg.arm_points:
                if name not in kin.tracked_names:
                    raise ValueError(f"arm point link {name!r} is not tracked; enable all_bodies or choose a tracked link")
                if len(xyz) != 3:
                    raise ValueError("arm point offsets must have three coordinates")
                ids.append(kin.tracked_names.index(name))
                offsets.append(xyz)
            self.arm_point_ids = torch.tensor(ids, dtype=torch.long, device=dev)
            self.arm_point_offsets = torch.tensor(offsets, dtype=default_q.dtype, device=dev)
            if not torch.isfinite(self.arm_point_offsets).all():
                raise ValueError("arm point offsets must be finite")
        self.leg_joints = select((r".*(?:hip|knee|ankle).*joint",), JOINT_NAMES,
                                 bool(cfg.w_leg_joint_pos or cfg.w_leg_joint_vel), "leg joints")
        self.ankle_joints = select((r".*ankle_(?:pitch|roll).*joint",), JOINT_NAMES,
                                  bool(cfg.w_feet_acc), "ankle pitch/roll joints")
        for name in ("leg_joint_pos", "leg_joint_vel", "root_z_vel", "arm_joint_pos", "arm_point_pos"):
            if getattr(cfg, f"w_{name}") and not 0 < getattr(cfg, f"{name}_std") < float("inf"):
                raise ValueError(f"{name}_std must be positive")
        self.support = None
        if cfg.w_support_lift or cfg.w_support_slide or cfg.w_support_flat or cfg.w_support_com:
            raise NotImplementedError("support_* rewards are not included in this minimal release")
        self.torque_limit_joints = torch.tensor([i for i, n in enumerate(JOINT_NAMES) if "ankle" not in n], device=dev)
        self.ankle_pitch_joints = torch.tensor([i for i, n in enumerate(JOINT_NAMES) if "ankle_pitch" in n], device=dev)
        if cfg.w_ankle_target_limit and not cfg.ankle_target_margin > 0:
            raise ValueError("ankle_target_limit needs a positive margin")
        self.tn_speed = self.tn_limit = None
        self.tn_progress = torch.ones((), device=dev)
        self.height_term_thresholds = torch.tensor([cfg.term_height, cfg.term_feet_z], device=dev)
        if cfg.positive_weight <= 0:
            raise ValueError("RewardCfg needs tracking terms with a positive total weight")
        self.r_scale = MAX_STEP_REWARD / (cfg.positive_weight * CONTROL_DT)
        self.pen_scale = torch.ones(3, device=dev)
        self.pen_start = torch.tensor(cfg.penalty_start, device=dev)

    def set_torque_speed(self, speeds, limits):
        """Torque-speed knots (J, K) of TrackingSim's torque_speed option: the torque-limit penalty then starts at
        torque_soft_ratio times the effort limit at the joint's speed instead of the constant one."""
        dev = self.default_q.device
        self.tn_speed, self.tn_limit = torch.tensor(speeds, device=dev), torch.tensor(limits, device=dev)

    def set_torque_speed_progress(self, progress: float):
        self.tn_progress.fill_(min(max(progress, 0.0), 1.0))

    def set_height_termination_progress(self, curriculum, iteration: int):
        """In-place thresholds shared by hard termination and imagined soft termination."""
        final = (self.cfg.term_height, self.cfg.term_feet_z)
        initial = (curriculum.root_height, curriculum.feet_z)
        progress = curriculum.progress(iteration)
        for i, (loose, strict) in enumerate(zip(initial, final)):
            if curriculum.on and strict and loose < strict:
                raise ValueError("initial height threshold must be >= final termination threshold")
            self.height_term_thresholds[i] = strict if not strict else loose + (strict - loose) * progress

    def set_penalty_progress(self, x: float):
        """Action-rate (with joint/ankle acceleration), torque and torque-limit weights go from ``cfg.penalty_start``
        (x = 0) to full (x = 1)."""
        start = self.pen_start
        self.pen_scale.copy_(start + (1 - start) * min(max(x, 0.0), 1.0))

    @property
    def critic_extra(self) -> int:
        """Critic input entries of :meth:`critic_features` before xi."""
        return NUM_J + 3 * len(self.kin.tracked_idx) + 3 + 6

    def executed_action(self, a, xi=None):
        """Normalized target after joint-position limiting (before actuator delay)."""
        offset = xi[..., 1:30] if xi is not None else 0.0
        return clipped_action(a.clamp(-ACTION_CLIP, ACTION_CLIP), self.default_q, self.alpha, self.kin.q_lo, self.kin.q_hi, offset)

    def obs(self, S, a_prev, xi, f) -> torch.Tensor:
        """Noise-free proprioceptive observation (+ reference-relative root orientation)."""
        p, R, v, w, q, qd = S
        Rt = R.transpose(-1, -2)
        dq0 = xi[..., 1:30]
        g_b = -R[..., 2, :]
        rel = mat_to_6d(mat_mul(Rt, self.motion.ref_root_R(f)))
        return torch.cat((q - self.default_q - dq0, qd, mat_vec(Rt, w), g_b, a_prev, rel), -1)

    def add_noise(self, o: torch.Tensor) -> torch.Tensor:
        return o + (2 * torch.rand_like(o) - 1) * self.obs_noise

    def feet_gap(self, bp, bR):
        """Signed distance [m] between the two feet's mesh boxes from their (..., 2, 3) positions and (..., 2, 3, 3)
        rotations: the least signed distance of either box's sample points to the other box. Exact while a corner
        is the closest point (feet side by side), the deepest sample point's penetration when they overlap."""
        w = bp.unsqueeze(-2) + mat_vec(bR.unsqueeze(-3), self.foot_pts)
        gaps = []
        for i, j in ((0, 1), (1, 0)):
            x = mat_vec(bR[..., j, None, :, :].transpose(-1, -2), w[..., i, :, :] - bp[..., j, None, :]) - self.foot_ctr[j]
            e = x.abs() - self.foot_half[j]
            gaps.append(_norm(e.clamp(min=0.0)) + e.max(-1).values.clamp(max=0.0))
        return torch.cat(gaps, -1).min(-1).values

    def _bodies(self, S, f):
        """Robot tracked bodies (pos, rot, lin vel, ang vel) and the reference positions / rotations
        re-anchored to the robot's root (xy + yaw, or 3D when anchor_root_z), as in BeyondMimic."""
        m = self.motion
        p, R, v, w, q, qd = S
        robot = self.kin.forward(p, R, v, w, q, qd)
        rp, rR = m.ref_root_p(f), m.ref_root_R(f)
        rb_p, rb_R, rb_v, rb_w = m.ref_bodies(f)
        dR = yaw_mat(mat_mul(R, rR.transpose(-1, -2)))
        anchor = p if self.cfg.anchor_root_z else torch.cat((p[..., :2], rp[..., 2:3]), -1)
        ref_bp = anchor.unsqueeze(-2) + mat_vec(dR.unsqueeze(-3), rb_p - rp.unsqueeze(-2))
        ref_bR = mat_mul(dR.unsqueeze(-3), rb_R)
        return robot, (ref_bp, ref_bR, rb_p, rb_v, rb_w)

    def reward(self, S, f, a, a_prev, terms: bool = False, bodies=None, qd_prev=None):
        """Per-step reward (already multiplied by dt) comparing S with reference frame f; ``qd_prev``: the joint
        velocities one control step before S (needed by ``w_joint_acc`` and ``w_feet_acc``)."""
        c, m = self.cfg, self.motion
        p, R, v, w, q, qd = S
        (bp, bR, bv, bw), (ref_bp, ref_bR, _, rb_v, rb_w) = bodies if bodies is not None else self._bodies(S, f)
        rp, rR = m.ref_root_p(f), m.ref_root_R(f)
        d_pos = ((ref_bp - bp) ** 2).sum(-1)
        d_lv = ((rb_v - bv) ** 2).sum(-1)
        d_av = ((rb_w - bw) ** 2).sum(-1)
        e_pos = d_pos.mean(-1)
        e_ori = rot_angle_sq(ref_bR, bR).mean(-1)
        e_lv, e_av = d_lv.mean(-1), d_av.mean(-1)
        e_rp = ((rp - p) ** 2).sum(-1)
        e_ro = rot_angle_sq(rR, R)
        body = ((c.w_body_pos, e_pos, c.body_pos_std), (c.w_body_ori, e_ori, c.body_ori_std),
                (c.w_body_linvel, e_lv, c.body_linvel_std), (c.w_body_angvel, e_av, c.body_angvel_std))  # fmt: skip
        if len({wt for wt, _, _ in body}) == 1:
            k = [torch.exp(-e / std**2) for _, e, std in body]
            r_track = c.w_body_pos * (k[0] + k[1] + k[2] + k[3])
        else:
            r_track = sum(wt * torch.exp(-e / std**2) for wt, e, std in body if wt)
        for wt, e, std in ((c.w_root_pos, e_rp, c.root_pos_std), (c.w_root_ori, e_ro, c.root_ori_std)):
            if wt:
                r_track = r_track + wt * torch.exp(-e / std**2)
        if c.w_root_xy:
            r_track = r_track + c.w_root_xy * torch.exp(-((rp[..., :2] - p[..., :2]) ** 2).sum(-1) / c.root_xy_std**2)
        if c.w_root_z:
            r_track = r_track + c.w_root_z * torch.exp(-(rp[..., 2] - p[..., 2]).abs() / c.root_z_std)
        if c.w_root_z_vel:
            r_track = r_track + c.w_root_z_vel * torch.exp(-((m.ref_root_v(f)[..., 2] - v[..., 2]) / c.root_z_vel_std).square())
        if c.w_root_angvel:
            r_track = r_track + c.w_root_angvel * torch.exp(-_norm(m.ref_root_w(f) - w) / c.root_angvel_std)
        if c.w_root_xy_vel:
            r_track = r_track + c.w_root_xy_vel * torch.exp(-((m.ref_root_v(f)[..., :2] - v[..., :2]) ** 2).sum(-1) / c.root_xy_vel_std**2)
        dq = m.ref_q(f) - q
        if c.w_arm_joint_pos:
            r_track = r_track + c.w_arm_joint_pos * torch.exp(
                -(dq[..., self.arm_joints] / c.arm_joint_pos_std).square()).mean(-1)
        arm_point_d2 = None
        if c.w_arm_point_pos:
            ids, offsets = self.arm_point_ids, self.arm_point_offsets
            points = bp[..., ids, :] + mat_vec(bR[..., ids, :, :], offsets)
            ref_points = ref_bp[..., ids, :] + mat_vec(ref_bR[..., ids, :, :], offsets)
            arm_point_d2 = (ref_points - points).square().sum(-1)
            r_track = r_track + c.w_arm_point_pos * torch.exp(-arm_point_d2 / c.arm_point_pos_std**2).mean(-1)
        if c.w_leg_joint_pos:
            r_track = r_track + c.w_leg_joint_pos * torch.exp(
                -(dq[..., self.leg_joints] / c.leg_joint_pos_std).square()).mean(-1)
        if c.w_leg_joint_vel:
            r_track = r_track + c.w_leg_joint_vel * torch.exp(
                -((m.ref_qd(f) - qd)[..., self.leg_joints] / c.leg_joint_vel_std).square()).mean(-1)
        for wt, ids, mx in ((c.w_joint_pos, None, c.joint_pos_max), (c.w_upper_joint_pos, self.upper_joints, c.upper_joint_pos_max),
                            (c.w_wrist_joint_pos, self.wrist_joints, c.wrist_joint_pos_max)):  # fmt: skip
            if wt:
                r_track = r_track + wt * (1 - torch.clamp(_norm(dq if ids is None else dq[..., ids]) / mx, max=1.0))
        if c.w_feet_rel_pos:
            d = bp[..., self.feet[0], :2] - bp[..., self.feet[1], :2]
            d_ref = ref_bp[..., self.feet[0], :2] - ref_bp[..., self.feet[1], :2]
            r_track = r_track + c.w_feet_rel_pos * torch.exp(-((d_ref - d) ** 2).sum(-1) / c.feet_rel_pos_std**2)
        if c.w_upper_linvel:
            r_track = r_track + c.w_upper_linvel * torch.exp(-d_lv[..., self.upper_bodies].mean(-1) / c.upper_linvel_std**2)
        if c.w_upper_angvel:
            r_track = r_track + c.w_upper_angvel * torch.exp(-d_av[..., self.upper_bodies].mean(-1) / c.upper_angvel_std**2)
        r_rate = ((a - a_prev) ** 2).sum(-1)
        r_lim = (torch.relu(q - self.soft_hi) + torch.relu(self.soft_lo - q)).sum(-1)
        pen_smooth = c.w_action_rate * r_rate
        r_acc = r_feet_acc = None
        if (c.w_joint_acc or c.w_feet_acc) and qd_prev is not None:
            acc_sq = ((qd - qd_prev) / CONTROL_DT).square()
            r_acc = acc_sq.sum(-1)
            pen_smooth = pen_smooth + c.w_joint_acc * r_acc
            if c.w_feet_acc:
                r_feet_acc = acc_sq[..., self.ankle_joints].sum(-1)
                pen_smooth = pen_smooth + c.w_feet_acc * r_feet_acc
        pen_smooth = pen_smooth * self.pen_scale[0]
        pen = pen_smooth + c.w_joint_limit * r_lim
        if c.w_joint_vel_limit:
            pen = pen + c.w_joint_vel_limit * (qd.abs() - c.vel_soft_ratio * self.vel_limit).clamp(0.0, 1.0).sum(-1)
        if c.w_feet_slide:
            down = torch.sigmoid((c.feet_ground_z - bp[..., self.feet, 2]) / c.feet_ground_temp)
            pen = pen + c.w_feet_slide * (_norm(bv[..., self.feet, :2]) * down).sum(-1)
        gap = None
        if self.foot_pts is not None and (c.w_feet_clearance or terms):
            gap = self.feet_gap(bp[..., self.feet, :], bR[..., self.feet, :, :])
        if c.w_feet_clearance:
            thr = (self.feet_gap_ref[f] - c.feet_clear_margin).clamp(c.feet_clear_min, c.feet_clear_max)
            pen = pen + c.w_feet_clearance * torch.relu(thr - gap)
        support = balance = None
        if c.w_support_lift or c.w_support_slide:
            support = self.support(bp, bR, bv, bw, f)
            pen = pen + (c.w_support_lift * support[0] + c.w_support_slide * support[1]) * self.pen_scale[0]
        if c.w_support_flat or c.w_support_com:
            balance = self.support.balance(bp, bR, f)
            pen = pen + c.w_support_flat * balance[0] * self.pen_scale[0]
            r_track = r_track + c.w_support_com * balance[1]
        if c.w_torque or c.w_torque_limit:
            tau = self.kp * (self.default_q + self.alpha * a - q) - self.kd * qd
            if c.w_torque:
                pen = pen + c.w_torque * self.pen_scale[1] * (torch.minimum(tau.abs(), self.effort) ** 2).sum(-1)
            if c.w_torque_limit:
                j = self.torque_limit_joints
                lim = c.torque_soft_ratio * self.effort[j]
                thr = lim if self.tn_speed is None else lim + self.tn_progress * (c.torque_soft_ratio * torque_speed_limit(self.tn_speed, self.tn_limit, qd)[..., j] - lim)
                excess = (tau[..., j].abs() - thr).clamp(min=0.0) / lim
                pen = pen + c.w_torque_limit * self.pen_scale[2] * (excess**2).sum(-1)
        if c.w_ankle_target_limit:
            j = self.ankle_pitch_joints
            tgt = self.default_q[j] + self.alpha[j] * a[..., j]
            excess = torch.relu(tgt - (self.kin.q_hi[j] - c.ankle_target_margin)) / c.ankle_target_margin
            pen = pen + c.w_ankle_target_limit * self.pen_scale[0] * (excess**2).sum(-1)
        if c.w_hand_leg_clearance or c.w_hand_leg_vel:
            p_wr = bp[..., self.hand_links, :]
            p_tcp = p_wr - 0.095 * bR[..., self.hand_links, :, 2]
            p_hand = torch.cat((p_wr, p_tcp), -2)
            seg_a = bp[..., self.leg_seg_a, :]
            seg_b = bp[..., self.leg_seg_b, :]
            ab = seg_b - seg_a
            ab_sq = (ab * ab).sum(-1).clamp_min(1e-8)
            ap = p_hand.unsqueeze(-2) - seg_a.unsqueeze(-3)
            t = ((ap * ab.unsqueeze(-3)).sum(-1) / ab_sq.unsqueeze(-2)).clamp(0.0, 1.0)
            closest = seg_a.unsqueeze(-3) + t.unsqueeze(-1) * ab.unsqueeze(-3)
            diff = p_hand.unsqueeze(-2) - closest
            dist = _norm(diff)
            if c.w_hand_leg_clearance:
                pen = pen + c.w_hand_leg_clearance * torch.relu(c.hand_leg_margin - dist).sum((-1, -2))
            if c.w_hand_leg_vel:
                v_wr = bv[..., self.hand_links, :]
                v_tcp = v_wr + torch.linalg.cross(bw[..., self.hand_links, :], -0.095 * bR[..., self.hand_links, :, 2], dim=-1)
                v_hand = torch.cat((v_wr, v_tcp), -2)
                v_leg = (1.0 - t.unsqueeze(-1)) * bv[..., self.leg_seg_a, :].unsqueeze(-3) + t.unsqueeze(-1) * bv[..., self.leg_seg_b, :].unsqueeze(-3)
                n_dir = diff / dist.unsqueeze(-1).clamp_min(1e-6)
                v_close = torch.relu(-((v_hand.unsqueeze(-2) - v_leg) * n_dir).sum(-1))
                prox = torch.relu(c.hand_leg_vel_margin - dist) / max(c.hand_leg_vel_margin, 1e-6)
                pen = pen + c.w_hand_leg_vel * (prox * v_close.square()).sum((-1, -2))
        r = (r_track + pen) * (self.r_scale * CONTROL_DT)
        if terms:
            feet = {} if gap is None else {"feet_gap": gap}
            return r, feet | {
                "feet_close": (gap < FEET_CLOSE).float() if gap is not None else torch.zeros_like(r_rate),
                "track": r_track * (self.r_scale * CONTROL_DT),
                "pen_smooth": pen_smooth * (self.r_scale * CONTROL_DT),
                "e_body_pos": e_pos,
                "e_body_ori": e_ori,
                "e_root_pos": e_rp,
                "action_rate": r_rate,
                "joint_acc": r_acc if r_acc is not None else torch.zeros_like(r_rate),
                "feet_acc": r_feet_acc if r_feet_acc is not None else torch.zeros_like(r_rate),
                "support_lift_excess": support[2] if support is not None else torch.zeros_like(r_rate),
                "support_slide_excess": support[3] if support is not None else torch.zeros_like(r_rate),
                "support_tilt": balance[2] if balance is not None else torch.zeros_like(r_rate),
                "support_com_err": balance[3] if balance is not None else torch.zeros_like(r_rate),
                "joint_limit": r_lim,
                "err_anchor_pos": e_rp.sqrt(),
                "err_body_pos": d_pos.sqrt().mean(-1),
                "err_joint_pos": _norm(dq),
                "err_root_z": (rp[..., 2] - p[..., 2]).abs(),
                "err_root_z_vel": (m.ref_root_v(f)[..., 2] - v[..., 2]).abs(),
                "err_arm_joint_pos": dq[..., self.arm_joints].abs().mean(-1) if self.arm_joints.numel() else torch.zeros_like(r_rate),
                "err_arm_point_pos": arm_point_d2.clamp(min=0).sqrt().mean(-1) if arm_point_d2 is not None else torch.zeros_like(r_rate),
            }
        return r

    def _termination_errors(self, S, f, bp=None):
        """(error, threshold, soft temperature) of every termination condition."""
        c, m = self.cfg, self.motion
        p, R = S[0], S[1]
        rp, rR = m.ref_root_p(f), m.ref_root_R(f)
        errs = []
        if c.term_height or c.term_feet_z:
            if c.relative_height_term:
                if bp is None:
                    bp = self.kin.forward(*S)[0]
                ref_feet_z = m.ref_bodies(f)[0][..., self.feet, 2]
                feet_z = bp[..., self.feet, 2]
                if c.term_height:
                    h_ref = rp[..., 2] - ref_feet_z.min(-1).values
                    h_rob = p[..., 2] - feet_z.min(-1).values
                    errs.append(((h_ref - h_rob).abs(), self.height_term_thresholds[0], c.term_height_temp))
                if c.term_feet_z:
                    e_feet = ((ref_feet_z - rp[..., 2:3]) - (feet_z - p[..., 2:3])).abs().max(-1).values
                    errs.append((e_feet, self.height_term_thresholds[1], c.term_feet_z_temp))
            else:
                if c.term_height:
                    errs.append(((rp[..., 2] - p[..., 2]).abs(), self.height_term_thresholds[0], c.term_height_temp))
                if c.term_feet_z:
                    if bp is None:
                        bp = self.kin.forward(*S)[0]
                    e_feet = (m.ref_bodies(f)[0][..., self.feet, 2] - bp[..., self.feet, 2]).abs().amax(-1)
                    errs.append((e_feet, self.height_term_thresholds[1], c.term_feet_z_temp))
        if c.term_tilt:
            e_tilt = _norm(rR[..., 2, :] - R[..., 2, :]) if c.tilt_vector else (rR[..., 2, 2] - R[..., 2, 2]).abs()
            errs.append((e_tilt, c.term_tilt, c.term_tilt_temp))
        if c.term_ori:
            errs.append((rot_angle(rR, R), c.term_ori, c.term_ori_temp))
        return errs

    def termination(self, S, f, bp=None) -> torch.Tensor:
        errs = self._termination_errors(S, f, bp)
        if not errs:
            return torch.zeros_like(S[0][..., 0], dtype=torch.bool)
        out = errs[0][0] > errs[0][1]
        for e, thr, _ in errs[1:]:
            out = out | (e > thr)
        return out

    def soft_termination(self, S, f, bp=None) -> torch.Tensor:
        """Differentiable termination probability for imagined rollouts."""
        errs = self._termination_errors(S, f, bp)
        if not errs:
            return torch.zeros_like(S[0][..., 0])
        alive = 1.0
        for e, thr, temp in errs:
            alive = alive * (1 - torch.sigmoid((e - thr) / temp))
        return 1 - alive

    def reward_and_soft_termination(self, S, f, a, a_prev, qd_prev=None):
        bodies = self._bodies(S, f)
        return self.reward(S, f, a, a_prev, bodies=bodies, qd_prev=qd_prev), self.soft_termination(S, f, bp=bodies[0][0])

    def reward_and_termination(self, S, f, a, a_prev, qd_prev=None):
        """``reward(..., terms=True)`` and ``termination`` of simulated states, sharing the forward kinematics."""
        bodies = self._bodies(S, f)
        r, terms = self.reward(S, f, a, a_prev, terms=True, bodies=bodies, qd_prev=qd_prev)
        return r, terms, self.termination(S, f, bp=bodies[0][0])

    def critic_features(self, S, f, xi) -> torch.Tensor:
        """Critic input: invariant state, goal, sim context, and robot-vs-reference errors."""
        m = self.motion
        p, R, v, w, q, qd = S
        H = yaw_mat(R)
        Ht = H.transpose(-1, -2)
        rp, rR = m.ref_root_p(f), m.ref_root_R(f)
        (bp, _, _, _), (ref_bp, _, _, _, _) = self._bodies(S, f)
        e_body = mat_vec(Ht.unsqueeze(-3), ref_bp - bp).flatten(-2)
        e_root = mat_vec(Ht, rp - p)
        rel = mat_to_6d(mat_mul(R.transpose(-1, -2), rR))
        return torch.cat((invariant_features(S), m.ref_q(f) - q, e_body, e_root, rel, xi), -1)


_XI_OFFSET_SCALE: torch.Tensor | float = 0.01


def set_xi_offset_scale(half: torch.Tensor):
    """Per-joint half-widths [rad] of the encoder zero offsets that scale xi[1:30] in :func:`normalize_xi`."""
    global _XI_OFFSET_SCALE
    _XI_OFFSET_SCALE = torch.where(half > 0, half, torch.full_like(half, 0.01))


def normalize_xi(xi: torch.Tensor) -> torch.Tensor:
    """Base context to unit scale; entries past XI_DIM (supermimic/dr.py) are stored normalized."""
    base = torch.cat(((xi[..., :1] - 0.75) / 0.45, xi[..., 1:30] / _XI_OFFSET_SCALE, xi[..., 30:33] / 0.05), -1)
    return torch.cat((base, xi[..., XI_DIM:]), -1) if xi.shape[-1] > XI_DIM else base
