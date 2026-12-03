"""Training tasks in one file: every reward term, termination, domain randomization term and curriculum, and the
run settings (motion, robot, iterations, checkpoints, log directory name).

``train.py --task NAME`` trains ``TASKS[NAME]``; without --task it trains ``TASK``, and a resumed run its checkpoint's
task as defined here now. Each registered task has a complete, independent TaskCfg block below.
Search for ``# task: NAME`` to edit its rewards and other settings in one place. To add a task, copy a complete
block, rename its variable and run.experiment_name, then add its name to TASKS. Editing one task does not affect others.
A reward term is off with ``on=False`` or weight 0, a termination, randomization term or curriculum with ``on=False``.
train.py's command-line options still override single settings (--motion_dir, --iterations, --dr, --feet_clearance, ...).

A run logs to ``logs/<experiment_name>/<YYYY-MM-DD_HH-MM-SS>_<motion path, '/' -> '__'>[_<run_name>]/``, also when it
resumes another one, and writes the task it trains (after the command-line overrides) to ``params/task.json`` there.
Its checkpoints store the resulting reward, termination and randomization settings, which sim2sim_mujoco.py and
export_onnx.py use, whatever this file says later.

Plain Python only: train.py reads the robot from here before it imports the robot-specific modules.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class RewTerm:
    """``weight`` times the term, with the ``params`` listed at the term in :class:`RewardsCfg` (missing ones keep
    the values given there). Positive terms make up the tracking reward, negative ones are penalties; every task's
    reward is rescaled so that perfect tracking earns the same per step."""

    weight: float
    params: dict = field(default_factory=dict)
    on: bool = True


@dataclass(frozen=True)
class DoneTerm:
    """The episode ends when the term's error exceeds ``threshold``; imagined rollouts end softly, with probability
    sigmoid((error - threshold) / temp)."""

    threshold: float
    temp: float
    params: dict = field(default_factory=dict)
    on: bool = True


@dataclass(frozen=True)
class DRTerm:
    """A domain randomization term; ``params`` replace its ranges (the supermimic/dr.py DRCfg fields named at the
    term in :class:`DomainRandCfg`), which otherwise follow the joint dynamics preset of the run."""

    on: bool = False
    params: dict = field(default_factory=dict)


@dataclass(frozen=True)
class RewardsCfg:
    """Every reward term, with the paper's weights. exp(-e^2 / std^2) unless noted; the body terms average over the
    tracked bodies, whose reference is re-anchored to the robot's root xy and yaw as in BeyondMimic."""

    body_pos: RewTerm = RewTerm(1.0, {"std": 0.3})
    body_ori: RewTerm = RewTerm(1.0, {"std": 0.4})
    body_lin_vel: RewTerm = RewTerm(1.0, {"std": 1.0})
    body_ang_vel: RewTerm = RewTerm(1.0, {"std": 3.14})
    root_pos: RewTerm = RewTerm(0.5, {"std": 0.3})
    root_ori: RewTerm = RewTerm(0.5, {"std": 0.4})
    root_xy: RewTerm = RewTerm(0.0, {"std": 0.3})
    root_z: RewTerm = RewTerm(0.0, {"std": 0.1})
    root_z_vel: RewTerm = RewTerm(0.0, {"std": 0.8})
    arm_joint_pos: RewTerm = RewTerm(0.0, {"std": 0.35})
    arm_point_pos: RewTerm = RewTerm(0.0, {"std": 0.15})
    root_ang_vel: RewTerm = RewTerm(0.0, {"std": 2.5})
    root_xy_vel: RewTerm = RewTerm(0.0, {"std": 0.3})
    joint_pos: RewTerm = RewTerm(0.0, {"max_error": 2.0})
    upper_joint_pos: RewTerm = RewTerm(0.0, {"max_error": 2.0})
    wrist_joint_pos: RewTerm = RewTerm(0.0, {"max_error": 0.3})
    leg_joint_pos: RewTerm = RewTerm(0.0, {"std": 0.2})
    leg_joint_vel: RewTerm = RewTerm(0.0, {"std": 1.5})
    feet_rel_pos: RewTerm = RewTerm(0.0, {"std": 0.05})
    upper_lin_vel: RewTerm = RewTerm(0.0, {"std": 1.0})
    upper_ang_vel: RewTerm = RewTerm(0.0, {"std": 3.14})
    action_rate: RewTerm = RewTerm(-0.1)
    joint_acc: RewTerm = RewTerm(0.0)
    feet_acc: RewTerm = RewTerm(0.0)
    joint_limit: RewTerm = RewTerm(-2.0, {"soft_factor": 0.9})
    joint_vel_limit: RewTerm = RewTerm(0.0, {"soft_ratio": 0.95})
    torque: RewTerm = RewTerm(0.0)
    torque_limit: RewTerm = RewTerm(0.0, {"soft_ratio": 0.7})
    ankle_target_limit: RewTerm = RewTerm(0.0, {"margin": 0.05})
    feet_slide: RewTerm = RewTerm(0.0, {"ground_z": 0.08, "temp": 0.005})
    feet_clearance: RewTerm = RewTerm(0.0, {"margin": 0.02, "min": 0.02, "max": 0.05})
    support_lift: RewTerm = RewTerm(0.0, {"ref_height": 0.02, "ref_speed": 0.25, "transition": 0.1,
                                          "tolerance": 0.015, "scale": 0.05, "double_support_scale": 0.25})
    support_slide: RewTerm = RewTerm(0.0, {"ref_height": 0.02, "ref_speed": 0.25, "transition": 0.1,
                                           "tolerance": 0.05, "scale": 0.5})
    support_flat: RewTerm = RewTerm(0.0, {"ref_height": 0.02, "transition": 0.1, "double_support_scale": 0.25,
                                          "tolerance": 0.05, "scale": 0.1})
    support_com: RewTerm = RewTerm(0.0, {"ref_height": 0.02, "transition": 0.1, "std": 0.03})
    hand_leg_clearance: RewTerm = RewTerm(0.0, {"margin": 0.20})
    hand_leg_approach_vel: RewTerm = RewTerm(0.0, {"margin": 0.25})


@dataclass(frozen=True)
class TerminationsCfg:
    root_height: DoneTerm = DoneTerm(0.25, 0.02)
    tilt: DoneTerm = DoneTerm(0.8, 0.04, {"vector": False})
    feet_z: DoneTerm = DoneTerm(0.25, 0.02, on=False)
    root_ori: DoneTerm = DoneTerm(1.2, 0.05, on=False)


@dataclass(frozen=True)
class TruncationsCfg:
    """Training collection only; reset on sustained XY drift without marking a failure.

    Disabled during full-motion evaluation. Does not alter imagined physical survival/critic bootstrap.
    """

    root_xy: bool = False
    root_xy_threshold: float = 0.4
    root_xy_min_steps: int = 25


@dataclass(frozen=True)
class DomainRandCfg:
    """Randomization for deployment (Tiangong3 only), on top of the paper's, which is always on: ground friction per
    environment (Tiangong3 0.6-1.6), joint offsets +-0.01 rad, a COM offset of the pelvis and
    observation noise. Every term is also written into the simulator context xi that the world model and the critic
    see. Ranges: supermimic/dr.py; the wide_dr joint dynamics widen pd, armature and joint_friction."""

    pd: DRTerm = DRTerm()
    push: DRTerm = DRTerm()
    mass: DRTerm = DRTerm()
    armature: DRTerm = DRTerm()
    joint_friction: DRTerm = DRTerm()
    delay: DRTerm = DRTerm()
    contact: DRTerm = DRTerm()
    ankle_offset: float = 0.01
    ankle_pitch_offset: float | None = None
    ankle_roll_offset: float | None = None
    ground_friction: tuple[float, float] | None = None
    const_force: float = 0.0
    joint_offset: float = 0.01
    com_x: tuple[float, float] = (-0.025, 0.035)


@dataclass(frozen=True)
class PenaltyCurriculum:
    """The action-rate (with joint-acceleration), torque and torque-limit weights start at ``start`` times their
    weight, hold that for ``hold`` iterations, then reach their full weight over ``ramp``."""

    on: bool = False
    start: tuple[float, float, float] = (0.5, 0.5, 0.0)
    hold: int = 4000
    ramp: int = 4000


@dataclass(frozen=True)
class DRCurriculum:
    """Explicit start/end iterations; late_* controls push/delay. Off: full DR immediately."""

    on: bool = False
    start: int = 6000
    end: int = 14000
    late_start: int = 12000
    late_end: int = 20000

    def __post_init__(self):
        if not (0 <= self.start <= self.end and self.start <= self.late_start <= self.late_end):
            raise ValueError("DR curriculum needs 0 <= start <= end and start <= late_start <= late_end")


@dataclass(frozen=True)
class HeightTerminationCurriculum:
    """Tighten root/feet Z error thresholds to terminations.*.threshold.

    Initial thresholds are metres; disabled termination terms remain disabled.
    Off: use the final task thresholds immediately (also the evaluation default).
    """

    on: bool = False
    start: int = 150000
    end: int = 200000
    root_height: float = 0.4
    feet_z: float = 0.4

    def __post_init__(self):
        if self.start < 0 or self.end <= self.start:
            raise ValueError("height termination curriculum needs 0 <= start < end")
        if not (0 < self.root_height < float("inf") and 0 < self.feet_z < float("inf")):
            raise ValueError("initial height termination thresholds must be finite and positive")

    def progress(self, iteration: int) -> float:
        return min(max((iteration - self.start) / (self.end - self.start), 0.0), 1.0) if self.on else 1.0


@dataclass(frozen=True)
class CurriculumCfg:
    penalty: PenaltyCurriculum = PenaltyCurriculum()
    domain_rand: DRCurriculum = DRCurriculum()
    height_termination: HeightTerminationCurriculum = HeightTerminationCurriculum()


@dataclass(frozen=True)
class RunCfg:
    """Run settings, like rsl_rl's agent cfg."""

    experiment_name: str
    run_name: str = ""
    motion: str = "data/motions"
    robot: str = "tiangong3"
    dynamics: str = "identified"
    datasheet_armature: bool = False
    ankle_effort: tuple[float, float] | None = None
    leg_effort_caps: tuple[float, float, float, float] | None = None
    ankle_pd: tuple[float, float] | None = None
    num_envs: int = 4096
    iterations: int = 320_000
    ckpt_every: int = 2000
    lr_decay_iters: int = 250_000


WM_PARAMS = ("delta", "accel")
WM_LOSSES = ("norm", "bryson")
JOINT_LIMIT_GRADS = ("clip", "straight")
START_SAMPLINGS = ("loop", "oversample")


@dataclass(frozen=True)
class AlgoCfg:
    """Learning-algorithm options. The defaults are the behaviour of the runs from before them; goal_stride and
    wm_param shape the networks, so a run resumes only with the values of its checkpoint."""

    goal_stride: int = 1
    wm_param: str = "delta"
    wm_loss: str = "norm"
    wm_nominal_error: tuple[float, float, float, float, float, float] = (0.01, 0.02, 0.0, 0.0, 0.1, 3.14)
    critic_norm_iters: int = 0
    log_action_clip: bool = False
    joint_limit_grad: str = "clip"
    start_sampling: str = "loop"
    wm_val_every: int = 1000
    wm_contact_labels: bool = False
    wm_contact_weight: float = 0.0

    def __post_init__(self):
        for name, value, allowed in (("wm_param", self.wm_param, WM_PARAMS), ("wm_loss", self.wm_loss, WM_LOSSES),
                                     ("joint_limit_grad", self.joint_limit_grad, JOINT_LIMIT_GRADS),
                                     ("start_sampling", self.start_sampling, START_SAMPLINGS)):  # fmt: skip
            if value not in allowed:
                raise ValueError(f"AlgoCfg.{name} must be one of {allowed}, got {value!r}")
        if not isinstance(self.goal_stride, int) or self.goal_stride < 1:
            raise ValueError("AlgoCfg.goal_stride must be an integer >= 1")
        if not isinstance(self.wm_val_every, int) or self.wm_val_every < 0:
            raise ValueError("AlgoCfg.wm_val_every must be an integer >= 0")
        if self.critic_norm_iters < 0:
            raise ValueError("AlgoCfg.critic_norm_iters must be >= 0")
        if not 0.0 <= float(self.wm_contact_weight) < float("inf"):
            raise ValueError("AlgoCfg.wm_contact_weight must be finite and >= 0")
        if self.wm_contact_weight and not self.wm_contact_labels:
            raise ValueError("AlgoCfg.wm_contact_weight > 0 needs wm_contact_labels=True")
        nom = self.wm_nominal_error
        if len(nom) != 6 or not all(0.0 <= float(x) < float("inf") for x in nom) or not any(nom):
            raise ValueError("AlgoCfg.wm_nominal_error needs six finite values >= 0, not all 0")
        if self.wm_loss == "bryson" and self.wm_param == "delta" and not (nom[2] and nom[3]):
            raise ValueError("wm_loss bryson with wm_param delta needs nonzero root velocity nominal errors: "
                             "the delta world model predicts the velocities separately from the poses")


@dataclass(frozen=True)
class TaskCfg:
    run: RunCfg
    rewards: RewardsCfg = RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()
    domain_rand: DomainRandCfg = DomainRandCfg()
    curriculum: CurriculumCfg = CurriculumCfg()
    all_bodies: bool = False
    goal_height: bool = False
    actor_no_root: bool = False
    actor_root_xy: bool = False
    anchor_root_z: bool = False
    relative_height_term: bool = False
    reset_ground_feet: bool = False
    truncations: TruncationsCfg = field(default_factory=TruncationsCfg)
    algo: AlgoCfg = field(default_factory=AlgoCfg)


TIANGONG3_TRACKING = TaskCfg(
    run=RunCfg(
        experiment_name='tiangong3_tracking',
        run_name='',
        motion='data/motions',
        robot='tiangong3',
        dynamics='wide_dr',
        num_envs=8192,
        iterations=1050000,
        ckpt_every=2000,
        lr_decay_iters=1050000,
    ),
    rewards=RewardsCfg(
        body_pos=RewTerm(weight=1.0, params={'std': 0.3}, on=True),
        body_ori=RewTerm(weight=1.0, params={'std': 0.4}, on=True),
        body_lin_vel=RewTerm(weight=1.0, params={'std': 1.0}, on=True),
        body_ang_vel=RewTerm(weight=1.0, params={'std': 3.14}, on=True),
        root_pos=RewTerm(weight=0.5, params={'std': 0.3}, on=False),
        root_ori=RewTerm(weight=1.5, params={'std': 0.4}, on=True),
        root_xy=RewTerm(weight=1.0, params={'std': 0.3}, on=True),
        root_z=RewTerm(weight=1.0, params={'std': 0.1}, on=True),
        root_ang_vel=RewTerm(weight=0.5, params={'std': 2.5}, on=True),
        root_xy_vel=RewTerm(weight=0.5, params={'std': 0.3}, on=True),
        joint_pos=RewTerm(weight=1.0, params={'max_error': 2.0}, on=True),
        upper_joint_pos=RewTerm(weight=1.0, params={'max_error': 2.0}, on=True),
        wrist_joint_pos=RewTerm(weight=0.5, params={'max_error': 0.3}, on=True),
        leg_joint_pos=RewTerm(weight=0.0, params={'std': 0.2}, on=False),
        leg_joint_vel=RewTerm(weight=0.0, params={'std': 1.5}, on=False),
        upper_lin_vel=RewTerm(weight=1.0, params={'std': 1.0}, on=True),
        upper_ang_vel=RewTerm(weight=1.0, params={'std': 3.14}, on=True),
        action_rate=RewTerm(weight=-0.04, params={}, on=True),
        joint_acc=RewTerm(weight=-5e-06, params={}, on=True),
        joint_limit=RewTerm(weight=-10.0, params={'soft_factor': 0.9}, on=True),
        joint_vel_limit=RewTerm(weight=-0.1, params={'soft_ratio': 0.95}, on=True),
        torque=RewTerm(weight=-1e-05, params={}, on=True),
        torque_limit=RewTerm(weight=-1.0, params={'soft_ratio': 0.7}, on=True),
        feet_slide=RewTerm(weight=-0.5, params={'ground_z': 0.08, 'temp': 0.005}, on=True),
        feet_clearance=RewTerm(weight=-10.0, params={'margin': 0.02, 'min': 0.02, 'max': 0.05}, on=False),
    ),
    terminations=TerminationsCfg(
        root_height=DoneTerm(threshold=0.25, temp=0.02, params={}, on=True),
        tilt=DoneTerm(threshold=0.8, temp=0.04, params={'vector': True}, on=True),
        feet_z=DoneTerm(threshold=0.25, temp=0.02, params={}, on=True),
        root_ori=DoneTerm(threshold=1.2, temp=0.05, params={}, on=True),
    ),
    domain_rand=DomainRandCfg(
        pd=DRTerm(on=True, params={}),
        push=DRTerm(on=True, params={}),
        mass=DRTerm(on=True, params={}),
        armature=DRTerm(on=True, params={}),
        joint_friction=DRTerm(on=True, params={}),
        delay=DRTerm(on=True, params={}),
        contact=DRTerm(on=True, params={}),
        ankle_offset=0.01,
    ),
    curriculum=CurriculumCfg(
        penalty=PenaltyCurriculum(on=True, start=(0.5, 0.5, 0.0), hold=4000, ramp=4000),
        domain_rand=DRCurriculum(on=True, start=6000, end=14000, late_start=12000, late_end=20000),
    ),
    all_bodies=True,
    goal_height=True,
    actor_no_root=True,
    actor_root_xy=False,
    truncations=TruncationsCfg(
        root_xy=False,
        root_xy_threshold=0.4,
        root_xy_min_steps=25,
    ),
    algo=AlgoCfg(wm_val_every=0),
)

TASKS: dict[str, TaskCfg] = {
    "tiangong3_tracking": TIANGONG3_TRACKING,
}
TASK = "tiangong3_tracking"
