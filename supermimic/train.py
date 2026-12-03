"""SuperMimic training (Algorithm A.1): collect -> fit world model -> BPTT policy + critic update.

The task (rewards, terminations, domain randomization, curricula, motion, robot, iterations) comes from
supermimic/train_cfg.py, ``--task`` or its TASK; the options below override single settings of it. A run logs to
logs/<experiment_name>/<YYYY-MM-DD_HH-MM-SS>_<motion path, '/' -> '__'>[_<run_name>]/, also when it resumes another
one: its output in stdout.log, the task in params/task.json, and TensorBoard serves it when the launcher sets
SUPERMIMIC_TB_PORT.

Ctrl+C (SIGINT, SIGTERM, or SIGHUP when the terminal closes) stops after the current iteration and saves a
checkpoint, or at once while no iteration has finished yet; a second one ends the process at once.

Multi-GPU: one process per GPU (RANK / WORLD_SIZE / MASTER_ADDR / MASTER_PORT, each process seeing a
single GPU, as started by ``sm_native.sh train --gpu 0,1,...``). Every rank simulates its own
``--num_envs`` environments on its own shard of the motion files; gradients and normalizers are
averaged over ranks, so the networks stay identical and see all motions.
"""

from __future__ import annotations

import argparse
import atexit
import datetime
import json
import math
import os
import signal
import subprocess
import sys
import threading
import time
from dataclasses import asdict, fields, replace

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
RANK, WORLD = int(os.environ.get("RANK", 0)), int(os.environ.get("WORLD_SIZE", 1))
MAIN = RANK == 0

STOP = {"signals": 0, "save": False}
STOP_SIGNALS = [signal.SIGINT, signal.SIGTERM] + [signal.SIGHUP] * (signal.getsignal(signal.SIGHUP) is not signal.SIG_IGN)


def _request_stop(sig, _frame):
    STOP["signals"] += 1
    for s in STOP_SIGNALS:
        signal.signal(s, signal.SIG_DFL)
    if not STOP["save"]:
        print(f"\n[{signal.Signals(sig).name}] Exiting: no iteration has finished yet, so there is nothing new to save.", flush=True)
        raise KeyboardInterrupt
    print(f"\n[{signal.Signals(sig).name}] Stopping after the current iteration and saving a checkpoint "
          "(Ctrl+C again quits at once without saving).", flush=True)


def _excepthook(kind, value, tb):
    if issubclass(kind, KeyboardInterrupt):
        print("Interrupted.", file=sys.stderr, flush=True)
    else:
        sys.__excepthook__(kind, value, tb)


for s in STOP_SIGNALS:
    signal.signal(s, _request_stop)
sys.excepthook = _excepthook

from isaaclab.app import add_launcher_args, launch_simulation

parser = argparse.ArgumentParser()
parser.add_argument("--motion_base_pitch_dr", type=float, default=0.0, help="policy-only reference pitch bias half-width in degrees")
parser.add_argument("--task", type=str, default=None,
                    help="task in supermimic/train_cfg.py (default: its TASK; a resumed run: the checkpoint's task)")
parser.add_argument("--experiment_name", type=str, default=None, help="logs/<experiment_name>/... (default: the task's)")
parser.add_argument("--run_name", type=str, default=None, help="suffix of the log directory name (default: the task's)")
parser.add_argument("--log_dir", type=str, default=None,
                    help="log directory instead of logs/<experiment_name>/<time>_<motion>[_<run_name>]")
parser.add_argument("--stamp", type=str, default=None,
                    help="time stamp of the log directory name (default: now; the launchers pass theirs)")
parser.add_argument("--num_envs", type=int, default=None, help="environments per GPU (default: the task's)")
parser.add_argument("--iterations", type=int, default=None, help="(default: the task's)")
parser.add_argument("--buffer_steps", type=int, default=1000)
parser.add_argument("--utd", type=float, default=0.4, help="updates per vectorized simulator step")
parser.add_argument("--horizon", type=int, default=32)
parser.add_argument("--goal_frames", type=int, default=10)
parser.add_argument("--hist", type=int, default=10)
parser.add_argument("--wm_window", type=int, default=8)
parser.add_argument("--wm_batches", type=int, default=10)
parser.add_argument("--wm_batch", type=int, default=2048)
parser.add_argument("--wm_val_every", type=int, default=None,
                    help="iterations between open-loop world-model validations (0: off; default: task.algo.wm_val_every)")
parser.add_argument("--wm_val_steps", type=int, default=None, help="validation window length (default: --horizon)")
parser.add_argument("--wm_val_batch", type=int, default=4096)
parser.add_argument("--pi_batch", type=int, default=4096)
parser.add_argument("--lr", type=float, default=2e-4)
parser.add_argument("--gamma", type=float, default=0.99)
parser.add_argument("--lam", type=float, default=0.95)
parser.add_argument("--action_noise", type=float, default=0.1)
parser.add_argument("--imu_bias", type=float, nargs=2, default=(0.0, 0.0), metavar=("GYRO", "TILT_DEG"),
                    help="per-episode policy-obs IMU bias: uniform gyro bias [rad/s] and orientation tilt [deg] half-widths")
parser.add_argument("--vel_est", action="store_true", help="policy root-velocity estimator head (supermimic/networks.py)")
parser.add_argument("--vel_est_weight", type=float, default=1.0, help="weight of the vel_est and bias_est losses")
parser.add_argument("--vel_est_target", choices=["instant", "window"], default="instant",
                    help="vel_est regression target: the current root velocity, or its mean over the observation history")
parser.add_argument("--bias_est", action="store_true",
                    help="policy head estimating the ankle encoder offsets and the COM offset of xi (supermimic/networks.py)")
parser.add_argument("--critic_epochs", type=int, default=5)
parser.add_argument("--critic_minibatches", type=int, default=4)
parser.add_argument("--critic_tau", type=float, default=0.05, help="per-iteration EMA rate of the target critic")
parser.add_argument("--no_critic", action="store_true")
parser.add_argument("--critic_layer_norm", action=argparse.BooleanOptionalAction, default=None,
                    help="LayerNorm in the critic MLP (default: on)")
parser.add_argument("--act_soft_clip", action=argparse.BooleanOptionalAction, default=None,
                    help="policy output saturates smoothly from |a| = 15 towards the simulator clip of 20 (default: on)")
parser.add_argument("--act_norm", choices=["ref", "running"], default=None,
                    help="normalize the action inputs with fixed per-joint statistics of the actions that hold the "
                    "reference poses, or with running statistics like the other inputs (default: ref)")  # fmt: skip
parser.add_argument("--reset_a_prev", choices=["pose", "zero"], default=None,
                    help="previous action at reset: the one that holds the reset pose, or 0 (default: pose)")
parser.add_argument("--detach_a_prev", action="store_true",
                    help="in imagination, no policy gradient through the previous action that the policy observes")
parser.add_argument("--reset_temp", type=float, default=25.0,
                    help="inverse temperature of the return-based reset sampling (paper: 25)")
parser.add_argument("--motion_exclude", type=str, default="", help="regex; motion files whose name matches are not loaded")
parser.add_argument("--tracking", type=str, default=None, help="old name of --task")
parser.add_argument("--feet_clearance", type=float, default=None,
                    help="weight of the task's feet_clearance term per metre below its threshold (suggested 10; 0: off)")
parser.add_argument("--penalty_curriculum", type=str, default=None, help="H,R: hold and ramp of the task's penalty curriculum")
parser.add_argument("--warmup_steps", type=int, default=64, help="sim steps before any update")
parser.add_argument("--wm_only_iters", type=int, default=500, help="world-model-only iterations at the start")
parser.add_argument("--lr_decay_iters", type=int, default=None, help="cosine decay length (default: the task's; 0: --iterations)")
parser.add_argument("--ckpt_every", type=int, default=None, help="(default: the task's)")
parser.add_argument("--log_every", type=int, default=50)
parser.add_argument("--motion_dir", type=str, default=None, help="motion directory or a single CSV/NPZ file (default: the task's)")
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--resume", type=str, default=None,
                    help="checkpoint, or a run directory for its last.pt; the run goes on in a new log directory")
parser.add_argument("--amp", type=str, default="bf16", choices=["none", "bf16"], help="autocast dtype for MLP matmuls")
parser.add_argument("--robot", choices=["tiangong3"], default=None, help="(default: the task's)")
parser.add_argument("--dr", type=str, default=None, help="replaces the task's domain_rand terms: comma list of pd, push, "
                    "mass, armature, joint_friction, delay, contact, or all (all but contact; all,contact adds it), or "
                    "none; see supermimic/dr.py")  # fmt: skip
parser.add_argument("--dr_curriculum", type=str, default=None, help="A,B: no domain_rand terms before iteration A, all "
                    "but push and delay from A, all from B; none: off (default: the task's)")  # fmt: skip
parser.add_argument("--dr_ramp", type=int, default=None, help="iterations over which each domain randomization curriculum "
                    "stage widens its ranges from nominal to full (0: at once; default: the task's)")  # fmt: skip
parser.add_argument("--dynamics", choices=["identified", "wide_dr"], default=None,
                    help="tiangong3 joint dynamics and domain randomization ranges: identified (armature/friction from "
                    "system identification, 100 N*m ankles) | wide_dr (55 N*m ankles, "
                    "armature 0.002-0.06 and Coulomb/viscous friction 0.001-0.6 for every joint, gains +-25%%). "
                    "Default: the task's")  # fmt: skip
parser.add_argument("--datasheet_armature", action=argparse.BooleanOptionalAction, default=None,
                    help="use manufacturer output-shaft inertia (Tiangong3 only)")
parser.add_argument("--ankle_effort", type=float, nargs=2, default=None, metavar=("PITCH", "ROLL"),
                    help="fixed Tiangong3 ankle torque limits [N*m] for every curriculum stage")
parser.add_argument("--height_termination_curriculum", type=str, default=None,
                    help="START,END: tighten height thresholds to the task's final values; off: final values immediately")
parser.add_argument("--goal_stride", type=int, default=None,
                    help="reference frames between the goal frames (default: the task's algo.goal_stride)")
parser.add_argument("--wm_contact_weight", type=float, default=None,
                    help="weight of the world model's auxiliary contact loss; 0: no contact head (default: the task's "
                         "algo.wm_contact_weight; > 0 needs algo.wm_contact_labels)")
add_launcher_args(parser)
args = parser.parse_args()
from supermimic.control import CONTROL_VERSION
from supermimic.train_cfg import TASK, TASKS

args.control_version = CONTROL_VERSION

import copy

import torch

if args.resume and os.path.isdir(args.resume):
    args.resume = os.path.join(args.resume, "last.pt")
ck = torch.load(args.resume, map_location="cpu", mmap=True) if args.resume else None
if ck is not None and ck["args"].get("control_version", 1) != CONTROL_VERSION:
    raise ValueError("Legacy checkpoint uses unclipped actions / scalar delay xi. Start a new run for control_version=2.")
if args.task and args.tracking and args.task != args.tracking:
    parser.error("--tracking is the old name of --task; give one of them")
ck_task = (ck["args"].get("task") or ck["args"].get("tracking", "paper")) if ck is not None else None
args.task = args.task or args.tracking or ck_task or TASK
if args.task not in TASKS:
    parser.error(f"task {args.task!r}{' of the checkpoint' if args.task == ck_task else ''} is not in "
                 f"supermimic/train_cfg.py TASKS: {', '.join(TASKS)}")
task = TASKS[args.task]
run = replace(task.run, **{k: v for k, v in (
    ("experiment_name", args.experiment_name), ("run_name", args.run_name), ("motion", args.motion_dir), ("robot", args.robot),
    ("ankle_effort", tuple(args.ankle_effort) if args.ankle_effort is not None else None),
    ("datasheet_armature", args.datasheet_armature), ("dynamics", args.dynamics), ("num_envs", args.num_envs),
    ("iterations", args.iterations), ("ckpt_every", args.ckpt_every), ("lr_decay_iters", args.lr_decay_iters)) if v is not None})  # fmt: skip
args.experiment_name, args.run_name, args.motion_dir, args.robot = run.experiment_name, run.run_name, run.motion, run.robot
args.dynamics, args.num_envs, args.iterations, args.ckpt_every = run.dynamics, run.num_envs, run.iterations, run.ckpt_every
args.ankle_effort = run.ankle_effort
args.leg_effort_caps = run.leg_effort_caps
args.ankle_pd = run.ankle_pd
args.datasheet_armature = run.datasheet_armature
args.lr_decay_iters = run.lr_decay_iters or run.iterations
os.environ["SUPERMIMIC_ROBOT"] = args.robot


import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.tensorboard import SummaryWriter

from supermimic.buffer import ReplayBuffer
from supermimic.dr import (ARMATURE, CONTACT, DELAY, JOINT_FRICTION, KP, LATE_TERMS, MASS, TERMS, DRCfg,
                           curriculum_scale, describe, describe_scale, parse_curriculum, parse_terms, task_terms)  # fmt: skip
from supermimic.env import TrackingSim, make_sim
from supermimic.mdp import (ACTION_CLIP, INV_DIM, MAX_STEP_REWARD, OBS_A_PREV, OBS_DIM, XI_DIM, Tracking, build_tracking,
                            normalize_xi, set_xi_offset_scale, tracking_from_args,
                            unflatten_state)  # fmt: skip
from supermimic.motion import CONTROL_DT
import supermimic.networks as networks
from supermimic.networks import Critic, Policy, WorldModel, load_adam_state
from supermimic.robot import JOINT_NAMES, action_scale, set_dynamics

rewards, curr = task.rewards, task.curriculum
if args.feet_clearance is not None:
    rewards = replace(rewards, feet_clearance=replace(rewards.feet_clearance, weight=-abs(args.feet_clearance),
                                                      on=bool(args.feet_clearance)))  # fmt: skip
dr_terms, dr_params = task_terms(task.domain_rand)
if args.dr is not None:
    dr_terms = parse_terms(args.dr)
pen_cur, dr_cur = curr.penalty, curr.domain_rand
if args.penalty_curriculum is not None:
    try:
        hold, ramp = (int(x) for x in args.penalty_curriculum.split(","))
    except ValueError:
        raise ValueError(f"--penalty_curriculum takes two iteration counts H,R, got {args.penalty_curriculum!r}") from None
    pen_cur = replace(pen_cur, hold=hold, ramp=ramp)
if args.dr_curriculum is not None:
    stages = None if args.dr_curriculum in ("none", "off") else parse_curriculum(args.dr_curriculum)
    if stages is None:
        dr_cur = replace(dr_cur, on=False)
    else:
        width, late_width = dr_cur.end - dr_cur.start, dr_cur.late_end - dr_cur.late_start
        dr_cur = replace(dr_cur, on=True, start=stages[0], end=stages[0] + width,
                         late_start=stages[1], late_end=stages[1] + late_width)
if args.dr_ramp is not None:
    dr_cur = replace(dr_cur, end=dr_cur.start + args.dr_ramp, late_end=dr_cur.late_start + args.dr_ramp)
if pen_cur.hold < 0 or pen_cur.ramp < 0:
    raise ValueError("curriculum iteration counts must be >= 0")
for name in ("height_termination",):
    spec = getattr(args, name + "_curriculum")
    if spec is None:
        continue
    current = getattr(curr, name)
    if spec in ("none", "off"):
        updated = replace(current, on=False)
    else:
        try:
            start, end = (int(x) for x in spec.split(","))
        except ValueError:
            parser.error(f"--{name}_curriculum takes START,END or off, got {spec!r}")
        if not 0 <= start < end:
            parser.error(f"--{name}_curriculum needs 0 <= START < END, got {spec!r}")
        updated = replace(current, on=True, start=start, end=end)
    curr = replace(curr, **{name: updated})
dr_curriculum = parse_curriculum(f"{dr_cur.start},{dr_cur.late_start}") if dr_cur.on and dr_terms else None
PEN_HOLD, PEN_RAMP = pen_cur.hold, pen_cur.ramp
algo = task.algo if args.goal_stride is None else replace(task.algo, goal_stride=args.goal_stride)
if args.wm_contact_weight is not None:
    algo = replace(algo, wm_contact_weight=args.wm_contact_weight)
if args.wm_val_every is not None:
    algo = replace(algo, wm_val_every=args.wm_val_every)
task = replace(task, run=run, rewards=rewards,
               domain_rand=replace(task.domain_rand, **{t: replace(getattr(task.domain_rand, t), on=t in dr_terms) for t in TERMS}),
               curriculum=replace(curr, penalty=pen_cur, domain_rand=dr_cur), algo=algo)  # fmt: skip
vars(args).update(asdict(algo))
tracking = Tracking.from_task(task)
vars(args).update(tracking.to_args())
args.tracking, args.feet_clearance = args.task, abs(tracking.reward.w_feet_clearance)
args.dr, args.dr_params = ",".join(t for t in TERMS if t in dr_terms), dr_params
args.dr_curriculum, args.dr_ramp = ",".join(map(str, dr_curriculum)) if dr_curriculum else "", dr_cur.end - dr_cur.start
args.dr_late_ramp = dr_cur.late_end - dr_cur.late_start
args.dr_schedule = asdict(dr_cur)
args.penalty_curriculum = f"{PEN_HOLD},{PEN_RAMP}"
args.height_termination_curriculum = asdict(curr.height_termination)
G_MAX = MAX_STEP_REWARD / (1 - args.gamma)


def motion_log_name(path: str) -> str:
    """Motion part of the log directory name: the path in the repository (else absolute) without extension, '/' -> '__'."""
    p = os.path.abspath(path)
    p = p if os.path.relpath(p, REPO).startswith("..") else os.path.relpath(p, REPO)
    if os.path.isfile(path):
        p = os.path.splitext(p)[0]
    return p.replace(os.sep, "__").lstrip("_")[-200:]


if args.log_dir is None:
    if WORLD > 1 and not args.stamp:
        raise ValueError("ranks need the same --stamp for their log directory name (sm_native.sh passes one)")
    name = [args.stamp or datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S"), motion_log_name(args.motion_dir)]
    if run.run_name:
        name.append(run.run_name)
    args.log_dir = os.path.join(os.path.relpath(os.path.join(REPO, "logs")), run.experiment_name, "_".join(name))
if ck is None and os.path.isfile(os.path.join(args.log_dir, "train_log.csv")):
    raise ValueError(f"{args.log_dir} already has a run; resume it with --resume {args.log_dir} or start a new one")
os.makedirs(args.log_dir, exist_ok=True)


def log_output(path: str, echo: bool):
    """This process's stdout and stderr, with what its libraries and child processes print, go to ``path``, and with
    ``echo`` also where they went so far, through a tee in its own session: Ctrl+C in the terminal does not reach it,
    and it writes what is left in the pipe after this process ends."""
    sys.stdout.flush(), sys.stderr.flush()
    saved = os.dup(1), os.dup(2)
    if echo:
        tee = subprocess.Popen(["tee", "-a", "-i", "--output-error=warn", path], stdin=subprocess.PIPE, start_new_session=True)
        fd = tee.stdin.fileno()
    else:
        tee, fd = None, os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o644)
    os.dup2(fd, 1), os.dup2(fd, 2)
    tee.stdin.close() if tee is not None else os.close(fd)

    def restore():
        sys.stdout.flush(), sys.stderr.flush()
        os.dup2(saved[0], 1), os.dup2(saved[1], 2)
        if tee is not None:
            try:
                tee.wait(timeout=5)
            except subprocess.TimeoutExpired:
                pass

    atexit.register(restore)


def start_tensorboard(port: str):
    """TensorBoard of this run, ended with this process however that ends (PR_SET_PDEATHSIG)."""
    import ctypes

    libc = ctypes.CDLL(None, use_errno=True)
    tb_dir = os.path.join(args.log_dir, "tensorboard")
    os.makedirs(tb_dir, exist_ok=True)
    with open(os.path.join(args.log_dir, "tensorboard.log"), "a") as out:
        try:
            subprocess.Popen(["tensorboard", "--logdir", tb_dir, "--host", os.environ.get("SUPERMIMIC_TB_HOST", "127.0.0.1"),
                              "--port", port], stdin=subprocess.DEVNULL, stdout=out, stderr=subprocess.STDOUT,
                             start_new_session=True, preexec_fn=lambda: libc.prctl(1, signal.SIGTERM))  # fmt: skip
        except OSError as e:
            print(f"TensorBoard did not start: {e}", flush=True)
            os.environ.pop("SUPERMIMIC_TB_URL", None)


log_output(os.path.join(args.log_dir, "stdout.log" if MAIN else f"rank{RANK}.log"), echo=MAIN)
if MAIN and os.environ.get("SUPERMIMIC_TB_PORT"):
    start_tensorboard(os.environ["SUPERMIMIC_TB_PORT"])

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
torch.manual_seed(args.seed)
networks.AMP_DTYPE = torch.bfloat16 if args.amp == "bf16" else None
dev = "cuda:0"
if WORLD > 1:
    dist.init_process_group("nccl", device_id=torch.device(dev), timeout=datetime.timedelta(hours=2))
args.world_size = WORLD
for k, new, old in (("critic_layer_norm", True, False), ("act_soft_clip", True, False), ("act_norm", "ref", "running"),
                    ("reset_a_prev", "pose", "zero")):  # fmt: skip
    if getattr(args, k) is None:
        setattr(args, k, ck["args"].get(k, old) if ck else new)
if ck is not None:
    t_ck = tracking_from_args(ck["args"])
    if ck["args"].get("feet_clearance") and "reward_cfg" not in ck["args"]:
        t_ck = replace(t_ck, reward=replace(t_ck.reward, w_feet_clearance=-abs(ck["args"]["feet_clearance"])))
    if (t_ck.all_bodies, t_ck.goal_height) != (tracking.all_bodies, tracking.goal_height):
        raise ValueError(f"The checkpoint's task {ck_task} and task {args.task} differ in all_bodies or goal_height, "
                         "the networks' input sizes")  # fmt: skip
    for k, old in (("goal_stride", 1), ("wm_param", "delta")):
        if ck["args"].get(k, old) != getattr(args, k):
            raise ValueError(f"The checkpoint was trained with {k}={ck['args'].get(k, old)!r}, task {args.task} has "
                             f"{getattr(args, k)!r}: its networks would not fit; start a new run")
    if t_ck.reward != tracking.reward:
        print(f"[rank {RANK}] Task {args.task}'s rewards or terminations differ from those of the checkpoint "
              f"(task {ck_task}); the critic has to re-adapt.", flush=True)
    if ck["args"].get("dynamics", "identified") != args.dynamics:
        print(f"[rank {RANK}] Checkpoint was trained with joint dynamics {ck['args'].get('dynamics', 'identified')}; "
              f"continuing with {args.dynamics} (the world model has to re-adapt).", flush=True)
    if tuple(ck["args"].get("ankle_effort") or ()) != tuple(args.ankle_effort or ()):
        print(f"[rank {RANK}] Checkpoint ankle effort override: {ck['args'].get('ankle_effort')}; "
              f"continuing with {args.ankle_effort} (the world model has to re-adapt).", flush=True)
if ck is not None and tuple(ck["args"].get("leg_effort_caps") or ()) != tuple(args.leg_effort_caps or ()):
    print(f"[rank {RANK}] Leg effort caps changed: {ck['args'].get('leg_effort_caps')} -> {args.leg_effort_caps}; "
          "world model and critic must re-adapt.", flush=True)
set_dynamics(args.dynamics, args.datasheet_armature, args.ankle_effort, args.leg_effort_caps, args.ankle_pd)
dr = DRCfg.for_dynamics(dr_terms, args.dynamics, dr_params)
if MAIN:
    json.dump(vars(args), open(os.path.join(args.log_dir, "args.json"), "w"), indent=2)
    os.makedirs(os.path.join(args.log_dir, "params"), exist_ok=True)
    json.dump({"task": args.task, **asdict(task)}, open(os.path.join(args.log_dir, "params", "task.json"), "w"), indent=2)

t_load = time.time()
kin, motion, mdp = build_tracking(tracking, dev, args.motion_dir, RANK, WORLD, exclude=args.motion_exclude)
print(f"[rank {RANK}] motion shard: {len(motion.names)} clips, {motion.num_frames} frames, "
      f"loaded in {time.time() - t_load:.0f} s", flush=True)
K, Hh, HZ = args.goal_frames, args.hist, args.horizon
if args.wm_val_steps is None:
    args.wm_val_steps = HZ
if args.wm_val_every and not 1 <= args.wm_val_steps <= args.buffer_steps:
    raise ValueError(f"--wm_val_steps needs 1..--buffer_steps ({args.buffer_steps}), got {args.wm_val_steps}")
GOAL_DIM = motion.goal_dim(K)
CRITIC_IN = INV_DIM + mdp.critic_extra + dr.xi_dim + GOAL_DIM
G_TAB = motion.goal(torch.arange(motion.num_frames, device=dev), K, args.goal_stride) if motion.num_frames * GOAL_DIM <= 2**28 else None
PI_COLS = motion.policy_goal_cols(K)
PI_GOAL_DIM = motion.policy_goal_dim(K)
PI_TAB = G_TAB if PI_COLS is None or G_TAB is None else G_TAB[:, PI_COLS]
Z_FROM_TABLE = PI_TAB is not None and motion.num_frames <= HZ * args.pi_batch


from supermimic.motion_base_dr import perturb_obs, perturb_goal
from supermimic.rotations import mat_vec
if not math.isfinite(args.motion_base_pitch_dr) or args.motion_base_pitch_dr < 0:
    raise ValueError("motion_base_pitch_dr must be finite and nonnegative")
PITCH_DR = math.radians(args.motion_base_pitch_dr)
policy_pitch = None
if PITCH_DR:
    Z_FROM_TABLE = False


IMU_GYRO, IMU_TILT = args.imu_bias[0], math.radians(args.imu_bias[1])
IMU_BIAS = bool(IMU_GYRO or IMU_TILT)
imu_bias = None


def sample_imu_bias(n: int) -> dict:
    """Gyro bias and the transposed rotation of a tilted orientation estimate (roll/pitch axis-angle)."""
    tilt = torch.zeros(n, 3, device=dev)
    tilt[:, :2].uniform_(-IMU_TILT, IMU_TILT)
    ang = tilt.norm(dim=-1, keepdim=True).clamp_min(1e-9)
    ax = tilt / ang
    k = torch.zeros(n, 3, 3, device=dev)
    k[:, 0, 1], k[:, 0, 2], k[:, 1, 2] = -ax[:, 2], ax[:, 1], -ax[:, 0]
    k = k - k.transpose(-1, -2)
    s, c = ang.sin()[..., None], ang.cos()[..., None]
    rot = torch.eye(3, device=dev) + s * k + (1 - c) * (k @ k)
    return {"gyro": torch.empty(n, 3, device=dev).uniform_(-IMU_GYRO, IMU_GYRO), "rot_t": rot.transpose(-1, -2)}


def bias_imu(o, b):
    """o (B, [T,] OBS_DIM): angular velocity plus the gyro bias; gravity and reference-relative orientation as seen
    from the tilted orientation estimate."""
    lead = (slice(None),) + (None,) * (o.dim() - 2)
    rt = b["rot_t"][lead]
    w = o[..., 58:61] + b["gyro"][lead]
    g = mat_vec(rt, o[..., 61:64])
    rel = (rt @ o[..., -6:].unflatten(-1, (3, 2))).flatten(-2)
    return torch.cat((o[..., :58], w, g, o[..., 64:-6], rel), -1)


def policy_obs(S, a_prev, xi, f):
    o = mdp.obs(S, a_prev, xi, f)
    o = perturb_obs(o, policy_pitch) if PITCH_DR else o
    return bias_imu(o, imu_bias) if IMU_BIAS else o


def policy_goal(f):
    if PITCH_DR:
        g = perturb_goal(goal_of(f), policy_pitch, K)
        return g if PI_COLS is None else g[..., PI_COLS]
    return PI_TAB[f] if PI_TAB is not None else motion.policy_goal(f, K, args.goal_stride)


def goal_of(f: torch.Tensor) -> torch.Tensor:
    return G_TAB[f] if G_TAB is not None else motion.goal(f, K, args.goal_stride)


def penalty_progress(it: int) -> float:
    return min(max((it - PEN_HOLD) / PEN_RAMP, 0.0), 1.0) if PEN_RAMP > 0 else float(it >= PEN_HOLD)

CONTACT_HEAD = args.wm_contact_weight > 0
wm = WorldModel(xi_dim=dr.xi_dim, a_prev=bool(dr.terms), accel=args.wm_param == "accel", contact_head=CONTACT_HEAD).to(dev)
pi = Policy(OBS_DIM, PI_GOAL_DIM, hist=Hh, soft_clip_actions=args.act_soft_clip, vel_est=args.vel_est,
            bias_est=args.bias_est).to(dev)
BIAS_EST_XI = [1 + JOINT_NAMES.index(n) for n in ("ankle_pitch_l_joint", "ankle_roll_l_joint",
                                                     "ankle_pitch_r_joint", "ankle_roll_r_joint")] + [30, 31, 32]
for norm in (pi.obs_norm, pi.goal_norm, wm.in_norm, wm.out_norm):
    norm.max_count *= WORLD * args.num_envs / 4096
N_XI_EXT = dr.xi_dim - XI_DIM
XI_EXT_STATS = (torch.zeros(N_XI_EXT, device=dev), torch.full((N_XI_EXT,), 3**-0.5, device=dev))
if N_XI_EXT:
    wm.in_norm.fix(slice(wm.in_dim - N_XI_EXT, wm.in_dim), *XI_EXT_STATS)


def make_critic() -> Critic:
    c = Critic(CRITIC_IN, layer_norm=args.critic_layer_norm).to(dev)
    if args.critic_norm_iters:
        c.norm.max_count = float(args.critic_norm_iters * (HZ + 1) * args.pi_batch * WORLD)
    else:
        c.norm.max_count *= WORLD * args.pi_batch / 4096
    if N_XI_EXT:
        i0 = INV_DIM + mdp.critic_extra + XI_DIM
        c.norm.fix(slice(i0, i0 + N_XI_EXT), *XI_EXT_STATS)
    return c


critic = make_critic()


def widen_xi(ck: dict, old_xi: int, n: int):
    """Insert ``n`` xi inputs after the checkpoint's ``old_xi`` into its world model and critics, with zero
    first-layer weights and Adam moments, so that they start out unused, and the fixed statistics of the
    extended xi entries."""

    def widen(sd: dict, at: int, norm: str, opt: dict | None):
        cat = lambda x, fill: torch.cat((x[..., :at], x.new_full((*x.shape[:-1], n), fill), x[..., at:]), -1)  # noqa: E731
        sd["net.0.weight"] = cat(sd["net.0.weight"], 0.0)
        sd[f"{norm}.mean"] = cat(sd[f"{norm}.mean"], float(XI_EXT_STATS[0][0]))
        sd[f"{norm}.var"] = cat(sd[f"{norm}.var"], float(XI_EXT_STATS[1][0]) ** 2)
        if opt is not None and 0 in opt["state"]:
            for k in ("exp_avg", "exp_avg_sq"):
                opt["state"][0][k] = cat(opt["state"][0][k], 0.0)

    widen(ck["wm"], wm.in_dim - n, "in_norm", ck.get("opt_wm"))
    at = INV_DIM + mdp.critic_extra + old_xi
    for key, opt in (("critic", ck.get("opt_v")), ("critic_targ", None)):
        if key in ck:
            widen(ck[key], at, "norm", opt)


def reference_action_stats() -> tuple[torch.Tensor, torch.Tensor]:
    """Per-joint mean / std of the actions that hold the reference joint positions, over every rank's motions."""
    var, mean = (x.double().to(dev) for x in torch.var_mean(motion.q, dim=0, correction=0))
    n = float(motion.num_frames)
    if WORLD > 1:
        s = torch.cat((mean.new_tensor([n]), mean * n, (var + mean**2) * n))
        dist.all_reduce(s)
        mean = s[1:30] / s[0]
        var = (s[30:] / s[0] - mean**2).clamp(min=0)
    alpha = torch.tensor([action_scale(j) for j in JOINT_NAMES], device=dev)
    return (mean.float() - mdp.default_q) / alpha, var.float().sqrt() / alpha


if args.act_norm == "ref":
    a_mean, a_std = reference_action_stats()
    a_std = a_std.clamp(min=0.5)
    pi.obs_norm.fix(slice(OBS_A_PREV, OBS_A_PREV + 29), a_mean, a_std)
    for i0 in (INV_DIM, INV_DIM + 29) if wm.a_prev else (INV_DIM,):
        wm.in_norm.fix(slice(i0, i0 + 29), a_mean, a_std)


def adam(params, betas=(0.9, 0.999)) -> torch.optim.Adam:
    return torch.optim.Adam(params, lr=args.lr, betas=betas, fused=True)


opt_wm = adam(wm.parameters())
opt_pi = adam(pi.parameters(), betas=(0.9, 0.95))
opt_v = adam(critic.parameters())
start_it, wall_offset, sim_steps = 0, 0.0, 0
if ck is not None:
    if ck["args"].get("robot", "tiangong3") != args.robot:
        raise ValueError("Checkpoint robot does not match --robot")
    if (ck["args"].get("wm_contact_weight", 0.0) > 0) != CONTACT_HEAD:
        raise ValueError(f"Checkpoint world model has {'a' if not CONTACT_HEAD else 'no'} contact head; resume with "
                         f"--wm_contact_weight {'> 0' if not CONTACT_HEAD else '0'} or start a new run")
    ck_dr = ck["args"].get("dr", "")
    if bool(parse_terms(ck_dr)) != bool(dr.terms):
        raise ValueError(f"Checkpoint was trained {f'with domain randomization {ck_dr}' if ck_dr else 'without domain randomization'}; "
                         f"resume it {'with some' if ck_dr else 'without'} domain_rand terms (the xi layouts differ; "
                         f"{'--dr ' + ck_dr if ck_dr else '--dr none'} sets them)")  # fmt: skip
    ck_xi = DRCfg(parse_terms(ck_dr)).xi_dim
    if ck_xi > dr.xi_dim:
        raise ValueError(f"Checkpoint was trained with domain randomization {ck_dr}; keep contact on (the xi layouts differ)")
    if ck_xi < dr.xi_dim:
        widen_xi(ck, ck_xi, dr.xi_dim - ck_xi)
        print(f"[rank {RANK}] Added {dr.xi_dim - ck_xi} xi input(s) with zero weights to the checkpoint's world model "
              "and critic.", flush=True)
    wm.load_state_dict(ck["wm"]), pi.load_state_dict(ck["pi"])
    load_adam_state(opt_wm, ck["opt_wm"]), load_adam_state(opt_pi, ck["opt_pi"])
    try:
        critic.load_state_dict(ck["critic"]), load_adam_state(opt_v, ck["opt_v"])
    except (RuntimeError, ValueError):
        print(f"[rank {RANK}] The checkpoint critic does not match --critic_layer_norm={args.critic_layer_norm}; "
              "starting a new critic.", flush=True)
        critic = make_critic()
        opt_v = adam(critic.parameters())
        ck.pop("critic_targ", None)
    start_it, wall_offset, sim_steps = ck["iteration"], ck["wall_time"], ck["sim_steps"]
if WORLD > 1:
    for t in (*wm.state_dict().values(), *pi.state_dict().values(), *critic.state_dict().values()):
        dist.broadcast(t, 0)
    torch.manual_seed(args.seed + RANK)
    shard = torch.tensor([len(motion.names), motion.num_frames], device=dev)
    dist.all_reduce(shard)
    num_clips, num_frames = shard.tolist()
else:
    num_clips, num_frames = len(motion.names), motion.num_frames
critic_targ = copy.deepcopy(critic).requires_grad_(False)
critic_targ.norm = critic.norm
if ck is not None and "critic_targ" in ck:
    critic_targ.load_state_dict(ck["critic_targ"])
del ck
CRITIC_EMA = list(critic_targ.net.parameters()), list(critic.net.parameters())


def sync_grads(m: nn.Module):
    """Average gradients over ranks before clipping, so every rank takes the same optimizer step."""
    if WORLD == 1:
        return
    ps = list(m.parameters())
    flat = torch.cat([(p.grad if p.grad is not None else torch.zeros_like(p)).reshape(-1) for p in ps])
    dist.all_reduce(flat, op=dist.ReduceOp.AVG)
    for p, g in zip(ps, flat.split([p.numel() for p in ps])):
        p.grad = g.view_as(p)


def clip_finite_grads(m: nn.Module, max_norm: float):
    """clip_grad_norm_, and zero gradients when their norm is not finite (without a host sync, unlike
    the policy's skipped step): a NaN step would reach every rank's weights."""
    gn = nn.utils.clip_grad_norm_(m.parameters(), max_norm)
    bad = ~torch.isfinite(gn)
    for p in m.parameters():
        if p.grad is not None:
            p.grad.masked_fill_(bad, 0.0)


def to_host(x):
    """Copy of nested dicts, lists and tuples (state dicts keep their type and metadata) with tensors in host memory."""
    if isinstance(x, torch.Tensor):
        return x.detach().to("cpu", copy=True)
    if isinstance(x, dict):
        out = type(x)((k, to_host(v)) for k, v in x.items())
        if hasattr(x, "_metadata"):
            out._metadata = copy.deepcopy(x._metadata)
        return out
    if isinstance(x, (list, tuple)):
        return type(x)(to_host(v) for v in x)
    return x


def stop_requested() -> bool:
    """A stop signal on any rank stops all ranks after the same iteration."""
    if WORLD == 1:
        return bool(STOP["signals"])
    flag = torch.tensor(STOP["signals"], device=dev)
    dist.all_reduce(flag, op=dist.ReduceOp.MAX)
    return bool(flag)


ERR_FLOOR = torch.cat((torch.full((3,), 3e-3), torch.full((3,), 5e-3), torch.full((3,), 2e-2), torch.full((3,), 5e-2),
                       torch.full((29,), 3e-3), torch.full((29,), 5e-2))).to(dev)  # fmt: skip
BRYSON_W = torch.cat([torch.full((n,), 1.0 / x**2 if x else 0.0) for n, x in zip((3, 3, 3, 3, 29, 29), args.wm_nominal_error)]).to(dev)
BRYSON_N = float((BRYSON_W > 0).sum())


def _wm_rollout(s, a, a_prev, xi):
    S = unflatten_state(s[:, 0])
    preds = []
    for j in range(args.wm_window):
        S = wm.step(S, a[:, j], normalize_xi(xi[:, j]), a_prev[:, j])
        preds.append(S)
    return tuple(torch.stack([P[i] for P in preds], 1) for i in range(6))


def _wm_rollout_contact(s, a, a_prev, xi):
    """:func:`_wm_rollout` and the contact logits (B, k, 2) of its steps."""
    S = unflatten_state(s[:, 0])
    preds, logits = [], []
    for j in range(args.wm_window):
        S, c = wm.step_contact(S, a[:, j], normalize_xi(xi[:, j]), a_prev[:, j])
        preds.append(S), logits.append(c)
    return tuple(torch.stack([P[i] for P in preds], 1) for i in range(6)), torch.stack(logits, 1)


def _contact_loss(logits, contact, mask):
    """Contact BCE of the windows (summed over steps, averaged over feet and windows, as the state loss) and the
    accuracy of their valid steps."""
    bce = F.binary_cross_entropy_with_logits(logits, contact, reduction="none").mean(-1)
    acc = ((logits > 0).float() == contact).float().mean(-1)
    return (bce * mask).sum() / mask.shape[0], (acc * mask).sum() / mask.sum().clamp(min=1)


def _wm_err(S_hat, s1, mask):
    """Loss of the windows, and the logged error of their last steps (over the increments' std either way)."""
    std = torch.maximum(wm.out_norm.std(), ERR_FLOOR)
    err = wm.state_error(S_hat, unflatten_state(s1))
    e = ((err / std) ** 2).mean(-1)
    loss = (err.square() * BRYSON_W).sum(-1) / BRYSON_N if args.wm_loss == "bryson" else e
    return (loss * mask).sum() / s1.shape[0], e[:, -1]


def _imag_step(S, o_hist, a_prev, f, xi, xi_n, z):
    a_pi = pi.act(o_hist, z)
    a = mdp.executed_action(a_pi, xi)
    if args.joint_limit_grad == "straight":
        a = a_pi + (a - a_pi).detach()
    S1 = wm.step(S, a, xi_n, a_prev)
    f1 = f + 1
    o1 = mdp.add_noise(policy_obs(S1, a.detach() if args.detach_a_prev else a, xi, f1))
    o_hist = torch.cat((o_hist[:, 1:], o1.unsqueeze(1)), 1)
    return S1, a, o_hist, f1


def goal_latents(frames: torch.Tensor) -> torch.Tensor:
    """Policy goal latents z at reference frames (any shape)."""
    if Z_FROM_TABLE:
        return pi.encode(PI_TAB)[frames]
    if PITCH_DR:
        g = perturb_goal(goal_of(frames.flatten()).view(*frames.shape, GOAL_DIM), policy_pitch, K)
        return pi.encode(g if PI_COLS is None else g[..., PI_COLS])
    g = PI_TAB[frames.flatten()] if PI_TAB is not None else motion.policy_goal(frames.flatten(), K, args.goal_stride)
    return pi.encode(g).view(*frames.shape, -1)


def _reward_term(S, f, a, a_prev, qd_prev):
    return mdp.reward_and_soft_termination(S, f, a, a_prev, qd_prev)


def _survival(d):
    """``torch.cumprod(1 - d, 0)`` as a chain of products: cumprod's backward checks the factors for zeros on the
    host, which stalls the GPU queue in the middle of the policy backward."""
    alive = [1 - d[0]]
    for t in range(1, d.shape[0]):
        alive.append(alive[-1] * (1 - d[t]))
    return torch.stack(alive)


def _critic_input(S, f, xi_n):
    return torch.cat((mdp.critic_features(S, f, xi_n), goal_of(f)), -1)


def _critic_targets(xn, rews, dones):
    """GAE(lambda) targets from the target critic's values of the normalized critic inputs of s_0..s_H."""
    V = critic_targ.head(xn).clamp(-G_MAX, G_MAX)
    R = V[-1]
    targets = []
    for t in range(HZ - 1, -1, -1):
        R = rews[t] + args.gamma * (1 - dones[t]) * ((1 - args.lam) * V[t + 1] + args.lam * R)
        targets.append(R)
    return torch.stack(targets[::-1]).clamp(-G_MAX, G_MAX)


def _critic_loss(xn, y, w):
    v = critic.head(xn)
    return (w * F.huber_loss(v, y, reduction="none", delta=1.0)).sum() / w.sum().clamp(min=1e-6), v


def _wm_norm_inputs(s, s1, a, xi, a_prev):
    """World-model inputs and targets of collected transitions, for its normalizers."""
    S0 = unflatten_state(s)
    return wm.inputs(S0, a, normalize_xi(xi), a_prev), wm.targets(S0, unflatten_state(s1))


wm_rollout = torch.compile(_wm_rollout)
wm_rollout_contact = torch.compile(_wm_rollout_contact)
contact_loss = torch.compile(_contact_loss)
wm_err = torch.compile(_wm_err)
imag_step = torch.compile(_imag_step)
reward_term = torch.compile(_reward_term)
survival = torch.compile(_survival)
critic_input_c = torch.compile(_critic_input, dynamic=False)
critic_targets = torch.compile(_critic_targets)
critic_loss = torch.compile(_critic_loss)
wm_norm_inputs = torch.compile(_wm_norm_inputs)


def lr_at(it: int) -> float:
    if it >= args.lr_decay_iters:
        return args.lr * 0.03
    return args.lr * (0.03 + 0.97 * 0.5 * (1 + math.cos(math.pi * it / args.lr_decay_iters)))


def set_requires_grad(m: nn.Module, flag: bool):
    for p in m.parameters():
        p.requires_grad_(flag)


CSV_FIELDS = ["iteration", "wall_h", "sim_steps", "wm_loss", "wm_err8", "pi_loss", "v_loss", "imag_rew", "pi_gradnorm",
              "imag_survival", "sim_rew", "ep_len", "ep_ret_norm", "term_frac", "it_per_s", "lr",
              "v_end_mean", "v_end_max", "v_end_over", "pi_gradnorm_max", "a_gain_med", "a_gain_max", "dr_scale", "sim_nonfinite",
              "err_anchor_pos", "err_body_pos", "err_joint_pos", "penalty_scale", "smooth_pen_frac", "joint_acc",
              "feet_close", "root_xy_error", "root_xy_truncated", "truncated"]  # fmt: skip
END_KEYS = ("end_failure", "end_xy", "end_motion", "end_time")
END_ERROR_KEYS = ("xy_cut_error_xy_m", "xy_cut_error_body_m", "xy_cut_error_joint_rad")
CSV_FIELDS += [k + suffix for k in END_KEYS for suffix in ("_count", "_fraction")] + list(END_ERROR_KEYS)
NEW_TRACK_KEYS = ("err_root_z", "err_root_z_vel", "err_arm_joint_pos", "err_arm_point_pos")
CSV_FIELDS += list(NEW_TRACK_KEYS)
EXTRA_STEP_KEYS = ("feet_acc", "support_lift_excess", "support_slide_excess", "support_tilt", "support_com_err",
                   "ankle_motor_sat")
CSV_FIELDS += list(EXTRA_STEP_KEYS)
CLIP_KEYS = ("act_clip_frac", "act_clip_joint_max") if args.log_action_clip else ()
CSV_FIELDS += list(CLIP_KEYS)
ERR_KEYS = ("err_anchor_pos", "err_body_pos", "err_joint_pos")
SMOOTH_KEYS = ("pen_smooth", "track", "joint_acc")
STEP_KEYS = (ERR_KEYS + SMOOTH_KEYS + ("feet_close", "root_xy_error", "root_xy_truncated", "truncated") + NEW_TRACK_KEYS
             + EXTRA_STEP_KEYS)
TB_TAGS = {
    "sim_rew": "1_tracking/sim_reward_per_step",
    "term_frac": "1_tracking/failure_rate_of_finished_episodes",
    "ep_len": "1_tracking/episode_length_steps_50_per_s",
    "ep_ret_norm": "1_tracking/finished_episode_return_normalized_biased",
    "wm_loss": "2_world_model/loss_per_step",
    "wm_err8": "2_world_model/error_after_8_steps",
    "imag_rew": "3_policy_imagination/reward_per_step",
    "imag_survival": "3_policy_imagination/survival_rate_over_horizon",
    "pi_loss": "3_policy_imagination/policy_loss",
    "pi_gradnorm": "3_policy_imagination/policy_grad_norm",
    "pi_gradnorm_max": "3_policy_imagination/policy_grad_norm_max",
    "a_gain_med": "3_policy_imagination/action_loop_gain_median",
    "a_gain_max": "3_policy_imagination/action_loop_gain_max",
    "dr_scale": "1_tracking/dr_range_scale_mean",
    "sim_nonfinite": "1_tracking/diverged_sim_states",
    "err_anchor_pos": "1_tracking/error_anchor_pos_m",
    "err_body_pos": "1_tracking/error_body_pos_m",
    "err_joint_pos": "1_tracking/error_joint_pos_rad",
    "err_root_z": "1_tracking/error_root_z_m",
    "err_root_z_vel": "1_tracking/error_root_z_vel_m_per_s",
    "err_arm_joint_pos": "1_tracking/error_arm_joint_pos_mean_abs_rad",
    "err_arm_point_pos": "1_tracking/error_arm_point_pos_m",
    "penalty_scale": "6_optimizer/penalty_curriculum_progress",
    "smooth_pen_frac": "1_tracking/smoothness_penalty_over_tracking_reward",
    "joint_acc": "1_tracking/joint_acc_sq_sum_rad2_per_s4",
    "feet_acc": "1_tracking/ankle_joint_acc_sq_sum_rad2_per_s4",
    "support_lift_excess": "1_tracking/support_lift_excess_weighted_m",
    "support_slide_excess": "1_tracking/support_slide_excess_weighted_m_per_s",
    "support_tilt": "1_tracking/support_foot_tilt_weighted_rad",
    "support_com_err": "1_tracking/support_com_error_m",
    "ankle_motor_sat": "1_tracking/ankle_motor_saturated_substep_frac",
    "feet_close": "1_tracking/feet_gap_below_2cm_frac",
    "root_xy_error": "1_tracking/error_root_xy_m",
    "root_xy_truncated": "1_tracking/root_xy_truncated_step_fraction",
    "truncated": "1_tracking/truncated_step_fraction",
    "v_loss": "4_critic/value_loss",
    "v_end_mean": "4_critic/horizon_value_mean",
    "v_end_max": "4_critic/horizon_value_max",
    "v_end_over": "4_critic/horizon_value_above_max_return_frac",
    "it_per_s": "5_speed/iterations_per_second",
    "sim_steps": "5_speed/total_sim_steps",
    "wall_h": "5_speed/wall_clock_hours",
    "lr": "6_optimizer/learning_rate",
    "act_clip_frac": "1_tracking/joint_target_clipped_frac",
    "act_clip_joint_max": "1_tracking/joint_target_clipped_frac_worst_joint",
}

for _key in END_KEYS:
    TB_TAGS[_key + "_count"] = "1_episode_end/" + _key + "_count"
    TB_TAGS[_key + "_fraction"] = "1_episode_end/" + _key + "_fraction"
for _key in END_ERROR_KEYS:
    TB_TAGS[_key] = "1_episode_end/" + _key


def _hms(seconds: float) -> str:
    s = int(max(seconds, 0))
    return f"{s // 3600:02d}:{s % 3600 // 60:02d}:{s % 60:02d}"


def _rss_gb() -> float:
    with open("/proc/self/status") as f:
        return next(int(line.split()[1]) for line in f if line.startswith("VmRSS")) / 2**20


def print_progress(r: dict, n_done: float, steps_per_s: float, elapsed_s: float, eta_s: float, last_ckpt: str):
    width, pad = 80, 34
    policy = r["iteration"] > args.wm_only_iters
    title = f"Learning iteration {r['iteration']}/{args.iterations}  ({'world model + policy' if policy else 'world-model warm-up'})"
    free, total = torch.cuda.mem_get_info()
    lines = [("World model loss / 8-step error", f"{r['wm_loss']:.4f} / {r['wm_err8']:.4f}")]
    if policy:
        lines += [("Policy loss / grad norm (max)", f"{r['pi_loss']:.3f} / {r['pi_gradnorm']:.3f} ({r['pi_gradnorm_max']:.3f})"),
                  ("Critic loss", f"{r['v_loss']:.4f}"),
                  ("Critic V(s_H) mean / max", f"{r['v_end_mean']:.2f} / {r['v_end_max']:.2f} "
                   f"({100 * r['v_end_over']:.1f}% above the max return {G_MAX:.0f})"),
                  ("Imagined reward / survival", f"{r['imag_rew']:.3f} / {r['imag_survival']:.3f}"),
                  ("Action loop gain median / max", f"{r['a_gain_med']:.2f} / {r['a_gain_max']:.2f}")]  # fmt: skip
    else:
        lines.append(("Policy updates", f"start after iteration {args.wm_only_iters}"))
    if dr.terms:
        lines.append(("DR range scale (mean of terms)", f"{100 * r['dr_scale']:.0f}%"))
    if r["sim_nonfinite"]:
        lines.append(("Diverged sim states (reset)", f"{r['sim_nonfinite']} in this window"))
    lines.append(("Sim reward per step", f"{r['sim_rew']:.3f}"))
    lines.append(("Smoothness penalty / tracking", f"{100 * r['smooth_pen_frac']:.1f}% (sum qdd^2 {r['joint_acc']:.3g})"))
    lines.append(("Error root / body pos, joints", f"{1e3 * r['err_anchor_pos']:.0f} mm / {1e3 * r['err_body_pos']:.0f} mm, "
                  f"{r['err_joint_pos']:.3f} rad"))
    if mdp.foot_pts is not None:
        lines.append(("Steps with feet < 2 cm apart", f"{100 * r['feet_close']:.2f}%"))
    if CLIP_KEYS:
        lines.append(("Joint targets at the limits", f"{100 * r['act_clip_frac']:.2f}% (most: {CLIP['worst']} "
                      f"{100 * r['act_clip_joint_max']:.1f}%)"))
    if n_done:
        lines += [("Mean episode length", f"{r['ep_len']:.1f} steps ({r['ep_len'] * CONTROL_DT:.1f} s)"),
                  ("Mean episode return (normalized)", f"{r['ep_ret_norm']:.3f}"),
                  ("Failure terminations", f"{100 * r['term_frac']:.0f}% of {n_done:.0f} finished")]  # fmt: skip
        lines.append(("End counts: fail / XY / clip / time",
                      " / ".join(str(round(r[k + "_count"])) for k in END_KEYS)))
    else:
        lines.append(("Episodes", "none finished in this window"))
    footer = [("Sim steps", f"{r['sim_steps']:,}"),
              ("Speed", f"{r['it_per_s']:.2f} it/s, {steps_per_s:,.0f} sim steps/s"),
              ("Learning rate", f"{r['lr']:.2e}"),
              ("GPU memory" + (" (rank 0)" if WORLD > 1 else ""), f"torch {torch.cuda.memory_reserved() / 2**30:.1f} GB, device {(total - free) / 2**30:.1f}/{total / 2**30:.1f} GB used"),
              ("Host RAM (RSS)", f"{_rss_gb():.1f} GB"),
              ("Last checkpoint", last_ckpt),
              ("Time elapsed", _hms(elapsed_s)),
              ("ETA", _hms(eta_s))]  # fmt: skip
    out = ["#" * width, " " * max((width - len(title)) // 2, 0) + f"\033[1m{title}\033[0m", ""]
    out += [f"{k + ':':>{pad}} {v}" for k, v in lines] + ["-" * width] + [f"{k + ':':>{pad}} {v}" for k, v in footer]
    print("\n".join(out), flush=True)


def wm_update():
    """State loss per step and 8-step error; with the contact head also its BCE per step and accuracy."""
    w = buffer.sample_windows(args.wm_batch, args.wm_window)
    c_bce = c_acc = None
    if CONTACT_HEAD:
        S_hat, logits = wm_rollout_contact(w["s"], w["a"], w["a_prev"], w["xi"])
        c_bce, c_acc = contact_loss(logits, w["contact"], w["mask"])
    else:
        S_hat = wm_rollout(w["s"], w["a"], w["a_prev"], w["xi"])
    loss, e_last = wm_err(S_hat, w["s1"], w["mask"])
    total = loss + args.wm_contact_weight * c_bce if CONTACT_HEAD else loss
    opt_wm.zero_grad(set_to_none=True)
    total.backward()
    sync_grads(wm)
    clip_finite_grads(wm, 1.0)
    opt_wm.step()
    m = w["mask"][:, -1]
    e8 = (e_last.detach() * m).sum() / m.sum().clamp(min=1)
    if CONTACT_HEAD:
        return loss.detach() / args.wm_window, e8, c_bce.detach() / args.wm_window, c_acc.detach()
    return loss.detach() / args.wm_window, e8, None, None


WM_VAL_GROUPS = {"friction": lambda xi: xi[:, 0], "com_offset": lambda xi: xi[:, 30:33].norm(dim=-1)}
for _t, _sl in (("pd", KP), ("mass", MASS), ("armature", ARMATURE), ("joint_friction", JOINT_FRICTION), ("delay", DELAY)):
    if _t in dr.terms:
        WM_VAL_GROUPS[_t] = lambda xi, _sl=_sl: xi[:, _sl].mean(-1)
if "contact" in dr.terms:
    WM_VAL_GROUPS["contact"] = lambda xi: xi[:, CONTACT]


@torch.no_grad()
def wm_validate() -> dict[str, float]:
    """Open-loop error of the world model over buffer windows of --wm_val_steps steps, driven by the recorded
    actions: the normalized error (wm_err8's unit) and root position [m] / joint position [rad] errors at a few
    steps, and the last step's normalized error in the lowest and highest third of each xi group (windows cut by
    an episode end or a push before their last step left out). With contact labels also the last step's error of
    windows with and without a foot touching down or lifting off, and with the contact head its open-loop
    accuracy, over all steps and over the steps where a foot's contact switches."""
    K, B = args.wm_val_steps, args.wm_val_batch
    w = buffer.sample_windows(B, K)
    S = unflatten_state(w["s"][:, 0])
    errs, logits = [], []
    for j in range(K):
        if CONTACT_HEAD:
            S, c = wm.step_contact(S, w["a"][:, j], normalize_xi(w["xi"][:, j]), w["a_prev"][:, j])
            logits.append(c)
        else:
            S = wm.step(S, w["a"][:, j], normalize_xi(w["xi"][:, j]), w["a_prev"][:, j])
        errs.append(wm.state_error(S, unflatten_state(w["s1"][:, j])))
    err = torch.stack(errs, 1)
    std = torch.maximum(wm.out_norm.std(), ERR_FLOOR)
    e = ((err / std) ** 2).mean(-1)
    pos = err[..., 0:3].norm(dim=-1)
    q = err[..., 12:41].abs().mean(-1)
    m = w["mask"]
    out = {"valid_frac_last": float(m[:, -1].mean())}
    for k in sorted({1, 8, 16, K} & set(range(1, K + 1))):
        mk = m[:, k - 1]
        n = mk.sum().clamp(min=1)
        out[f"err_step{k}"] = float((e[:, k - 1] * mk).sum() / n)
        out[f"root_pos_m_step{k}"] = float((pos[:, k - 1] * mk).sum() / n)
        out[f"joint_pos_rad_step{k}"] = float((q[:, k - 1] * mk).sum() / n)
    if "contact" in w:
        contact = w["contact"]
        switch = torch.cat((torch.zeros_like(contact[:, :1]), (contact[:, 1:] != contact[:, :-1]).float()), 1)
        if CONTACT_HEAD:
            hit = ((torch.stack(logits, 1) > 0).float() == contact).float()
            for k in sorted({1, 8, 16, K} & set(range(1, K + 1))):
                mk = m[:, k - 1, None].expand_as(hit[:, k - 1])
                out[f"contact_acc_step{k}"] = float((hit[:, k - 1] * mk).sum() / mk.sum().clamp(min=1))
            ms = switch * m[..., None]
            out["contact_acc_at_switch"] = float((hit * ms).sum() / ms.sum().clamp(min=1))
        ok = m[:, -1] > 0
        any_switch = switch.amax((1, 2)) > 0
        out["contact_switch_window_frac"] = float((any_switch & ok).sum() / ok.sum().clamp(min=1))
        for name, sel in (("switch", any_switch), ("no_switch", ~any_switch)):
            if (sel & ok).sum() >= 30:
                out[f"err_step{K}_contact_{name}"] = float(e[sel & ok, -1].mean())
    ok = m[:, -1] > 0
    if ok.sum() < 30:
        return out
    e_last, xi0 = e[ok, -1], w["xi"][ok, 0]
    for name, fn in WM_VAL_GROUPS.items():
        x = fn(xi0)
        lo_q, hi_q = torch.quantile(x, torch.tensor([1 / 3, 2 / 3], device=dev))
        if float(x.max() - x.min()) < 1e-6 or float(hi_q - lo_q) < 1e-6:
            continue
        out[f"err_step{K}_{name}_low"] = float(e_last[x <= lo_q].mean())
        out[f"err_step{K}_{name}_high"] = float(e_last[x >= hi_q].mean())
    return out


def sample_valid_starts(B: int):
    if args.start_sampling == "oversample":
        age, env_id, f = buffer.sample_start_frames(4 * B)
        ok = f + HZ <= motion.clip_end[motion.clip_id[f]]
        idx = torch.topk(ok.float() + torch.rand(ok.shape, device=dev), B, sorted=True).indices
        idx = torch.where(ok[idx], idx, idx[:1])
        return buffer.starts_at(age[idx], env_id[idx], Hh)
    starts, hists, n = [], [], 0
    while n < B:
        s, h = buffer.sample_starts(2 * B, Hh)
        f = s["f"]
        ok = f + HZ <= motion.clip_end[motion.clip_id[f]]
        idx = ok.nonzero(as_tuple=False).squeeze(-1)[: B - n]
        starts.append({k: v[idx] for k, v in s.items()}), hists.append({k: v[idx] for k, v in h.items()})
        n += len(idx)
    cat = lambda ds: {k: torch.cat([d[k] for d in ds]) for k in ds[0]}  # noqa: E731
    return cat(starts), cat(hists)


PROFILE = bool(int(os.environ.get("SM_PROFILE", "0")))
TRACE_AT = int(os.environ.get("SM_TRACE", "0"))


def write_trace(tracer, at: int):
    path = os.path.join(args.log_dir, f"trace_it{at}")
    tracer.export_chrome_trace(path + ".json")
    ka = tracer.key_averages()
    tables = [ka.table(sort_by=k, row_limit=40) for k in ("self_device_time_total", "self_cpu_time_total", "cpu_time_total")]
    with open(path + ".txt", "w") as fh:
        fh.write("\n\n".join(tables))
    print(f"[trace] iterations {at}-{at + 2}: {path}.json, {path}.txt", flush=True)


def policy_update():
    global policy_pitch
    if PROFILE:
        torch.cuda.synchronize(); tq0 = time.time()
    s, h = sample_valid_starts(args.pi_batch)
    S = unflatten_state(s["s"])
    xi, f, a_prev = s["xi"], s["f"], s["a_prev"]
    xi_n = normalize_xi(xi)
    global imu_bias
    if PITCH_DR:
        policy_pitch = torch.empty(args.pi_batch, device=dev).uniform_(-PITCH_DR, PITCH_DR)
    if IMU_BIAS:
        imu_bias = sample_imu_bias(args.pi_batch)
    with torch.no_grad():
        o_hist = mdp.obs(unflatten_state(h["s"]), h["a_prev"], h["xi"], h["f"])
        if PITCH_DR:
            o_hist = perturb_obs(o_hist, policy_pitch[:, None])
        if IMU_BIAS:
            o_hist = bias_imu(o_hist, imu_bias)
    o_hist = mdp.add_noise(o_hist)
    est_loss = torch.zeros((), device=dev)
    if args.vel_est:
        if args.vel_est_target == "window":
            p_hist = unflatten_state(h["s"])[0]
            v_target = (S[0] - p_hist[:, 0]) / ((Hh - 1) * CONTROL_DT)
        else:
            v_target = S[2]
        est_loss = F.mse_loss(pi.estimate_vel(o_hist), mat_vec(S[1].transpose(-1, -2), v_target))
    if args.bias_est:
        est_loss = est_loss + F.mse_loss(pi.estimate_bias(o_hist), xi_n[:, BIAS_EST_XI])
    set_requires_grad(wm, False)
    set_requires_grad(critic, False)
    B = args.pi_batch
    f_seq = f + torch.arange(HZ + 1, device=dev).unsqueeze(-1)
    z = goal_latents(f_seq[:HZ]).unbind(0)
    S0 = S
    Ss, As, Aps = [], [], []
    for t in range(HZ):
        Aps.append(a_prev)
        S, a_prev, o_hist, f = imag_step(S, o_hist, a_prev, f, xi, xi_n, z[t])
        Ss.append(S), As.append(a_prev)
    flat = lambda xs: torch.stack(xs).flatten(0, 1)  # noqa: E731  (H*B, ...)
    S_all = tuple(flat([St[i] for St in Ss]) for i in range(6))
    f_all = f_seq[1:].flatten()
    qd_prev = flat([S0[5]] + [St[5] for St in Ss[:-1]])
    r, d = reward_term(S_all, f_all, flat(As), flat(Aps), qd_prev)
    r, d = r.view(HZ, B), d.view(HZ, B)
    alive = survival(d)
    c_t = torch.cat((torch.ones(1, B, device=dev), alive[:-1]), 0)
    disc = args.gamma ** torch.arange(HZ, device=dev, dtype=torch.float32).unsqueeze(-1)
    J = (disc * c_t * r).sum(0)
    c = alive[-1]
    r_sum = (c_t * r).detach().sum(0)
    rews, dones = r.detach(), d.detach()
    v_end = torch.zeros(B, device=dev)
    if not args.no_critic:
        v_end = critic(critic_input_c(S, f, xi_n))
        J = J + (args.gamma**HZ) * c * v_end.clamp(-G_MAX, G_MAX)
        v_end = v_end.detach()
    loss = -J.mean() + args.vel_est_weight * est_loss
    if PROFILE:
        torch.cuda.synchronize(); tq1 = time.time()
    opt_pi.zero_grad(set_to_none=True)
    loss.backward()
    sync_grads(pi)
    if PROFILE:
        torch.cuda.synchronize(); tq2 = time.time()
    gn = nn.utils.clip_grad_norm_(pi.parameters(), 1.0)
    nn.utils.clip_grad_value_(pi.parameters(), 0.1)
    opt_pi.found_inf = (~torch.isfinite(gn)).float()
    opt_pi.step()
    set_requires_grad(wm, True)
    set_requires_grad(critic, True)
    v_mse = torch.zeros((), device=dev)
    if not args.no_critic:
        with torch.no_grad():
            S_c = tuple(torch.cat((S0[i].unsqueeze(0), torch.stack([St[i].detach() for St in Ss])), 0).flatten(0, 1) for i in range(6))
            xi_c = xi_n.unsqueeze(0).expand(HZ + 1, -1, -1).flatten(0, 1)
            X = critic_input_c(S_c, f_seq.flatten(), xi_c).view(HZ + 1, B, -1)
        critic.norm.update(X)
        with torch.no_grad():
            X.sub_(critic.norm.mean).div_(critic.norm.std())
            targets = critic_targets(X, rews, dones)
        Xf, Yf, Wf = X[:-1].reshape(-1, X.shape[-1]), targets.reshape(-1), c_t.detach().reshape(-1)
        n = Xf.shape[0]
        mb = n // args.critic_minibatches
        for _ in range(args.critic_epochs):
            perm = torch.randperm(n, device=dev)
            for i in range(args.critic_minibatches):
                idx = perm[i * mb : (i + 1) * mb]
                y, w = Yf[idx], Wf[idx]
                v_loss, v = critic_loss(Xf[idx], y, w)
                opt_v.zero_grad(set_to_none=True)
                v_loss.backward()
                sync_grads(critic)
                clip_finite_grads(critic, 1.0)
                opt_v.step()
        v_mse = (w * (v.detach() - y) ** 2).sum() / w.sum().clamp(min=1e-6)
        with torch.no_grad():
            torch._foreach_lerp_(CRITIC_EMA[0], CRITIC_EMA[1], args.critic_tau)
    if PROFILE:
        torch.cuda.synchronize()
        print(f"[prof] imagine fwd {1e3*(tq1-tq0):.0f} ms | bwd {1e3*(tq2-tq1):.0f} ms | critic {1e3*(time.time()-tq2):.0f} ms", flush=True)
    v_stats = (v_end.mean(), v_end.max(), (v_end > G_MAX).float().mean())
    return loss.detach(), v_mse, (r_sum / HZ / MAX_STEP_REWARD).mean(), gn.detach(), c.mean().detach(), *v_stats


def a_prev_gain(n: int = 256) -> torch.Tensor:
    """Largest singular value of da_t / da_{t-1} through the newest observation, at n buffer states:
    above 1 the imagined action loop (and its BPTT gradient) can grow from step to step."""
    s, h = buffer.sample_starts(n, Hh)
    with torch.no_grad():
        o = mdp.add_noise(mdp.obs(unflatten_state(h["s"]), h["a_prev"], h["xi"], h["f"]))
    x = o[:, -1, OBS_A_PREV : OBS_A_PREV + 29].clone().requires_grad_(True)
    newest = torch.cat((o[:, -1, :OBS_A_PREV], x, o[:, -1, OBS_A_PREV + 29 :]), -1)
    a = pi(torch.cat((o[:, :-1], newest.unsqueeze(1)), 1), policy_goal(s["f"]))
    rows = torch.eye(29, device=dev).unsqueeze(1).expand(29, n, 29)
    jac = torch.autograd.grad(a, x, rows, is_grads_batched=True)[0].transpose(0, 1)
    return torch.linalg.matrix_norm(jac, ord=2)


sim_cfg = make_sim(dev, args)
with launch_simulation(sim_cfg, args):
    dr_scale = curriculum_scale(dr.terms, dr_curriculum, args.dr_ramp, start_it, late_ramp=args.dr_late_ramp)
    env = TrackingSim(sim_cfg, args.num_envs, motion, mdp, gamma=args.gamma, dr=dr, dr_scale=dr_scale,
                      reset_a_prev=args.reset_a_prev, reset_temp=args.reset_temp,
                      contact_labels=args.wm_contact_labels)
    set_xi_offset_scale(env.offset_half)
    mdp.set_height_termination_progress(curr.height_termination, start_it)
    buffer = ReplayBuffer(args.buffer_steps, args.num_envs, dev, xi_dim=dr.xi_dim, contact=args.wm_contact_labels)
    obs_hist = torch.zeros(args.num_envs, Hh, OBS_DIM, device=dev)
    collect_pitch = torch.zeros(args.num_envs, device=dev)
    collect_imu = sample_imu_bias(args.num_envs) if IMU_BIAS else None
    CLIP = {"sum": torch.zeros(29, device=dev), "n": 0, "worst": "-"}

    @torch.no_grad()
    def collect(n_steps: int, stats: dict):
        global obs_hist, sim_steps, policy_pitch, imu_bias, collect_imu
        for _ in range(n_steps):
            S = env.state()
            if PITCH_DR:
                fresh_pitch = torch.empty(args.num_envs, device=dev).uniform_(-PITCH_DR, PITCH_DR)
                collect_pitch.copy_(torch.where(env.ep_step == 0, fresh_pitch, collect_pitch))
                policy_pitch = collect_pitch
            if IMU_BIAS:
                new, keep = sample_imu_bias(args.num_envs), env.ep_step > 0
                collect_imu = {k: torch.where(keep.view(-1, *[1] * (v.dim() - 1)), v, new[k]) for k, v in collect_imu.items()}
                imu_bias = collect_imu
            o = mdp.add_noise(policy_obs(S, env.a_prev, env.xi, env.f))
            fresh = env.ep_step == 0
            obs_hist = torch.where(fresh[:, None, None], o.unsqueeze(1).expand_as(obs_hist), torch.cat((obs_hist[:, 1:], o.unsqueeze(1)), 1))
            g = policy_goal(env.f)
            pi.obs_norm.update(o)
            pi.goal_norm.update(g)
            a = pi(obs_hist, g)
            a = torch.clamp(a + args.action_noise * torch.randn_like(a), -ACTION_CLIP, ACTION_CLIP)
            if CLIP_KEYS:
                tgt = mdp.default_q + env.xi[:, 1:30] + mdp.alpha * a
                CLIP["sum"] += ((tgt < mdp.kin.q_lo) | (tgt > mdp.kin.q_hi)).float().mean(0)
                CLIP["n"] += 1
            out = env.step(a, S)
            buffer.add(out)
            if not (wm.in_norm.frozen and wm.out_norm.frozen):
                x_in, x_out = wm_norm_inputs(out["s"], out["s1"], out["a"], out["xi"], out["a_prev"])
                wm.in_norm.update(x_in)
                wm.out_norm.update(x_out)
            sim_steps += args.num_envs * WORLD
            stats["r"].append(out["r"].mean() / MAX_STEP_REWARD)
            for k in STEP_KEYS:
                stats[k].append(out["terms"][k].mean())
            for k in END_KEYS:
                stats[k].append(out["terms"][k].sum())
            xy_cut = out["root_xy_truncated"]
            for key, error_key in zip(END_ERROR_KEYS, ("root_xy_error", "err_body_pos", "err_joint_pos")):
                stats[key].append(torch.where(xy_cut, out["terms"][error_key], 0.0).sum())
            if "ep_len" in out:
                stats["ep_len"].append(out["ep_len"].mean())
                stats["ep_ret"].append(out["ep_ret_norm"].mean())
                stats["term"].append(out["term"].float().sum())
                stats["done"].append(out["done"].float().sum())

    saver = {"thread": None, "error": None}

    def write_checkpoint(ck: dict, path: str):
        try:
            last = os.path.join(args.log_dir, "last.pt")
            torch.save(ck, last + ".tmp")
            os.replace(last + ".tmp", last)
            small = {k: ck[k] for k in ("pi", "wm", "iteration", "wall_time", "sim_steps", "args", "saved_at")}
            torch.save(small, path + ".tmp")
            os.replace(path + ".tmp", path)
            print(f"Saved checkpoint {path} (and last.pt)", flush=True)
        except BaseException as e:
            saver["error"] = e

    def wait_checkpoint():
        """Wait until the checkpoint being written is on disk."""
        if saver["thread"] is not None:
            saver["thread"].join()
            saver["thread"] = None
        if saver["error"] is not None:
            raise RuntimeError("Writing the checkpoint failed") from saver["error"]

    def save_checkpoint(n_it: int) -> str:
        """Snapshot the training state to host memory; a background thread writes it while training goes on."""
        path = os.path.join(args.log_dir, f"ckpt_{n_it:06d}.pt")
        if not MAIN:
            return path
        wait_checkpoint()
        ck = {"wm": wm.state_dict(), "pi": pi.state_dict(), "critic": critic.state_dict(), "critic_targ": critic_targ.state_dict(),
              "opt_wm": opt_wm.state_dict(), "opt_pi": opt_pi.state_dict(), "opt_v": opt_v.state_dict(), "iteration": n_it,
              "wall_time": time.time() - t_start, "sim_steps": sim_steps, "args": vars(args),
              "saved_at": time.strftime("%Y-%m-%d %H:%M:%S")}  # fmt: skip
        saver["thread"] = threading.Thread(target=write_checkpoint, args=(to_host(ck), path), name="checkpoint")
        saver["thread"].start()
        return path

    tb_url = os.environ.get("SUPERMIMIC_TB_URL")
    if MAIN:
        envs = f"{args.num_envs} envs" + (f" per GPU x {WORLD} GPUs = {args.num_envs * WORLD}" if WORLD > 1 else "")
        on = lambda group: [(f.name, getattr(group, f.name)) for f in fields(group) if getattr(group, f.name).on]  # noqa: E731
        weights = [(n, t.weight) for n, t in on(task.rewards) if t.weight]
        print("=" * 80)
        print(f" SuperMimic training | task {args.task} (supermimic/train_cfg.py) | robot {args.robot} | {torch.cuda.get_device_name(0)}")
        print(f" Motion {args.motion_dir}: {num_clips} clips, {num_frames} frames" + (f" (split over {WORLD} GPUs)" if WORLD > 1 else ""))
        print(f" Tracking: {len(kin.tracked_idx)} bodies, goal {GOAL_DIM} ({K} frames), lr decay over {args.lr_decay_iters} iterations")
        print(" Rewards: " + ", ".join(f"{n} {w:g}" for n, w in weights if w > 0))
        print("   penalties: " + ", ".join(f"{n} {w:g}" for n, w in weights if w < 0))
        if mdp.cfg.penalty_start != (1.0, 1.0, 1.0):
            s = mdp.cfg.penalty_start
            print(f"   penalty curriculum: action_rate, joint_acc, feet_acc and support x{s[0]:g}, torque x{s[1]:g}, torque_limit x{s[2]:g} "
                  f"until iteration {PEN_HOLD}, full at {PEN_HOLD + PEN_RAMP}")
        print(" Terminations: " + (", ".join(f"{n} {t.threshold:g}" + (" (vector)" if t.params.get("vector") else "")
                                             for n, t in on(task.terminations)) or "none"))  # fmt: skip
        print(f" {envs} | iterations {start_it} -> {args.iterations} | world-model warm-up until {args.wm_only_iters}"
              f" | checkpoint every {args.ckpt_every}")
        if mdp.foot_pts is not None:
            rc, gap_ref = mdp.cfg, mdp.feet_gap_ref
            print(f" Reference feet gap: min {1e3 * gap_ref.min():.0f} mm, < 2 cm in {100 * (gap_ref < 0.02).float().mean():.1f}% of frames"
                  + (f" | clearance penalty {-rc.w_feet_clearance:g}/m below reference - {100 * rc.feet_clear_margin:g} cm, "
                     f"clipped to [{100 * rc.feet_clear_min:g}, {100 * rc.feet_clear_max:g}] cm" if rc.w_feet_clearance else ""))
        if mdp.support is not None:
            rc, st = mdp.cfg, mdp.support.stats
            print(f" Reference support: sole down L/R {100 * st['low'][0]:.1f}/{100 * st['low'][1]:.1f}% (single support "
                  f"{100 * st['single'][0]:.1f}/{100 * st['single'][1]:.1f}%, double {100 * st['double']:.1f}%, flight "
                  f"{100 * st['flight']:.1f}%), also slow {100 * st['slow'][0]:.1f}/{100 * st['slow'][1]:.1f}% | lift "
                  f"{rc.w_support_lift:g} where down (double support x{rc.support_double_lift_scale:g}), slide "
                  f"{rc.w_support_slide:g} where down and slow, ramps {1e3 * rc.support_transition:.0f} ms"
                  + (f" | flat {rc.w_support_flat:g} beyond {rc.support_flat_tol:g} rad tilt" if rc.w_support_flat else "")
                  + (f" | COM over support {rc.w_support_com:g} (std {100 * rc.support_com_std:g} cm)" if rc.w_support_com else ""))
        print(f" Joint dynamics: {args.dynamics}")
        print(" Domain randomization: friction, joint offsets, pelvis COM (Tiangong3)" + (f" + {describe(dr.terms)} (xi {dr.xi_dim})" if dr.terms else "")
              + (f"; ranges set by the task: {', '.join(f'{k} {v}' for k, v in dr_params.items())}" if dr_params else ""))
        if curr.height_termination.on:
            hc = curr.height_termination
            print(f" Height termination curriculum: root {hc.root_height:g} -> {mdp.cfg.term_height:g} m, "
                  f"feet {hc.feet_z:g} -> {mdp.cfg.term_feet_z:g} m, iterations {hc.start} to {hc.end}")
        if dr_curriculum:
            print(f"   curriculum: + {describe(dr.terms - LATE_TERMS) or '-'} from iteration {dr_curriculum[0]}, "
                  f"to {dr_cur.end}; + {describe(dr.terms & LATE_TERMS) or '-'} "
                  f"from {dr_cur.late_start} to {dr_cur.late_end}; now {describe_scale(dr_scale)}")
        if args.leg_effort_caps:
            print(f" Leg torque ceilings (Nm, hip pitch/roll/yaw, knee pitch): {args.leg_effort_caps}")
        print(f" Stabilization: action inputs normalized by {args.act_norm}, actions "
              f"{'soft-clipped' if args.act_soft_clip else 'hard-clipped'} at {ACTION_CLIP:.0f}, reset a_prev "
              f"{args.reset_a_prev}{', a_prev detached in imagination' if args.detach_a_prev else ''}, critic "
              f"{'LayerNorm, ' if args.critic_layer_norm else ''}target EMA {args.critic_tau}, values clamped to +-{G_MAX:.0f}")
        crit_freeze = (f"after {args.critic_norm_iters} policy updates" if args.critic_norm_iters
                       else f"after ~{2e8 / (4096 * (HZ + 1)):.0f} policy updates")
        print(f" Algorithm: goal frames every {args.goal_stride} ({(1 + (K - 1) * args.goal_stride) * CONTROL_DT:.2f} s ahead), "
              f"world model {args.wm_param} with {args.wm_loss} loss"
              + (f" (nominal errors {', '.join(f'{x:g}' for x in args.wm_nominal_error)})" if args.wm_loss == "bryson" else "")
              + f", critic normalizer frozen {crit_freeze}, joint-limit gradient {args.joint_limit_grad}, "
              f"imagination starts by {args.start_sampling}" + (", joint-limit clipping logged" if CLIP_KEYS else ""))
        if args.wm_contact_labels:
            print(f" Foot contact: simulated labels (> {env.feet_contact_force:.0f} N) in the replay buffer; "
                  + (f"world-model contact head with loss weight {args.wm_contact_weight:g}" if CONTACT_HEAD else "no contact head"))
        if args.motion_exclude or args.reset_temp != 25.0:
            print(f" Motions excluded by {args.motion_exclude!r}" if args.motion_exclude else " All motions",
                  f"| reset sampling temperature {args.reset_temp:g}")
        if args.resume:
            print(f" Resumed from {args.resume} (task {ck_task}) at iteration {start_it}")
        print(" Root XY collection truncation: " +
              (f"{mdp.cfg.trunc_root_xy:g} m for {mdp.cfg.trunc_root_xy_min_steps} consecutive steps; bootstrap retained"
               if mdp.cfg.trunc_root_xy else "off"))
        print(f" Logs {args.log_dir}" + (f" | TensorBoard {tb_url}" if tb_url else ""))
        print(" Ctrl+C: stop after the current iteration and save a checkpoint; twice: quit at once")
        print("=" * 80, flush=True)

    stats = {"r": [], "ep_len": [], "ep_ret": [], "term": [], "done": [], **{k: [] for k in STEP_KEYS + END_KEYS + END_ERROR_KEYS}}
    nonfinite_logged = 0
    mdp.set_penalty_progress(penalty_progress(start_it))
    if MAIN:
        print(f"Collecting {args.warmup_steps} warm-up steps; the first iterations compile kernels with torch.compile...", flush=True)
    collect(args.warmup_steps, stats)
    log_f = tb = None
    if MAIN:
        csv_path = os.path.join(args.log_dir, "train_log.csv")
        header = ",".join(CSV_FIELDS) + "\n"
        new_csv = not os.path.isfile(csv_path)
        if start_it and not new_csv:
            with open(csv_path) as fh:
                lines = fh.readlines()
            rows = [ln for ln in lines[1:] if ln.split(",")[0].isdigit() and int(ln.split(",")[0]) <= start_it]
            if lines and (lines[0] != header or len(rows) != len(lines) - 1):
                with open(csv_path + ".tmp", "w") as fh:
                    fh.writelines([header] + rows)
                os.replace(csv_path + ".tmp", csv_path)
        log_f = open(csv_path, "a")
        if start_it == 0 or new_csv:
            log_f.write(header)
        tb = SummaryWriter(os.path.join(args.log_dir, "tensorboard"), purge_step=start_it or None, flush_secs=10)
        tc = mdp.cfg
        tb.add_text("0_config/root_xy_truncation",
                    f"enabled={bool(tc.trunc_root_xy)}, threshold_m={tc.trunc_root_xy}, "
                    f"min_steps={tc.trunc_root_xy_min_steps}; collection only, bootstrap retained", start_it)
        tb.add_scalar("0_config/root_xy_truncation_enabled", int(bool(tc.trunc_root_xy)), start_it)
        tb.add_scalar("0_config/root_xy_truncation_threshold_m", tc.trunc_root_xy, start_it)
        tb.add_scalar("0_config/root_xy_truncation_min_steps", tc.trunc_root_xy_min_steps, start_it)
    t_start = time.time() - wall_offset
    t_session = t_log = time.time()
    steps_log = sim_steps
    step_acc = 0.0
    agg = {"wm": [], "wm8": [], "pi": [], "v": [], "ir": [], "gn": [], "surv": [], "vm": [], "vx": [], "vo": []}
    if CONTACT_HEAD:
        agg |= {"wmc": [], "wmca": []}
    done_it = saved_it = start_it
    last_ckpt = "none yet"
    tracer = None
    for it in range(start_it, args.iterations):
        if stop_requested():
            break
        if TRACE_AT and it == TRACE_AT and MAIN:
            tracer = torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA])
            tracer.start()
        if it == args.wm_only_iters and it > start_it and MAIN:
            print(f"World-model warm-up done; policy and critic updates start at iteration {it + 1} (first ones compile kernels).", flush=True)
        scale = curriculum_scale(dr.terms, dr_curriculum, args.dr_ramp, it, late_ramp=args.dr_late_ramp)
        if scale != dr_scale:
            env.set_dr_scale(scale)
            if MAIN:
                print(f"Domain randomization ranges at iteration {it}: {describe_scale(scale)}", flush=True)
            dr_scale = scale
        mdp.set_height_termination_progress(curr.height_termination, it)
        pen_progress = penalty_progress(it)
        mdp.set_penalty_progress(pen_progress)
        lr = lr_at(it)
        for o in (opt_wm, opt_pi, opt_v):
            for gparam in o.param_groups:
                gparam["lr"] = lr
        step_acc += 1.0 / args.utd
        n = int(step_acc)
        step_acc -= n
        prof = PROFILE and it % 20 == 0 and it > args.wm_only_iters + 5
        if prof:
            torch.cuda.synchronize(); tp0 = time.time()
        with torch.profiler.record_function("collect"):
            collect(n, stats)
        if prof:
            torch.cuda.synchronize(); tp1 = time.time()
        with torch.profiler.record_function("wm_updates"):
            for _ in range(args.wm_batches):
                l, e8, cb, ca = wm_update()
        if prof:
            torch.cuda.synchronize(); tp2 = time.time()
        agg["wm"].append(l), agg["wm8"].append(e8)
        if CONTACT_HEAD:
            agg["wmc"].append(cb), agg["wmca"].append(ca)
        if MAIN and args.wm_val_every and (it + 1) % args.wm_val_every == 0 and buffer.size >= args.wm_val_steps:
            val = wm_validate()
            for k, v in val.items():
                tb.add_scalar(f"2_world_model_validation/{k}", v, it + 1)
            kl = args.wm_val_steps
            sw, nsw = val.get(f"err_step{kl}_contact_switch"), val.get(f"err_step{kl}_contact_no_switch")
            print(f"[wm val] it {it + 1}: err step 1/8/{kl} = " + " / ".join(
                f"{val[f'err_step{k}']:.3g}" for k in sorted({1, 8, kl} & set(range(1, kl + 1))))
                  + f", root pos {1e3 * val[f'root_pos_m_step{kl}']:.0f} mm, valid {100 * val['valid_frac_last']:.0f}%"
                  + (f", err with / without contact switch {sw:.3g} / {nsw:.3g}" if sw is not None and nsw is not None else "")
                  + (f", contact acc step {kl} {100 * val[f'contact_acc_step{kl}']:.1f}% (at switches "
                     f"{100 * val['contact_acc_at_switch']:.1f}%)" if CONTACT_HEAD else ""), flush=True)
        if it >= args.wm_only_iters:
            with torch.profiler.record_function("policy_update"):
                pl, vl, ir, gn, surv, vm, vx, vo = policy_update()
            if prof:
                torch.cuda.synchronize(); tp3 = time.time()
                print(f"[prof] collect {1e3*(tp1-tp0):.0f} ms ({n} steps) | wm {1e3*(tp2-tp1):.0f} ms | policy+critic {1e3*(tp3-tp2):.0f} ms", flush=True)
            agg["pi"].append(pl), agg["v"].append(vl), agg["ir"].append(ir), agg["gn"].append(gn), agg["surv"].append(surv)
            agg["vm"].append(vm), agg["vx"].append(vx), agg["vo"].append(vo)
        done_it = it + 1
        STOP["save"] = True
        if tracer is not None and done_it == TRACE_AT + 3:
            torch.cuda.synchronize()
            tracer.stop()
            write_trace(tracer, TRACE_AT)
            tracer = None
        if it == start_it and MAIN:
            print(f"First iteration done after {time.time() - t_session:.0f} s; progress is printed every {args.log_every} iterations.", flush=True)
        if done_it % args.log_every == 0:
            mean = lambda x: float(sum(x) / max(len(x), 1))  # noqa: E731
            total = lambda x: float(sum(x))  # noqa: E731
            top = lambda x: max(x, default=0.0)  # noqa: E731
            now = time.time()
            ips = args.log_every / (now - t_log)
            sps = (sim_steps - steps_log) / (now - t_log)
            t_log, steps_log = now, sim_steps
            gain = a_prev_gain() if it >= args.wm_only_iters else torch.zeros(1, device=dev)
            window = stats | agg | {"gain": [gain.median(), gain.max()]}
            flat = torch.stack([v for x in window.values() for v in x]).tolist()
            host, i = {}, 0
            for k, x in window.items():
                host[k], i = flat[i : i + len(x)], i + len(x)
            vals = [mean(host[k]) for k in ("wm", "wm8", "pi", "v", "ir", "gn", "surv")] + [mean(host["r"])]
            vals += [mean(host["vm"]), mean(host["vo"]), host["gain"][0]] + [mean(host[k]) for k in STEP_KEYS]
            maxes = [top(host["vx"]), top(host["gn"]), host["gain"][1]]
            n_nonfinite_total = env.n_nonfinite
            pooled = [total(host["ep_len"]), total(host["ep_ret"]), float(len(host["ep_len"])), total(host["term"]), total(host["done"]),
                      float(n_nonfinite_total - nonfinite_logged)] + [total(host[k]) for k in END_KEYS + END_ERROR_KEYS]  # fmt: skip
            nonfinite_logged = n_nonfinite_total
            if WORLD > 1:
                t = torch.tensor(vals + pooled, dtype=torch.float64, device=dev)
                dist.all_reduce(t)
                vals, pooled = [x / WORLD for x in t[: len(vals)].tolist()], t[len(vals) :].tolist()
                t = torch.tensor(maxes, dtype=torch.float64, device=dev)
                dist.all_reduce(t, op=dist.ReduceOp.MAX)
                maxes = t.tolist()
            ep_len_sum, ep_ret_sum, n_ep, n_term, n_done, n_nonfinite = pooled[:6]
            end_counts, end_error_sums = pooled[6:10], pooled[10:13]
            (v_end_mean, v_end_over, gain_med), (v_end_max, gn_max, gain_max) = vals[8:11], maxes
            dr_mean = sum(dr_scale.values()) / max(len(dr_scale), 1)
            row = [done_it, (now - t_start) / 3600, sim_steps, *vals[:8], ep_len_sum / max(n_ep, 1), ep_ret_sum / max(n_ep, 1),
                   n_term / max(n_done, 1), ips, lr, v_end_mean, v_end_max, v_end_over, gn_max, gain_med, gain_max, dr_mean,
                   int(n_nonfinite), *vals[11:14], pen_progress, -vals[14] / max(vals[15], 1e-9), vals[16], vals[17], *vals[18:21]]  # fmt: skip
            row += [value for count in end_counts for value in (int(count), count / max(n_done, 1))]
            row += [value / max(end_counts[1], 1) for value in end_error_sums]
            row += [vals[11 + STEP_KEYS.index(k)] for k in NEW_TRACK_KEYS + EXTRA_STEP_KEYS]
            if CLIP_KEYS:
                per_joint = CLIP["sum"] / max(CLIP["n"], 1)
                if WORLD > 1:
                    dist.all_reduce(per_joint, op=dist.ReduceOp.AVG)
                per_joint = per_joint.tolist()
                worst = max(range(29), key=per_joint.__getitem__)
                CLIP["worst"] = JOINT_NAMES[worst]
                row += [sum(per_joint) / 29, per_joint[worst]]
                CLIP["sum"].zero_()
                CLIP["n"] = 0
            if MAIN:
                log_f.write(",".join(f"{x:.6g}" if isinstance(x, float) else str(x) for x in row) + "\n")
                log_f.flush()
                for k, v in zip(CSV_FIELDS[1:], row[1:]):
                    tb.add_scalar(TB_TAGS[k], v, done_it)
                tb.add_scalar("1_tracking/root_xy_truncations_in_window",
                              vals[19] * len(host["root_xy_truncated"]) * args.num_envs * WORLD, done_it)
                if CONTACT_HEAD:
                    tb.add_scalar("2_world_model/contact_bce_per_step", mean(host["wmc"]), done_it)
                    tb.add_scalar("2_world_model/contact_accuracy_8_step_windows", mean(host["wmca"]), done_it)
                eta = (now - t_session) / (done_it - start_it) * (args.iterations - done_it)
                print_progress(dict(zip(CSV_FIELDS, row)), n_done, sps, now - t_start, eta, last_ckpt)
            stats = {k: [] for k in stats}
            agg = {k: [] for k in agg}
        if done_it % args.ckpt_every == 0 or done_it == args.iterations:
            last_ckpt, saved_it = save_checkpoint(done_it), done_it
    if done_it > saved_it:
        save_checkpoint(done_it)
    if MAIN:
        wait_checkpoint()
        tb.close()
        log_f.close()
        finished = done_it == args.iterations
        print(f"Training {'finished' if finished else 'stopped'} at iteration {done_it}/{args.iterations} "
              f"({_hms(time.time() - t_start)} total).", flush=True)
        if not finished and done_it > 0:
            print(f"Resume with: --resume {args.log_dir}", flush=True)
    if WORLD > 1:
        dist.destroy_process_group()
