"""Reference motion library resampled to 50 Hz, with FK of tracked bodies."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import glob
import json
import hashlib
import os
import re

import numpy as np
import torch

from .kinematics import RobotKinematics
from .robot import JOINT_NAMES, ROBOT_NAME
from .rotations import mat_mul, mat_to_6d, mat_vec, quat_slerp, quat_to_mat, so3_log, yaw_mat

CONTROL_DT = 0.02
BIN_FRAMES = 50
GOAL_FRAME_DIM = 73
REF_BODY_TABLE_GB = float(os.environ.get("SM_REF_BODY_TABLE_GB") or "8")
REF_MOTION_GPU_GB = float(os.environ.get("SM_REF_MOTION_GPU_GB") or "8")


@torch.compiler.disable
def _cpu_gather(t: torch.Tensor, idx: torch.Tensor, device: str) -> torch.Tensor:
    return t[idx.cpu()].to(device, non_blocking=True)


def _init_load_worker():
    torch.set_num_threads(1)


def _load_and_process_clip(args):
    f, name, src_fps, skip_invalid = args
    velocities = None
    if f.endswith(".npz"):
        try:
            p, quat, j, velocities, clip_fps = _load_npz(f)
            if len(p) < 2:
                raise ValueError("fewer than two frames")
        except (ValueError, KeyError, OSError) as e:
            if not skip_invalid:
                raise
            return None, f"{f}\t{type(e).__name__}: {e}"
    else:
        raise ValueError(f"Unsupported motion file format (expected .npz): {f}")
    if len(p) < 2:
        raise ValueError(f"Motion must contain at least two frames: {f}")
    T_src = p.shape[0]
    dur = (T_src - 1) / clip_fps
    n = int(np.floor(dur / CONTROL_DT)) + 1
    t = torch.arange(n, dtype=torch.float32) * CONTROL_DT * clip_fps
    i0 = torch.clamp(t.floor().long(), max=T_src - 2)
    a = (t - i0.float()).clamp(0, 1)
    p = p[i0] * (1 - a[:, None]) + p[i0 + 1] * a[:, None]
    j = j[i0] * (1 - a[:, None]) + j[i0 + 1] * a[:, None]
    quat = quat_slerp(quat[i0], quat[i0 + 1], a)
    R = quat_to_mat(quat)
    if velocities is not None:
        v, w, qd = (x[i0] * (1 - a[:, None]) + x[i0 + 1] * a[:, None] for x in velocities)
    else:
        v = _gradient(p, CONTROL_DT)
        qd = _gradient(j, CONTROL_DT)
        w = torch.zeros_like(p)
        w[1:-1] = so3_log(R[2:] @ R[:-2].transpose(-1, -2)) / (2 * CONTROL_DT)
        w[0] = so3_log(R[1] @ R[0].T) / CONTROL_DT
        w[-1] = so3_log(R[-1] @ R[-2].T) / CONTROL_DT
    return (name, p.numpy(), R.numpy(), v.numpy(), w.numpy(), j.numpy(), qd.numpy()), None


def motion_group(name: str) -> str:
    """``walk__dataset__clip_00012`` -> ``walk``; names without ``__`` drop the trailing index."""
    return name.split("__")[0] if "__" in name else re.sub(r"_\d+$", "", name)


class MotionLib:
    """``goal_height``: the goal also holds the absolute reference root height of each future frame."""

    def __init__(self, files: list[str], kin: RobotKinematics, device: str, src_fps: float = 30.0, goal_height: bool = False,
                 names: list[str] | None = None, skip_invalid: bool = False,
                 actor_no_root: bool = False, actor_root_xy: bool = False):
        self.device = device
        self.goal_height = goal_height
        self.actor_no_root = actor_no_root
        self.actor_root_xy = actor_root_xy
        names = names or [os.path.splitext(os.path.basename(f))[0] for f in files]
        self.names, self.skipped = [], []
        root_p, root_R, root_v, root_w, jq, jqd = [], [], [], [], [], []
        lens = []
        tasks = [(f, name, src_fps, skip_invalid) for f, name in zip(files, names)]
        n_workers = int(os.environ.get("SM_LOAD_WORKERS") or min(16, max(1, (os.cpu_count() or 8) // 4)))
        if len(tasks) > 64 and n_workers > 1:
            print(f"[MotionLib] Loading {len(tasks)} clips with {n_workers} workers...", flush=True)
            with ProcessPoolExecutor(max_workers=n_workers, initializer=_init_load_worker) as pool:
                for idx, (res, err) in enumerate(pool.map(_load_and_process_clip, tasks, chunksize=64), 1):
                    if err is not None:
                        self.skipped.append(err)
                    else:
                        name, p, R, v, w, j, qd = res
                        self.names.append(name)
                        root_p.append(p), root_R.append(R), root_v.append(v), root_w.append(w), jq.append(j), jqd.append(qd)
                        lens.append(len(p))
                    if idx % 10000 == 0 or idx == len(tasks):
                        print(f"[MotionLib] Loaded {idx}/{len(tasks)} clips ({len(self.names)} ok, {len(self.skipped)} skipped)", flush=True)
        else:
            for task in tasks:
                res, err = _load_and_process_clip(task)
                if err is not None:
                    self.skipped.append(err)
                else:
                    name, p, R, v, w, j, qd = res
                    self.names.append(name)
                    root_p.append(p), root_R.append(R), root_v.append(v), root_w.append(w), jq.append(j), jqd.append(qd)
                    lens.append(len(p))
        self.clip_len = torch.tensor(lens, device=device)
        self.clip_start = torch.cumsum(torch.cat((torch.zeros(1, dtype=torch.long), torch.tensor(lens[:-1], dtype=torch.long))), 0).to(device)
        self.clip_end = self.clip_start + self.clip_len - 1
        self.num_frames = int(sum(lens))
        self.clip_id = torch.cat([torch.full((n,), i, dtype=torch.long) for i, n in enumerate(lens)]).to(device)

        motion_bytes = self.num_frames * (3 + 9 + 3 + 3 + 29 + 29 + 3 + 3 + 1) * 4
        self.on_cpu = str(device).startswith("cuda") and motion_bytes > REF_MOTION_GPU_GB * 2**30
        store_dev = "cpu" if self.on_cpu else device
        def _cat_store(xs):
            t = torch.from_numpy(np.concatenate(xs, axis=0))
            xs.clear()
            if self.on_cpu:
                return t.pin_memory()
            return t.to(store_dev)
        self.root_p, self.root_R, self.root_v, self.root_w = _cat_store(root_p), _cat_store(root_R), _cat_store(root_v), _cat_store(root_w)
        self.q, self.qd = _cat_store(jq), _cat_store(jqd)
        if self.on_cpu:
            print(f"[MotionLib] Reference table ({motion_bytes / 2**30:.1f} GiB > {REF_MOTION_GPU_GB:.1f} GiB) kept in CPU pinned memory.", flush=True)
        self.kin = kin
        table_bytes = self.num_frames * len(kin.tracked_idx) * (3 + 9 + 3 + 3) * 4
        self.body_table = (not self.on_cpu) and (table_bytes <= REF_BODY_TABLE_GB * 2**30)
        self.body_p = self.body_R = self.body_v = self.body_w = None
        self._fk = torch.compile(kin.forward) if not self.body_table and str(device).startswith("cuda") else kin.forward
        if self.body_table:
            with torch.no_grad():
                bp, bR, bv, bw = [], [], [], []
                for s in range(0, self.num_frames, 65536):
                    out = self._ref_fk(torch.arange(s, min(s + 65536, self.num_frames), device=device))
                    bp.append(out[0]), bR.append(out[1]), bv.append(out[2]), bw.append(out[3])
                self.body_p, self.body_R, self.body_v, self.body_w = torch.cat(bp), torch.cat(bR), torch.cat(bv), torch.cat(bw)
        Rt = self.root_R.transpose(-1, -2)
        self.root_v_local = (Rt @ self.root_v.unsqueeze(-1)).squeeze(-1)
        self.root_w_local = (Rt @ self.root_w.unsqueeze(-1)).squeeze(-1)
        self.root_gz = self.root_R[:, 2, 2]
        if self.on_cpu:
            self.root_v_local = self.root_v_local.pin_memory()
            self.root_w_local = self.root_w_local.pin_memory()
            self.root_gz = self.root_gz.pin_memory()
        bin_clip, bin_start = [], []
        for c in range(len(lens)):
            nb = int(np.ceil(lens[c] / BIN_FRAMES))
            for b in range(nb):
                bin_clip.append(c)
                bin_start.append(int(self.clip_start[c]) + b * BIN_FRAMES)
        self.bin_clip = torch.tensor(bin_clip, device=device)
        self.bin_start = torch.tensor(bin_start, device=device)
        self.num_bins = len(bin_start)
        bin_len = torch.minimum(self.bin_start + BIN_FRAMES, self.clip_end[self.bin_clip] + 1) - self.bin_start
        self.frame_bin = torch.repeat_interleave(torch.arange(self.num_bins, device=device), bin_len)

    @staticmethod
    def from_dir(path: str, kin: RobotKinematics, device: str, rank: int = 0, world: int = 1, exclude: str | None = None,
                 goal_height: bool = False, actor_no_root: bool = False, actor_root_xy: bool = False) -> MotionLib:
        """Load all motions, or with ``world > 1`` every ``world``-th file starting at ``rank``
        (all files on every rank when there are fewer files than ranks). ``exclude``: regex; files whose
        name it matches (``re.search``) are skipped. Searches recursively and skips invalid NPZs when
        top-level has no motion files."""
        recursive = False
        if os.path.isfile(path):
            files = [path]
        else:
            files = sorted(glob.glob(os.path.join(path, "*.csv")) + glob.glob(os.path.join(path, "*.npz")))
            if not files:
                recursive = True
                files = sorted(glob.glob(os.path.join(path, "**", "*.csv"), recursive=True)
                               + glob.glob(os.path.join(path, "**", "*.npz"), recursive=True))
        name_of = (lambda f: os.path.splitext(os.path.relpath(f, path))[0].replace(os.sep, "__")) if recursive else \
            (lambda f: os.path.splitext(os.path.basename(f))[0])  # fmt: skip
        if exclude:
            files = [f for f in files if not re.search(exclude, name_of(f))]
        if not files:
            raise FileNotFoundError(f"No motion files found at {path}" + (f" outside --motion_exclude {exclude!r}" if exclude else ""))
        if len(files) >= world:
            files = files[rank::world]
        return MotionLib(files, kin, device, goal_height=goal_height, names=[name_of(f) for f in files],
                         skip_invalid=recursive or len(files) > 1, actor_no_root=actor_no_root, actor_root_xy=actor_root_xy)

    def goal_dim(self, K: int) -> int:
        return (GOAL_FRAME_DIM + int(self.goal_height)) * K

    def policy_goal_cols(self, K: int) -> torch.Tensor | None:
        """Goal columns the policy sees (None: all). ``actor_no_root`` drops reference root z / dz and
        root linear/angular velocity, keeping root orientation, q and qd, and with ``actor_root_xy`` dx, dy."""
        if not self.actor_no_root:
            return None
        D = GOAL_FRAME_DIM + int(self.goal_height)
        keep = [i for i in range(GOAL_FRAME_DIM) if (i < 2 and self.actor_root_xy) or 3 <= i < 9 or i >= 15]
        return torch.tensor([k * D + i for k in range(K) for i in keep], device=self.device)

    def policy_goal_dim(self, K: int) -> int:
        cols = self.policy_goal_cols(K)
        return self.goal_dim(K) if cols is None else len(cols)

    def policy_goal(self, f: torch.Tensor, K: int, stride: int = 1) -> torch.Tensor:
        g = self.goal(f, K, stride)
        cols = self.policy_goal_cols(K)
        return g if cols is None else g[:, cols]

    def future_frames(self, f: torch.Tensor, K: int, stride: int = 1) -> torch.Tensor:
        """Frames f+1, f+1+stride, ..., f+1+(K-1)*stride clamped to the clip's last frame, shape (B, K)."""
        end = self.clip_end[self.clip_id[f]]
        fut = f.unsqueeze(-1) + 1 + stride * torch.arange(K, device=f.device)
        return torch.minimum(fut, end.unsqueeze(-1))

    def _gather(self, t: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
        if not self.on_cpu:
            return t[idx]
        return _cpu_gather(t, idx, self.device)

    def ref_root_p(self, f: torch.Tensor) -> torch.Tensor:
        return self._gather(self.root_p, f)

    def ref_root_R(self, f: torch.Tensor) -> torch.Tensor:
        return self._gather(self.root_R, f)

    def ref_root_v(self, f: torch.Tensor) -> torch.Tensor:
        return self._gather(self.root_v, f)

    def ref_root_w(self, f: torch.Tensor) -> torch.Tensor:
        return self._gather(self.root_w, f)

    def ref_q(self, f: torch.Tensor) -> torch.Tensor:
        return self._gather(self.q, f)

    def ref_qd(self, f: torch.Tensor) -> torch.Tensor:
        return self._gather(self.qd, f)

    def goal(self, f: torch.Tensor, K: int, stride: int = 1) -> torch.Tensor:
        """Goal features from the reference only: K future frames relative to the current reference frame."""
        fut = self.future_frames(f, K, stride)
        root_R_f = self._gather(self.root_R, f)
        root_p_f = self._gather(self.root_p, f)
        root_p_fut = self._gather(self.root_p, fut)
        root_R_fut = self._gather(self.root_R, fut)
        H = yaw_mat(root_R_f)
        Ht = H.transpose(-1, -2).unsqueeze(1)
        dp = mat_vec(Ht, root_p_fut - root_p_f.unsqueeze(1))
        rot = mat_to_6d(mat_mul(Ht, root_R_fut))
        parts = [dp, rot, self._gather(self.root_v_local, fut), self._gather(self.root_w_local, fut),
                 self._gather(self.q, fut), self._gather(self.qd, fut) * 0.1]
        if self.goal_height:
            parts.append(root_p_fut[..., 2:3])
        return torch.cat(parts, -1).reshape(f.shape[0], -1)

    def _ref_fk(self, f: torch.Tensor):
        return self._fk(*self.ref_state(f))

    def ref_bodies(self, f: torch.Tensor):
        """Tracked-body reference positions, rotations, linear and angular velocities (world) at frames f."""
        if self.body_table:
            return self.body_p[f], self.body_R[f], self.body_v[f], self.body_w[f]
        with torch.no_grad():
            return self._ref_fk(f)

    def ref_state(self, f: torch.Tensor):
        return (self._gather(self.root_p, f), self._gather(self.root_R, f),
                self._gather(self.root_v, f), self._gather(self.root_w, f),
                self._gather(self.q, f), self._gather(self.qd, f))


def _gradient(x: torch.Tensor, dt: float) -> torch.Tensor:
    g = torch.zeros_like(x)
    g[1:-1] = (x[2:] - x[:-2]) / (2 * dt)
    g[0] = (x[1] - x[0]) / dt
    g[-1] = (x[-1] - x[-2]) / dt
    return g


TIANGONG3_NPZ_JOINTS = [
    'hip_pitch_l_joint', 'hip_pitch_r_joint', 'waist_yaw_joint', 'hip_roll_l_joint', 'hip_roll_r_joint',
    'waist_roll_joint', 'hip_yaw_l_joint', 'hip_yaw_r_joint', 'waist_pitch_joint', 'knee_pitch_l_joint',
    'knee_pitch_r_joint', 'shoulder_pitch_l_joint', 'shoulder_pitch_r_joint', 'ankle_pitch_l_joint',
    'ankle_pitch_r_joint', 'shoulder_roll_l_joint', 'shoulder_roll_r_joint', 'ankle_roll_l_joint',
    'ankle_roll_r_joint', 'shoulder_yaw_l_joint', 'shoulder_yaw_r_joint', 'elbow_pitch_l_joint',
    'elbow_pitch_r_joint', 'elbow_yaw_l_joint', 'elbow_yaw_r_joint', 'wrist_pitch_l_joint', 'wrist_pitch_r_joint',
    'wrist_roll_l_joint', 'wrist_roll_r_joint',
]


def _load_npz(path):
    """Read a named NPZ in wxyz convention and reorder to simulator joints."""
    metadata = path + '.metadata.json'
    if os.path.isfile(metadata):
        with open(metadata) as stream:
            meta = json.load(stream)
        if meta['robot'] != ROBOT_NAME or meta['quaternion_format'] != 'wxyz':
            raise ValueError('Motion metadata does not match selected robot/quaternion format')
        with open(path, 'rb') as stream:
            if hashlib.sha256(stream.read()).hexdigest() != meta['sha256']:
                raise ValueError('Motion file changed; regenerate its validation metadata')
        names, root = meta['joint_names'], meta['root_body_index']
    elif ROBOT_NAME == 'tiangong3':
        meta, root = None, 0
    else:
        raise ValueError(f"Missing motion metadata: {metadata}")
    with np.load(path, allow_pickle=False) as data:
        if meta is None:
            names = [str(x) for x in data['joint_names']] if 'joint_names' in data.files else TIANGONG3_NPZ_JOINTS
            if data['joint_pos'].shape[-1] != len(names):
                raise ValueError(f"{data['joint_pos'].shape[-1]} joints, expected {len(names)}")
        order = [names.index(n) for n in JOINT_NAMES]
        def tensor(key):
            x = np.asarray(data[key], dtype=np.float32)
            if not np.isfinite(x).all(): raise ValueError(f'Nonfinite {key}')
            return torch.from_numpy(x.copy())
        p, quat = tensor('body_pos_w')[:,root], tensor('body_quat_w')[:,root]
        q, qd = tensor('joint_pos')[:,order], tensor('joint_vel')[:,order]
        v, w = tensor('body_lin_vel_w')[:,root], tensor('body_ang_vel_w')[:,root]
        fps = float(data['fps'].reshape(-1)[0])
    if fps <= 0 or len(p) != len(q): raise ValueError('Invalid NPZ fps/frame count')
    if not torch.allclose(quat.norm(dim=-1), torch.ones(len(quat)), atol=1e-3):
        raise ValueError('NPZ root quaternions are not normalized')
    return p, quat, q, (v,w,qd), fps
