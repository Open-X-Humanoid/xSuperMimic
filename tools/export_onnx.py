"""Export a single-motion SuperMimic policy to ONNX for robot deployment.

The motion's goal table is baked in, so the graph needs only the robot's observation history:

    inputs   obs        (1, hist * 99)  observation history, oldest first; each frame is
                                        [q - default_q (29), qd (29), base ang vel in body frame (3),
                                         projected gravity (3), previous action (29),
                                         first two columns of R_robot^T R_ref(f), row-major (6)]
             time_step  (1, 1)          reference frame f (50 Hz), clamped to the motion
    outputs  actions        (1, 29)     joint target = default_joint_pos + action_scale * actions
             ref_joint_pos  (1, 29)     reference joint angles of frame f
             ref_root_quat  (1, 4)      reference pelvis orientation of frame f (w, x, y, z)

Joint order, default pose, action scale, PD gains and the motion length are stored as metadata.
Usage:
    python tools/export_onnx.py --ckpt logs/<run>/last.pt --motion /path/to/reference_motion.npz [--out x.onnx]
"""

from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

ap = argparse.ArgumentParser()
ap.add_argument("--ckpt", required=True)
ap.add_argument("--motion", required=True, help="the single NPZ motion the policy was trained on")
ap.add_argument("--out", default=None, help="default: <run stamp>_<ckpt>_<motion>.onnx next to the checkpoint")
ap.add_argument("--robot", choices=["tiangong3"], default="tiangong3")
args = ap.parse_args()
os.environ["SUPERMIMIC_ROBOT"] = args.robot

import numpy as np
import onnx
import torch
import torch.nn as nn

from supermimic.control import clipped_action
from supermimic.mdp import ACTION_CLIP, OBS_DIM, build_tracking, tracking_from_args
from supermimic.motion import CONTROL_DT
from supermimic.networks import Policy
from supermimic.robot import JOINT_NAMES, action_scale, default_joint_pos_list, drive_params
from supermimic.rotations import mat_to_quat


class Deploy(nn.Module):
    def __init__(self, pi: Policy, goals: torch.Tensor, ref_q: torch.Tensor, ref_quat: torch.Tensor, mdp, clip_targets: bool):
        super().__init__()
        self.pi = pi
        self.clip_targets = clip_targets
        for name, value in (("default_q", mdp.default_q), ("alpha", mdp.alpha),
                            ("q_lo", mdp.kin.q_lo), ("q_hi", mdp.kin.q_hi)):
            self.register_buffer(name, value.clone())
        self.register_buffer("goals", goals)
        self.register_buffer("ref_q", ref_q)
        self.register_buffer("ref_quat", ref_quat)

    def forward(self, obs: torch.Tensor, time_step: torch.Tensor):
        f = time_step.reshape(-1).round().clamp(0, self.goals.shape[0] - 1).long()
        a = self.pi(obs.reshape(obs.shape[0], self.pi.hist, OBS_DIM), self.goals[f])
        a = a.clamp(-ACTION_CLIP, ACTION_CLIP)
        if self.clip_targets:
            a = clipped_action(a, self.default_q, self.alpha, self.q_lo, self.q_hi)
        return a, self.ref_q[f], self.ref_quat[f]


def main():
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    a_ = ck["args"]
    if a_.get("robot", "tiangong3") != args.robot:
        raise ValueError(f"checkpoint robot {a_.get('robot')} != --robot {args.robot}")
    if args.robot == "tiangong3":
        from supermimic.tiangong3 import set_dynamics
        set_dynamics(a_.get("dynamics", "identified"), a_.get("datasheet_armature", False), a_.get("ankle_effort"), a_.get("leg_effort_caps"),
                     a_.get("ankle_pd"))
    kin, motion, mdp = build_tracking(tracking_from_args(a_), "cpu", args.motion)
    if len(motion.names) != 1:
        raise ValueError(f"--motion must be one motion file, got {len(motion.names)}")
    K, H, stride = a_["goal_frames"], a_["hist"], a_.get("goal_stride", 1)
    pi = Policy(OBS_DIM, motion.policy_goal_dim(K), hist=H, soft_clip_actions=a_.get("act_soft_clip", False), vel_est=a_.get("vel_est", False),
                bias_est=a_.get("bias_est", False))
    pi.load_state_dict(ck["pi"])
    pi.eval()

    T = int(motion.clip_len[0])
    f = torch.arange(T)
    with torch.no_grad():
        goals = motion.policy_goal(f, K, stride)
    clip_targets = a_.get("control_version", 1) >= 2
    model = Deploy(pi, goals, motion.q[f].clone(), mat_to_quat(motion.root_R[f]).clone(), mdp, clip_targets).eval()

    stamp = a_.get("stamp") or os.path.basename(os.path.dirname(os.path.abspath(args.ckpt)))[:19]
    ckpt_dir, ckpt_name = os.path.split(os.path.splitext(args.ckpt)[0])
    motion_name = os.path.splitext(os.path.basename(args.motion))[0]
    out = args.out or os.path.join(ckpt_dir, f"{stamp}_{ckpt_name}_{motion_name}.onnx")
    obs = torch.zeros(1, H * OBS_DIM)
    ts = torch.zeros(1, 1)
    torch.onnx.export(model, (obs, ts), out, input_names=["obs", "time_step"],
                      output_names=["actions", "ref_joint_pos", "ref_root_quat"], opset_version=17, dynamo=False)

    meta = {
        "policy": "supermimic",
        "asset_version": "v3",
        "dynamics": a_.get("dynamics", "identified"),
        "datasheet_armature": str(a_.get("datasheet_armature", False)).lower(),
        "control_version": str(a_.get("control_version", 1)),
        "action_history": "clipped_target_normalized" if clip_targets else "policy_output",
        "tracking": a_.get("tracking", "paper"),
        "checkpoint": os.path.basename(args.ckpt),
        "iteration": str(ck.get("iteration", "")),
        "motion": motion.names[0],
        "motion_length": str(T),
        "control_dt": str(CONTROL_DT),
        "history_length": str(H),
        "obs_frame_dim": str(OBS_DIM),
        "future_frames": str(K),
        "future_frame_stride": str(stride),
        "joint_names": ",".join(JOINT_NAMES),
        "default_joint_pos": ",".join(f"{v:.6g}" for v in default_joint_pos_list()),
        "joint_pos_lower": ",".join(f"{v:.6g}" for v in kin.q_lo.tolist()),
        "joint_pos_upper": ",".join(f"{v:.6g}" for v in kin.q_hi.tolist()),
        "action_scale": ",".join(f"{action_scale(n):.6g}" for n in JOINT_NAMES),
        "joint_effort_limit": ",".join(f"{drive_params(n)[0]:.6g}" for n in JOINT_NAMES),
        "joint_stiffness": ",".join(f"{drive_params(n)[2]:.6g}" for n in JOINT_NAMES),
        "joint_damping": ",".join(f"{drive_params(n)[3]:.6g}" for n in JOINT_NAMES),
    }
    if a_.get("leg_effort_caps") is not None:
        meta["leg_effort_caps"] = ",".join(str(v) for v in a_["leg_effort_caps"])
    m = onnx.load(out)
    for k, v in meta.items():
        m.metadata_props.add(key=k, value=v)
    onnx.save(m, out)

    g = torch.Generator().manual_seed(0)
    o = pi.obs_norm.mean + torch.randn(8, H, OBS_DIM, generator=g) * pi.obs_norm.std()
    fr = torch.randint(0, T, (8,), generator=g)
    with torch.no_grad():
        ref = pi(o, goals[fr]).clamp(-ACTION_CLIP, ACTION_CLIP)
        if clip_targets:
            ref = mdp.executed_action(ref)
        ref = ref.numpy()
    np.savez(out.replace(".onnx", "_check.npz"), obs=o.reshape(8, -1).numpy(), time_step=fr.float().numpy()[:, None], actions=ref)
    print(f"wrote {out}  (motion {motion.names[0]}, {T} frames = {T * CONTROL_DT:.1f} s, obs {H}x{OBS_DIM}, goal {goals.shape[1]})")
    print(f"check data: {out.replace('.onnx', '_check.npz')} (compare with onnxruntime)")


if __name__ == "__main__":
    main()
