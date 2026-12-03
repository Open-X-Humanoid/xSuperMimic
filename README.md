# SuperMimic for Tiangong3

**English** | [中文](README_CN.md)

Model-based whole-body motion tracking framework (World-Model BPTT) for the **Tiangong3 (29 DoF)** humanoid robot, built on Isaac Lab + Newton / MuJoCo-Warp with large-scale motion library training, Sim-to-Real domain randomization, and ONNX deployment export.

## Demos

| Simulation Tracking (Policy vs. Reference) | Real-Robot Deployment (Tiangong3) |
| :---: | :---: |
| <img src="docs/tiangong3_dance_tracking.gif" width="420" alt="Simulation Tracking" /> | <img src="docs/tiangong3_real_robot.gif" width="420" alt="Real-Robot Deployment" /> |

## Robot Model

Decimated visual meshes (`data/tiangong3_urdf-V3/meshes/`) are used for URDF visualization and trajectory rendering; simplified convex hulls (`data/tiangong3_urdf-V3/meshes_convex/`) are used for full-body self-collision during training.

| Visual Model | Collision Model |
| :---: | :---: |
| <img src="docs/tiangong3_visual_mesh.png" width="420" alt="Tiangong3 Visual Model" /> | <img src="docs/tiangong3_collision_mesh.png" width="420" alt="Tiangong3 Collision Model" /> |

---

## Quick Start

Requires Linux, NVIDIA GPU (CUDA 12.6+), `tmux`, `ffmpeg` (for trajectory rendering), and Conda (Python 3.12 / PyTorch `2.11+cu130`).

### 1. Environment Setup

```bash
bash tools/setup.sh supermimic
conda activate supermimic
```

### 2. Training

A demo motion clip is included at `data/motions/new_island_k_end4412_slow0p8.npz`. Default task is `tiangong3_tracking` (see `supermimic/train_cfg.py`, default `--motion_dir data/motions`):

```bash
# Single-GPU (runs on the included demo motion by default; lower --num_envs if VRAM is limited)
./sm_native.sh train --gpu 0 -d --motion_dir data/motions

# Multi-GPU (DDP)
./sm_native.sh train --gpu all -d --motion_dir /path/to/motions
```

<details>
<summary>Configurable Parameters & Environment Variables (<code>./sm_native.sh --help</code>)</summary>

**Launcher options (`./sm_native.sh train ...`)**

| Option | Default | Description |
|---|---|---|
| `--gpu N\|N,M\|all` | `0` (`$GPU`) | GPU index(es); multiple GPUs or `all` automatically launch DDP |
| `-d` / `--detach` | off | Run in background tmux session without attaching |
| `--tb_port PORT` | auto (`16006+`) | TensorBoard port bound to `127.0.0.1` |
| `--no_tb` | off | Disable automatic TensorBoard launch |

**Common `train.py` override options** (run `python supermimic/train.py --help` for the full list)

| Option | Default | Description |
|---|---|---|
| `--task NAME` | `tiangong3_tracking` | Task preset in `supermimic/train_cfg.py` |
| `--motion_dir PATH` | `data/motions` | Motion directory (recursive) or single `.npz` clip |
| `--num_envs N` | `8192` | Environments **per GPU** (lower to `2048`/`4096` for smaller GPUs) |
| `--iterations N` | `1050000` | Total training iterations |
| `--ckpt_every N` | `2000` | Checkpoint save interval |
| `--resume PATH` | `None` | Resume training from a `last.pt` checkpoint or run directory |
| `--experiment_name NAME` | `tiangong3_tracking` | Output folder under `logs/` |
| `--run_name NAME` | `""` | Optional suffix appended to the run directory name |
| `--dynamics NAME` | `wide_dr` | Joint dynamics preset (`wide_dr` or `identified`) |
| `--dr LIST` | task preset | Override DR terms (`pd,push,mass,armature,joint_friction,delay,contact`, `all`, or `none`) |
| `--dr_curriculum A,B` | `6000,12000` | Iteration schedule for early DR terms (`A`) and push/delay (`B`), or `none` |
| `--seed N` | `0` | Random seed |

**Environment variables**

| Variable | Default | Description |
|---|---|---|
| `SM_PYTHON` | active `python3` | Python interpreter used inside tmux |
| `SM_LOAD_WORKERS` | `min(16, cpus/4)` | Parallel worker processes for loading large motion libraries |
| `SM_REF_MOTION_GPU_GB` | `8` | Keep reference motions in pinned CPU RAM if larger than this (GiB) |
| `SM_REF_BODY_TABLE_GB` | `8` | Switch to online FK if precomputed body table exceeds this (GiB) |
| `SUPERMIMIC_TIANGONG3_EXPANDED_HAND_HULL` | unset | Set `1` to expand hand/wrist self-collision hulls by 1.5x |
| `SM_NCCL_DEBUG` / `NCCL_IB_DISABLE` | `WARN` / `1` | Multi-GPU NCCL logging and transport controls |

</details>

### 3. Sim2Sim Verification & Rendering

A pretrained 50k-iteration checkpoint (`logs/tiangong3_tracking/pretrained/ckpt_050000.pt`) is included so you can run Sim2Sim verification, rendering, and ONNX export right away:

```bash
# Sim2Sim verification in standalone CPU MuJoCo (1 kHz explicit PD) and record trajectories
python tools/sim2sim_mujoco.py \
  --ckpt logs/tiangong3_tracking/pretrained/ckpt_050000.pt \
  --motion_dir data/motions/new_island_k_end4412_slow0p8.npz \
  --record sim2sim_traj.npz

# Render policy (solid) vs reference (blue ghost) to MP4 using visual meshes
MUJOCO_GL=egl python tools/render.py sim2sim_traj.npz sim2sim_demo.mp4
```

### 4. Export ONNX

```bash
CUDA_VISIBLE_DEVICES="" python tools/export_onnx.py \
  --ckpt logs/tiangong3_tracking/pretrained/ckpt_050000.pt \
  --motion data/motions/new_island_k_end4412_slow0p8.npz \
  --out exported_policy.onnx
```

---

## Repository Structure

```text
supermimic/
├── train.py          # World-model + BPTT training loop (DDP)
├── train_cfg.py      # Task configuration (tiangong3_tracking)
├── env.py            # Newton / MuJoCo-Warp vectorized environment
├── mdp.py            # Observations, rewards, and terminations
├── dr.py             # Domain randomization & curriculum
├── motion.py         # Motion library & online FK
├── networks.py       # WorldModel / Policy / Critic
└── tiangong3.py      # Tiangong3 asset & dynamics parameters
logs/
└── tiangong3_tracking/
    └── pretrained/
        └── ckpt_050000.pt  # Pretrained 50k policy checkpoint (new runs also save here)
tools/
├── setup.sh          # Conda environment setup
├── sim2sim_mujoco.py # Standalone CPU MuJoCo sim2sim verification
├── export_onnx.py    # ONNX export
└── render.py         # Trajectory rendering
sm_native.sh          # Single/multi-GPU launcher
```

## Motion Data Format (`.npz`)

50 Hz motion clips with the following keys:

| Key | Shape | Description |
|---|---|---|
| `fps` | `(1,)` | Frame rate (e.g. `50`) |
| `joint_pos` / `joint_vel` | `(T, 29)` | Joint positions [rad] / velocities [rad/s] |
| `body_pos_w` / `body_quat_w` | `(T, 30, 3)` / `(T, 30, 4)` | World link positions [m] / quaternions `(w, x, y, z)` |
| `body_lin_vel_w` / `body_ang_vel_w` | `(T, 30, 3)` | World link linear [m/s] / angular velocities [rad/s] |

<details>
<summary>29-DOF Joint Order (JOINT_NAMES)</summary>

```text
0-5   (Left Leg)  : hip_pitch_l_joint, hip_roll_l_joint, hip_yaw_l_joint,
                    knee_pitch_l_joint, ankle_pitch_l_joint, ankle_roll_l_joint
6-11  (Right Leg) : hip_pitch_r_joint, hip_roll_r_joint, hip_yaw_r_joint,
                    knee_pitch_r_joint, ankle_pitch_r_joint, ankle_roll_r_joint
12-14 (Waist)     : waist_yaw_joint, waist_roll_joint, waist_pitch_joint
15-21 (Left Arm)  : shoulder_pitch_l_joint, shoulder_roll_l_joint, shoulder_yaw_l_joint,
                    elbow_pitch_l_joint, elbow_yaw_l_joint, wrist_pitch_l_joint, wrist_roll_l_joint
22-28 (Right Arm) : shoulder_pitch_r_joint, shoulder_roll_r_joint, shoulder_yaw_r_joint,
                    elbow_pitch_r_joint, elbow_yaw_r_joint, wrist_pitch_r_joint, wrist_roll_r_joint
```

</details>

---

## Acknowledgements & Citation

* **Method**: *SuperMimic: Scaling Humanoid Whole-Body Control with One Differentiable World Model* (Qiayuan Liao et al., CoRL 2026, [arXiv:2610.28480](https://arxiv.org/abs/2610.28480), [HybridRobotics/supermimic](https://github.com/HybridRobotics/supermimic)). This repository is an independent re-implementation and is not affiliated with the authors of the paper.
* **Upstream Codebase**: Adapted from [zita-ch/supermimic_vibed](https://github.com/zita-ch/supermimic_vibed) (Copyright © 2026 ETH Zurich, Chong Zhang), extended with Tiangong3 robot adaptation.
* **Simulation & Physics**: Built on [NVIDIA Isaac Lab](https://github.com/isaac-sim/IsaacLab) (BSD-3-Clause) and [Newton / MuJoCo-Warp](https://github.com/google-deepmind/mujoco_warp) (Apache-2.0).

## License

This project is licensed under the [MIT License](LICENSE). See [NOTICE.md](NOTICE.md) for ownership, trademark, and safety notices.
