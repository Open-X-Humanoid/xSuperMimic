"""Motion-tracking simulator on Isaac Lab 3 (kit-less, Newton physics with the MuJoCo-Warp solver).

The environment is a thin batched wrapper: it applies the joint setpoint, steps MuJoCo-Warp, labels
the transition with the analytic reward/termination of :mod:`supermimic.mdp`, and resets episodes to
reference-motion states drawn by return-based bin sampling (paper Appendix D.1).
"""

from __future__ import annotations

import math
import re

import torch
import warp as wp
from contextlib import nullcontext
from torch.profiler import record_function
from isaaclab_newton.cloner import newton_builder_world_hook
from isaaclab_newton.physics import MJWarpSolverCfg, NewtonCfg
from isaaclab_newton.physics.newton_manager import NewtonManager
from newton import ModelFlags

import isaaclab.sim as sim_utils
from isaaclab.assets import AssetBaseCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import ContactSensorCfg
from isaaclab.sim import SimulationContext
from isaaclab.utils import configclass, instantiate, replace

from .control import DELAY_GROUPS, GroupedTargetDelay
from .dr import (ARMATURE, CONTACT, DELAY, JOINT_FRICTION, KD, KP, MASS, MASS_SEGMENTS, DRCfg,
                 mass_segment, parse_terms, per_joint, to_unit, uniform)  # fmt: skip
from .mdp import MAX_STEP_REWARD, MDP, flatten_state
from .motion import CONTROL_DT, MotionLib
from .truncation import root_xy_truncation, episode_end_reasons
from .robot import FRICTION_RANGE, ROBOT_CFG, JOINT_NAMES, SELF_COLLISION_PAIRS, TORSO_BODY, ROBOT_NAME, action_scale
from .rotations import mat_to_quat, quat_to_mat, so3_exp

SIM_STATE_BOUND = 1e3
FOOT_CONTACT_FORCE_FRAC = 0.05


@configclass
class TrackingSceneCfg(InteractiveSceneCfg):
    ground = AssetBaseCfg(prim_path="/World/ground", spawn=sim_utils.GroundPlaneCfg())
    robot = replace(ROBOT_CFG, prim_path="{ENV_REGEX_NS}/Robot")


@configclass
class TrackingContactSceneCfg(TrackingSceneCfg):
    feet_contact = ContactSensorCfg(prim_path="{ENV_REGEX_NS}/Robot/.*ankle_roll.*_link")


def allow_link_collisions(pairs) -> None:
    """Enable Tiangong3 full-body hull self-collision before world replication."""
    if not pairs or getattr(NewtonManager._cl_inject_sites, "link_pairs", None) == pairs:
        return
    inject = getattr(NewtonManager._cl_inject_sites, "inject", NewtonManager._cl_inject_sites)

    def cl_inject_sites(self, main_builder, source_builders):
        from .collisions import add_body_self_hulls
        from .robot import URDF_PATH
        from .self_collision import configure_body_self_filters

        for b in source_builders.values():
            add_body_self_hulls(b)
            configure_body_self_filters(b, URDF_PATH)
        return inject(self, main_builder, source_builders)

    cl_inject_sites.inject, cl_inject_sites.link_pairs = inject, pairs
    NewtonManager._cl_inject_sites = cl_inject_sites


def make_sim(device: str, args) -> SimulationContext:
    allow_link_collisions(SELF_COLLISION_PAIRS)
    k = 4 if "delay" in parse_terms(getattr(args, "dr", None)) else 1
    physics = NewtonCfg(
        solver_cfg=MJWarpSolverCfg(njmax=500, nconmax=128, cone="pyramidal", integrator="implicitfast", use_mujoco_contacts=True),
        num_substeps=4 // k,
    )
    return sim_utils.SimulationCfg(dt=CONTROL_DT / k, device=device, physics=physics)


class TrackingSim:
    """Batched motion-tracking simulator.

    Must be constructed inside ``launch_simulation(sim_cfg, ...)`` with ``sim_cfg`` from :func:`make_sim`.
    ``randomize`` (default: not ``eval_mode``) draws the paper's context randomization and the ``dr``
    terms; otherwise every parameter stays nominal, with friction 1. ``dr_scale`` maps each ``dr`` term
    to the fraction of its range in use (0: nominal, 1: full; default all 1); :meth:`set_dr_scale` changes
    it later. ``reset_a_prev``: ``"pose"`` starts each episode with the previous action that holds the
    reset pose, ``"zero"`` with 0 (checkpoints trained before the pose option existed). ``reset_temp`` is
    the inverse temperature of the return-based start sampling.
    ``contact_labels`` adds a contact sensor on the feet; :meth:`step` then returns their ground contact (left,
    right; 0/1) at the end of the step as ``contact``.
    """

    def __init__(self, sim_cfg, num_envs: int, motion: MotionLib, mdp: MDP, gamma: float = 0.99, eval_mode: bool = False,
                 max_episode_steps: int = 500, reset_noise: bool = True, dr: DRCfg | None = None, randomize: bool | None = None,
                 dr_scale: dict[str, float] | None = None, reset_a_prev: str = "pose", reset_temp: float = 25.0,
                 contact_labels: bool = False):
        self.device = sim_cfg.device
        self.sim = SimulationContext(sim_cfg)
        scene_cls = TrackingContactSceneCfg if contact_labels else TrackingSceneCfg
        scene_cfg = scene_cls(num_envs=num_envs, env_spacing=0.0, replicate_physics=True)
        scene_cfg.robot = replace(ROBOT_CFG, prim_path="{ENV_REGEX_NS}/Robot")
        if ROBOT_NAME == "tiangong3":
            from .collisions import filter_ankle_hulls_from_ground
            hook = newton_builder_world_hook(filter_ankle_hulls_from_ground)
        else:
            hook = nullcontext()
        with hook:
            self.scene = instantiate(scene_cfg)
            self.sim.reset()
        self.robot = self.scene["robot"]
        assert list(self.robot.joint_names) == JOINT_NAMES, self.robot.joint_names
        self.N = num_envs
        self.feet_contact = None
        if contact_labels:
            self.feet_contact = self.scene["feet_contact"]
            names = self.feet_contact.sensor_names
            if len(names) != 2:
                raise RuntimeError(f"the feet contact sensor found {names}, expected two ankle-roll links")
            self.feet_contact_ids = sorted(range(2), key=names.__getitem__)
            weight = float(self.robot.data.body_mass.torch[0].sum()) * 9.81
            self.feet_contact_force = FOOT_CONTACT_FORCE_FRAC * weight
        self.motion, self.mdp, self.gamma = motion, mdp, gamma
        self.eval_mode = eval_mode
        self.randomize = not eval_mode if randomize is None else randomize
        self.dr = dr or DRCfg()
        dr_scale = {t: 1.0 for t in self.dr.terms} if dr_scale is None else dict(dr_scale)
        if not set(dr_scale) <= self.dr.terms or not all(0.0 <= s <= 1.0 for s in dr_scale.values()):
            raise ValueError(f"dr_scale {dr_scale} needs dr terms {sorted(self.dr.terms)} and scales in [0, 1]")
        self.dr_scale = {t: float(dr_scale.get(t, 0.0)) if self.randomize else 0.0 for t in self.dr.terms}
        self.dr_on = frozenset(t for t, s in self.dr_scale.items() if s > 0)
        if reset_a_prev not in ("pose", "zero"):
            raise ValueError(f"reset_a_prev must be 'pose' or 'zero', got {reset_a_prev!r}")
        self.reset_a_prev = reset_a_prev
        self.reset_temp = reset_temp
        self.substeps = round(CONTROL_DT / sim_cfg.dt)
        if "delay" in self.dr.terms and self.substeps < 4:
            raise ValueError("actuator delay needs the 5 ms physics steps of make_sim(device, args) with args.dr")
        self.max_episode_steps = max_episode_steps if not eval_mode else 10**9
        self.reset_noise = reset_noise and not eval_mode
        dev = self.device
        self.default_q = self.robot.data.default_joint_pos.torch[0].clone()
        self.alpha = torch.tensor([action_scale(n) for n in JOINT_NAMES], device=dev)
        self.offset_half = torch.tensor([self.dr.joint_offset_half(n)
                                         for n in JOINT_NAMES], device=dev)  # fmt: skip
        self.com_body_id = self.robot.find_bodies("pelvis" if ROBOT_NAME == "tiangong3" else TORSO_BODY)[0][0]

        self.xi = torch.zeros(self.N, self.dr.xi_dim, device=dev)
        self._setup_friction()
        if not self.randomize:
            self.xi[:, 0] = 1.0
        else:
            self.xi[:, 0] = torch.empty(self.N, device=dev).uniform_(*(self.dr.ground_friction or FRICTION_RANGE))
            com = torch.stack(
                (
                    torch.empty(self.N, device=dev).uniform_(*self.dr.com_x),
                    torch.empty(self.N, device=dev).uniform_(-0.05, 0.05),
                    torch.empty(self.N, device=dev).uniform_(-0.05, 0.05),
                ),
                -1,
            )
            self.xi[:, 30:33] = com
            default_com = self.robot.data.body_com_pose_b.torch[:, self.com_body_id, :3].clone()
            self.robot.set_coms_index(coms=(default_com + com).unsqueeze(1), body_ids=[self.com_body_id])
        self._apply_friction()
        if self.dr.terms:
            self._setup_dr()
        self.ankle_sat = torch.zeros(self.N, device=dev)

        self.f = torch.zeros(self.N, dtype=torch.long, device=dev)
        self.ep_step = torch.zeros(self.N, dtype=torch.long, device=dev)
        self.a_prev = torch.zeros(self.N, 29, device=dev)
        self.target_prev = torch.zeros(self.N, 29, device=dev)
        self.delay = torch.zeros(self.N, len(DELAY_GROUPS), dtype=torch.long, device=dev)
        self.hold_left = torch.zeros(self.N, dtype=torch.long, device=dev)
        self.target_delay = (GroupedTargetDelay(self.N, JOINT_NAMES, self.dr.max_delay, dev)
                             if "delay" in self.dr.terms else None)
        self.push_timer = torch.zeros(self.N, dtype=torch.long, device=dev)
        self.start_bin = torch.zeros(self.N, dtype=torch.long, device=dev)
        self.ep_disc_ret = torch.zeros(self.N, device=dev)
        self.ep_ret = torch.zeros(self.N, device=dev)
        self.G_max = MAX_STEP_REWARD / (1 - gamma)
        self.bin_G = torch.full((motion.num_bins,), 0.0, device=dev)
        self.bin_w_avg = torch.full((motion.num_bins,), 1.0 / motion.num_bins, device=dev)
        self.done_eval = torch.zeros(self.N, dtype=torch.bool, device=dev)
        self.failed_eval = torch.zeros(self.N, dtype=torch.bool, device=dev)
        self.root_xy_exceeded = torch.zeros(self.N, dtype=torch.long, device=dev)
        self._n_nonfinite = torch.zeros((), dtype=torch.long, device=dev)
        self._post = self._post_step if eval_mode else torch.compile(self._post_step)
        self.reset(torch.arange(self.N, device=dev))

    def _setup_friction(self):
        mgr = self.sim.backend_manager
        model = mgr.get_model()
        self._mu_view = wp.to_torch(self.robot._root_view.get_attribute("shape_material_mu", model)[:, 0])
        shape_body = wp.to_torch(model.shape_body)
        mu_all = wp.to_torch(model.shape_material_mu)
        mu_all[shape_body < 0] = (self.dr.ground_friction or FRICTION_RANGE)[0] if self.randomize else 1.0

    def _apply_friction(self):
        self._mu_view[:] = self.xi[:, :1]
        self.sim.backend_manager.add_model_change(ModelFlags.SHAPE_PROPERTIES)

    def _setup_dr(self):
        """Every extended xi entry starts at its nominal value; then the start-up terms in use are drawn."""
        c, d, dev, N = self.dr, self.robot.data, self.device, self.N
        self.kp0, self.kd0 = d.joint_stiffness.torch.clone(), d.joint_damping.torch.clone()
        self.mass0, self.inertia0 = d.body_mass.torch.clone(), d.body_inertia.torch.clone()
        self.arm0, self.fric0 = d.joint_armature.torch.clone(), d.joint_friction_coeff.torch.clone()
        self.visc0 = d.joint_viscous_friction_coeff.torch.clone()
        self.arm_lo, self.arm_hi = (torch.tensor(x, device=dev) for x in per_joint(c.armature_scale))
        self.xi[:, KP] = to_unit(1.0, *c.kp_scale)
        self.xi[:, KD] = to_unit(1.0, *c.kd_scale)
        self.xi[:, ARMATURE] = to_unit(1.0, self.arm_lo, self.arm_hi)
        self.xi[:, JOINT_FRICTION] = to_unit(1.0, *c.friction_scale)
        self.xi[:, MASS] = to_unit(1.0, *c.mass_scale)
        self.xi[:, DELAY] = to_unit(0.0, 0, c.max_delay)
        self.u_arm = uniform(self.arm_lo, self.arm_hi, (N, 29), dev)
        self.u_fric = uniform(*c.friction_scale, (N, 29), dev)
        self.u_mass = uniform(*c.mass_scale, (N, len(MASS_SEGMENTS)), dev)
        if "contact" in c.terms:
            self._setup_contact()
            self.xi[:, CONTACT] = -1.0
            self.u_contact = torch.rand(N, device=dev)
        self._apply_startup_dr(self.dr_on | (c.terms & {"contact"}))

    def _setup_contact(self):
        """Per-environment views of the MuJoCo contact parameters of the foot collision shapes. The feet get a
        large solmix, so that their solref / solimp, not the shared ground's, apply to foot-ground contacts."""
        model = self.sim.backend_manager.get_model()
        mj = model.mujoco
        ids = [[] for _ in range(self.N)]
        for s, label in enumerate(model.shape_label):
            parts = label.split("/")
            env = re.search(r"/env_(\d+)/", label)
            if env and len(parts) > 1 and re.fullmatch(r".*ankle_roll.*link", parts[-2]) and parts[-1] != "ankle_self_hull":
                ids[int(env.group(1))].append(s)
        if not ids[0] or any(len(i) != len(ids[0]) for i in ids):
            raise RuntimeError(f"found {sorted({len(i) for i in ids})} foot collision shapes per environment")
        self.foot_shapes = torch.tensor(ids, device=self.device)
        if bool((wp.to_torch(mj.solref_mode)[self.foot_shapes] != 1).any()):
            raise RuntimeError("the foot shapes need raw MuJoCo solref values (mjc:solref in the robot USD)")
        self._solref, self._solimp = wp.to_torch(mj.solref), wp.to_torch(mj.geom_solimp)
        wp.to_torch(mj.geom_solmix)[self.foot_shapes] = 1e3
        phys_dt = CONTROL_DT / 4
        if self.dr.contact_hard[0] < 2 * phys_dt - 1e-9:
            raise ValueError(f"contact_hard time constant {self.dr.contact_hard[0]} s is below 2 physics steps ({phys_dt} s)")

    def _apply_startup_dr(self, terms: frozenset[str]):
        """Start-up terms, fixed per environment until their scale changes."""
        c, r, s = self.dr, self.robot, self.dr_scale
        if "armature" in terms:
            arm = 1.0 + s["armature"] * (self.u_arm - 1.0)
            r.write_joint_armature_to_sim_index(armature=self.arm0 * arm)
            self.xi[:, ARMATURE] = to_unit(arm, self.arm_lo, self.arm_hi)
        if "joint_friction" in terms:
            fric = 1.0 + s["joint_friction"] * (self.u_fric - 1.0)
            r.write_joint_friction_coefficient_to_sim_index(joint_friction_coeff=self.fric0 * fric,
                                                            joint_viscous_friction_coeff=self.visc0 * fric)
            self.xi[:, JOINT_FRICTION] = to_unit(fric, *c.friction_scale)
        if "mass" in terms:
            mass = 1.0 + s["mass"] * (self.u_mass - 1.0)
            m = mass[:, [mass_segment(b) for b in r.body_names]]
            r.set_masses_index(masses=self.mass0 * m)
            r.set_inertias_index(inertias=self.inertia0 * m.unsqueeze(-1))
            self.xi[:, MASS] = to_unit(mass, *c.mass_scale)
        if "contact" in terms:
            h = (s["contact"] * self.u_contact).unsqueeze(-1)
            lo, hi = (torch.tensor(x, device=self.device) for x in (c.contact_soft, c.contact_hard))
            tc = lo[0] * (hi[0] / lo[0]) ** h
            imp = lo[1:] + h * (hi[1:] - lo[1:])
            k = self.foot_shapes.shape[1]
            self._solref[self.foot_shapes, 0] = tc.expand(-1, k)
            self._solimp[self.foot_shapes, 0] = imp[:, :1].expand(-1, k)
            self._solimp[self.foot_shapes, 1] = imp[:, 1:].expand(-1, k)
            self.sim.backend_manager.add_model_change(ModelFlags.SHAPE_PROPERTIES)
            self.xi[:, CONTACT] = 2 * h.squeeze(-1) - 1

    def set_dr_scale(self, scale: dict[str, float]):
        """Change the range scale of ``dr`` terms mid-training (missing terms: 0): start-up terms and push
        timers now, pd/delay at each environment's next reset."""
        if not self.randomize:
            return
        new = {t: float(scale.get(t, 0.0)) for t in self.dr.terms}
        changed = frozenset(t for t in new if new[t] != self.dr_scale[t])
        if not changed:
            return
        was_on = self.dr_on
        self.dr_scale = new
        self.dr_on = frozenset(t for t, s in new.items() if s > 0)
        self._apply_startup_dr(changed)
        if "push" in self.dr_on - was_on:
            self.push_timer[:] = self._push_interval(self.N)

    def _reset_dr(self, env_ids: torch.Tensor):
        """Per-episode terms."""
        c, n, dev, s = self.dr, len(env_ids), self.device, self.dr_scale
        if "pd" in self.dr_on:
            kp = 1.0 + s["pd"] * (uniform(*c.kp_scale, (n, 29), dev) - 1.0)
            kd = 1.0 + s["pd"] * (uniform(*c.kd_scale, (n, 29), dev) - 1.0)
            mgr = self.sim.backend_manager
            pending = ModelFlags.JOINT_DOF_PROPERTIES in mgr._model_changes
            self.robot.write_joint_stiffness_to_sim_index(stiffness=self.kp0[env_ids] * kp, env_ids=env_ids)
            self.robot.write_joint_damping_to_sim_index(damping=self.kd0[env_ids] * kd, env_ids=env_ids)
            if not pending:
                mgr._model_changes.discard(ModelFlags.JOINT_DOF_PROPERTIES)
                mgr.add_model_change(ModelFlags.JOINT_DOF_FORCE_PROPERTIES)
            self.xi[env_ids, KP] = to_unit(kp, *c.kp_scale)
            self.xi[env_ids, KD] = to_unit(kd, *c.kd_scale)
        if "delay" in self.dr_on:
            self.delay[env_ids] = torch.randint(0, round(s["delay"] * c.max_delay) + 1, (n, len(DELAY_GROUPS)), device=dev)
            self.xi[env_ids, DELAY] = to_unit(self.delay[env_ids].float(), 0, c.max_delay)
        if "push" in self.dr_on:
            self.push_timer[env_ids] = self._push_interval(n)

    def _hold(self, a: torch.Tensor) -> torch.Tensor:
        """Control-loop stalls: with hold_prob (times the delay range in use) per step, the previous executed action
        stays for 1..hold_max control steps."""
        c, dev = self.dr, self.device
        start = (self.hold_left == 0) & (torch.rand(self.N, device=dev) < c.hold_prob * self.dr_scale.get("delay", 0.0))
        self.hold_left = torch.where(start, torch.randint(1, c.hold_max + 1, (self.N,), device=dev), self.hold_left)
        held = self.hold_left > 0
        self.hold_left = (self.hold_left - 1).clamp(min=0)
        return torch.where(held.unsqueeze(-1), self.a_prev, a)

    def _push_interval(self, n: int) -> torch.Tensor:
        return (uniform(*self.dr.push_interval_s, (n,), self.device) / CONTROL_DT).round().long()

    def _push_due(self) -> torch.Tensor:
        self.push_timer -= 1
        return self.push_timer <= 0

    def _push(self, S1, push: torch.Tensor, n: int):
        """Add a random root velocity every 1-5 s per environment; ``push``:
        the ``n`` due environments."""
        ids = torch.nonzero_static(push, size=n).squeeze(-1)
        half = self.dr_scale["push"] * torch.tensor(self.dr.push_lin_vel + self.dr.push_ang_vel, device=self.device)
        vel = torch.cat((S1[2][ids], S1[3][ids]), -1) + (2 * torch.rand(n, 6, device=self.device) - 1) * half
        self.robot.write_root_link_velocity_to_sim_index(root_velocity=vel, env_ids=ids)
        self.push_timer[ids] = self._push_interval(n)

    @property
    def n_nonfinite(self) -> int:
        """Diverged transitions so far (a host sync)."""
        return int(self._n_nonfinite)

    def state(self):
        d = self.robot.data
        pose = d.root_link_pose_w.torch.clone()
        vel = d.root_link_vel_w.torch.clone()
        p = pose[:, :3] - self.scene.env_origins
        quat = pose[:, 3:7]
        R = quat_to_mat(torch.cat((quat[:, 3:4], quat[:, :3]), -1))
        return (p, R, vel[:, :3], vel[:, 3:6], d.joint_pos.torch.clone(), d.joint_vel.torch.clone())

    def sample_frames(self, n: int) -> tuple[torch.Tensor, torch.Tensor]:
        m = self.motion
        soft = torch.softmax(-self.reset_temp * self.bin_G / self.G_max, 0)
        self.bin_w_avg.mul_(0.999).add_(0.001 * soft)
        probs = 0.5 / m.num_bins + 0.4 * soft + 0.1 * self.bin_w_avg / self.bin_w_avg.sum()
        bins = torch.multinomial(probs, n, replacement=True)
        start = m.bin_start[bins]
        end = torch.minimum(start + 50, m.clip_end[m.bin_clip[bins]])
        f = start + (torch.rand(n, device=self.device) * (end - start).float()).long()
        return f, bins

    def reset(self, env_ids: torch.Tensor, frames: torch.Tensor | None = None):
        if len(env_ids) == 0:
            return
        n = len(env_ids)
        dev = self.device
        if frames is None:
            frames, bins = self.sample_frames(n)
        else:
            bins = self.motion.frame_bin[frames]
        m = self.motion
        p, R, v, w, q, qd = (x.clone() for x in m.ref_state(frames))
        if self.mdp.cfg.reset_ground_feet and self.mdp.feet.numel():
            ref_foot_z = m.ref_bodies(frames)[0][..., self.mdp.feet, 2].min(-1).values
            p[:, 2] = p[:, 2] - (ref_foot_z - 0.056)
        if self.reset_noise:
            p = p + torch.stack(
                (torch.empty(n, device=dev).uniform_(-0.05, 0.05), torch.empty(n, device=dev).uniform_(-0.05, 0.05),
                 torch.empty(n, device=dev).uniform_(-0.01, 0.01)), -1)  # fmt: skip
            rv = torch.stack(
                (torch.empty(n, device=dev).uniform_(-0.1, 0.1), torch.empty(n, device=dev).uniform_(-0.1, 0.1),
                 torch.empty(n, device=dev).uniform_(-0.2, 0.2)), -1)  # fmt: skip
            R = so3_exp(rv) @ R
            v = v + torch.stack(
                (torch.empty(n, device=dev).uniform_(-0.5, 0.5), torch.empty(n, device=dev).uniform_(-0.5, 0.5),
                 torch.empty(n, device=dev).uniform_(-0.2, 0.2)), -1)  # fmt: skip
            w = w + torch.stack(
                (torch.empty(n, device=dev).uniform_(-0.52, 0.52), torch.empty(n, device=dev).uniform_(-0.52, 0.52),
                 torch.empty(n, device=dev).uniform_(-0.78, 0.78)), -1)  # fmt: skip
            q = q + torch.empty_like(q).uniform_(-0.1, 0.1)
        q = torch.clamp(q, self.mdp.kin.q_lo, self.mdp.kin.q_hi)
        quat = mat_to_quat(R)
        pose = torch.cat((p + self.scene.env_origins[env_ids], quat[:, 1:4], quat[:, 0:1]), -1)
        self.robot.write_root_link_pose_to_sim_index(root_pose=pose, env_ids=env_ids)
        self.robot.write_root_link_velocity_to_sim_index(root_velocity=torch.cat((v, w), -1), env_ids=env_ids)
        self.robot.write_joint_position_to_sim_index(position=q, env_ids=env_ids)
        self.robot.write_joint_velocity_to_sim_index(velocity=qd, env_ids=env_ids)
        self.robot.set_joint_position_target_index(target=q, env_ids=env_ids)
        self.target_prev[env_ids] = q
        if self.target_delay is not None:
            self.target_delay.reset(env_ids, q)
        self.f[env_ids] = frames
        self.ep_step[env_ids] = 0
        self.hold_left[env_ids] = 0
        self.root_xy_exceeded[env_ids] = 0
        self.start_bin[env_ids] = bins
        self.ep_disc_ret[env_ids] = 0.0
        self.ep_ret[env_ids] = 0.0
        if self.randomize:
            self.xi[env_ids, 1:30] = torch.empty(n, 29, device=dev).uniform_(-1.0, 1.0) * self.offset_half
        if self.reset_a_prev == "pose":
            a0 = (q - self.default_q - self.xi[env_ids, 1:30]) / self.alpha
            self.a_prev[env_ids] = a0
        else:
            self.a_prev[env_ids] = 0.0
        if self.dr.terms:
            self._reset_dr(env_ids)
        self.scene.reset(env_ids)
        if self.dr.const_force:
            self._reset_force(env_ids)

    def _reset_force(self, env_ids: torch.Tensor):
        """Constant horizontal world-frame pelvis force per episode, up to const_force times the push scale; after
        scene.reset, which clears the wrench composer."""
        n, dev = len(env_ids), self.device
        mag = self.dr.const_force * self.dr_scale.get("push", 0.0) * torch.rand(n, device=dev)
        ang = 2 * math.pi * torch.rand(n, device=dev)
        f = torch.stack((mag * ang.cos(), mag * ang.sin()), -1)
        self.xi[env_ids, self.dr.force_xi] = f / self.dr.const_force
        forces = torch.cat((f, torch.zeros(n, 1, device=dev)), -1).unsqueeze(1)
        self.robot.permanent_wrench_composer.set_forces_and_torques_index(
            forces=forces, body_ids=[self.com_body_id], env_ids=env_ids.to(torch.int32), is_global=True)

    def refresh(self):
        """Propagate written states so that ``state()`` is consistent after a reset."""
        self.sim.forward() if hasattr(self.sim, "forward") else None
        self.scene.update(0.0)

    def _post_step(self, S, S1, f, a, a_prev, ep_step):
        """Reward, termination and the stored transition of a control step from S to S1."""
        f1 = f + 1
        r, terms, term = self.mdp.reward_and_termination(S1, f1, a, a_prev, qd_prev=S[5])
        s, s1 = flatten_state(S), flatten_state(S1)
        bad = ~((torch.isfinite(s1) & (s1.abs() < SIM_STATE_BOUND)).all(-1) & torch.isfinite(r))
        s = torch.where(bad.unsqueeze(-1), torch.nan_to_num(s).clamp(-SIM_STATE_BOUND, SIM_STATE_BOUND), s)
        s1 = torch.where(bad.unsqueeze(-1), s, s1)
        S1 = tuple(torch.where(bad.view(-1, *[1] * (x.dim() - 1)), x0, x) for x0, x in zip(S, S1))
        r = torch.where(bad, 0.0, r)
        any_bad = bad.any()
        terms = {k: torch.where(any_bad, torch.nan_to_num(v, nan=0.0, posinf=0.0, neginf=0.0), v) for k, v in terms.items()}
        term = term | bad
        clip_end = self.motion.clip_end[self.motion.clip_id[f]]
        timeout = (f1 >= clip_end) | (ep_step + 1 >= self.max_episode_steps)
        xy_error = (S1[0][..., :2] - self.motion.ref_root_p(f1)[..., :2]).norm(dim=-1)
        xy_truncated = torch.zeros_like(term)
        if self.mdp.cfg.trunc_root_xy and not self.eval_mode:
            count, xy_truncated = root_xy_truncation(
                xy_error, self.root_xy_exceeded, self.mdp.cfg.trunc_root_xy,
                self.mdp.cfg.trunc_root_xy_min_steps, term)
            self.root_xy_exceeded.copy_(count)
            timeout = timeout | xy_truncated
        terms["root_xy_error"] = xy_error
        terms["root_xy_truncated"] = xy_truncated.float()
        terms["truncated"] = (timeout & ~term).float()
        terms.update({k: v.float() for k, v in episode_end_reasons(
            term, xy_truncated, f1 >= clip_end, ep_step + 1 >= self.max_episode_steps).items()})
        return s, s1, S1, r, terms, term, term | timeout, bad, f1

    def step(self, a: torch.Tensor, S=None) -> dict:
        """``S``: the current ``state()``, if the caller has it already."""
        S = self.state() if S is None else S
        f = self.f.clone()
        xi = self.xi.clone()
        a_prev = self.a_prev.clone()
        ep_step = self.ep_step.clone()
        a = self.mdp.executed_action(a, xi)
        if self.dr.hold_prob and "delay" in self.dr_on:
            a = self._hold(a)
        target = self.default_q + xi[:, 1:30] + self.alpha * a
        self.ankle_sat.zero_()
        with record_function("env.physics"):
            for k in range(self.substeps):
                tgt = self.target_delay.step(target, self.delay) if self.target_delay is not None else target
                self.robot.set_joint_position_target_index(target=tgt)
                self.scene.write_data_to_sim()
                self.sim.step(render=False)
            self.target_prev = target
            self.scene.update(CONTROL_DT)
        S1 = self.state()
        with record_function("env.post"):
            s, s1, S1, r, terms, term, done, bad, f1 = self._post(S, S1, f, a, a_prev, ep_step)
        terms["ankle_motor_sat"] = self.ankle_sat / self.substeps
        self._n_nonfinite += bad.sum()
        push = self._push_due() if "push" in self.dr_on else torch.zeros_like(done)
        n_push, n_done = torch.stack((push.sum(), done.sum())).tolist()
        if n_push:
            self._push(S1, push, n_push)
        out = {
            "s": s, "a": a.clone(), "a_prev": a_prev, "f": f, "s1": s1, "r": r,
            "term": term, "terminated": term, "truncated": done & ~term,
            "root_xy_truncated": terms["root_xy_truncated"].bool(),
            "done": done, "cut": push | bad, "ep_step": ep_step, "xi": xi, "terms": terms,
        }  # fmt: skip
        if self.feet_contact is not None:
            fz = self.feet_contact.data.net_forces_w.torch[:, self.feet_contact_ids, 2]
            out["contact"] = (fz > self.feet_contact_force).float()
        self.ep_disc_ret += (self.gamma ** ep_step.float()) * r
        self.ep_ret += r
        self.f = f1
        self.ep_step = ep_step + 1
        self.a_prev = a.clone()
        if self.eval_mode:
            self.failed_eval |= term & ~self.done_eval
            self.done_eval |= done
            return out
        if n_done:
            ids = torch.nonzero_static(done, size=n_done).squeeze(-1)
            T = self.ep_step[ids].float()
            boot = torch.where(term[ids], 0.0, (self.gamma**T) * (self.ep_ret[ids] / T) / (1 - self.gamma))
            G = self.ep_disc_ret[ids] + boot
            b = self.start_bin[ids]
            self.bin_G.index_put_((b,), 0.8 * self.bin_G[b] + 0.2 * G)
            out["ep_len"] = T
            out["ep_ret_norm"] = self.ep_ret[ids] / (T * MAX_STEP_REWARD)
            with record_function("env.reset"):
                self.reset(ids)
        return out
