"""Opt-in domain randomization for deployment (a task's ``domain_rand`` in supermimic/train_cfg.py, or
``train.py --dr``; Tiangong3), scaling the nominal dynamics parameters of supermimic/tiangong3.py.

Every randomized parameter is also written into the simulator context ``xi``. The world model and the
critic see ``xi`` while the policy does not, so imagination keeps each environment's own dynamics and
the policy has to work across the whole range; a parameter missing from ``xi`` would only blur the
world model towards average dynamics. Any term switches to one extended layout whose size does not
depend on which terms are on, so checkpoints resume across term sets; terms that are off keep their
nominal value. The extended entries are stored normalized to [-1, 1] over their range.

``contact`` (foot-ground contact stiffness) came later: it appends one more entry, is not part of
``all`` (whose meaning old checkpoints store) and is asked for as ``all,contact``. train.py widens the
first layers of a checkpoint without it when resuming with it.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, fields, replace

import torch

from .control import DELAY_GROUPS
from .mdp import XI_DIM
from .robot import JOINT_NAMES, ROBOT_NAME

TERMS = ("pd", "push", "mass", "armature", "joint_friction", "delay", "contact")
ALL_TERMS = frozenset(TERMS) - {"contact"}

if ROBOT_NAME == "tiangong3":
    from .tiangong3 import MASS_SEGMENTS, mass_segment
else:
    MASS_SEGMENTS, mass_segment = [], None

NJ = len(JOINT_NAMES)
KP = slice(XI_DIM, XI_DIM + NJ)
KD = slice(KP.stop, KP.stop + NJ)
ARMATURE = slice(KD.stop, KD.stop + NJ)
JOINT_FRICTION = slice(ARMATURE.stop, ARMATURE.stop + NJ)
MASS = slice(JOINT_FRICTION.stop, JOINT_FRICTION.stop + len(MASS_SEGMENTS))
DELAY = slice(MASS.stop, MASS.stop + len(DELAY_GROUPS))
XI_DIM_DR = DELAY.stop
CONTACT = XI_DIM_DR


def parse_terms(spec: str | None) -> frozenset[str]:
    """``"pd,push"``, ``"all"`` (every term but contact) or ``"all,contact"``; ``""``, ``"none"`` and ``"base"``
    add nothing to the paper's randomization."""
    if not spec or spec in ("none", "base"):
        return frozenset()
    names = {t.strip() for t in spec.split(",") if t.strip()}
    terms = (names - {"all"}) | (ALL_TERMS if "all" in names else frozenset())
    if unknown := terms - set(TERMS):
        raise ValueError(f"unknown --dr term(s) {sorted(unknown)}; choose from {', '.join(TERMS)}, all or all,contact")
    if terms and ROBOT_NAME != "tiangong3":
        raise ValueError("--dr is only available for --robot tiangong3")
    return terms


def describe(terms: frozenset[str]) -> str:
    return ", ".join(t for t in TERMS if t in terms)


TERM_FIELDS = {
    "pd": ("kp_scale", "kd_scale"),
    "push": ("push_interval_s", "push_lin_vel", "push_ang_vel"),
    "mass": ("mass_scale",),
    "armature": ("armature_scale",),
    "joint_friction": ("friction_scale",),
    "delay": ("max_delay", "hold_prob", "hold_max"),
    "contact": ("contact_soft", "contact_hard"),
}
BASE_FIELDS = ("ankle_offset", "ankle_pitch_offset", "ankle_roll_offset", "ground_friction", "const_force", "joint_offset",
               "com_x")
ANKLE_OFFSET_JOINTS = r"ankle_(?:pitch|roll)_[lr]_joint"


def task_terms(domain_rand) -> tuple[frozenset[str], dict]:
    """The terms that are on in a supermimic/train_cfg.py DomainRandCfg, and the ranges that its terms and base
    fields set (base fields only where they differ from the DRCfg default)."""
    names = {f.name for f in fields(domain_rand)} - set(BASE_FIELDS)
    if names != set(TERMS):
        raise ValueError(f"train_cfg domain_rand terms {sorted(names ^ set(TERMS))} are not supermimic/dr.py terms")
    on, params = [], {}
    for k in BASE_FIELDS:
        v = getattr(domain_rand, k, getattr(DRCfg, k))
        if v != getattr(DRCfg, k):
            params[k] = v
    for t in TERMS:
        term = getattr(domain_rand, t)
        if unknown := set(term.params) - set(TERM_FIELDS[t]):
            raise ValueError(f"train_cfg domain_rand.{t}: unknown params {sorted(unknown)}; it takes {list(TERM_FIELDS[t])}")
        params.update(term.params)
        if term.on:
            on.append(t)
    return parse_terms(",".join(on)), params


def describe_scale(scale: dict[str, float]) -> str:
    return ", ".join(f"{t} {100 * scale[t]:.0f}%" for t in TERMS if scale.get(t, 0.0) > 0) or "base only"


LATE_TERMS = frozenset({"push", "delay"})


def parse_curriculum(spec: str | None) -> tuple[int, int] | None:
    """``"A,B"``: base randomization only before iteration A, the terms other than push/delay widen from A,
    push/delay from B (see :func:`curriculum_scale`)."""
    if not spec:
        return None
    try:
        a, b = (int(x) for x in spec.split(","))
    except ValueError:
        raise ValueError(f"--dr_curriculum takes two iterations A,B, got {spec!r}") from None
    if not 0 <= a <= b:
        raise ValueError(f"--dr_curriculum needs 0 <= A <= B, got {spec!r}")
    return a, b


def curriculum_scale(terms: frozenset[str], curriculum: tuple[int, int] | None, ramp: int, it: int, *, late_ramp: int | None = None) -> dict[str, float]:
    """Fraction of each term's range in use at iteration ``it`` (0: nominal, 1: full). Each curriculum stage
    widens linearly over ``ramp`` iterations (0: at once), in 5 % steps since every step rewrites the
    start-up terms of all environments."""
    out = {}
    for t in terms:
        if curriculum is None:
            out[t] = 1.0
            continue
        start = curriculum[1] if t in LATE_TERMS else curriculum[0]
        width = late_ramp if t in LATE_TERMS and late_ramp is not None else ramp
        x = (it - start) / width if width > 0 else float(it >= start)
        out[t] = math.floor(min(max(x, 0.0), 1.0) * 20) / 20
    return out


@dataclass(frozen=True)
class DRCfg:
    terms: frozenset[str] = frozenset()
    kp_scale: tuple[float, float] = (0.9, 1.1)
    kd_scale: tuple[float, float] = (0.85, 1.15)
    push_interval_s: tuple[float, float] = (1.0, 5.0)
    push_lin_vel: tuple[float, float, float] = (0.5, 0.5, 0.2)
    push_ang_vel: tuple[float, float, float] = (0.52, 0.52, 0.78)
    mass_scale: tuple[float, float] = (0.85, 1.15)
    armature_scale: tuple[tuple[str, tuple[float, float]], ...] = (
        (r"(hip|knee)_.*", (0.9, 1.1)),
        (r"ankle_.*", (0.7, 1.2)),
        (r".*", (0.75, 1.25)),
    )
    friction_scale: tuple[float, float] = (0.7, 1.3)
    max_delay: int = 4
    hold_prob: float = 0.0
    hold_max: int = 3
    contact_soft: tuple[float, float, float] = (0.02, 0.9, 0.95)
    contact_hard: tuple[float, float, float] = (0.01, 0.99, 0.99)
    ankle_offset: float = 0.01
    ankle_pitch_offset: float | None = None
    ankle_roll_offset: float | None = None
    ground_friction: tuple[float, float] | None = None
    const_force: float = 0.0
    joint_offset: float = 0.01
    com_x: tuple[float, float] = (-0.025, 0.035)

    def joint_offset_half(self, name: str) -> float:
        if not re.fullmatch(ANKLE_OFFSET_JOINTS, name):
            return self.joint_offset
        value = self.ankle_pitch_offset if "pitch" in name else self.ankle_roll_offset
        return self.ankle_offset if value is None else value

    def __post_init__(self):
        for name in ("ankle_offset", "ankle_pitch_offset", "ankle_roll_offset", "const_force", "joint_offset"):
            value = getattr(self, name)
            if value is not None and (not math.isfinite(value) or value < 0):
                raise ValueError(f"{name} must be finite and nonnegative")
        if not (0.0 <= self.hold_prob <= 1.0 and self.hold_max >= 1):
            raise ValueError("hold_prob must lie in [0, 1] and hold_max be at least 1")
        r = self.ground_friction
        if r is not None and not (len(r) == 2 and 0 < r[0] <= r[1] and math.isfinite(r[1])):
            raise ValueError("ground_friction needs (low, high) with 0 < low <= high")
        if not (len(self.com_x) == 2 and self.com_x[0] <= self.com_x[1] and all(map(math.isfinite, self.com_x))):
            raise ValueError("com_x needs finite (low, high) with low <= high")
        if self.const_force and not self.terms:
            raise ValueError("const_force needs a domain_rand term (the extended xi layout)")

    @property
    def force_xi(self) -> slice:
        """xi entries of the constant pelvis force (world x, y over const_force), after the contact entry."""
        i = XI_DIM_DR + ("contact" in self.terms)
        return slice(i, i + (2 if self.const_force else 0))

    @property
    def xi_dim(self) -> int:
        return self.force_xi.stop if self.terms else XI_DIM

    @classmethod
    def for_dynamics(cls, terms: frozenset[str], dynamics: str = "identified", params: dict | None = None) -> "DRCfg":
        """The ranges for a joint dynamics preset of supermimic/tiangong3.py, then ``params`` (DRCfg fields, as
        from :func:`task_terms`). With ``wide_dr`` the nominal armature and friction are the midpoints of the
        wide randomization ranges, which these scales span."""
        if dynamics == "identified":
            cfg = cls(terms)
        elif dynamics == "wide_dr":
            from .tiangong3 import WIDE_DR_ARMATURE_RANGE as A, WIDE_DR_FRICTION_RANGE as F

            a0, f0 = sum(A) / 2, sum(F) / 2
            cfg = cls(terms, kp_scale=(0.75, 1.25), kd_scale=(0.75, 1.25),
                      armature_scale=((r".*", (A[0] / a0, A[1] / a0)),), friction_scale=(F[0] / f0, F[1] / f0))
        else:
            raise ValueError(f"unknown dynamics {dynamics!r}")
        if not params:
            return cfg
        if unknown := set(params) - {f for names in TERM_FIELDS.values() for f in names} - set(BASE_FIELDS):
            raise ValueError(f"unknown domain randomization ranges {sorted(unknown)}")
        return replace(cfg, **{k: _tuples(v) for k, v in params.items()})


def _tuples(x):
    """Tuples for the lists that ranges become in JSON (push_lin_vel + push_ang_vel concatenates them)."""
    return tuple(_tuples(v) for v in x) if isinstance(x, (list, tuple)) else x


def per_joint(ranges) -> tuple[list[float], list[float]]:
    """Lower and upper bounds in JOINT_NAMES order from ``(pattern, (lo, hi))`` pairs."""
    picked = [next(r for p, r in ranges if re.fullmatch(p, n)) for n in JOINT_NAMES]
    return [r[0] for r in picked], [r[1] for r in picked]


def to_unit(x, lo, hi):
    """Map [lo, hi] to [-1, 1]."""
    return (x - 0.5 * (lo + hi)) / (0.5 * (hi - lo))


def uniform(lo, hi, shape, device) -> torch.Tensor:
    return lo + (hi - lo) * torch.rand(shape, device=device)
