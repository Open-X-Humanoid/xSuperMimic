"""Joint-target interface and physics-step command delay, shared with deployment checks."""

import torch

CONTROL_VERSION = 2
DELAY_GROUPS = ("legs", "feet", "waist", "arms")


def delay_group_ids(names):
    """Tiangong3 actuator grouping, in canonical joint order."""
    ids = []
    for name in names:
        if name.startswith(("hip_", "knee_")):
            ids.append(0)
        elif name.startswith("ankle_"):
            ids.append(1)
        elif name.startswith("waist_"):
            ids.append(2)
        elif name.startswith(("shoulder_", "elbow_", "wrist_")):
            ids.append(3)
        else:
            raise ValueError(f"No delay group for joint {name}")
    return ids


def clipped_action(a, default_q, alpha, q_lo, q_hi, offset=0.0):
    """Return normalized commanded action after hard joint-target clipping.

    This is the clipped command before actuator delay;
    it is not a measured joint position or delayed target.
    """
    origin = default_q + offset
    target = torch.clamp(origin + alpha * a, min=q_lo, max=q_hi)
    return (target - origin) / alpha


class GroupedTargetDelay:
    """Physics-step FIFO with independently sampled lag for each actuator group."""

    def __init__(self, num_envs, names, max_delay, device):
        self.buffer = torch.zeros(num_envs, max_delay + 1, len(names), device=device)
        self.groups = torch.tensor(delay_group_ids(names), device=device)
        self.head = 0

    def reset(self, env_ids, target):
        self.buffer[env_ids] = target.unsqueeze(1)

    def step(self, target, delays):
        self.buffer[:, self.head] = target
        slots = (self.head - delays[:, self.groups]) % self.buffer.shape[1]
        out = self.buffer.gather(1, slots.unsqueeze(1)).squeeze(1)
        self.head = (self.head + 1) % self.buffer.shape[1]
        return out
