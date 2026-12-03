"""Collection-only root XY truncation; never a physical failure/soft termination."""
import torch


def episode_end_reasons(terminated, xy_truncated, motion_end, time_limit):
    """Mutually exclusive reasons: failure > XY cutoff > motion end > time limit."""
    xy = xy_truncated & ~terminated
    motion = motion_end & ~terminated & ~xy
    time = time_limit & ~terminated & ~xy & ~motion
    return {"end_failure": terminated, "end_xy": xy, "end_motion": motion, "end_time": time}


def root_xy_truncation(error, count, threshold, min_steps, terminated):
    """Consecutive exceedances, reset on recovery; failures take precedence."""
    count = torch.where(error >= threshold, count + 1, torch.zeros_like(count))
    return count, (count >= min_steps) & ~terminated
