"""Policy-only reference pitch augmentation; never changes physical state or reward targets."""
import torch
from .rotations import mat_mul, mat_to_6d, mat_vec


def rotation(pitch):
    c, s = pitch.cos(), pitch.sin()
    z, o = torch.zeros_like(c), torch.ones_like(c)
    return torch.stack((c,z,s,z,o,z,-s,z,c), -1).reshape(*pitch.shape,3,3)


def rotate_six(x, bias):
    cols = x.reshape(*x.shape[:-1],3,2)
    third = torch.linalg.cross(cols[...,0],cols[...,1],dim=-1)
    R = torch.cat((cols,third.unsqueeze(-1)),-1)
    return mat_to_6d(mat_mul(R,bias))


def perturb_obs(obs, pitch):
    return torch.cat((obs[...,:-6],rotate_six(obs[...,-6:],rotation(pitch))),-1)


def perturb_goal(goal, pitch, frames):
    g = goal.reshape(*goal.shape[:-1],frames,-1)
    bias = rotation(pitch).unsqueeze(-3)
    bt = bias.transpose(-1,-2)
    return torch.cat((g[...,:3],rotate_six(g[...,3:9],bias),
                      mat_vec(bt,g[...,9:12]),mat_vec(bt,g[...,12:15]),g[...,15:]),-1).reshape_as(goal)
