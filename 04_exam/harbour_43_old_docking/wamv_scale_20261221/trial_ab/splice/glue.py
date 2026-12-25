"""Glue between the harbour env (Isaac, run machine only) and the adapters.  Written against the attribute names of
port_obs57's harbor_mission_env.py (`_journal_get_observations`, lines 2213-2321) and tested here only on a fake env.

STUB for the real thing: nothing in this file has been run against Isaac.
"""
from __future__ import annotations

import math

import numpy as np

from . import config as C
from .adapter import HarbourState, RayFan


def state_from_harbour_env(env, row=0):
    """HarbourState of env row `row` right after `env._journal_get_observations()` ran (it fills env.journal_estimate with
    the own-state estimates the harbour's own policies and the classical controllers read).  Positions are env-local."""
    est = env.journal_estimate
    pose = env.robot.data.root_link_pose_w[row]
    w, x, y, z = (float(v) for v in pose[3:7])
    yaw = math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
    return HarbourState(
        tick=int(env.episode_length_buf[row]),
        pos_xy=np.asarray(est.position[row].detach().cpu(), dtype=np.float64).reshape(2),
        yaw=yaw,
        body_vel=np.asarray(est.velocity[row].detach().cpu(), dtype=np.float64).reshape(3),
        rays=np.asarray(est.rays[row].detach().cpu(), dtype=np.float64).reshape(-1),
        ray_fan=RayFan(int(env.cfg.ray_count), float(env.cfg.ray_max_range_m), 0.0),
        stage_flag=int(env.phase[row]))


def action_to_env(action, num_envs=1, row=0, device="cpu"):
    """[surge, yaw] in [-1, 1] -> the (num_envs, 2) action tensor of the harbour env (other rows zero)."""
    import torch
    a = torch.zeros((num_envs, C.ACTION_DIM), dtype=torch.float32, device=device)
    a[row] = torch.as_tensor(np.asarray(action, dtype=np.float32), device=device)
    return a
