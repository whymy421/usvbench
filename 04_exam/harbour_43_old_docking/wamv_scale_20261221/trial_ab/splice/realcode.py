"""Run the small tasks' OWN observation code without Isaac.

The env classes cannot be imported without isaaclab, but the observation methods are plain torch code over `self`.  Here
the method source is cut out of the tree's file with `ast`, compiled in a namespace that holds torch and the tree's real
pure modules (ppo_vnext_a11, ppo_vnext_a11_terms, journal_kernels, d7_point_return), and called on a fake `self` that
carries the same tensors the env would (open water: no obstacle, so every ray reads the maximum range).

What is real here: the assembly of the observation (dot, cross, distance / d0, body-motion divisors, ray normalisation,
docking's six native numbers, the clock features, the dock-motion numbers).  What is a stand-in: reading the physical
state (root pose / velocity tensors are given directly) and the berth memory of docking (`_journal_memory_step` returns
the numbers the test hands in).
"""
from __future__ import annotations

import ast
import math
import textwrap
import types
from pathlib import Path

import numpy as np

from . import config as C
from . import geometry as G


def cut_method(path, class_name, method_name):
    """Source text of `class_name.method_name` in the file `path` (dedented)."""
    path = Path(path)
    text = path.read_text(encoding="utf-8")
    tree = ast.parse(text, filename=str(path))
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == class_name:
            for item in node.body:
                if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)) and item.name == method_name:
                    return textwrap.dedent(ast.get_source_segment(text, item, padded=True))
    raise LookupError("%s.%s not found in %s" % (class_name, method_name, path))


def compile_method(path, class_name, method_name, namespace):
    src = cut_method(path, class_name, method_name)
    ns = dict(namespace)
    exec(compile(src, "%s:%s.%s" % (Path(path).name, class_name, method_name), "exec"), ns)  # noqa: S102 - tree code
    return ns[method_name]


def _tensor(x, dtype=None):
    import torch
    return torch.as_tensor(np.asarray(x), dtype=dtype or torch.float32)


# ---------------------------------------------------------------------------------------------- hazard_nav
def reference_hazard_nav(spec: C.PolicySpec, case, tree_dir=None):
    """The tree's HazardNavEnv._journal_get_observations (+ A11HazardNav clock / body_motion) on a fake env.

    case: pos_xy, yaw, body_vel (surge, sway, yaw rate), goal_xy, d0_m, ticks (episode_length_buf), route_length_m
    Returns the 44 numbers as float32 numpy."""
    import torch
    tree_dir = Path(tree_dir or C.TREE_DIRS[spec.tree_key])
    with G.tree_context(tree_dir):
        import tasks._shared.ppo_vnext_a11 as A
        import tasks._shared.ppo_vnext_a11_terms as TM
        import tasks._shared.obs_superset as SUP
        get_obs = compile_method(tree_dir / "tasks/hazard_nav/hazard_nav_env.py", "HazardNavEnv",
                                 "_journal_get_observations", {"torch": torch, "math": math, "np": np})
        body_obs = compile_method(tree_dir / "tasks/hazard_nav/hazard_nav_env.py", "HazardNavEnv",
                                  "_body_motion_observation",
                                  {"torch": torch, "SPEED_SCALE_MPS": SUP.SPEED_SCALE_MPS})
        clock_obs = compile_method(tree_dir / "tasks/hazard_nav/a11_hazard_nav.py", "A11HazardNav", "clock_obs",
                                   {"torch": torch, "A": A, "TM": TM})
        body_motion = compile_method(tree_dir / "tasks/hazard_nav/a11_hazard_nav.py", "A11HazardNav", "body_motion",
                                     {"torch": torch, "A": A, "TM": TM})
        u_top = A.top_speed_mps("blueboat")
        lines = _lines(A, spec, case["route_length_m"])
        pos = _tensor(case["pos_xy"]).reshape(1, 2)
        yaw = float(case["yaw"])
        v = np.asarray(case["body_vel"], dtype=np.float64)

        a11 = types.SimpleNamespace(
            motion_norm=(spec.speed_norm != "fixed2" or spec.yawrate_norm != "fixed"), clock=True, frames=1,
            speed_div=TM.speed_divisor(spec.speed_norm, u_top),
            yaw_div=TM.yaw_rate_divisor(spec.yawrate_norm, 1.0, C.R_MAX_RPS),
            control_dt=C.CONTROL_DT_S, route_on=False,
            standard=torch.tensor([lines["standard_time_s"]], dtype=torch.float64),
            extreme=torch.tensor([lines["extreme_time_s"]], dtype=torch.float64),
            env=types.SimpleNamespace(episode_length_buf=torch.tensor([int(case["ticks"])])))
        a11.clock_obs = types.MethodType(clock_obs, a11)
        a11.body_motion = types.MethodType(body_motion, a11)

        yaw_t = torch.tensor([yaw], dtype=torch.float32)
        fwd = torch.stack((torch.cos(yaw_t), torch.sin(yaw_t)), dim=-1)
        quat = torch.tensor([[math.cos(yaw / 2.0), 0.0, 0.0, math.sin(yaw / 2.0)]], dtype=torch.float32)
        env = types.SimpleNamespace()
        env.robot = types.SimpleNamespace(data=types.SimpleNamespace(
            root_link_pose_w=torch.cat((torch.cat((pos, torch.zeros(1, 1)), dim=-1), quat), dim=-1),
            root_com_vel_w=torch.zeros(1, 6)))
        env.scene = types.SimpleNamespace(env_origins=torch.zeros(1, 3))
        env.obstacle_active = torch.zeros(1, 0, dtype=torch.bool)
        env._d7_visible = torch.zeros(1, 0, dtype=torch.bool)
        env._journal_obs_sealed = False
        env.target_pos = _tensor(case["goal_xy"]).reshape(1, 2)
        env.d0_per_env = torch.tensor([float(case["d0_m"])], dtype=torch.float32)
        env.cfg = types.SimpleNamespace(ray_max_range_m=spec.ray_max_range_m, yaw_rate_obs_scale_rad_s=1.0)
        env._a11 = a11
        env._forward_2d = lambda: fwd
        env._body_motion_measurement = lambda: torch.tensor(v.reshape(1, 3), dtype=torch.float32)
        env._journal_rays = lambda mask: torch.full((1, spec.ray_count), float(spec.ray_max_range_m))
        env.journal_estimates = lambda com, body, rays: types.SimpleNamespace(position=com, velocity=body, rays=rays)
        env._body_motion_observation = types.MethodType(body_obs, env)
        out = get_obs(env)["policy"]
    return out.reshape(-1).numpy().astype(np.float32), lines


def _lines(A, spec, route_length_m):
    """The tree's own referee lines (ppo_vnext_a11.episode_lines) of an episode with route length L: the frozen deadline
    that makes referee.route_length = L is 2 L + dwell."""
    dwell = A.referee.DWELL_S.get(A.referee.task_key(spec.task), 0.0)
    table = A.load_train_table(spec.kext_table) if hasattr(A, "load_train_table") else A.referee.load_table()
    return A.episode_lines(spec.task, "blueboat", 2.0 * float(route_length_m) + dwell, [], table, uncapped=True)


# ---------------------------------------------------------------------------------------------- docking
def reference_docking(spec: C.PolicySpec, case, tree_dir=None):
    """The tree's DockingEnv._journal_get_observations (+ A11Family.extra_obs / clock_obs, A11Docking.dock_motion_obs).

    case adds: berth_heading, entered, hold (the berth memory numbers the real `_journal_memory_step` would return).
    The berth point is the env origin in the real env: positions are given RELATIVE to the berth point."""
    import torch
    tree_dir = Path(tree_dir or C.TREE_DIRS["docking"])
    with G.tree_context(tree_dir):
        G.stub_package("tasks", tree_dir / "tasks")
        G.stub_package("tasks.docking", tree_dir / "tasks" / "docking")
        import tasks._shared.ppo_vnext_a11 as A
        import tasks._shared.ppo_vnext_a11_terms as TM
        ns = {"torch": torch, "math": math, "np": np, "__name__": "tasks.docking.docking_env",
              "__package__": "tasks.docking"}
        get_obs = compile_method(tree_dir / "tasks/docking/docking_env.py", "DockingEnv", "_journal_get_observations", ns)
        fam = tree_dir / "tasks/_shared/a11_family.py"
        fam_ns = {"torch": torch, "A": A, "TM": TM}
        clock_obs = compile_method(fam, "A11Family", "clock_obs", fam_ns)
        extra_obs = compile_method(fam, "A11Family", "extra_obs", fam_ns)
        body_motion = compile_method(fam, "A11Family", "body_motion", fam_ns)
        dock_motion = compile_method(tree_dir / "tasks/docking/a11_docking.py", "A11Docking", "dock_motion_obs",
                                     {"torch": torch, "F": types.SimpleNamespace(A=A), "TM": TM})
        u_top = A.top_speed_mps("blueboat")
        lines = _lines(A, spec, case["route_length_m"])
        a11 = types.SimpleNamespace(
            motion_norm=True, speed_div=TM.speed_divisor(spec.speed_norm, u_top), yaw_div=1.0, clock=True,
            sk_timer=False, dock_motion=spec.dock_motion, line_obs_on=False, control_dt=C.CONTROL_DT_S,
            obs_table=None, top_speed=u_top, constants={"r_max_rps": C.R_MAX_RPS},
            standard=torch.tensor([lines["standard_time_s"]], dtype=torch.float64),
            extreme=torch.tensor([lines["extreme_time_s"]], dtype=torch.float64),
            env=types.SimpleNamespace(episode_length_buf=torch.tensor([int(case["ticks"])])))
        for name, fn in (("clock_obs", clock_obs), ("extra_obs", extra_obs), ("body_motion", body_motion),
                         ("dock_motion_obs", dock_motion)):
            setattr(a11, name, types.MethodType(fn, a11))
        yaw = float(case["yaw"])
        pos = _tensor(case["pos_xy"]).reshape(1, 2)
        quat = torch.tensor([[math.cos(yaw / 2.0), 0.0, 0.0, math.sin(yaw / 2.0)]], dtype=torch.float32)
        vel6 = torch.zeros(1, 6)
        # the real code rotates the world velocity into the body frame: hand it the world velocity of the body vector
        c, s = math.cos(yaw), math.sin(yaw)
        v = case["body_vel"]
        vel6[0, 0], vel6[0, 1], vel6[0, 5] = c * v[0] - s * v[1], s * v[0] + c * v[1], v[2]
        env = types.SimpleNamespace()
        env.robot = types.SimpleNamespace(data=types.SimpleNamespace(
            root_link_pose_w=torch.cat((torch.cat((pos, torch.zeros(1, 1)), dim=-1), quat), dim=-1), root_com_vel_w=vel6))
        env.scene = types.SimpleNamespace(env_origins=torch.zeros(1, 3))
        env.cfg = types.SimpleNamespace(ray_count=spec.ray_count, ray_max_range_m=spec.ray_max_range_m,
                                        observation_speed_scale_mps=C.SPEED_SCALE_FIXED_MPS,
                                        observation_distance_scale_m=C.DOCK_DISTANCE_SCALE_M)
        env._jd_wall_centers = torch.zeros(1, 0, 2, dtype=torch.float64)
        env._jd_wall_radii = torch.zeros(1, 0, dtype=torch.float64)
        env._d7_centers = torch.zeros(1, 0, 2, dtype=torch.float64)
        env._d7_radii = torch.zeros(1, 0, dtype=torch.float64)
        env._d7_visible = torch.zeros(1, 0, dtype=torch.bool)
        env._jd_heading = torch.tensor([float(case.get("berth_heading", 0.0))], dtype=torch.float64)
        env._jd_reward_version = 2
        env._a11 = a11
        env.journal_estimates = lambda com, body, rays: types.SimpleNamespace(position=com, velocity=body, rays=rays)
        entered = torch.tensor([float(case["entered"])])
        hold = torch.tensor([float(case["hold"])])
        env._journal_memory_step = lambda est, rot, vel, quat: (entered, hold)
        out = get_obs(env)["policy"]
    return out.reshape(-1).numpy().astype(np.float32), lines
