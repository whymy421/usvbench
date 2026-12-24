"""journal-scaling-v2 (owner decision 2026-11-22): MPPI gates-mode radius = the plan's gate radius, checked against
the referee; v1 keeps the 2.0 m cfg value. CPU only: the REAL journal path-following env on the F3 CPU fixtures.
Run: python -B -m pytest -q scripts/test_mppi_scaling_v2.py"""
from __future__ import annotations

import os
from pathlib import Path
import sys

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.dont_write_bytecode = True
SCRIPTS = Path(__file__).resolve().parent
for _p in (SCRIPTS, SCRIPTS.parent / "tasks" / "path_following" / "tests_journal"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import torch  # noqa: E402

torch.set_num_threads(1)


def _env(vessel):
    import f3_fixtures as F
    F.install_isaaclab_stubs()
    cfg = F.journal_cfg(vessel, num_envs=2, episodes=1)
    env = F.make_env(cfg)
    env.reset()
    return env


def _bridge(env, scaling):
    import eval_mppi
    import journal_controllers as jc
    return eval_mppi.JournalEnvBridge(torch, env, "gates", jc.ray_max_range(env.cfg), scaling=scaling)


def test_gates_radius_is_the_plan_gate_radius_under_v2_only():
    import mppi_controller as mc
    for vessel in ("blueboat_v2", "wamv_vrx_v2_opt1"):
        env = _env(vessel)
        plan_radius = float(env.cfg.journal_plan.params["gate_radius_m"])
        s = mc.vessel_length_scale(vessel)
        assert abs(plan_radius - 2.0 * s) < 1e-9
        v1 = _bridge(env, mc.JOURNAL_SCALING_V1)
        assert v1.goal_radius == float(env.cfg.goal_radius) == 2.0            # the v1 (2026-10 certificate) value
        v2 = _bridge(env, mc.JOURNAL_SCALING_V2)
        assert v2.goal_radius == plan_radius
        targets, index = v2.targets()                                      # runs the referee check once
        assert targets.shape[1] == env.cfg.num_waypoints and v2._gate_radius_checked
        if vessel == "blueboat_v2":
            assert v1.goal_radius == v2.goal_radius                        # BlueBoat bit-identical


def test_gates_radius_check_refuses_a_referee_mismatch():
    import mppi_controller as mc
    env = _env("wamv_vrx_v2_opt1")
    bridge = _bridge(env, mc.JOURNAL_SCALING_V2)
    env._journal_oracle.gate_radius[1] = 2.0                               # tampered referee radius
    try:
        bridge.targets()
        raise AssertionError("a referee radius different from the MPPI radius must end the run")
    except SystemExit as exc:
        assert "differs from the referee" in str(exc)
