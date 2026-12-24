"""A07 (MPPI v3) unit tests, CPU only. Run: python -B -m pytest -q scripts/test_mppi_v3.py"""
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import mppi_g39_fix as g39  # noqa: E402
from classical_planner_pid import occupancy_grid_windowed  # noqa: E402


def _scan(ranges, pos=(0.0, 0.0), yaw=0.0):
    count = len(ranges)
    ang = yaw + np.arange(count) * (2.0 * math.pi / count)
    r = np.asarray(ranges, dtype=np.float64)
    pts = np.asarray(pos)[None, :] + r[:, None] * np.stack((np.cos(ang), np.sin(ang)), -1)
    return pts, r


def _wall_ranges(distance, count=36, max_range=1.0e3):
    """Infinite straight wall x = distance seen from the origin (rays pointing at +x hit it)."""
    out = []
    for k in range(count):
        c = math.cos(2.0 * math.pi * k / count)
        out.append(distance / c if c > 1.0e-6 and distance / c < max_range else max_range)
    return out


def test_wall_far_away_has_no_free_channel_when_connected():
    pts, r = _scan(_wall_ranges(40.0))
    hit = r < 1.0e3 * (1 - 1e-6)
    spacing = 0.125
    extra = g39.connected_scan_points(pts, r, hit, spacing)
    xs = np.arange(30.0, 50.0, 0.25)
    ys = np.arange(-15.0, 15.0, 0.25)
    rung = 0.579
    radii_old = np.full(int(hit.sum()), spacing)
    occ_old = occupancy_grid_windowed(pts[hit], radii_old, xs, ys, rung)
    both = np.vstack((pts[hit], extra))
    occ_new = occupancy_grid_windowed(both, np.full(len(both), spacing), xs, ys, rung)
    # a column x = const crossing the wall: old raster has free cells inside |y| < 10 at x = 40 (a channel)
    col = int(round((40.0 - 30.0) / 0.25))
    band = (ys > -10.0) & (ys < 10.0)
    assert (~occ_old[band, col]).any()          # rows are y in occupancy_grid_windowed
    assert occ_new[band, col].all()


def test_range_jump_is_not_joined():
    ranges = [1.0e3] * 36
    ranges[0], ranges[1] = 20.0, 35.0        # foreground pillar edge, background surface
    pts, r = _scan(ranges)
    hit = r < 1.0e3 * (1 - 1e-6)
    assert len(g39.connected_scan_points(pts, r, hit, 0.125)) == 0
    ranges[1] = 21.0                         # same surface
    pts, r = _scan(ranges)
    assert len(g39.connected_scan_points(pts, r, r < 999.0, 0.125)) > 0


def test_cyclic_neighbour_and_misses():
    ranges = [1.0e3] * 36
    ranges[35], ranges[0] = 10.0, 10.0
    pts, r = _scan(ranges)
    assert len(g39.connected_scan_points(pts, r, r < 999.0, 0.125)) > 0
    ranges[35] = 1.0e3
    pts, r = _scan(ranges)
    assert len(g39.connected_scan_points(pts, r, r < 999.0, 0.125)) == 0


def test_heading_terms_and_param_dicts():
    import torch
    import mppi_controller as mc
    base = mc.MPPIParams()
    assert "w_heading_m_per_rad" not in base.as_dict()            # v2.6.x dicts unchanged
    for vessel in ("blueboat_v2", "wamv_vrx_v2_opt1"):
        dyn = mc.VesselDynamicsV2(vessel)
        t = mc.mppi_v3_heading_terms(dyn)
        u, r = dyn.terminal_speed_forward(), dyn.terminal_yaw_rate()
        assert abs(t["w_heading_m_per_rad"] - u / r) < 1e-12 and abs(t["heading_gate_m"] - u * math.pi / r) < 1e-12
        on = g39.params_for_variant(base, "v3", heading_terms=t)
        assert on.as_dict()["w_heading_m_per_rad"] == t["w_heading_m_per_rad"]
        assert on.geodesic_potential and on.dock_deadzone_fraction == g39.DOCK_DEADZONE_FRACTION
    off = g39.params_for_variant(base, "c3")
    assert off.w_heading_m_per_rad == 0.0 and off.as_dict() == g39.params_for_variant(base, "c3").as_dict()
    import pytest
    with pytest.raises(ValueError):
        g39.params_for_variant(base, "v3")
    with pytest.raises(ValueError):
        mc.MPPIParams(w_heading_m_per_rad=1.0).validate()


def test_variant_selection_env(monkeypatch):
    monkeypatch.delenv(g39.VARIANT_ENV, raising=False)
    assert g39.selected_variant() == g39.RELEASE_VARIANT == "c3"
    monkeypatch.setenv(g39.VARIANT_ENV, "v3")
    assert g39.selected_variant() == "v3"
    assert g39.variant_flags("v3")["connect_scan"] and g39.variant_flags("v3")["heading"]
    assert "connect_scan" not in g39.variant_flags("c3")
    monkeypatch.setenv(g39.VARIANT_ENV, "nope")
    import pytest
    with pytest.raises(ValueError):
        g39.selected_variant()


def test_heading_term_off_is_bit_identical_and_on_turns_bow_first():
    import torch
    import mppi_controller as mc
    dyn = mc.VesselDynamicsV2("blueboat_v2")
    base = mc.MPPIParams()
    state = torch.zeros((1, 6))
    targets = torch.tensor([[[-20.0, 0.0]]])                      # goal dead astern
    a1, _ = mc.MPPIController(1, params=base, dynamics=dyn).rollout(state, targets=targets, goal_radius=2.0)
    a2, _ = mc.MPPIController(1, params=mc.MPPIParams(), dynamics=dyn).rollout(state, targets=targets, goal_radius=2.0)
    assert torch.equal(a1, a2)
    on = g39.params_for_variant(base, "v3", heading_terms=mc.mppi_v3_heading_terms(dyn))
    from dataclasses import replace
    on = replace(on, geodesic_potential=False)                    # no raster in this unit test
    ctrl_old, ctrl_new = mc.MPPIController(1, params=base, dynamics=dyn), mc.MPPIController(1, params=on, dynamics=dyn)
    s_old = s_new = state
    astern_old = astern_new = 0
    for _ in range(120):                                          # 2 s
        a, _ = ctrl_old.rollout(s_old, targets=targets, goal_radius=2.0)
        s_old = dyn.step(s_old, a)
        b, _ = ctrl_new.rollout(s_new, targets=targets, goal_radius=2.0)
        s_new = dyn.step(s_new, b)
        astern_old += float(s_old[0, 3]) < -0.1
        astern_new += float(s_new[0, 3]) < -0.1
    # released reverses almost the whole 2 s; v3 backs off briefly (<= 0.75 s, nominal model) and turns
    assert astern_old > 100 and astern_new <= 45
    assert abs(float(s_new[0, 2])) > 1.0                           # bow swung toward the goal


def test_default_guide_is_the_c3_raster():
    guide = g39.GeodesicGuide(1, vessel="blueboat_v2", ray_max_range_m=30.0, field_rule="capsule")
    assert guide.connect_scan is False
    pts_r = np.asarray(_wall_ranges(12.0, max_range=30.0))
    pos, yw = np.zeros((1, 2)), np.zeros(1)
    c_old, r_old = guide._obstacles(0, pos, yw, pts_r[None, :])
    on = g39.GeodesicGuide(1, vessel="blueboat_v2", ray_max_range_m=30.0, field_rule="capsule", connect_scan=True)
    c_new, r_new = on._obstacles(0, pos, yw, pts_r[None, :])
    n_hits = int((pts_r < 30.0 * (1 - 1e-6)).sum())
    assert len(c_old) == n_hits and len(c_new) > n_hits
    assert np.array_equal(c_new[:n_hits], c_old)
