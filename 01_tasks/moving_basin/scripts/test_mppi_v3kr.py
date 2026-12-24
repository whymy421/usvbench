"""A07 WAM-V fortress detour: v3kn (v3k without the connected scan, diagnostic) and v3kr (v3k whose heading term
steers by the resolved evidence only) unit tests, CPU only. Run: python -B -m pytest -q scripts/test_mppi_v3kr.py
Development inputs only (synthetic fields / scans, nominal model); no evaluation key is used.
"""
import math
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import mppi_controller as mc  # noqa: E402
import mppi_g39_fix as g39  # noqa: E402
import test_mppi_v3b as T  # noqa: E402

# Golden v3b / v3k rollouts (same inputs and format as test_mppi_v3b.GOLDEN) computed with the tree BEFORE this
# change (g77dev_32 cb4594f, scripts/mppi_controller.py and mppi_g39_fix.py as committed in ce44ba5).
GOLDEN_V3X = {
    "v3b/gates_straight": [
        "-0x1.beeb400000000p-6", "0x1.b8340a0000000p-1", "0x1.e832a80000000p+16",
        "0x1.ffaf740000000p-1", "-0x1.08ba3c0000000p-6", "0x1.e81e2a0000000p+16",
        "0x1.0000000000000p+0", "-0x1.b460a00000000p-4", "0x1.e7fdc40000000p+16",
    ],
    "v3b/goal_geodesic": [
        "0x1.c555700000000p-1", "0x1.9ca4680000000p-3", "0x1.ec9db20000000p+16",
        "0x1.3d7c380000000p-1", "-0x1.01956c0000000p-2", "0x1.ec6e200000000p+16",
        "0x1.1f4abe0000000p-1", "0x1.bf8b4a0000000p-2", "0x1.ec4b420000000p+16",
    ],
    "v3b/goal_straight_astern": [
        "-0x1.1153d20000000p-3", "0x1.df6a2e0000000p-1", "0x1.e629ca0000000p+16",
        "0x1.fffff80000000p-1", "0x1.3aa4360000000p-6", "0x1.e6134e0000000p+16",
        "0x1.d06e7c0000000p-1", "0x1.f045be0000000p-3", "0x1.e5fe940000000p+16",
    ],
    "v3b/hold_straight": [
        "0x1.5ddcbe0000000p-1", "-0x1.7151f40000000p-1", "0x1.e2af960000000p+16",
        "-0x1.57661e0000000p-1", "0x1.54e9f80000000p-2", "0x1.e2a4980000000p+16",
        "0x1.06c5b80000000p-1", "0x1.c53caa0000000p-1", "0x1.e2990a0000000p+16",
    ],
    "v3k/gates_straight": [
        "0x1.c512540000000p-1", "0x1.9d66080000000p-3", "0x1.e8cec80000000p+16",
        "0x1.3d800a0000000p-1", "-0x1.0185b80000000p-2", "0x1.e8b0c40000000p+16",
        "0x1.1f65a40000000p-1", "0x1.beac520000000p-2", "0x1.e88ec80000000p+16",
    ],
    "v3k/goal_geodesic": [
        "0x1.c4cd780000000p-1", "0x1.9e2ca80000000p-3", "0x1.ec9dc20000000p+16",
        "0x1.3d83b80000000p-1", "-0x1.0178840000000p-2", "0x1.ec6e2e0000000p+16",
        "0x1.1f7f340000000p-1", "0x1.bdc9ea0000000p-2", "0x1.ec4b4e0000000p+16",
    ],
    "v3k/goal_straight_astern": [
        "0x1.c804000000000p-1", "0x1.94e7a00000000p-3", "0x1.e6f60c0000000p+16",
        "0x1.3d57fa0000000p-1", "-0x1.0219ba0000000p-2", "0x1.e6d9220000000p+16",
        "0x1.1e4bee0000000p-1", "0x1.c85e520000000p-2", "0x1.e6b6d60000000p+16",
    ],
    "v3k/hold_straight": [
        "0x1.5e92520000000p-1", "-0x1.72b63a0000000p-1", "0x1.e32f640000000p+16",
        "-0x1.61649a0000000p-1", "-0x1.ffbd640000000p-1", "0x1.e3270c0000000p+16",
        "0x1.b7be8e0000000p-3", "0x1.ff7f060000000p-1", "0x1.e31efc0000000p+16",
    ],
}


def test_flags_and_params():
    v3 = {"dock_deadzone": True, "geodesic": True, "field_rule": "capsule", "connect_scan": True, "heading": True}
    assert g39.variant_flags("v3k") == dict(v3, heading_shape="turnloss")
    assert g39.variant_flags("v3kn") == dict(v3, connect_scan=False, heading_shape="turnloss")
    assert g39.variant_flags("v3kr") == dict(v3, heading_shape="turnloss", heading_reference="resolved")
    for v in ("base", "c1", "c2", "c3", "v3", "v3h", "v3c", "v3b", "v3k", "v3kn"):
        assert "heading_reference" not in g39.variant_flags(v)
    assert g39.RELEASE_VARIANT == "c3"
    terms = mc.mppi_v3_heading_terms(mc.VesselDynamicsV2("wamv_vrx_v2_opt1"))
    k = g39.params_for_variant(mc.MPPIParams(), "v3k", heading_terms=terms)
    assert g39.params_for_variant(mc.MPPIParams(), "v3kn", heading_terms=terms).as_dict() == k.as_dict()
    r = g39.params_for_variant(mc.MPPIParams(), "v3kr", heading_terms=terms)
    assert r.as_dict() == dict(k.as_dict(), heading_reference="resolved")
    assert "heading_reference" not in k.as_dict()
    with pytest.raises(ValueError):
        replace(k, heading_reference="sideways").validate()
    with pytest.raises(ValueError):
        mc.MPPIParams(heading_reference="resolved").validate()           # needs heading term + geodesic


@pytest.mark.skipif(not GOLDEN_V3X, reason="golden values not embedded")
def test_v3b_v3k_rollouts_bit_identical_to_the_tree_before():
    got = {}
    for variant in ("v3b", "v3k"):
        got.update(T._golden_actions(variant))
    assert got == GOLDEN_V3X


def test_v3kn_rollout_equals_v3k_rollout():
    """Same MPPIParams -> same rollout; the variants differ only in the guide's connected scan."""
    a = T._golden_actions("v3k")
    b = T._golden_actions("v3kn")
    assert list(a.values()) == list(b.values())


def test_resolution_radius():
    for vessel, want in (("blueboat_v2", 9.51), ("wamv_vrx_v2_opt1", 29.7)):
        gd = g39.GeodesicGuide(1, vessel=vessel, ray_max_range_m=30.0, field_rule="capsule")
        assert abs(gd.resolution_radius_m(gd.ladder[0], 36) - want) < 0.05 * want, vessel


def _reference_rollouts(valid, angle):
    dyn = mc.VesselDynamicsV2("blueboat_v2")
    terms = mc.mppi_v3_heading_terms(dyn)
    field, origin, cell, centers, radii, active, _ = T._golden_inputs()
    p = g39.params_for_variant(mc.MPPIParams(), "v3kr", heading_terms=terms)
    ctrl = mc.MPPIController(1, "cpu", params=p, dynamics=dyn)
    ctrl.set_potential(field, origin, torch.tensor([cell]), torch.tensor([True]))
    ctrl.set_heading_reference(torch.tensor([[math.cos(angle), math.sin(angle)]]), torch.tensor([valid]))
    st = torch.tensor([[0.3, -0.2, 0.4, 1.0, 0.1, 0.2]])
    acts = []
    for _ in range(3):
        a, info = ctrl.rollout(st, targets=torch.tensor([[[30.0, 5.0]]]), goal_radius=2.0, mode="goal",
                               obstacle_centers=centers, obstacle_radii=radii, obstacle_active=active)
        acts += [float(a[0, 0]).hex(), float(a[0, 1]).hex(), float(info["cost_min"][0]).hex()]
        st = dyn.step(st, a)
    return acts


def test_v3kr_falls_back_to_v3k_when_the_reference_is_invalid_and_uses_it_when_valid():
    v3k = T._golden_actions("v3k")["v3k/goal_geodesic"]
    assert _reference_rollouts(False, 0.0) == v3k                     # invalid -> the v3k rollout bit for bit
    assert _reference_rollouts(True, 0.4 + 0.5 * math.pi) != v3k      # valid -> the term steers by it


def _scan(pos, yaw, walls, count=36, max_range=134.4):
    """Ray ranges against discs (x, y, r)."""
    out = np.full(count, max_range)
    for i in range(count):
        a = yaw + i * 2.0 * math.pi / count
        d = np.array([math.cos(a), math.sin(a)])
        for cx, cy, r in walls:
            q = pos - np.array([cx, cy])
            b = float(q @ d)
            disc = b * b - (float(q @ q) - r * r)
            if disc > 0.0:
                t = -b - math.sqrt(disc)
                if 0.0 < t < out[i]:
                    out[i] = t
    return out


def test_guide_reference_is_the_bearing_without_resolved_evidence_and_bends_round_near_walls():
    vessel = "wamv_vrx_v2_opt1"
    target = np.array([[0.0, 0.0]])
    # a row of posts 60 m ahead (beyond the 29.7 m resolution radius) -> the reference is the exact bearing
    posts = [(x, 60.0, 5.37) for x in np.arange(-60.0, 61.0, 12.97)]
    gd = g39.GeodesicGuide(1, vessel=vessel, ray_max_range_m=134.4, field_rule="capsule", connect_scan=True,
                           resolved_reference=True)
    pos = np.array([[3.0, 125.0]])
    gd.observe(pos, np.array([-1.5]), _scan(pos[0], -1.5, posts)[None], target)
    want = (target[0] - pos[0]) / np.linalg.norm(target[0] - pos[0])
    assert gd.heading_ref_valid[0] and np.allclose(gd.heading_ref[0], want, atol=1e-6)
    assert gd.reference_counts["bearing_no_evidence"] == 1
    # the same wall 12 m ahead (resolved) -> the reference bends away from the straight bearing
    posts = [(x, 112.0, 5.37) for x in np.arange(-60.0, 61.0, 12.97)]
    gd2 = g39.GeodesicGuide(1, vessel=vessel, ray_max_range_m=134.4, field_rule="capsule", connect_scan=True,
                            resolved_reference=True)
    gd2.observe(pos, np.array([-1.5]), _scan(pos[0], -1.5, posts)[None], target)
    assert gd2.heading_ref_valid[0] and gd2.reference_counts["resolved_field"] == 1
    ang = math.degrees(math.acos(float(np.clip(gd2.heading_ref[0] @ want, -1.0, 1.0))))
    assert ang > 20.0
    # the main guide field is the v3k field bit for bit (the reference is extra)
    gk = g39.GeodesicGuide(1, vessel=vessel, ray_max_range_m=134.4, field_rule="capsule", connect_scan=True)
    gk.observe(pos, np.array([-1.5]), _scan(pos[0], -1.5, posts)[None], target)
    assert np.array_equal(gk.field, gd2.field) and np.array_equal(gk.origin, gd2.origin)
    # apply() copies the reference into the controller buffers
    terms = mc.mppi_v3_heading_terms(mc.VesselDynamicsV2(vessel))
    ctrl = mc.MPPIController(1, "cpu", params=g39.params_for_variant(mc.MPPIParams(), "v3kr", heading_terms=terms),
                             dynamics=mc.VesselDynamicsV2(vessel))
    gd2.apply(ctrl)
    assert torch.allclose(ctrl.heading_ref[0], torch.as_tensor(gd2.heading_ref[0])) and bool(ctrl.heading_ref_valid[0])
