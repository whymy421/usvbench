"""A07 (MPPI v3b / v3k) unit tests, CPU only. Run: python -B -m pytest -q scripts/test_mppi_v3b.py

v3b / v3k = v3 with another bow-error shape of the heading term (MPPIParams.heading_shape "behind" / "turnloss").
Development inputs only (synthetic fields / walls, nominal model); no evaluation key is used.
"""
import math
import sys
from dataclasses import replace
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import mppi_controller as mc  # noqa: E402
import mppi_g39_fix as g39  # noqa: E402

# Golden v3 / c3 rollouts (3 control steps: action surge, action yaw, cost_min, as float hex) computed with the tree
# BEFORE v3b (commit 5e139e6, scripts/mppi_controller.py sha256 11a3a41a...); same inputs as _golden_inputs().
GOLDEN = {
    "c3/gates_straight": [
        "-0x1.6bf84c0000000p-3", "0x1.efa6300000000p-1", "0x1.e7a8240000000p+16",
        "0x1.fffdfe0000000p-1", "0x1.87bd880000000p-6", "0x1.e7911e0000000p+16",
        "0x1.9cedd20000000p-1", "0x1.3be11a0000000p-10", "0x1.e77bba0000000p+16",
    ],
    "c3/goal_geodesic": [
        "0x1.c555700000000p-1", "0x1.9ca4680000000p-3", "0x1.ec9db20000000p+16",
        "0x1.3d7c380000000p-1", "-0x1.01956c0000000p-2", "0x1.ec6e200000000p+16",
        "0x1.1f4abe0000000p-1", "0x1.bf8b4a0000000p-2", "0x1.ec4b420000000p+16",
    ],
    "c3/goal_straight_astern": [
        "-0x1.68c9260000000p-3", "0x1.ee12960000000p-1", "0x1.e560b60000000p+16",
        "0x1.fff9520000000p-1", "0x1.824dea0000000p-6", "0x1.e54b040000000p+16",
        "0x1.9cd6d60000000p-1", "0x1.f4afec0000000p-9", "0x1.e535fc0000000p+16",
    ],
    "c3/hold_straight": [
        "-0x1.42be800000000p-3", "0x1.db68da0000000p-1", "0x1.e22ed60000000p+16",
        "0x1.fff7620000000p-1", "0x1.36b30a0000000p-6", "0x1.e21a9c0000000p+16",
        "0x1.9ccf420000000p-1", "0x1.28a8260000000p-5", "0x1.e205140000000p+16",
    ],
    "v3/gates_straight": [
        "0x1.3acea60000000p-2", "0x1.3c9a100000000p-1", "0x1.e99b560000000p+16",
        "0x1.fec01e0000000p-1", "-0x1.99d3220000000p-5", "0x1.e981cc0000000p+16",
        "0x1.fffffe0000000p-1", "0x1.c4a0500000000p-2", "0x1.e967f40000000p+16",
    ],
    "v3/goal_geodesic": [
        "0x1.b2fe520000000p-1", "0x1.d18dda0000000p-3", "0x1.ec9f2e0000000p+16",
        "0x1.3e7f440000000p-1", "-0x1.fb5e800000000p-3", "0x1.ec70440000000p+16",
        "0x1.265ecc0000000p-1", "0x1.82ed8a0000000p-2", "0x1.ec4d260000000p+16",
    ],
    "v3/goal_straight_astern": [
        "-0x1.5efffa0000000p-3", "0x1.ed6b8e0000000p-1", "0x1.e7918c0000000p+16",
        "0x1.fffffc0000000p-1", "0x1.7cb2e80000000p-6", "0x1.e779be0000000p+16",
        "0x1.fffb4e0000000p-1", "0x1.573e6a0000000p-2", "0x1.e765740000000p+16",
    ],
    "v3/hold_straight": [
        "0x1.46fd6c0000000p-1", "-0x1.5a91960000000p-1", "0x1.e3555a0000000p+16",
        "-0x1.6473440000000p-1", "-0x1.450cc20000000p-2", "0x1.e349940000000p+16",
        "-0x1.09c06c0000000p-5", "0x1.43d3b40000000p-2", "0x1.e343680000000p+16",
    ],
    "v3h/gates_straight": [
        "0x1.3acea60000000p-2", "0x1.3c9a100000000p-1", "0x1.e99b560000000p+16",
        "0x1.fec01e0000000p-1", "-0x1.99d3220000000p-5", "0x1.e981cc0000000p+16",
        "0x1.fffffe0000000p-1", "0x1.c4a0500000000p-2", "0x1.e967f40000000p+16",
    ],
    "v3h/goal_geodesic": [
        "0x1.b2fe520000000p-1", "0x1.d18dda0000000p-3", "0x1.ec9f2e0000000p+16",
        "0x1.3e7f440000000p-1", "-0x1.fb5e800000000p-3", "0x1.ec70440000000p+16",
        "0x1.265ecc0000000p-1", "0x1.82ed8a0000000p-2", "0x1.ec4d260000000p+16",
    ],
    "v3h/goal_straight_astern": [
        "-0x1.5efffa0000000p-3", "0x1.ed6b8e0000000p-1", "0x1.e7918c0000000p+16",
        "0x1.fffffc0000000p-1", "0x1.7cb2e80000000p-6", "0x1.e779be0000000p+16",
        "0x1.fffb4e0000000p-1", "0x1.573e6a0000000p-2", "0x1.e765740000000p+16",
    ],
    "v3h/hold_straight": [
        "0x1.46fd6c0000000p-1", "-0x1.5a91960000000p-1", "0x1.e3555a0000000p+16",
        "-0x1.6473440000000p-1", "-0x1.450cc20000000p-2", "0x1.e349940000000p+16",
        "-0x1.09c06c0000000p-5", "0x1.43d3b40000000p-2", "0x1.e343680000000p+16",
    ],
}


def _golden_inputs():
    n = g39.GRID_CELLS
    cell = 0.25
    origin = torch.tensor([[-5.0, -20.0]])
    gx = origin[0, 0] + cell * torch.arange(n, dtype=torch.float32)
    gy = origin[0, 1] + cell * torch.arange(n, dtype=torch.float32)
    Y, X = torch.meshgrid(gy, gx, indexing="ij")
    field = (40.0 - X * math.cos(0.3) - Y * math.sin(0.3)).reshape(1, -1)
    ts = torch.arange(-8.0, 8.0, 0.25)
    centers = torch.stack((4.0 + ts * math.cos(-0.35), -ts * math.sin(-0.35) + 1.0), -1)[None].float()
    radii = torch.full((1, len(ts)), 0.125)
    active = torch.ones((1, len(ts)), dtype=torch.bool)
    cases = {"goal_geodesic": ("goal", True, [[[30.0, 5.0]]]), "goal_straight_astern": ("goal", False, [[[-15.0, 2.0]]]),
             "gates_straight": ("gates", False, [[[-6.0, 3.0], [-12.0, 8.0], [-20.0, 8.0]]]),
             "hold_straight": ("hold", False, [[[-4.0, -3.0]]])}
    return field, origin, cell, centers, radii, active, cases


def _golden_actions(variant):
    dyn = mc.VesselDynamicsV2("blueboat_v2")
    terms = mc.mppi_v3_heading_terms(dyn)
    field, origin, cell, centers, radii, active, cases = _golden_inputs()
    p = g39.params_for_variant(mc.MPPIParams(), variant,
                               heading_terms=terms if g39.variant_flags(variant).get("heading") else None)
    out = {}
    for name, (mode, geo, tg) in cases.items():
        q = replace(p, geodesic_potential=bool(geo and p.geodesic_potential))
        ctrl = mc.MPPIController(1, "cpu", params=q, dynamics=dyn)
        if q.geodesic_potential:
            ctrl.set_potential(field, origin, torch.tensor([cell]), torch.tensor([True]))
        st = torch.tensor([[0.3, -0.2, 0.4, 1.0, 0.1, 0.2]])
        acts = []
        for _ in range(3):
            a, info = ctrl.rollout(st, targets=torch.tensor(tg), goal_radius=2.0, mode=mode,
                                   obstacle_centers=centers, obstacle_radii=radii, obstacle_active=active)
            acts += [float(a[0, 0]).hex(), float(a[0, 1]).hex(), float(info["cost_min"][0]).hex()]
            st = dyn.step(st, a)
        out["%s/%s" % (variant, name)] = acts
    return out


def test_flags_older_variants_unchanged_and_v3b():
    assert g39.variant_flags("base") == {"dock_deadzone": False, "geodesic": False, "field_rule": None}
    assert g39.variant_flags("c3") == {"dock_deadzone": True, "geodesic": True, "field_rule": "capsule"}
    v3 = {"dock_deadzone": True, "geodesic": True, "field_rule": "capsule", "connect_scan": True, "heading": True}
    assert g39.variant_flags("v3") == v3
    assert g39.variant_flags("v3h") == dict(v3, connect_scan=False)
    assert g39.variant_flags("v3c") == dict(v3, heading=False)
    assert g39.variant_flags("v3b") == dict(v3, heading_shape="behind")
    assert g39.variant_flags("v3k") == dict(v3, heading_shape="turnloss")
    assert g39.RELEASE_VARIANT == "c3"


def test_param_dicts():
    dyn = mc.VesselDynamicsV2("wamv_vrx_v2_opt1")
    terms = mc.mppi_v3_heading_terms(dyn)
    v3 = g39.params_for_variant(mc.MPPIParams(), "v3", heading_terms=terms)
    assert "heading_shape" not in v3.as_dict() and v3.heading_shape == ""
    for variant, shape in (("v3b", "behind"), ("v3k", "turnloss")):
        p = g39.params_for_variant(mc.MPPIParams(), variant, heading_terms=terms)
        assert p.as_dict() == dict(v3.as_dict(), heading_shape=shape)
        with pytest.raises(ValueError):
            g39.params_for_variant(mc.MPPIParams(), variant)              # needs the vessel's weights
    assert "heading_shape" not in g39.params_for_variant(mc.MPPIParams(), "c3").as_dict()
    with pytest.raises(ValueError):
        mc.MPPIParams(heading_shape="behind").validate()                 # needs the heading term on
    with pytest.raises(ValueError):
        replace(v3, heading_shape="cos").validate()                      # unknown shape name


def test_journal_params_select_v3b_v3k(monkeypatch):
    for variant, shape in (("v3b", "behind"), ("v3k", "turnloss")):
        monkeypatch.setenv(g39.VARIANT_ENV, variant)
        for vessel in ("blueboat_v2", "wamv_vrx_v2_opt1"):
            p, stamp = mc.journal_mppi_params(vessel)
            t = mc.mppi_v3_heading_terms(mc.VesselDynamicsV2(vessel))
            assert stamp["g39_variant"] == variant and p.heading_shape == shape
            assert p.w_heading_m_per_rad == t["w_heading_m_per_rad"] and p.heading_gate_m == t["heading_gate_m"]


def _cost_of_heading(shape, psi_deg):
    """Closed form of each bow-error shape (radians), checked against the rollout in the next test."""
    psi = math.radians(psi_deg)
    return {"behind": max(0.0, psi - 0.5 * math.pi), "turnloss": psi - math.sin(psi),
            "": 0.5 * math.pi * (1.0 - math.cos(psi))}[shape]


def test_shapes_against_the_rollout():
    """One-step horizon from rest (yaw stays put within one 1/60 s step to < 0.01 deg): the rollout's cost spread
    between two bow errors equals w * (1 + w_terminal) * shape difference (position terms cancel: same position)."""
    dyn = mc.VesselDynamicsV2("blueboat_v2")
    terms = mc.mppi_v3_heading_terms(dyn)
    for variant, shape in (("v3", ""), ("v3b", "behind"), ("v3k", "turnloss")):
        p = replace(g39.params_for_variant(mc.MPPIParams(), variant, heading_terms=terms), geodesic_potential=False,
                    H=1, K=2, sigma=(1.0e-6, 1.0e-6), w_effort=0.0)
        costs = {}
        for psi_deg in (0.0, 30.0, 100.0, 170.0):
            ctrl = mc.MPPIController(1, params=p, dynamics=dyn)
            st = torch.tensor([[0.0, 0.0, math.radians(psi_deg), 0.0, 0.0, 0.0]])
            _, info = ctrl.rollout(st, targets=torch.tensor([[[30.0, 0.0]]]), goal_radius=2.0)
            costs[psi_deg] = float(info["cost_min"][0])
        for psi_deg in (30.0, 100.0, 170.0):
            want = terms["w_heading_m_per_rad"] * (1.0 + p.w_terminal) * (
                _cost_of_heading(shape, psi_deg) - _cost_of_heading(shape, 0.0))
            assert abs((costs[psi_deg] - costs[0.0]) - want) < 2e-3 * max(1.0, abs(want)), (variant, psi_deg)


@pytest.mark.skipif(not GOLDEN, reason="golden values not embedded")
def test_v3_and_c3_rollouts_bit_identical_to_the_tree_before_v3b():
    got = {}
    for variant in ("c3", "v3", "v3h"):
        got.update(_golden_actions(variant))
    assert got == GOLDEN


def _closed_loop(p, targets, steps):
    dyn = mc.VesselDynamicsV2("blueboat_v2")
    ctrl = mc.MPPIController(1, params=p, dynamics=dyn)
    st = torch.zeros((1, 6))
    acts, astern = [], 0
    for _ in range(steps):
        a, _ = ctrl.rollout(st, targets=targets, goal_radius=2.0)
        acts.append(a)
        st = dyn.step(st, a)
        astern += float(st[0, 3]) < -0.1
    return torch.cat(acts), astern, st


def _variant(name):
    terms = mc.mppi_v3_heading_terms(mc.VesselDynamicsV2("blueboat_v2"))
    flags = g39.variant_flags(name)
    return replace(g39.params_for_variant(mc.MPPIParams(), name, heading_terms=terms if flags.get("heading") else None),
                   geodesic_potential=False)                           # no raster in these unit tests


def test_v3b_is_free_within_the_beam():
    """Route ahead (psi_0 = 10 deg; no sample turns past 90 deg in the 1 s horizon): v3b acts exactly as the
    heading term off; v3 and v3k charge the 10 deg (v3k only ~ psi^3 / 6)."""
    targets = torch.tensor([[[20.0 * math.cos(0.17), 20.0 * math.sin(0.17)]]])
    acts = {name: _closed_loop(_variant(name), targets, 20)[0] for name in ("c3", "v3b", "v3", "v3k")}
    assert torch.equal(acts["v3b"], acts["c3"])
    assert not torch.equal(acts["v3"], acts["c3"])


@pytest.mark.parametrize("variant", ["v3b", "v3k"])
def test_turns_bow_first_when_the_goal_is_behind(variant):
    targets = torch.tensor([[[-20.0, 0.0]]])                          # goal dead astern
    _, astern_off, _ = _closed_loop(_variant("c3"), targets, 120)    # 2 s
    _, astern_new, final = _closed_loop(_variant(variant), targets, 120)
    assert astern_off > 100 and astern_new <= 45
    assert abs(float(final[0, 2])) > 1.0                              # bow swung toward the goal


