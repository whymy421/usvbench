"""Docking (journal task 'docking'): the small-boat recipe's numbers -> another vessel (WAM-V), for vessel_scale on.

史进 2026-12-21 (总管 work order): convert only, do not redesign. The run command keeps the SMALL boat's dock_r1_params
(plan D02-DK-BB-43V2C); this module converts them once, in the env (a11_dock_r1.DockR1 / a11_docking) and, for the
record, in the trainer's plan (a11.dock_vessel_scale: before / after of every number). A converted key whose given value is
not the small boat's is refused (SMALL), so numbers that were already converted by hand are never converted again.
Never called on the BlueBoat or with vessel_scale off. No torch here (the trainer's preflight loads it)."""
from . import vessel_scale as VS

# the numbers that are converted, at the small boat's formal values (plan 43V2C a11.dock_r1_params, else the code default)
SMALL = {"v_ref_mps_1": 2.09, "v_ref_mps_2": 2.98, "v_ref_mps_3": 2.93, "e_brake_zero": 1.0, "e_stop_v": 0.6,
         "e_keep_v": 2.5, "e_rate_tol": 0.05, "e_rate_hi": 0.5, "circle_excl_s": 1.0, "gate_soft_m": 1.47,
         "lag_rate": 1.0}
# the reference speeds of the three path parts are MEASURED, not converted (大脑 12-22, item 2): the median speed of the
# WAM-V journal PID on the calm docking episodes, taken the way the small boat's 2.09 / 2.98 / 2.93 were taken
V_REF_MEASURED = {"wamv": {"v_ref_mps_1": 1.924, "v_ref_mps_2": 2.253, "v_ref_mps_3": 2.217}}
E_STOP_V_TOLS = 2.0                 # e_stop_v = 2 x v_tol (the referee's settle speed)
REFEREE_V_TOL_MPS = 0.3             # both vessels (journal_cfg_v2; the env uses the episode's own referee value)
GATE_SOFT_HALF_WIDTHS = 1.0034      # gate_soft_m = 1.0034 x the berth half width (small boat 1.47 / 1.465)
V_ALLOW_FLOOR_MPS = 0.3             # the allowed-speed curve's floor: kept
NEEDS = {"gate": "r2", "e_mode": "brake"}     # the recipe the conversion was written for (e_speed_hi is unused there)


class DockScaleError(ValueError):
    pass


def problems(params):
    """Refusal texts for the complete small-boat parameter dict (code defaults filled in)."""
    out = ["vessel_scale on (docking) needs dock_r1_params %s=%s (got %r)" % (k, v, params.get(k))
           for k, v in NEEDS.items() if params.get(k) != v]
    out += ["vessel_scale on (docking) converts the small boat's %s = %r itself; got %r (already converted?)"
            % (k, v, params.get(k)) for k, v in SMALL.items()
            if params.get(k) is None or abs(float(params[k]) - v) > 1.0e-9]
    return out


def convert(params, scale, run_ratio):
    """(converted copy of the complete parameter dict, {key: {small, value, rule}}). gate_soft_m and e_stop_v are taken
    per episode by the env (berth half width, referee settle speed): the record gives the factor / the 0.3 m/s value and
    the copy keeps gate_soft_m at the small value, which the env does not read."""
    bad = problems(params)
    if bad:
        raise DockScaleError("; ".join(bad))
    new, rec = dict(params), {}

    def put(key, value, rule):
        new[key] = value
        rec[key] = {"small": float(params[key]), "value": value, "rule": rule}
    for k in ("v_ref_mps_1", "v_ref_mps_2", "v_ref_mps_3"):
        put(k, V_REF_MEASURED[scale.vessel][k], "measured (this vessel's PID, calm, median)")
    for k in ("e_brake_zero", "e_keep_v"):
        put(k, scale.speed(params[k]), "x U_top ratio")
    put("e_stop_v", E_STOP_V_TOLS * REFEREE_V_TOL_MPS, "2 x the referee's settle speed (0.3 m/s, not converted)")
    for k in ("e_rate_tol", "e_rate_hi"):
        put(k, scale.turn_rate(params[k]), "x r_max ratio")
    put("circle_excl_s", scale.turn_time(params["circle_excl_s"]), "x turn time ratio (r_max_ref / r_max)")
    put("lag_rate", scale.rate_per_s(params["lag_rate"], run_ratio), "/ run-time ratio (T_std - dwell)")
    rec["gate_soft_m"] = {"small": float(params["gate_soft_m"]), "value": None, "half_widths": GATE_SOFT_HALF_WIDTHS,
                          "rule": "1.0034 x the episode's berth half width"}
    return new, rec


def speed_range(pair, scale):
    """A (low, high) start-speed range in m/s x the U_top ratio."""
    return tuple(scale.speed(v) for v in pair)


def allow_knots(knots, scale):
    """The allowed-speed knots (d small-boat m, v m/s): v x the U_top ratio, never below the floor 0.3 m/s (a knot at the
    floor stays there); d is untouched (the env reads the curve at distance / s)."""
    return tuple((d, v if v <= V_ALLOW_FLOOR_MPS else max(V_ALLOW_FLOOR_MPS, scale.speed(v))) for d, v in knots)


def dock_ratios(terms, referee, vehicle, ref_vehicle, dwell_s):
    """(Scale, run-time ratio) of ``vehicle``: (T_std - dwell) over the reference's on the same route scaled by s
    = s x U_top_ref / U_top, whatever the route length."""
    scale = VS.Scale(vehicle, terms.vessel_constants(vehicle), terms.vessel_constants(ref_vehicle))
    k_std, route_ref = 1.5, 30.0
    t = k_std * route_ref * scale.s / referee.U_TOP_MPS[referee.vessel_key(vehicle)] + dwell_s
    t_ref = k_std * route_ref / referee.U_TOP_MPS[referee.vessel_key(ref_vehicle)] + dwell_s
    return scale, VS.run_time_ratio(t, t_ref, dwell_s)
