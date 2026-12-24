"""Per-vessel numbers of the path-following line reward and its off-line training starts (WAM-V conversion, 2026-12-21).

ONE place converts, ONE direction: the run sheet always passes the SMALL-BOAT line_params (--a11-line-params), whatever
the vessel; the env (a11_path_following) converts them when vessel_scale is on and the vessel is not the BlueBoat. The
trainer calls the same functions only to write both sets into the plan and to check the env; it never puts converted
numbers on the env cfg. A length / rate number that is neither 0 nor the small boat's formal value is refused on the
converted vessel, so an already converted number cannot be converted a second time.

  per_m, back_in, back_out   points per metre   / s
  off_rate                   points per second  / this task's run-time ratio (vessel_scale.run_time_ratio)
  back_max, start offset, start bounds margin   metres x s
  off_cap (points), start_off (share)           unchanged
The tolerance (2 m x s) is the REFEREE's and does not depend on any switch: line_rule.tolerance_m.
"""
from __future__ import annotations

SMALL_BOAT = {"per_m": 0.5, "off_rate": 0.2, "back_in": 0.5, "back_out": 0.75, "back_max": 20.0}   # D02-PF-BB-42M2
RULE = ("run sheet = small-boat numbers; converted once, by the env: per_m / back_in / back_out / s, off_rate / the "
        "run-time ratio, back_max and the start metres x s; off_cap and start_off unchanged")


class LineScaleError(ValueError):
    pass


def run_ratio(A, task, scale, vessel, reference_vehicle="blueboat_v2", route_m=330.0):
    """(T_std - dwell) of the vessel / of the BlueBoat on the same route / s. No dwell on this task, so the value does
    not depend on ``route_m``. ``A`` = tasks/_shared/ppo_vnext_a11."""
    referee = A.referee
    dwell = referee.DWELL_S.get(referee.task_key(task), 0.0)
    k_std = referee.k_standard(task, referee.load_table())
    t_std = k_std * route_m / referee.U_TOP_MPS[referee.vessel_key(vessel)] + dwell
    t_ref = k_std * (route_m / scale.s) / referee.U_TOP_MPS[referee.vessel_key(reference_vehicle)] + dwell
    return A.vessel_scale.run_time_ratio(t_std, t_ref, dwell)


def make_scale(A, vessel, reference_vehicle="blueboat_v2"):
    return A.vessel_scale.Scale(vessel, A.terms.vessel_constants(vessel), A.terms.vessel_constants(reference_vehicle))


def convert(params, scale, ratio):
    """The numbers in force from the complete small-boat ``params`` (floats); the reference vessel: unchanged."""
    out = dict(params)
    if scale.ref:
        return out
    for name, formal in SMALL_BOAT.items():
        if out[name] != 0.0 and out[name] != formal:
            raise LineScaleError("line_params %s=%r with vessel_scale on: give the small boat's %r (or 0); the code "
                                 "converts it (an already converted number would be converted twice)"
                                 % (name, out[name], formal))
    for name in ("per_m", "back_in", "back_out"):
        out[name] = out[name] / scale.s
    out["off_rate"] = scale.rate_per_s(out["off_rate"], ratio)
    out["back_max"] = scale.metres(out["back_max"])
    return out


def resolve(A, task, vessel, vessel_scale_switch, small):
    """{used, record}: the numbers in force of a run from the complete small-boat numbers. ``record`` is None on the
    BlueBoat (nothing converted, switch on or off). Another vessel needs vessel_scale on."""
    if A.vessel_scale.is_reference(vessel):
        return {"used": dict(small), "scale": None, "record": None}
    if vessel_scale_switch != "on":
        raise LineScaleError("rw_line on %s needs vessel_scale on (the line numbers are the small boat's)" % (vessel,))
    scale = make_scale(A, vessel)
    ratio = run_ratio(A, task, scale, vessel)
    used = convert(small, scale, ratio)
    return {"used": used, "scale": scale,
            "record": {"small_boat": dict(small), "in_force": dict(used), "s": scale.s, "run_time_ratio": ratio,
                       "rule": RULE}}
