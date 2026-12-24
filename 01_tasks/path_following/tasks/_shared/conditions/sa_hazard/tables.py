"""SA vessel parameters from the registry and the pre-registered tables (tiers, avoidability, NA combinations).
Commit 13: the measured manoeuvring table (manoeuvre_table_v1.json, load_manoeuvre_table) is the dose basis."""
import dataclasses
import hashlib
import json
import math
from pathlib import Path

from . import contact as sa_contact
from . import core
from .bridge import max_release_range_m, na_reason

# ---------------------------------------------------------------------------- commit 13: measured manoeuvring --
# The data file is versioned (file name + schema core.MANOEUVRE_TABLE_SCHEMA) and hashed: the SHA-256 of its CANONICAL
# JSON (json.dumps(sort_keys=True, separators=(",", ":"))) of the parsed file - line endings / indentation of a
# checkout cannot change it - must equal MANOEUVRE_TABLE_SHA256, else every SA env refuses to build (fail closed).
# Regenerate with tools_32_hazv3/stage1f/manoeuvre_test.py (its *_table.json output) whenever the runtime physics
# (the table's measured_by.physics_sources_sha256 lists the files) or the vessel registry changes.
MANOEUVRE_TABLE_FILE = "manoeuvre_table_v1.json"
MANOEUVRE_TABLE_SHA256 = "777785c1b158a17a8db0d6666f6e9b6b0cb63bba77b5b537501f58ee6c2d0efa"   # stage1f run 3 (= run 4)
_MANOEUVRE = {}


def manoeuvre_payload_sha256(payload):
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode("ascii")).hexdigest()


def load_manoeuvre_table(vessel_id, path=None, expected_sha256=None):
    """The measured core.ManoeuvreTable of a journal vessel from the pinned data file (refuses a wrong hash, schema,
    vessel or reaction time)."""
    key = (vessel_id, None if path is None else str(path), expected_sha256)
    if key in _MANOEUVRE:
        return _MANOEUVRE[key]
    src = Path(__file__).resolve().parent / MANOEUVRE_TABLE_FILE if path is None else Path(path)
    payload = json.loads(src.read_text(encoding="ascii"))
    digest = manoeuvre_payload_sha256(payload)
    want = MANOEUVRE_TABLE_SHA256 if expected_sha256 is None else expected_sha256
    if digest != want:
        raise ValueError("REFUSE manoeuvre table %s: canonical sha256 %s != pinned %s" % (src.name, digest, want))
    if payload.get("schema") != core.MANOEUVRE_TABLE_SCHEMA:
        raise ValueError("REFUSE manoeuvre table %s: schema %r" % (src.name, payload.get("schema")))
    block = (payload.get("vessels") or {}).get(vessel_id)
    if block is None:
        raise ValueError("REFUSE manoeuvre table %s: no measured vessel %r" % (src.name, vessel_id))
    if float(block["swerve_margin_beams"]) != core.ESCAPE_CLEARANCE_BEAMS or \
            float(block["witness_clearance_m"]) != core.WITNESS_CLEARANCE_M:
        raise ValueError("REFUSE manoeuvre table %s: measured with other rule constants" % src.name)
    table = core.ManoeuvreTable(vessel_id, block, digest, src.name)
    _MANOEUVRE[key] = table
    return table

# commit 12 (owner decision 2026-11-21, correction B; audit finding 13): the D7 envelope's yaw-rate bound is
# reference_speed / turning_radius = 1.0 m/s / L (dynamic/vessels.py envelope_from_physics; WAM-V 0.18597, BlueBoat
# 0.83276 rad/s), a number of the 1.0 m/s route-anchored scale. The SA rule (dose basis U_top) uses the vessel's own
# turn capability instead: the steady zero-surge spin rate of the journal vehicle's RUNTIME yaw law,
# N_0 = yaw_lin r + yaw_quad r^2 (N_0 = 2 x arm x min(fwd, rev) per motor, the registry's pure_yaw_limit_nm; damping =
# hydro_profiles.swayyaw_profile_spec of the DEFAULT journal profile: WAM-V adds the cross-flow quadratic yaw term
# 1784.61, crossflow_damping.py, controller decision G4-A5). It is the yaw-rate ceiling the envelope itself enforces
# (vessels.py "must not exceed the steady spin rate") and, at U_top, equals min(U_top / L, spin) for both vessels.
# Speed-independent, as before (model.py: "yaw-rate bound, independent of speed in this model").
TURN_RATE_RULE = "steady_spin_runtime_yaw_law_v1"
_TURN = {}


def turn_rate(vessel_id):
    """(max yaw rate rad/s, stamp block) of a journal vessel: the steady spin rate of its default runtime yaw law."""
    if vessel_id not in _TURN:
        from ... import journal_cfg_v2 as plans
        from ... import journal_vehicle
        from ..dynamic.vessels import physics_from_spec_v2
        record = plans.vessel_record(vessel_id)
        spec = journal_vehicle.envelope_spec(journal_vehicle.resolve_journal_vehicle(vessel_id))
        phys, _ = physics_from_spec_v2(spec, reference_speed_mps=record.cruise_speed_m_s,
                                       turning_radius_m=record.turning_radius_design_m)
        r = float(phys.steady_spin_rate_rps)
        if not (math.isfinite(r) and r > 0.0):
            raise ValueError("no finite steady spin rate for %s" % vessel_id)
        _TURN[vessel_id] = (r, {"rule": TURN_RATE_RULE, "max_yaw_rate_rps": r,
                                "zero_surge_yaw_torque_nm": float(phys.yaw_torque_zero_surge_nm),
                                "yaw_lin": float(phys.yaw_lin), "yaw_quad": float(phys.yaw_quad),
                                "law": "N_0 = yaw_lin r + yaw_quad r^2 (default journal profile)"})
    return _TURN[vessel_id]


def vessel_for(envelope, manoeuvre=None):
    """VesselSA of a D7 envelope (the one journal_env_mixin.journal_setup builds): length scale and ray range from
    journal_cfg_v2 (30 m x s), cruise speed = speed_basis.cruise_speed_mps (the top-speed ship's cruise, v2.6.6-dy).
    Commit 13: the MEASURED manoeuvring table (load_manoeuvre_table; or the given table) is the dose basis:
    t_avoid_top_s = the measured t_avoid at the hardest speed of the operating range, max_yaw_rate_rps = the largest
    measured r(U) in that range, turning radius U / r(U) (core module docstring)."""
    from ... import journal_cfg_v2 as plans
    from ..dynamic import speed_basis
    record = plans.vessel_record(envelope.vessel_id)
    s = float(record.length_scale)
    cruise = speed_basis.cruise_speed_mps(speed_basis.vessel_physics(envelope.vessel_id))
    table = load_manoeuvre_table(envelope.vessel_id) if manoeuvre is None else manoeuvre
    if abs(table.reaction_s - float(envelope.reaction_s)) > 1e-12:
        raise ValueError("REFUSE manoeuvre table of %s: reaction %r != envelope %r" % (
            envelope.vessel_id, table.reaction_s, envelope.reaction_s))
    return core.vessel_sa(envelope, length_scale=s, cruise_speed_mps=cruise, t_avoid_top_s=table.t_avoid_dose_s,
                          ray_range_m=plans.RAY_SENSOR_MAX_RANGE_REF_M * s, ray_count=36, manoeuvre=table)


def vessel_for_c12(envelope):
    """The c12 VesselSA (analytic spin-rate bound, t_avoid(U_top) of speed_basis), kept for the before / after tables
    only; never used by the env."""
    from ... import journal_cfg_v2 as plans
    from ..dynamic import speed_basis
    record = plans.vessel_record(envelope.vessel_id)
    s = float(record.length_scale)
    cruise = speed_basis.cruise_speed_mps(speed_basis.vessel_physics(envelope.vessel_id))
    r, _ = turn_rate(envelope.vessel_id)
    own = dataclasses.replace(envelope, max_yaw_rate_rps=r)
    t_top, _ = speed_basis.t_avoid_parts(own, own.top_speed_mps)
    return core.vessel_sa(own, length_scale=s, cruise_speed_mps=cruise, t_avoid_top_s=t_top,
                          ray_range_m=plans.RAY_SENSOR_MAX_RANGE_REF_M * s, ray_count=36)


def tier_table(p):
    """Per dose: dynamic T_k; appearing tau_k, the release gap at U_top, the closed-form limits and margins."""
    tau = core.tau_app(p)
    rows = []
    for k in core.DOSES:
        per_class = core.PER_CLASS_DOSE and p.manoeuvre is not None       # v4: T_k depends on the class
        T = None if per_class else core.ttc_tier_s(p, k)
        tk = core.headway_tier_s(p, k)
        rows.append({"dose": k, "dynamic_ttc_s": T, "dynamic_ratio": core.TTC_RATIOS[k],
                     **({"dynamic_ttc_by_class_s": {c: core.ttc_tier_s(p, k, c) for c in core.CLASS_HEADING}}
                        if per_class else {}),
                     "appearing_headway_s": tk, "appearing_ratio": core.HEADWAY_RATIOS[k],
                     "appearing_gap_at_top_m": tk * p.top_speed_mps,
                     "appearing_gap_at_floor_m": tk * core.U_FLOOR_MPS,
                     "appearing_margin_at_top": tk * p.top_speed_mps / core.g_star(p, p.top_speed_mps,
                                                                                  p.appearing_radius_m),
                     "appearing_min_margin_floor_to_top": min(
                         tk * u / core.g_star(p, u, p.appearing_radius_m)
                         for u in [core.U_FLOOR_MPS + (p.top_speed_mps - core.U_FLOOR_MPS) * i / 200
                                   for i in range(201)])})
    top = p.top_speed_mps
    out = {"tau_app_s": tau, "t_avoid_top_s": p.t_avoid_top_s,
           "stopping_distance_top_m": top * p.reaction_s + top * top / (2.0 * p.max_decel_mps2),
           "turning_radius_top_m": p.turning_radius_m(top),
           "d_brake_top_m": core.d_brake(p, top), "d_turn_top_m": core.d_turn(p, top, p.appearing_radius_m),
           "g_star_top_m": core.g_star(p, top, p.appearing_radius_m), "tiers": rows}
    m = p.manoeuvre
    if m is not None:
        # commit 13: the dose basis is measured; the analytic keys above are the witness MODEL (diagnostic). Margins
        # over the measured speeds of the operating range: tau_k x U / g*_meas(U) = tau_k / tau_app_meas(U) >= ratio
        speeds = [u for u in m.speeds if m.range_mps[0] - 1e-12 <= u <= m.range_mps[1] + 1e-12]
        out["model_keys"] = "analytic witness model with the measured r(U) (diagnostic; doses use the measured table)"
        out["measured"] = dict(m.stamp(), g_star_top_m=m.g_star_at(top), t_avoid_top_speed_s=m.t_avoid_at(top),
                               tau_app_top_speed_s=m.tau_app_at(top))
        for row in rows:
            tk = row["appearing_headway_s"]
            row["appearing_margin_at_top_measured"] = tk * top / m.g_star_at(top)
            row["appearing_min_margin_measured"] = min(tk / m.tau_app_at(u) for u in speeds)
            if row.get("dynamic_ttc_by_class_s") is None:
                row["dynamic_min_margin_measured"] = min(row["dynamic_ttc_s"] / m.t_avoid_at(u) for u in speeds)
            else:       # v4: each class against its own measured need (swerve / crash stop) over the range
                by = {}
                for c, T in row["dynamic_ttc_by_class_s"].items():
                    col = m.swerve if c in core.SWERVE_CLASSES else m.stop
                    by[c] = min(T / (m.reaction_s + m._interp(col, u)) for u in speeds)
                row["dynamic_min_margin_measured_by_class"] = by
                row["dynamic_min_margin_measured"] = min(by.values())
    return out


ALL_CLASSES = ("head_on", "crossing_from_starboard", "crossing_from_port", "being_overtaken", "overtaking")


def na_table(p):
    """Every (speed multiple, class, dose) with its status and the largest release range over U in
    [U_floor, U_top] (edge range from the COM, metres)."""
    out = []
    for m in core.SPEED_MULTIPLES:
        vi = m * p.cruise_speed_mps
        for klass in ALL_CLASSES:
            for k in core.DOSES:
                if klass == "overtaking":
                    status = "class_not_offered"
                    why = ("own ship faster than the intruder only above U = %.3f m/s: feasibility would depend on the "
                           "realized speed" % vi) if vi < p.top_speed_mps else "intruder faster than U_top: impossible"
                    out.append({"multiple": m, "class": klass, "dose": k, "status": status, "why": why,
                                "max_release_range_m": None})
                    continue
                if klass == "being_overtaken" and klass not in core.classes_for(p, m):
                    out.append({"multiple": m, "class": klass, "dose": k, "status": "class_not_offered",
                                "why": "v_i = %.3f m/s <= U_top %.3f: zero closing speed at some own speed"
                                       % (vi, p.top_speed_mps), "max_release_range_m": None})
                    continue
                rng = max_release_range_m(p, m, klass, k)
                reason = na_reason(p, m, klass, k)
                out.append({"multiple": m, "class": klass, "dose": k, "status": reason or "offered",
                            "why": ("release range %.1f m > ray range %.1f m" % (rng, p.ray_range_m)) if reason
                            else "", "max_release_range_m": rng})
    return out


def header(p, task, mode, multiple, channels, slots, placement="predict"):
    from . import twin
    return {"schema": core.HEADER_SCHEMA, "rule_version": core.RULE_VERSION, "release_rule": core.RELEASE_RULE,
            "placement": twin.PLACEMENT_RULE if placement == "twin" else "predict2s_v1",
            "twin_constants": {"schema": twin.SCHEMA, "every_control_steps": twin.EVERY_CONTROL_STEPS,
                               "state_tol_m": twin.STATE_TOL_M, "state_tol_rad": twin.STATE_TOL_RAD},
            "release_constants": {"pred_window_control_steps": core.PRED_WINDOW_CONTROL_STEPS,
                                  "omega_clamp_rmax_fraction": core.OMEGA_CLAMP_RMAX_FRACTION,
                                  "psi_clamp_rad": core.PSI_CLAMP_RAD, "backstop_fraction": core.BACKSTOP_FRACTION,
                                  "u_backstop_min_mps": core.U_BACKSTOP_MIN_MPS, "f_floor": core.F_FLOOR,
                                  "window_margin_lengths": core.WINDOW_MARGIN_LENGTHS,
                                  "self_check_samples": core.SELF_CHECK_SAMPLES,
                                  "gate": "diagnostic_only"},
            "suite_versions": {"dynamic": core.DYNAMIC_SUITE_VERSION, "appearing": core.APPEARING_SUITE_VERSION},
            "task": task, "mode": mode, "speed_multiple": float(multiple),
            "intruder_speed_mps": float(multiple) * p.cruise_speed_mps,
            "channels": [list(c) for c in channels], "slots": dict(slots), "vessel": p.stamp(),
            "window": list(core.TASK_WINDOWS[task]), "stream_group": core.stream_group(task),
            "constants": {"odometer_every_control_steps": core.ODOMETER_EVERY_CONTROL_STEPS,
                          "deadband_m": core.DEADBAND_LENGTH_FRACTION * p.length_scale,
                          "window_control_steps": core.WINDOW_CONTROL_STEPS, "u_floor_mps": core.U_FLOOR_MPS,
                          "sigma_factor": core.SIGMA_FACTOR, "accel_tol_mps2": core.ACCEL_TOL_MPS2,
                          "delta_max_fraction": core.DELTA_MAX_FRACTION,
                          "witness_clearance_m": core.WITNESS_CLEARANCE_M,
                          "escape_clearance_beams": core.ESCAPE_CLEARANCE_BEAMS,
                          "static_margin_m": core.STATIC_MARGIN_M,
                          "head_on_free_width_beams": core.HEAD_ON_FREE_WIDTH_BEAMS,
                          "intruder_diameter_beams": core.INTRUDER_DIAMETER_BEAMS,
                          "delta_limit_fraction": core.DELTA_LIMIT_FRACTION,
                          "sidecar_every_control_steps": core.SIDECAR_EVERY_CONTROL_STEPS},
            "classes_offered": list(core.classes_for(p, multiple)),
            "tiers": tier_table(p),
            # commit 12: the contact definition / decision (correction A)
            "contact": sa_contact.header_block(),
            # commit 13: the yaw-rate bound and the dose basis come from the measured manoeuvring table
            "turn_rate": turn_rate_block(p),
            "manoeuvre": manoeuvre_block(p)}


def turn_rate_block(p):
    """Header turn_rate block (commit 13: measured; max_yaw_rate_rps = the VesselSA bound)."""
    m = p.manoeuvre
    if m is None:
        raise ValueError("commit 13: the SA header needs the measured manoeuvring table")
    c12 = turn_rate(p.vessel_id)[0]
    return {"rule": MEASURED_TURN_RATE_RULE, "max_yaw_rate_rps": p.max_yaw_rate_rps,
            "at_speed_mps": m.r_max_speed_mps,
            "definition": "largest measured steady yaw rate in the operating range under the maximum differential "
                          "command with the surge command of the speed held; geometry uses r(U) of the table",
            "replaces": "c12 %s (analytic zero-surge spin rate %.6f rad/s)" % (TURN_RATE_RULE, c12)}


def manoeuvre_block(p):
    """Header manoeuvre block (commit 13): which measured table, its hash, the dose rule and the dose bases."""
    m = p.manoeuvre
    if m is None:
        raise ValueError("commit 13: the SA header needs the measured manoeuvring table")
    return dict(m.stamp(), table_file=MANOEUVRE_TABLE_FILE, pinned_sha256=MANOEUVRE_TABLE_SHA256,
                t_avoid_definition="reaction_s + min(swerve: hull edge nearest the course line at intruder radius + "
                                   "%.2f beam from it, best measured turn; crash stop: full astern to zero along-course "
                                   "speed)" % core.ESCAPE_CLEARANCE_BEAMS,
                tau_app_definition="g*(U)/U, g* = smallest dead-ahead gap (default cylinder) the best measured turn or "
                                   "the crash stop clears by %.2f m (exact hull-disc contact)" % core.WITNESS_CLEARANCE_M)


MEASURED_TURN_RATE_RULE = core.MANOEUVRE_RULE

__all__ = ["vessel_for", "vessel_for_c12", "turn_rate", "TURN_RATE_RULE", "MEASURED_TURN_RATE_RULE", "tier_table",
           "na_table", "header", "ALL_CLASSES", "load_manoeuvre_table", "MANOEUVRE_TABLE_FILE",
           "MANOEUVRE_TABLE_SHA256", "manoeuvre_payload_sha256", "turn_rate_block", "manoeuvre_block"]
