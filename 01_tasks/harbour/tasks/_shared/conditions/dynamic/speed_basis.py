"""T29 (tools_29_dynfix, 2026-11-14; candidate, default OFF): D7 dose placement and time scale at the vessel's
modelled top speed.

Why. v2.6.6 places every D7 conflict on the frozen nominal plan at the reference speed u_ref = 1.0 m/s and scales
the dose with t_avoid at u_ref (vessels.py:64, model.py:290-311): the straight approach that must hold the D1
reveal is 4 x t_avoid x u_ref metres long (adapters._conflict_time -> _fit_conflict). Both baseline controllers
drive near the vessel top speed (BlueBoat 3.00, WAM-V 2.26 m/s), so the runtime reveal rule d7_reveal_sync_v3
(reveal.py, already speed-aware) finds the own ship still accelerating or turning when its time to the conflict
first falls below the dose: main table v2.6.6, 11 route tasks, independent acceleration-aware TTC at the reveal,
median over episodes / nominal: BlueBoat classical 2.64 / 4, 2.12 / 3, 1.72 / 2, 1.14 / 1.25; dose achieved
(within 5 %) 3 / 4 / 15 / 34 % of the exposed episodes (tools_29_dynfix/diag/out/dyn_summary.txt).

What the switch changes (SpeedBasisSuiteConfig, tokens dynamic.speed_basis=<basis> dynamic.first_tier=<k>;
absent = v2.6.6, bit for bit):
  * placement: the conflict must end a straight, constant-speed stretch of the frozen nominal plan at least
        L_k = ratio_k x t_avoid_dose x U_top + s_run          metres long (time window L_k / u_ref on the plan),
    the D_k lead of a ship at the top speed plus its run-up s_run (RUN_UP_RULE: distance from rest to the
    top-speed cruise speed under the registry surge law; BlueBoat 4.97 m, WAM-V 5.68 m).
    Tasks whose site rule slides (route_fraction, leg_midpoint) slide the conflict forward as v2.6.6 does
    (adapters._fit_conflict); gate tasks (waypoint_arrival) and station keeping (fixed meeting point) do not.
  * tiers: first_tier = k > 0 (the release mode; one k per task x vessel, chosen by the mechanical rule of the
    T29 plan): only window L_k is tried; a key whose L_k does not fit is rejected (joint admission: not admitted
    at every dose); the tiers j < k are NOT APPLICABLE BY GEOMETRY: their ladder entries are placeholders
    (adapters.CandidateT29NA, never searched, never run: the runtime refuses them), so every family's joint
    five-dose pool format is unchanged. first_tier = 0: per key, the lowest fitting tier (lower tiers raise
    NotApplicableByDesign); CPU analysis only, no family pool format carries it.
  * top-speed witness: every applicable tier (dose >= k) also needs the second witness below (T29 top-speed
    witness); the v2.6.6 witness (nominal own ship at u_ref) is still required as well.
  * time scale (basis "top_speed_v1"): t_avoid is evaluated at U_top with the SAME declared law (reaction +
    min(full brake, turn at the speed-independent yaw-rate bound) to open one beam; model.py:236 "yaw-rate bound,
    independent of speed in this model"): BlueBoat 1.369 s (v2.6.6 1.645 s), WAM-V 3.180 s (3.743 s). Basis
    "top_placement_v1" keeps t_avoid at u_ref (TTC seconds of v2.6.6) and changes the placement only.
  * runtime: the corridor heading tolerance of d7_reveal_sync_v3 uses the placement speed for the D1 horizon
    (reveal.py; v2.6.6 used u_ref). Nothing else of the runtime rule changes: it already times the reveal from
    the measured surge speed.
Unchanged: the nominal plan (u_ref), the v2.6.6 witness (kinematic own ship at u_ref until reveal + reaction),
the intruder line, speed (0.5 m/s), size, static margin, path types, sides, aim, the scenario (route, gates,
obstacles; also the F1 gate tasks' straight final approach, journal_hazard_nav.d7_route, sized at u_ref: a gate
whose approach is too short for L_k simply loses the tier), the moving basin (its native axis is already a ratio
of the top speed; the switch does not apply there).
"""

from dataclasses import asdict, dataclass, fields
import math

from .model import (DOSE_TTC_RATIOS, VesselEnvelope, brake_displacement_time, check_number,
                    serial_stop_turn_translate_time, steer_displacement_time, surge_displacement_time)

T29_VERSION = "t29_speed_basis_v1"
SPEED_BASES = ("top_speed_v1", "top_placement_v1")
NEUTRAL_BASES = ("", "reference")               # explicit neutral spellings -> the v2.6.6 objects
NOT_APPLICABLE_REASON = "t29_tier_not_applicable_top_speed_window"
NO_WINDOW_REASON = "t29_no_top_speed_window_for_any_tier"
FIXED_TIER_REASON = "t29_fixed_first_tier_window_does_not_fit"
RUN_UP_RULE = ("s_run = distance from rest to the cruise speed U_c (registry law acceleration = 0.05 m/s^2, the "
               "runtime rule's accelerating guard) under m dv/dt = T - a v - b v^2 (closed form)")
TEXT = ("T29 speed basis: D7 conflict placed so that the straight constant-speed stretch of the nominal plan before "
        "it is at least ratio(first tier k) x t_avoid x U_top + s_run metres long (a key where it does not fit is "
        "not admitted); tiers below k are not applicable by geometry; top_speed_v1 evaluates t_avoid at U_top with "
        "the declared speed-independent yaw-rate bound; every applicable tier carries the v2.6.6 witness AND a "
        "top-speed witness (registry surge law, runtime reveal rule, dose delivered); nominal plan, intruder "
        "line/speed/size unchanged; moving basin unchanged")


def t_avoid_parts(envelope, speed):
    """(t_avoid, components) of `envelope`'s declared method evaluated at `speed` (VesselEnvelope.__post_init__
    arithmetic with u = speed; at u = reference_speed_mps it reproduces envelope.t_avoid_s exactly)."""
    check_number("speed", speed, positive=True)
    distance = envelope.clearance_beams * envelope.footprint.beam_m
    u = float(speed)
    method = envelope.t_avoid_method
    if method == "min_brake_steer_v1":
        parts = (("brake_s", brake_displacement_time(u, envelope.max_decel_mps2, distance)),
                 ("steer_s", steer_displacement_time(u, envelope.max_yaw_rate_rps, distance)))
        best = min(value for _, value in parts)
    elif method == "min_brake_surge_steer_v1":
        parts = (("brake_s", brake_displacement_time(u, envelope.max_decel_mps2, distance)),
                 ("surge_s", surge_displacement_time(u, envelope.max_speed_mps, envelope.max_accel_mps2, distance)),
                 ("steer_s", steer_displacement_time(u, envelope.max_yaw_rate_rps, distance)))
        best = min(value for _, value in parts)
    else:
        best = serial_stop_turn_translate_time(u, envelope.max_decel_mps2, envelope.max_yaw_rate_rps,
                                               envelope.max_speed_mps, envelope.max_accel_mps2, distance)
        parts = (("serial_s", best),)
    value = envelope.reaction_s + best
    check_number("t_avoid_s", value, positive=True)
    parts = tuple((name, part if math.isfinite(part) else None) for name, part in parts)
    return value, (("reaction_s", envelope.reaction_s), ("clearance_m", distance)) + parts


@dataclass(frozen=True)
class DoseSpeedEnvelope(VesselEnvelope):
    """A VesselEnvelope whose t_avoid is evaluated at dose_speed_mps (T29). Every other field and bound is the
    base envelope's (the nominal plan and the witness keep u_ref). Only created under the T29 switch."""

    dose_speed_mps: float = 0.0
    placement_speed_mps: float = 0.0
    speed_basis: str = ""

    def __post_init__(self):
        super().__post_init__()
        if self.speed_basis not in SPEED_BASES:
            raise ValueError("unknown T29 speed basis %r" % (self.speed_basis,))
        check_number("dose_speed_mps", self.dose_speed_mps, positive=True)
        check_number("placement_speed_mps", self.placement_speed_mps, positive=True)
        if self.dose_speed_mps > self.top_speed_mps * (1.0 + 1e-12):
            raise ValueError("dose speed exceeds the vessel top speed")
        if not self.reference_speed_mps <= self.placement_speed_mps <= self.top_speed_mps * (1.0 + 1e-12):
            raise ValueError("placement speed must lie in [reference speed, top speed]")
        value, components = t_avoid_parts(self, self.dose_speed_mps)
        object.__setattr__(self, "t_avoid_s", value)
        object.__setattr__(self, "t_avoid_components",
                           components + (("dose_speed_mps", self.dose_speed_mps), ("speed_basis", self.speed_basis)))

    @property
    def run_up_m(self):
        return run_up_m(self, self.placement_speed_mps)

    def base_envelope(self):
        values = {f.name: getattr(self, f.name) for f in fields(VesselEnvelope) if f.init}
        return VesselEnvelope(**values)


def run_up_m(envelope, speed=None):
    """Run-up distance (m) from rest to the top-speed CRUISE speed under the vessel's registry surge law
    m dv/dt = T - a v - b v^2 (closed form; RUN_UP_RULE). `speed` is ignored (kept for the call signature)."""
    physics = vessel_physics(envelope.vessel_id)
    return law_run_up_m(physics, cruise_speed_mps(physics))


def cruise_speed_mps(physics):
    """The top-speed ship's cruise speed: where the registry law's acceleration falls to the runtime rule's
    'accelerating' guard (release.ACCEL_GUARD_MPS2 = 0.05 m/s^2); BlueBoat 2.981 m/s (0.9935 x top), WAM-V
    2.221 m/s (0.9833 x top). Above it the reveal rule would treat the ship as accelerating."""
    from .release import ACCEL_GUARD_MPS2
    a, b, m, thrust = physics.surge_lin, physics.surge_quad, physics.mass_kg, physics.thrust_fwd_total_n
    rhs = thrust - ACCEL_GUARD_MPS2 * m
    if b == 0.0:
        return rhs / a
    return (-a + math.sqrt(a * a + 4.0 * b * rhs)) / (2.0 * b)


def law_run_up_m(physics, speed):
    """Exact distance from rest to `speed` under m v dv/ds = T - a v - b v^2 (partial fractions)."""
    a, b, m, thrust = physics.surge_lin, physics.surge_quad, physics.mass_kg, physics.thrust_fwd_total_n
    if b == 0.0:
        raise ValueError("T29 run-up needs a quadratic surge term")
    root = math.sqrt(a * a + 4.0 * b * thrust)
    r1, r2 = (-a + root) / (2.0 * b), (-a - root) / (2.0 * b)       # T - a v - b v^2 = -b (v - r1)(v - r2)
    u = float(speed)
    if not 0.0 <= u < r1:
        raise ValueError("run-up speed must lie in [0, top speed)")
    c1, c2 = r1 / (r1 - r2), -r2 / (r1 - r2)
    return -(m / b) * (c1 * math.log((r1 - u) / r1) + c2 * math.log((u - r2) / (-r2)))


def dose_envelope(envelope, basis):
    """The T29 envelope of a base VesselEnvelope for `basis` (top_speed_v1: t_avoid at U_top; top_placement_v1:
    t_avoid at u_ref); placement speed = top speed in both."""
    if isinstance(envelope, DoseSpeedEnvelope):
        raise ValueError("envelope already carries a T29 speed basis")
    if basis not in SPEED_BASES:
        raise ValueError("unknown T29 speed basis %r" % (basis,))
    values = {f.name: getattr(envelope, f.name) for f in fields(VesselEnvelope) if f.init}
    dose_speed = envelope.top_speed_mps if basis == "top_speed_v1" else envelope.reference_speed_mps
    return DoseSpeedEnvelope(**values, dose_speed_mps=float(dose_speed),
                             placement_speed_mps=float(envelope.top_speed_mps), speed_basis=basis)


def lead_m(envelope, tier):
    """Straight stretch (m) the tier needs before the conflict: ratio x t_avoid x U_place + s_run."""
    if tier not in (1, 2, 3, 4):
        raise ValueError("tier must be 1..4")
    return DOSE_TTC_RATIOS[tier] * envelope.t_avoid_s * envelope.placement_speed_mps + envelope.run_up_m


def window_s(envelope, tier):
    """The same stretch as a time window on the frozen nominal plan (constant speed u_ref on straight legs)."""
    return lead_m(envelope, tier) / envelope.reference_speed_mps


def tiers_to_try(first_tier):
    return (1, 2, 3, 4) if first_tier == 0 else (int(first_tier),)


def metadata(envelope, first_tier_rule, first_dose):
    return (("t29_version", T29_VERSION), ("t29_speed_basis", envelope.speed_basis),
            ("t29_dose_speed_mps", float(envelope.dose_speed_mps)),
            ("t29_placement_speed_mps", float(envelope.placement_speed_mps)),
            ("t29_run_up_m", float(envelope.run_up_m)), ("t29_first_tier_rule", first_tier_rule),
            ("t29_lead_m", float(lead_m(envelope, first_dose))),
            ("t29_window_s", float(window_s(envelope, first_dose))))


def stamp_block(envelope):
    """JSON-native T29 block (None for every v2.6.6 envelope)."""
    if not isinstance(envelope, DoseSpeedEnvelope):
        return None
    return {"version": T29_VERSION, "speed_basis": envelope.speed_basis,
            "dose_speed_mps": envelope.dose_speed_mps, "placement_speed_mps": envelope.placement_speed_mps,
            "t_avoid_s": envelope.t_avoid_s, "run_up_m": envelope.run_up_m, "run_up_rule": RUN_UP_RULE,
            "lead_m": {"D%d" % k: lead_m(envelope, k) for k in (1, 2, 3, 4)}, "text": TEXT}


# ================================================================================ T29 top-speed witness ====
# What the second witness proves (CandidateT29.top_witness), for every APPLICABLE tier (dose >= first tier k): there
# is a bounded-control unicycle own ship with the vessel's OWN speed-dependent forward acceleration bound
# a(v) = (T_fwd - a_lin v - b_quad v^2) / m (D5 registry surge law, whose terminal speed IS the modelled top speed),
# the envelope's braking / astern / yaw-rate bounds and speeds up to the modelled top speed, that
#   (1) drives the frozen nominal plan (u_ref) to the start of the conflict stretch (the straight constant-speed
#       stretch of L_k metres the placement reserved) and then the SAME straight line accelerating under a(v) to the
#       top-speed cruise speed (BlueBoat 2.981 m/s, WAM-V 2.221 m/s; build_window_top_plan) - its path is the nominal
#       path, so its static safety is the nominal plan's (re-checked by the witness prefix check);
#   (2) meets the intruder exactly as the RUNTIME rule d7_reveal_sync_v3 presents it to that ship (RevealState fed the
#       top plan at 1/60 s: reveal time, phase shift, line, speed, certified segment) and receives the dose (reveal
#       cause ttc_reveal or cpa_reveal AND dose_achieved: independent acceleration-aware TTC within 5 % of
#       ratio_k x t_avoid(U_top));
#   (3) from the reveal + reaction time on, avoids that intruder with the swept-footprint clearance certificate
#       (clearance > witness_clearance_m to it, every static obstacle and the bounds) and still completes the task
#       (gates, goal, hold, dwell) before the deadline, starting from the top-speed state at the release.
# The intruder is treated as physically present before its reveal too (conservative; at runtime it is hidden).
# It does NOT prove anything about how a controller drives before the conflict stretch (corners, gates), nor that a
# ship faster than the modelled top speed (impossible in the model) or slower than u_ref receives the dose.
# Admission requires this witness AND the v2.6.6 witness (nominal own ship at u_ref) for every applicable tier.
T29_TOP_WITNESS = "t29_top_speed_witness_v1"
OBSERVE_DT_S = 1.0 / 60.0
TOP_REJECT = "t29_top"


@dataclass(frozen=True)
class TopSpeedEnvelope(VesselEnvelope):
    """VesselEnvelope for the top-speed witness: max_speed = modelled top speed, forward acceleration bounded by
    the speed-dependent registry law accel_upper_bound(v) (max_accel_mps2 = its value at rest)."""

    thrust_fwd_n: float = 0.0
    surge_lin: float = 0.0
    surge_quad: float = 0.0
    mass_kg: float = 0.0
    speed_dependent_accel = True        # class attribute, not a field (read by feasibility.py)

    def __post_init__(self):
        super().__post_init__()
        for name in ("thrust_fwd_n", "mass_kg"):
            check_number(name, getattr(self, name), positive=True)
        for name in ("surge_lin", "surge_quad"):
            check_number(name, getattr(self, name), minimum=0.0)
        if not math.isclose(self.max_speed_mps, self.top_speed_mps, rel_tol=0.0, abs_tol=1e-12):
            raise ValueError("the top-speed witness envelope caps speed at the modelled top speed")
        if self.accel_upper_bound(self.top_speed_mps) > 1e-6:
            raise ValueError("the registry surge law does not stop accelerating at the modelled top speed")

    def accel_upper_bound(self, speed):
        u = max(0.0, float(speed))
        return max(0.0, (self.thrust_fwd_n - self.surge_lin * u - self.surge_quad * u * u) / self.mass_kg)


_PHYSICS = {}


def vessel_physics(vessel_id):
    """VesselPhysics of a journal vessel from D5's final registry (loaded by path; the single vessel source)."""
    if vessel_id not in _PHYSICS:
        import hashlib
        from pathlib import Path
        from .vessels import load_registry_by_path, physics_from_spec_v2
        shared = Path(__file__).resolve().parents[2]
        name = "_t29_registry_" + hashlib.sha1(str(shared).encode("utf-8")).hexdigest()[:12]
        registry = load_registry_by_path(shared, package_name=name)
        _PHYSICS[vessel_id] = physics_from_spec_v2(registry.get_vehicle_v2(vessel_id))[0]
    return _PHYSICS[vessel_id]


def top_envelope(envelope):
    """TopSpeedEnvelope of a T29 DoseSpeedEnvelope; fails closed unless the registry physics reproduce the
    candidate's base envelope exactly (envelope_from_physics == base envelope)."""
    from .vessels import envelope_from_physics
    base = envelope.base_envelope() if isinstance(envelope, DoseSpeedEnvelope) else envelope
    physics = vessel_physics(base.vessel_id)
    rebuilt = envelope_from_physics(physics, t_avoid_method=base.t_avoid_method,
                                    clearance_beams=base.clearance_beams)[0]
    if rebuilt != base:
        raise ValueError("T29: the registry physics of %s do not reproduce the candidate envelope" % base.vessel_id)
    values = {f.name: getattr(base, f.name) for f in fields(VesselEnvelope) if f.init}
    accel0 = physics.thrust_fwd_total_n / physics.mass_kg
    values.update(max_speed_mps=base.top_speed_mps, max_accel_mps2=accel0)
    return TopSpeedEnvelope(**values, thrust_fwd_n=physics.thrust_fwd_total_n, surge_lin=physics.surge_lin,
                            surge_quad=physics.surge_quad, mass_kg=physics.mass_kg)


def bounded_forward_accel(envelope, speed, accel, dt_s):
    """Clamp a positive acceleration to the speed-dependent bound over one interval (exact two-step rule)."""
    if accel <= 0.0:
        return accel
    accel = min(accel, envelope.accel_upper_bound(speed))
    return min(accel, envelope.accel_upper_bound(speed + accel * dt_s))


def window_start_s(nominal, t_conflict, window, dt_s):
    """First plan grid time at or after t_conflict - window (inside the candidate's straight constant-speed stretch,
    which the placement checked with plan.is_constant_velocity(t_conflict - window, t_conflict))."""
    start = max(0.0, t_conflict - window)
    index = math.ceil(start / dt_s - 1e-9)
    t0 = index * dt_s
    if t0 > t_conflict + 1e-9 or not nominal.is_constant_velocity(t_conflict - window, t_conflict):
        raise ValueError("T29 top plan: the conflict stretch is not a straight constant-speed stretch")
    return t0


def build_window_top_plan(nominal, t_start, t_conflict, envelope, cruise_mps, dt_s):
    """The T29 top plan: the frozen nominal plan up to t_start (a grid time inside the conflict stretch), then the
    SAME straight line, accelerating from the nominal speed under the registry surge law (bounded_forward_accel) to
    the cruise speed, until the own ship reaches the conflict point (the nominal pose at t_conflict). Its path is the
    nominal path (static safety as certified for the nominal plan); only the speed on the conflict stretch differs."""
    from .kinematics import integrate, pose_on_states
    from .reference import NominalPlan
    from .model import TimedState
    if not isinstance(envelope, TopSpeedEnvelope):
        raise ValueError("the T29 top plan needs a TopSpeedEnvelope")
    if not 0.0 < cruise_mps <= envelope.max_speed_mps:
        raise ValueError("top plan cruise speed outside the envelope")
    states = [s for s in nominal.states if s.time_s <= t_start + 1e-9]
    if abs(states[-1].time_s - t_start) > 1e-9:
        raise ValueError("t_start is not a nominal plan grid time")
    end = pose_on_states(nominal.states, t_conflict)
    pose = states[-1].pose
    remaining = math.hypot(end.x - pose.x, end.y - pose.y)
    step = int(round(states[-1].time_s / dt_s))
    travelled = 0.0
    while travelled < remaining - 1e-9:
        gap = cruise_mps - pose.speed
        accel = 0.0 if gap <= 1e-12 else bounded_forward_accel(envelope, pose.speed, gap / dt_s, dt_s)
        new = integrate(pose, accel, 0.0, dt_s)
        travelled += math.hypot(new.x - pose.x, new.y - pose.y)
        step += 1
        pose = new
        states.append(TimedState(step * dt_s, pose, accel, 0.0))
    targets = tuple(t for t in nominal.target_times if t <= t_start + 1e-9)
    return NominalPlan(tuple(states), targets, "transit", False)


def top_reveal(candidate, plan_kind, top_plan):
    """Run the RUNTIME rule d7_reveal_sync_v3 on the top plan (observer every OBSERVE_DT_S): RevealState or None."""
    from .kinematics import pose_on_states
    from .reveal import RevealState
    state = RevealState(candidate, plan_kind, v3=True)
    t, end = 0.0, min(top_plan.end_s, candidate.request.encounter.duration_s)
    step = 0
    while t <= end + 1e-12:
        pose = pose_on_states(top_plan.states, t)
        state.observe(t, pose, candidate.reveal_evidence, candidate.sensor)
        if state.reveal_s is not None:
            return state
        step += 1
        t = step * OBSERVE_DT_S
    return None


def shifted_intruder(obj, shift_s, lo, hi, reveal_s):
    """The pinned intruder in the top ship's clock: position(t) = pinned line at phase t + shift on [lo, hi]."""
    from .model import Intruder
    start = max(0.0, lo - shift_s)
    stop = None if math.isinf(hi) else max(start, hi - shift_s)
    return Intruder(obj.path_type, obj.x0 + obj.vx * shift_s, obj.y0 + obj.vy * shift_s, obj.vx, obj.vy,
                    obj.radius_m, float(reveal_s), obj.reveal_kind, start, stop)


__all__ = ["T29_VERSION", "SPEED_BASES", "NEUTRAL_BASES", "DoseSpeedEnvelope", "t_avoid_parts", "dose_envelope",
           "run_up_m", "lead_m", "window_s", "tiers_to_try", "metadata", "stamp_block", "NOT_APPLICABLE_REASON",
           "NO_WINDOW_REASON", "FIXED_TIER_REASON", "TEXT", "TopSpeedEnvelope", "top_envelope", "window_start_s",
           "build_window_top_plan", "top_reveal", "shifted_intruder", "vessel_physics", "T29_TOP_WITNESS"]
