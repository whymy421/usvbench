"""State-anchored hazards (SA, rule ``state_anchored_v3`` since commit 13, v2 since commit 12; SPEC_hazards_v3 + owner decisions
2026-11-18 and 2026-11-21: exact contact (contact.py) and the vessel's own yaw-rate bound, tables.turn_rate).

Pure Python (math only), CPU reference; no simulator import, no RNG of its own (the key's draws come from
``draws()`` on the new scenario stream group ``sa_hazard.<task>``; nothing is consumed from an existing stream).

What replaces the route-anchored (RA) rules for the dynamic intruder (11 route tasks) and the appearing cylinder
(12 tasks):
  * TRIGGER: odometer s(t) (COM samples every 6 control steps, deadband 0.01 x length scale per sample) reaches
    s* = f x L_ref (f per key from the scenario seed, uniform in the task window), or the shortcut guard
    d_goal(p) <= (1 - f) d_goal(p0); first control step at which either holds = ARMING.
  * STEADY-COURSE GATE (every control step after arming): least-squares course over ground (COG) and speed over the
    last 1.0 s of COM positions; G1 U >= max(0.3 m/s, 5 sigma_v), G2 |course rate| <= 2 (hy + r_h) / (U T_h^2),
    G3 |along-track acceleration| <= 0.05 m/s^2 (W: window not yet full). Bounded postponement: the gate and the
    terrain validity are re-evaluated every control step until release or until the vessel has travelled
    0.10 L_ref beyond the arming point (or the episode ends).
  * DYNAMIC (time-to-conflict to the HULL EDGE): T_k = ratio_k x t_avoid(U_top) (the v2.6.6-dy top-speed basis);
    intruder speed v_i = m x U_cruise (m in 0.5 / 1 / 2, U_cruise = the vessel's top-speed cruise speed);
    class (head-on / crossing from starboard / crossing from port / being overtaken) from the key's stream; the
    intruder disc first touches the hull rectangle exactly T_k after release under constant velocity on the
    measured COG (rounded-box entry of dynamic/trajectory.py with (V, 0) replaced by the own COG velocity).
  * APPEARING (time headway): tau_k = ratio_k x tau_app, tau_app = g*(U_top) / U_top (closed-form witness model:
    unicycle, 0.5 s reaction, full braking or a maximum-rate turn, 0.02 m clearance); the cylinder centre lies on
    the COG ray (lateral offset delta in [-0.5 hy, 0.5 hy] from the key) with the HULL-EDGE gap exactly
    U_hat x tau_k at release.
  * TERRAIN VALIDITY at release (domain, statics, goal / gates / berth / hold circle, native sweeps, an escape
    envelope swept with the turning radius on at least one side, head-on free width, line of sight); fallbacks
    MIRROR (crossing side / sign of delta) or POSTPONE only.
  * NOT DELIVERED: class 1 (never armed), 2 (gate held, validity failed every time), 3 (gate never held).

STAGE 1b (owner decision 14, 2026-11-18; release rule ``predict2s_backstop_v1``) - supersedes the gate above:
  (a) NO hard steady-course gate. From the trigger on, a release is attempted at every control step with the
      vessel path PREDICTED from the last 2 s of COM samples: mean course over ground (chord), mean speed (path
      length / 2 s), mean yaw rate clamped to min(0.5 r_max, 0.25 rad / horizon), mean crab angle; constant-turn arc
      (straight line when the clamped rate is 0). The only motion condition is genuine progress: the 2 s window is
      full and the mean speed >= 0.3 m/s. G1-G3 / W of the 1 s estimator are stamped as diagnostics only.
      BACKSTOP: at the route fraction f_k + 0.10 (f_k from the scenario seed, the same for every controller) the
      last attempt is made with the smoothed prediction (speed floor relaxed to 0.1 m/s); validity is never waived.
  (b) Per-dose trigger window: f_k is drawn (same uniform as f) in the task window shifted down so that the
      remaining reference route (1 - f_k) L_ref >= U_top x T_k (dynamic) or U_top x tau_k (appearing) + bow reach +
      2 hazard radii + goal clearance depth (goal radius + half beam; docking: the berth-mouth rule depth) + one
      vessel length; lower end >= 0.20. No f fits -> the key's channel is not applicable by design
      (route_too_short_for_dose).
  (c) Dynamic goal_berth: the CONTACT point only (+ the own predicted path to contact: conflict_after_goal); the
      intruder line may cross the goal region before contact. static_clearance stays on the whole intruder line.

COMMIT 13 (owner decisions 2026-11-21, rule ``state_anchored_v3``): NO assumed speed and NO un-measured turn model in
the dose basis. The vessel's manoeuvring ability comes from a MEASURED manoeuvring test in the benchmark's own runtime
physics (tools_32_hazv3/stage1f/manoeuvre_test.py: the journal template's HydroV2Runtime, thruster mixer, dt and
decimation; standstill to top speed incl. the cruise speeds of the main-table certificates), stored per vessel in the
versioned, hashed data file manoeuvre_table_v1.json (ManoeuvreTable below; tables.load_manoeuvre_table refuses any
other content). Per measured steady speed U the table holds
  r(U)        steady yaw rate under the maximum differential command with the surge command of U held,
  t_avoid(U)  reaction_s + min(swerve time, crash-stop time): swerve = first instant the hull rectangle's edge nearest
              the original course line is (intruder radius + ESCAPE_CLEARANCE_BEAMS x beam) away from it, best of the
              measured turn commands; crash stop = full astern until the along-course speed is zero,
  tau_app(U)  g*(U) / U, g*(U) = smallest dead-ahead bow-to-cylinder gap (default cylinder) at the start of the
              reaction from which the best measured turn or the crash stop keeps the hull >= WITNESS_CLEARANCE_M from
              the cylinder (exact hull-disc contact between physics samples).
DOSE RULE (DOSE_SPEED_RULE): every dose is defined at the HARDEST speed within the vessel's operating range
[U_FLOOR_MPS, measured top speed]:
  dynamic   T_k   = TTC_RATIOS[k]     x max over the table speeds in the range of t_avoid(U)   (VesselSA.t_avoid_top_s)
  appearing tau_k = HEADWAY_RATIOS[k] x max over the table speeds in the range of tau_app(U)   (tau_app(p))
so every speed in the range has at least the tier ratio of headroom (piecewise-linear interpolation between table
speeds never exceeds the larger end point). The turn geometry of the validity / diagnostic code (escape envelope,
witness d_turn, steer flags) uses the turning radius U / r(U) of the measured table; the omega clamp of the predicted
path uses r_max = the largest measured r(U) in the range (VesselSA.max_yaw_rate_rps). The registry top speed U_top
(release gaps, route need, intruder speed basis) is unchanged. A VesselSA without a table (hand-built in tests) keeps
the c12 analytic forms.
Contact (commit 13, decision 2): the SA appearing cylinder of reach / iceberg (hazard_nav) and path_hazard is decided
by the exact SA latch (contact.py) like every other delivered SA hazard; the families' static contract no longer sees
its slot (rays and the reward clearance still do).
"""
import hashlib
import math
import struct
from dataclasses import dataclass

from ..dynamic.geometry import point_clearance, rounded_box_entry, segment_circle_min_distance, to_body, to_world
from ..dynamic.kinematics import wrap
from ..dynamic.model import DOSE_TTC_RATIOS, Pose, brake_displacement_time, check_number, steer_displacement_time

# commit 12 (owner decision 2026-11-21): v2 = exact contact (contact.py, the stage-1c guard only stamped) and the
# vessel's own turn capability instead of the 1.0 m/s / L yaw-rate bound (tables.turn_rate) -> doses change
# commit 13 (owner decisions 2026-11-21, 1 and 2): v3 = doses from the MEASURED manoeuvring table at the hardest speed
# of the operating range (module docstring) + the hazard_nav / path_hazard SA cylinder decided by the exact latch
# commit 18 (todo A09, owner decision 2026-11-25): v4 = the dynamic dose basis per encounter class: head-on and
# being-overtaken use reaction + the measured SWERVE time at top speed (a crash stop cannot avoid a head-on intruder;
# independent review REVIEW_sa_hazard_c13_independent_20261126 finding 1), the crossings keep reaction + the measured
# CRASH STOP at the hardest speed; appearing unchanged. Selected per process by USVBENCH_SA_RULE (default v3, so every
# existing certificate reproduces); every stamp carries RULE_VERSION.
RULE_VERSIONS = ("state_anchored_v3", "state_anchored_v4")
SA_RULE_ENV = "USVBENCH_SA_RULE"


def _selected_rule():
    import os
    value = os.environ.get(SA_RULE_ENV, "").strip() or RULE_VERSIONS[0]
    if value not in RULE_VERSIONS:
        raise ValueError("%s=%r is not one of %s" % (SA_RULE_ENV, value, ", ".join(RULE_VERSIONS)))
    return value


RULE_VERSION = _selected_rule()
PER_CLASS_DOSE = RULE_VERSION == "state_anchored_v4"
DOSE_CLASS_RULE = ("per_class_v1: head_on / being_overtaken -> reaction + measured swerve at top speed; crossings -> "
                   "reaction + measured crash stop, hardest speed of the operating range") if PER_CLASS_DOSE else None
DYNAMIC_SUITE_VERSION = "d7_" + RULE_VERSION
APPEARING_SUITE_VERSION = "g3_appearing_state_anchored_v3"           # appearing doses unchanged in v4
SWERVE_CLASSES = ("head_on", "being_overtaken")
STAMP_SCHEMA = "usvbench.sa_hazard/5"                # commit 13: + measured g* in the appearing avoidability block
HEADER_SCHEMA = "usvbench.sa_hazard_header/5"        # commit 13: + manoeuvre block (table file, hash, dose rule)
MANOEUVRE_RULE = "measured_manoeuvre_table_v1"       # r(U), t_avoid(U), tau_app(U) from the measured table
DOSE_SPEED_RULE = "hardest_measured_speed_in_operating_range_v1"
MANOEUVRE_TABLE_SCHEMA = "usvbench.sa_manoeuvre_table/1"
RELEASE_RULE = "predict2s_backstop_v1"               # owner decision 14 (a)-(c)
FAMILIES = ("dynamic", "appearing")
DOSES = (1, 2, 3, 4)
TTC_RATIOS = tuple(DOSE_TTC_RATIOS)                  # (None, 4, 3, 2, 1.25): dynamic T_k = ratio x t_avoid(U_top)
HEADWAY_RATIOS = (None, 4.0, 3.0, 2.0, 1.25)         # appearing tau_k = ratio x tau_app
# --- trigger / gate constants [CD of SPEC_hazards_v3 sections 5.1-5.5]
ODOMETER_EVERY_CONTROL_STEPS = 6                     # 10 Hz at the 60 Hz control rate
DEADBAND_LENGTH_FRACTION = 0.01                      # per odometer sample, x vessel length scale
WINDOW_CONTROL_STEPS = 60                            # W_g = 1.0 s at 60 Hz
U_FLOOR_MPS = 0.3
SIGMA_FACTOR = 5.0
ACCEL_TOL_MPS2 = 0.05                                # = dynamic/release.py ACCEL_GUARD_MPS2 (F18)
DELTA_MAX_FRACTION = 0.10                            # postponement budget, x L_ref of travel after arming
SIDECAR_EVERY_CONTROL_STEPS = 6                      # trajectory log, 10 Hz
# --- stage 1b release rule (owner decision 14)
PRED_WINDOW_CONTROL_STEPS = 120                      # 2.0 s at 60 Hz (121 samples span exactly 2 s)
OMEGA_CLAMP_RMAX_FRACTION = 0.5                      # |predicted yaw rate| <= 0.5 r_max ...
PSI_CLAMP_RAD = 0.25                                 # ... and <= 0.25 rad of heading change over the horizon
BACKSTOP_FRACTION = 0.10                             # forced last attempt at (f_k + 0.10) L_ref (= old Delta_max)
U_BACKSTOP_MIN_MPS = 0.10                            # speed floor of the backstop attempt (deadband speed x s=1)
F_FLOOR = 0.20                                       # lower end of every shifted per-dose trigger window
WINDOW_MARGIN_LENGTHS = 1.0                          # + one vessel length in the remaining-route requirement
SELF_CHECK_SAMPLES = 2000                            # numeric first-contact search on the predicted arc
# --- witness model of the closed-form avoidability (SPEC 6.2; appearing/ladder.py D7 witness model)
WITNESS_CLEARANCE_M = 0.02
# --- terrain validity
ESCAPE_CLEARANCE_BEAMS = 0.3
ESCAPE_MIN_CLEARANCE_M = 0.02
ESCAPE_SAMPLES = 40
STATIC_MARGIN_M = 0.05                               # dynamic/config.py static_margin_m
HEAD_ON_FREE_WIDTH_BEAMS = 2.0                       # free width at the contact point >= 2 B + 3 c
# --- hazards
INTRUDER_DIAMETER_BEAMS = 0.5                        # legacy disc (dynamic/config.py intruder_size_beams)
SPEED_MULTIPLES = (0.5, 1.0, 2.0)                    # owner decision 5 (advisor 2026-10-30): x own cruise speed
DEFAULT_SPEED_MULTIPLE = 1.0
APPEARING_RADIUS_FACTOR = 0.8                        # x length scale (appearing/config.py RADIUS_LENGTH_FACTOR)
SCATTER_RADIUS_FACTORS = (0.8, 2.0)                  # scatter: uniform [0.8 s, 2.0 s] (journal_cfg_v2 radius range)
DELTA_LIMIT_FRACTION = 0.5                           # appearing |delta| <= 0.5 hy
# per-task window of f (fraction of L_ref); SPEC 5.2 (+ station keeping, owner decision 2: approach route)
TASK_WINDOWS = {
    "reach": (0.40, 0.60), "scatter": (0.40, 0.60), "ring": (0.40, 0.60), "path_hazard": (0.40, 0.60),
    "harbour_mission": (0.40, 0.60), "path_following": (0.40, 0.60), "docking": (0.40, 0.60),
    "station_keeping": (0.40, 0.60), "fortress": (0.30, 0.70), "forced_crossing": (0.65, 0.85),
    "iceberg": (0.75, 0.90), "moving_basin": (0.40, 0.55)}
DYNAMIC_TASKS = tuple(t for t in TASK_WINDOWS if t != "moving_basin")      # moving basin keeps its native axis
APPEARING_TASKS = tuple(TASK_WINDOWS)
# encounter classes: intruder velocity direction relative to the own COG (hull frame: x ahead, y to port)
CLASS_HEADING = {"head_on": math.pi, "crossing_from_starboard": 0.5 * math.pi,
                 "crossing_from_port": -0.5 * math.pi, "being_overtaken": 0.0}
MIRROR = {"crossing_from_starboard": "crossing_from_port", "crossing_from_port": "crossing_from_starboard"}
GATE_KEYS = ("W", "G1", "G2", "G3")
VALIDITY_REASONS = ("outside_domain", "static_clearance", "goal_berth", "native_sweep", "escape_envelope",
                    "head_on_free_width", "no_line_of_sight", "geometry_residual", "not_closing",
                    "conflict_after_goal")
NOT_DELIVERED = {1: "no_progress", 2: "benchmark_side_invalid", 3: "no_genuine_motion_after_trigger",
                 4: "calm_twin_refused_or_mismatched"}                # 4: decision 15 (twin.py)


def stream_group(task):
    return "sa_hazard." + str(task)


# --------------------------------------------------------------------------------- measured manoeuvring --
class ManoeuvreTable:
    """One vessel's measured manoeuvring table (manoeuvre_table_v1.json, see the module docstring). Speeds strictly
    increasing; r(U) at every speed; t_avoid / tau_app / g* at every speed > 0 (None at standstill). Linear
    interpolation in speed, clamped at the ends (never extrapolated)."""

    def __init__(self, vessel_id, block, payload_sha256, source):
        self.vessel_id = str(vessel_id)
        self.speeds = tuple(float(u) for u in block["speeds_mps"])
        self.yaw_rate = tuple(float(v) for v in block["yaw_rate_rps"])
        self.t_avoid = tuple(None if v is None else float(v) for v in block["t_avoid_s"])
        self.tau_app = tuple(None if v is None else float(v) for v in block["tau_app_s"])
        self.g_star = tuple(None if v is None else float(v) for v in block["g_star_m"])
        # the parts (diagnostic columns of the stamp): swerve / crash-stop times without the reaction, witness gaps of
        # the best turn and of the crash stop
        self.swerve = tuple(None if v is None else float(v) for v in block["swerve_s"])
        self.stop = tuple(None if v is None else float(v) for v in block["stop_s"])
        self.g_turn = tuple(None if v is None else float(v) for v in block["g_turn_m"])
        self.g_brake = tuple(None if v is None else float(v) for v in block["g_brake_m"])
        self.top_speed_mps = float(block["top_speed_mps"])
        self.range_mps = (float(block["operating_range_mps"][0]), float(block["operating_range_mps"][1]))
        self.reaction_s = float(block["reaction_s"])
        self.payload_sha256 = str(payload_sha256)
        self.source = str(source)
        n = len(self.speeds)
        cols = (self.yaw_rate, self.t_avoid, self.tau_app, self.g_star, self.swerve, self.stop, self.g_turn,
                self.g_brake)
        if n < 2 or any(len(v) != n for v in cols):
            raise ValueError("manoeuvre table of %s: column lengths differ" % vessel_id)
        if any(b <= a for a, b in zip(self.speeds, self.speeds[1:])):
            raise ValueError("manoeuvre table of %s: speeds not strictly increasing" % vessel_id)
        if not all(math.isfinite(v) and v > 0.0 for v in self.yaw_rate):
            raise ValueError("manoeuvre table of %s: yaw rates must be finite and positive" % vessel_id)
        for u, ta, sw, st, ga, gt, gb, tau in zip(self.speeds, self.t_avoid, self.swerve, self.stop, self.g_star,
                                                  self.g_turn, self.g_brake, self.tau_app):
            if u <= 0.0:
                continue
            parts = [v for v in (sw, st) if v is not None]
            gaps = [v for v in (gt, gb) if v is not None]
            if not parts or not gaps or ta is None or ga is None or tau is None \
                    or abs(ta - (self.reaction_s + min(parts))) > 1e-12 or abs(ga - min(gaps)) > 1e-12 \
                    or abs(tau - ga / u) > 1e-12:
                raise ValueError("manoeuvre table of %s: t_avoid / g* / tau_app inconsistent with their parts at "
                                 "%.6f m/s" % (vessel_id, u))
        for col in cols[1:4]:
            for u, v in zip(self.speeds, col):
                if u > 0.0 and not (v is not None and math.isfinite(v) and v > 0.0):
                    raise ValueError("manoeuvre table of %s: missing value at %.6f m/s" % (vessel_id, u))
        if not (self.range_mps[0] >= self.speeds[0] and abs(self.range_mps[1] - self.speeds[-1]) < 1e-12
                and abs(self.top_speed_mps - self.speeds[-1]) < 1e-12):
            raise ValueError("manoeuvre table of %s: operating range / top speed do not match the speeds" % vessel_id)
        in_range = [i for i, u in enumerate(self.speeds) if self.range_mps[0] - 1e-12 <= u <= self.range_mps[1] + 1e-12]
        if not in_range:
            raise ValueError("manoeuvre table of %s: no speed in the operating range" % vessel_id)
        self._in_range = tuple(in_range)
        # DOSE_SPEED_RULE: the hardest speed of the range (ties -> the higher speed)
        self.t_avoid_dose_s, self.t_avoid_dose_speed_mps = max((self.t_avoid[i], self.speeds[i]) for i in in_range)
        self.tau_app_dose_s, self.tau_app_dose_speed_mps = max((self.tau_app[i], self.speeds[i]) for i in in_range)
        self.r_max_rps, self.r_max_speed_mps = max((self.yaw_rate[i], self.speeds[i]) for i in in_range)
        # v4 per-class bases (owner 2026-11-25): swerve at TOP speed (the owner's 1.54 s / 6.48 s are top-speed
        # values; the hardest-speed rule would pick 0.3 m/s, review finding 2, kept as an open question), crash stop
        # at the hardest speed of the range
        self.t_swerve_top_s = self.reaction_s + self.swerve[-1]
        self.t_stop_dose_s = max(self.reaction_s + self.stop[i] for i in in_range)

    def _interp(self, col, speed):
        u = float(speed)
        xs = self.speeds
        lo = 0
        while lo < len(xs) and col[lo] is None:            # standstill rows of t_avoid / tau / g* are None
            lo += 1
        if u <= xs[lo]:
            return col[lo]
        if u >= xs[-1]:
            return col[-1]
        for i in range(lo, len(xs) - 1):
            if xs[i] <= u <= xs[i + 1]:
                w = (u - xs[i]) / (xs[i + 1] - xs[i])
                return col[i] + w * (col[i + 1] - col[i])
        raise ValueError("speed %r outside the manoeuvre table" % speed)

    def yaw_rate_at(self, speed):
        return self._interp(self.yaw_rate, speed)

    def t_avoid_at(self, speed):
        return self._interp(self.t_avoid, speed)

    def tau_app_at(self, speed):
        return self._interp(self.tau_app, speed)

    def g_star_at(self, speed):
        return self._interp(self.g_star, speed)

    def swerve_at(self, speed):
        return self._interp(self.swerve, speed)

    def stop_at(self, speed):
        return self._interp(self.stop, speed)

    def g_turn_at(self, speed):
        return self._interp(self.g_turn, speed)

    def g_brake_at(self, speed):
        return self._interp(self.g_brake, speed)

    def stamp(self):
        return {"rule": MANOEUVRE_RULE, "dose_speed_rule": DOSE_SPEED_RULE, "table_schema": MANOEUVRE_TABLE_SCHEMA,
                "source": self.source, "payload_sha256": self.payload_sha256, "vessel_id": self.vessel_id,
                "operating_range_mps": list(self.range_mps), "top_speed_measured_mps": self.top_speed_mps,
                "t_avoid_dose_s": self.t_avoid_dose_s, "t_avoid_dose_speed_mps": self.t_avoid_dose_speed_mps,
                "tau_app_dose_s": self.tau_app_dose_s, "tau_app_dose_speed_mps": self.tau_app_dose_speed_mps,
                "r_max_rps": self.r_max_rps, "r_max_speed_mps": self.r_max_speed_mps,
                "reaction_s": self.reaction_s, "speeds": len(self.speeds)}


# ------------------------------------------------------------------------------------------------- vessel --
@dataclass(frozen=True)
class VesselSA:
    """Every vessel number the SA rule uses (derived from the D7 envelope and the registry; stamped)."""
    vessel_id: str
    footprint: object
    length_m: float
    beam_m: float
    hx: float
    hy: float
    cx: float
    cy: float
    x_bow: float
    reach_m: float
    length_scale: float
    top_speed_mps: float
    cruise_speed_mps: float
    max_decel_mps2: float
    max_yaw_rate_rps: float
    reaction_s: float
    t_avoid_top_s: float
    ray_range_m: float
    ray_count: int
    intruder_radius_m: float
    appearing_radius_m: float
    manoeuvre: object = None          # commit 13: the measured ManoeuvreTable (None: c12 analytic forms, tests only)

    def yaw_rate_at(self, speed):
        """Turn rate at speed U: the measured steady r(U) (commit 13), else the speed-independent bound."""
        return self.manoeuvre.yaw_rate_at(speed) if self.manoeuvre is not None else self.max_yaw_rate_rps

    def turning_radius_m(self, speed):
        return float(speed) / self.yaw_rate_at(speed)

    def stamp(self):
        out = {k: getattr(self, k) for k in ("vessel_id", "length_m", "beam_m", "hx", "hy", "cx", "cy", "x_bow",
                                             "reach_m", "length_scale", "top_speed_mps", "cruise_speed_mps",
                                             "max_decel_mps2", "max_yaw_rate_rps", "reaction_s", "t_avoid_top_s",
                                             "ray_range_m", "ray_count", "intruder_radius_m", "appearing_radius_m")}
        f = self.footprint
        out["footprint"] = [f.x_min_m, f.x_max_m, f.y_min_m, f.y_max_m]
        out["tau_app_s"] = tau_app(self)
        if self.manoeuvre is not None:      # commit 13: t_avoid_top_s / tau_app_s are the measured dose bases
            out["t_avoid_basis"] = "measured_hardest_speed"
            out["t_avoid_dose_speed_mps"] = self.manoeuvre.t_avoid_dose_speed_mps
            out["tau_app_dose_speed_mps"] = self.manoeuvre.tau_app_dose_speed_mps
            out["manoeuvre_payload_sha256"] = self.manoeuvre.payload_sha256
            if PER_CLASS_DOSE:              # v4 only (v3 stamps unchanged)
                out["t_avoid_basis"] = "per_class_v1"
                out["dose_class_rule"] = DOSE_CLASS_RULE
                out["t_avoid_swerve_top_s"] = self.manoeuvre.t_swerve_top_s
                out["t_avoid_stop_dose_s"] = self.manoeuvre.t_stop_dose_s
        return out


def vessel_sa(envelope, *, length_scale, cruise_speed_mps, t_avoid_top_s, ray_range_m, ray_count=36, manoeuvre=None):
    """commit 13: with a measured ManoeuvreTable, t_avoid_top_s and max_yaw_rate_rps are the table's dose t_avoid
    (hardest speed of the operating range) and its largest r(U) in that range; the caller's values are then ignored
    (tables.vessel_for passes the table)."""
    f = envelope.footprint
    (cx, cy), (hx, hy) = f.center, f.half_extents
    r_max = float(envelope.max_yaw_rate_rps)
    t_top = float(t_avoid_top_s)
    if manoeuvre is not None:
        if manoeuvre.vessel_id != envelope.vessel_id:
            raise ValueError("manoeuvre table of %s given for %s" % (manoeuvre.vessel_id, envelope.vessel_id))
        r_max, t_top = float(manoeuvre.r_max_rps), float(manoeuvre.t_avoid_dose_s)
    return VesselSA(vessel_id=envelope.vessel_id, footprint=f, length_m=f.length_m, beam_m=f.beam_m, hx=hx, hy=hy,
                    cx=cx, cy=cy, x_bow=f.x_max_m, reach_m=f.reach_m, length_scale=float(length_scale),
                    top_speed_mps=float(envelope.top_speed_mps), cruise_speed_mps=float(cruise_speed_mps),
                    max_decel_mps2=float(envelope.max_decel_mps2), max_yaw_rate_rps=r_max,
                    reaction_s=float(envelope.reaction_s), t_avoid_top_s=t_top,
                    ray_range_m=float(ray_range_m), ray_count=int(ray_count),
                    intruder_radius_m=0.5 * INTRUDER_DIAMETER_BEAMS * f.beam_m,
                    appearing_radius_m=APPEARING_RADIUS_FACTOR * float(length_scale), manoeuvre=manoeuvre)


# ----------------------------------------------------------------------------------------- avoidability --
def d_brake(p, speed):
    """Smallest dead-ahead gap avoidable by braking: U t_r + U^2 / (2 a_dec) + c_w."""
    u = float(speed)
    return u * p.reaction_s + u * u / (2.0 * p.max_decel_mps2) + WITNESS_CLEARANCE_M


def d_turn(p, speed, radius_m, delta_m=0.0):
    """Smallest gap avoidable by a maximum-rate turn (SPEC 6.2 witness geometry; turning radius R_t = U / r(U), commit
    13: r(U) measured; a diagnostic since commit 13 - the appearing dose uses the measured g*, tau_app)."""
    u = float(speed)
    rt = p.turning_radius_m(u)
    outer = math.hypot(rt + p.hy, p.x_bow) + radius_m + WITNESS_CLEARANCE_M
    inner = rt + abs(delta_m)
    along = math.sqrt(max(outer * outer - inner * inner, 0.0))
    return u * p.reaction_s + along - p.x_bow - radius_m


def g_star(p, speed, radius_m, delta_m=0.0):
    return min(d_brake(p, speed), d_turn(p, speed, radius_m, delta_m))


def g_star_measured(p, speed):
    """commit 13: the measured g*(U) of the default cylinder dead ahead (None without a table)."""
    return None if p.manoeuvre is None else p.manoeuvre.g_star_at(speed)


def tau_app(p):
    """Appearing reference headway. commit 13 (DOSE_SPEED_RULE): the largest measured g*(U) / U over the operating
    range (the hardest speed). Without a table (tests): the c12 analytic g*(U_top) / U_top, dead ahead, default
    cylinder radius."""
    if p.manoeuvre is not None:
        return p.manoeuvre.tau_app_dose_s
    return g_star(p, p.top_speed_mps, p.appearing_radius_m, 0.0) / p.top_speed_mps


def t_avoid_basis_s(p, klass=None):
    """Dynamic dose basis: v3 -> p.t_avoid_top_s for every class; v4 -> per class (module RULE note)."""
    if not PER_CLASS_DOSE or p.manoeuvre is None:
        return p.t_avoid_top_s
    if klass is None:
        raise ValueError("rule %s: the dynamic dose depends on the encounter class (none given)" % RULE_VERSION)
    return p.manoeuvre.t_swerve_top_s if klass in SWERVE_CLASSES else p.manoeuvre.t_stop_dose_s


def ttc_tier_s(p, dose, klass=None):
    """Dynamic T_k = ratio_k x t_avoid basis (t_avoid_basis_s; v3: the measured t_avoid at the hardest speed)."""
    return TTC_RATIOS[int(dose)] * t_avoid_basis_s(p, klass)


def headway_tier_s(p, dose):
    return HEADWAY_RATIOS[int(dose)] * tau_app(p)


def t_avoid_at(p, speed):
    """t_avoid at `speed`: commit 13 the measured table (reaction + min(swerve, crash stop)); without a table the D7
    t_avoid (min_brake_steer_v1, 1 beam, = speed_basis.t_avoid_parts)."""
    if p.manoeuvre is not None:
        return p.manoeuvre.t_avoid_at(speed)
    u = max(float(speed), 1e-9)
    return p.reaction_s + min(brake_displacement_time(u, p.max_decel_mps2, p.beam_m),
                              steer_displacement_time(u, p.max_yaw_rate_rps, p.beam_m))


def steer_escape_time_s(p, speed, y_esc):
    """t_r + time of a constant-speed turn at r(U) to open y_esc sideways (dynamic/model.py; a stamped diagnostic;
    commit 13: r(U) measured)."""
    return p.reaction_s + steer_displacement_time(float(speed), p.yaw_rate_at(speed), float(y_esc))


def min_steer_speed_mps(p, T, y_esc, hi=None):
    """Smallest speed at which t_r + steer time <= T (steer time decreases with speed); None if never (to U_top)."""
    hi = p.top_speed_mps if hi is None else hi
    if steer_escape_time_s(p, hi, y_esc) > T:
        return None
    lo = 1e-6
    if steer_escape_time_s(p, lo, y_esc) <= T:
        return lo
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if steer_escape_time_s(p, mid, y_esc) <= T:
            hi = mid
        else:
            lo = mid
    return hi


def classes_for(p, multiple):
    """Encounter classes offered at speed multiple m (pre-registered; never depends on the realized speed):
    head-on and both crossings always; being overtaken only when v_i = m U_cruise > U_top (so it is feasible at
    every own speed); overtaking (own ship faster) is never offered (feasible only above v_i: speed-dependent)."""
    out = ["head_on", "crossing_from_starboard", "crossing_from_port"]
    if float(multiple) * p.cruise_speed_mps > p.top_speed_mps:
        out.append("being_overtaken")
    return tuple(out)


# ----------------------------------------------------------------------------------------------- draws --
def draws(key, task, numpy_generator, protocol_version):
    """The key's SA draws, in a FIXED order, from its own stream (scenario_rng.numpy_generator, group
    sa_hazard.<task>): f, class uniform, delta fraction, scatter radius fraction. Shared by every dose and both
    families (pairing across doses and families)."""
    rng = numpy_generator(protocol_version, int(key.eval_seed), int(key.env), int(key.episode), stream_group(task))
    lo, hi = TASK_WINDOWS[task]
    f = float(rng.uniform(lo, hi))
    u_class = float(rng.uniform(0.0, 1.0))
    delta_fraction = float(rng.uniform(-DELTA_LIMIT_FRACTION, DELTA_LIMIT_FRACTION))
    u_radius = float(rng.uniform(0.0, 1.0))
    return {"f": f, "u_class": u_class, "delta_fraction": delta_fraction, "u_radius": u_radius,
            "stream_group": stream_group(task), "protocol_version": int(protocol_version)}


def class_of(p, multiple, u_class):
    options = classes_for(p, multiple)
    return options[min(int(u_class * len(options)), len(options) - 1)]


def goal_clearance_depth_m(p, terrain):
    """Stage 1b (b): how far before the END of the route a contact point must lie to pass the goal / berth rules:
    goal radius + half beam (goal circle; hold circle in station keeping); docking: also the berth-mouth rule, i.e. the
    berth-axis distance goal -> mouth opening + approach run-up + half beam (the hazard radius is added by the
    caller). 0.5 beam when the task has no goal."""
    hw = 0.5 * p.beam_m
    goal = terrain.goal if terrain.goal is not None else terrain.hold
    depth = hw if goal is None else float(goal.radius) + hw
    if terrain.berth is not None and terrain.mouth is not None and goal is not None:
        from ..appearing.placement import berth_axis_x
        depth = max(depth, berth_axis_x(terrain.berth, goal.x, goal.y) - float(terrain.mouth["opening_x_m"])
                    + float(terrain.mouth["approach_runup_m"]) + hw)
    return depth


def remaining_route_need_m(p, family, dose, goal_depth_m, hazard_radius_m, klass=None):
    """Stage 1b (b): remaining reference route the dose needs at TOP speed (a priori, never the realized speed):
    U_top x T_k (dynamic) or U_top x tau_k (appearing) + bow reach + 2 hazard radii + the goal clearance depth + one
    vessel length of margin."""
    reach = p.top_speed_mps * (ttc_tier_s(p, dose, klass) if family == "dynamic" else headway_tier_s(p, dose))
    return (reach + p.x_bow + 2.0 * float(hazard_radius_m) + float(goal_depth_m)
            + WINDOW_MARGIN_LENGTHS * p.length_m)


def dose_window(p, task, family, dose, l_ref_m, goal_depth_m, hazard_radius_m, klass=None):
    """(window or None, need_m): the task window shifted down (same width) so that (1 - f) L_ref >= need; lower end
    clipped at F_FLOOR; None when even F_FLOOR leaves too little route (the key's channel is NA by design)."""
    lo, hi = TASK_WINDOWS[task]
    need = remaining_route_need_m(p, family, dose, goal_depth_m, hazard_radius_m, klass)
    if not l_ref_m > 0.0:
        return None, need
    hi_k = min(hi, 1.0 - need / float(l_ref_m))
    if hi_k < F_FLOOR:
        return None, need
    lo_k = max(F_FLOOR, lo - (hi - hi_k))
    return (lo_k, hi_k), need


def f_in_window(f, task, window):
    """Same uniform as the key's f, mapped into the (shifted) per-dose window (pairing across doses kept)."""
    lo, hi = TASK_WINDOWS[task]
    if tuple(window) == (lo, hi):
        return float(f)
    u = (float(f) - lo) / (hi - lo)
    return window[0] + u * (window[1] - window[0])


def cylinder_radius(p, task, u_radius):
    if task == "scatter":
        lo, hi = SCATTER_RADIUS_FACTORS
        return p.length_scale * (lo + (hi - lo) * float(u_radius))
    return p.appearing_radius_m


def pose_digest(x, y, yaw, speed):
    return hashlib.sha256(struct.pack("<4d", float(x), float(y), float(yaw), float(speed))).hexdigest()


# ------------------------------------------------------------------------------------------- estimator --
class StateTrack:
    """Odometer + least-squares COG / speed estimator over the last WINDOW_CONTROL_STEPS control samples."""

    def __init__(self, control_dt_s, deadband_m):
        self.dt = float(control_dt_s)
        self.deadband = float(deadband_m)
        self.hist = []
        self.n = 0
        self.odometer = 0.0
        self.path = 0.0
        self.last_sample = None
        self.prev = None
        self.stopped_s = 0.0

    def update(self, x, y, yaw, speed):
        """One control step (true simulator state, COM)."""
        if self.prev is not None:
            step = math.hypot(x - self.prev[0], y - self.prev[1])
            self.path += step
            if step / self.dt < U_FLOOR_MPS:
                self.stopped_s += self.dt
        if self.n % ODOMETER_EVERY_CONTROL_STEPS == 0:
            if self.last_sample is not None:
                inc = math.hypot(x - self.last_sample[0], y - self.last_sample[1])
                if inc >= self.deadband:
                    self.odometer += inc
            self.last_sample = (x, y)
        self.hist.append((self.n, x, y, yaw, speed))
        if len(self.hist) > PRED_WINDOW_CONTROL_STEPS + 1:          # stage 1b: 2 s prediction window
            del self.hist[0]
        self.prev = (x, y)
        self.n += 1

    @staticmethod
    def _fit(ts, vs):
        n = len(ts)
        tm = sum(ts) / n
        vm = sum(vs) / n
        stt = sum((t - tm) * (t - tm) for t in ts)
        slope = sum((t - tm) * (v - vm) for t, v in zip(ts, vs)) / stt
        return slope, vm - slope * tm

    def estimate(self):
        """None until the window is full; else {U, chi, chi_dot, a, sigma_v} (SPEC 5.3; stage 1b: diagnostics)."""
        h = self.hist[-WINDOW_CONTROL_STEPS:]
        if len(h) < WINDOW_CONTROL_STEPS:
            return None
        n0 = h[0][0]
        ts = [(r[0] - n0) * self.dt for r in h]
        vx, _ = self._fit(ts, [r[1] for r in h])
        vy, _ = self._fit(ts, [r[2] for r in h])
        half = len(h) // 2
        vx1, _ = self._fit(ts[:half], [r[1] for r in h[:half]])
        vy1, _ = self._fit(ts[:half], [r[2] for r in h[:half]])
        vx2, _ = self._fit(ts[half:], [r[1] for r in h[half:]])
        vy2, _ = self._fit(ts[half:], [r[2] for r in h[half:]])
        chi1, chi2 = math.atan2(vy1, vx1), math.atan2(vy2, vx2)
        chi_dot = wrap(chi2 - chi1) / (half * self.dt)
        sp_t = [0.5 * (ts[i] + ts[i - 1]) for i in range(1, len(h))]
        sp_v = [math.hypot(h[i][1] - h[i - 1][1], h[i][2] - h[i - 1][2]) / self.dt for i in range(1, len(h))]
        a, b = self._fit(sp_t, sp_v)
        res = [v - (a * t + b) for t, v in zip(sp_t, sp_v)]
        sigma = math.sqrt(sum(r * r for r in res) / max(len(res) - 2, 1))
        return {"U": math.hypot(vx, vy), "chi": math.atan2(vy, vx), "chi_dot": chi_dot, "a": a, "sigma_v": sigma}

    def prediction(self):
        """Stage 1b: the 2 s means the predicted path is built from (None until 2 s of samples exist):
        U = path length / 2 s, chi_mean = chord direction (None if the chord is zero), omega_raw = mean yaw rate
        (unwrapped yaw change / 2 s), beta_mean = path-length-weighted circular mean of (step course - yaw)."""
        h = self.hist
        if len(h) < PRED_WINDOW_CONTROL_STEPS + 1:
            return None
        w = h[-(PRED_WINDOW_CONTROL_STEPS + 1):]
        span = (w[-1][0] - w[0][0]) * self.dt
        path = dyaw = sb = cb = 0.0
        for a, b in zip(w, w[1:]):
            step = math.hypot(b[1] - a[1], b[2] - a[2])
            dpsi = wrap(b[3] - a[3])
            dyaw += dpsi
            path += step
            if step > 0.0:
                beta = wrap(math.atan2(b[2] - a[2], b[1] - a[1]) - (a[3] + 0.5 * dpsi))
                sb += step * math.sin(beta)
                cb += step * math.cos(beta)
        dx, dy = w[-1][1] - w[0][1], w[-1][2] - w[0][2]
        chord = math.hypot(dx, dy)
        return {"U": path / span, "chi_mean": math.atan2(dy, dx) if chord > 0.0 else None, "chord_m": chord,
                "path_m": path, "omega_raw": dyaw / span, "beta_mean": math.atan2(sb, cb) if path > 0.0 else 0.0,
                "span_s": span}


# ------------------------------------------------------------------------------- stage 1b: predicted path --
class Motion:
    """Predicted own motion from release (t = 0): COM on a constant-turn arc (straight if omega == 0) at speed U,
    course chi(t) = chi0 + omega t, hull heading psi(t) = chi(t) - beta (mean crab held)."""

    def __init__(self, x, y, U, chi0, omega, beta):
        self.x, self.y, self.U, self.chi0, self.omega, self.beta = (float(x), float(y), float(U), float(chi0),
                                                                    float(omega), float(beta))

    def com(self, t):
        if self.omega == 0.0:
            return (self.x + self.U * math.cos(self.chi0) * t, self.y + self.U * math.sin(self.chi0) * t)
        # chord form (no cancellation for small omega): chord length U t sinc(omega t / 2) along chi0 + omega t / 2
        h = 0.5 * self.omega * t
        chord = self.U * t * (math.sin(h) / h if h != 0.0 else 1.0)
        mid = self.chi0 + h
        return (self.x + chord * math.cos(mid), self.y + chord * math.sin(mid))

    def chi(self, t):
        return self.chi0 + self.omega * t

    def pose(self, t):
        x, y = self.com(t)
        return Pose(x, y, wrap(self.chi(t) - self.beta), self.U)

    def path_points(self, t_end, n=24):
        return [self.com(t_end * i / n) for i in range(n + 1)]

    def stamp(self):
        return {"x": self.x, "y": self.y, "U": self.U, "chi0": self.chi0, "omega": self.omega, "beta": self.beta}


def omega_clamp(p, horizon_s):
    return min(OMEGA_CLAMP_RMAX_FRACTION * p.max_yaw_rate_rps, PSI_CLAMP_RAD / float(horizon_s))


def motion_from(p, pred, x, y, horizon_s):
    """Motion of a prediction dict (TrackState.prediction) from the current COM position (x, y)."""
    lim = omega_clamp(p, horizon_s)
    om = max(-lim, min(lim, pred["omega_raw"]))
    chi0 = wrap(pred["chi_mean"] + om * 0.5 * pred["span_s"])      # chord = course at the window centre (arc)
    return Motion(x, y, pred["U"], chi0, om, pred["beta_mean"]), {"omega_clamp_rps": lim, "omega_used_rps": om,
                                                                  "omega_clamped": om != pred["omega_raw"]}


def first_contact_time(p, motion, start, vel, radius, t_max, samples=SELF_CHECK_SAMPLES):
    """First t in [0, t_max] at which the disc (start + vel t) touches the predicted hull (numeric: uniform
    samples, then bisection to machine precision); inf if none."""
    sx, sy = start
    vx, vy = vel

    def gap(tt):
        return point_clearance(sx + vx * tt, sy + vy * tt, motion.pose(tt), p.footprint) - radius

    if gap(0.0) <= 0.0:
        return 0.0
    prev = 0.0
    for i in range(1, samples + 1):
        tt = t_max * i / samples
        if gap(tt) <= 0.0:
            lo, hi = prev, tt
            for _ in range(200):
                mid = 0.5 * (lo + hi)
                if mid == lo or mid == hi:
                    break
                if gap(mid) <= 0.0:
                    hi = mid
                else:
                    lo = mid
            return hi
        prev = tt
    return math.inf


def place_dynamic_pred(p, motion, klass, multiple, T):
    """Hull-first-contact at exactly T on the PREDICTED path. Straight prediction: the closed form place_dynamic
    (own pose = predicted heading at release). Arc: the closed-form contact geometry at the predicted pose at T with
    the translational relative velocity at T, the intruder start back-propagated on its straight line; the first
    contact on the arc is verified numerically later (self_check_dynamic) -> residual_s (None until checked)."""
    if motion.omega == 0.0:
        pose0 = motion.pose(0.0)
        out = place_dynamic(p, motion.x, motion.y, pose0.yaw, motion.chi0, motion.U, klass, multiple, T)
        if out["ok"]:
            out["model"] = "straight"
        return out
    pt = motion.pose(T)
    base = place_dynamic(p, pt.x, pt.y, pt.yaw, motion.chi(T), motion.U, klass, multiple, T)
    if not base["ok"]:
        return base
    cx, cy = base["contact_xy"]
    vx, vy = base["velocity_xy"]
    sx, sy = cx - vx * T, cy - vy * T
    pose0 = motion.pose(0.0)
    r = base["radius_m"]
    rng = math.hypot(sx - motion.x, sy - motion.y)
    out = dict(base)
    out.update({"model": "arc", "start_xy": [sx, sy], "self_check_tau_s": None, "residual_s": None,
                "dcpa_m": None, "range_com_m": rng, "range_edge_m": rng - r,
                "start_hull_xy": list(to_body(sx, sy, pose0)), "contact_hull_xy": base["contact_hull_xy"]})
    return out


def self_check_dynamic(p, motion, placed):
    """Fill self_check_tau_s / residual_s of an arc placement (numeric first contact on the predicted arc)."""
    if placed.get("residual_s") is not None:
        return placed
    T = placed["ttc_nominal_s"]
    tau = first_contact_time(p, motion, placed["start_xy"], placed["velocity_xy"], placed["radius_m"],
                             1.02 * T + 0.05)
    placed["self_check_tau_s"] = tau
    placed["residual_s"] = abs(tau - T) if math.isfinite(tau) else math.inf
    return placed


def place_appearing_pred(p, motion, psi_actual, tau, radius_m, delta_m):
    """Cylinder centre on the PREDICTED COM path (arc), offset delta along its normal, with the hull-edge gap from
    the ACTUAL hull at release exactly U x tau (bisection on the arc length). Straight prediction = place_appearing
    on the predicted course."""
    if motion.omega == 0.0:
        out = place_appearing(p, motion.x, motion.y, psi_actual, motion.chi0, motion.U, tau, radius_m, delta_m)
        if out["ok"]:
            out["model"] = "straight"
        return out
    own = Pose(motion.x, motion.y, float(psi_actual), motion.U)
    d = motion.U * float(tau)

    def centre(s):
        tt = s / motion.U
        x, y = motion.com(tt)
        c = motion.chi(tt)
        return x - delta_m * math.sin(c), y + delta_m * math.cos(c)

    def gap(s):
        cx_, cy_ = centre(s)
        return point_clearance(cx_, cy_, own, p.footprint) - radius_m

    lo, hi = 0.0, d + p.reach_m + radius_m + abs(delta_m) + 1.0
    if not gap(lo) < d <= gap(hi):
        return {"ok": False, "reason": "geometry_residual"}
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if mid == lo or mid == hi:
            break
        if gap(mid) < d:
            lo = mid
        else:
            hi = mid
    s = hi
    cxw, cyw = centre(s)
    realized = gap(s)
    bxh, byh = to_body(cxw, cyw, own)
    return {"ok": True, "model": "arc", "center_xy": [cxw, cyw], "radius_m": float(radius_m),
            "delta_m": float(delta_m), "headway_nominal_s": float(tau), "gap_nominal_m": d,
            "gap_realized_m": realized, "residual_m": abs(realized - d), "along_cog_m": s,
            "bearing_rad": math.atan2(byh, bxh), "beta_rad": wrap(motion.chi0 - float(psi_actual)),
            "closing_speed_mps": motion.U * math.cos(wrap(math.atan2(byh, bxh)))}


def gate(est, horizon_s, lane_half_width_m):
    """(ok, failed sub-conditions, tolerances) of the steady-course gate (SPEC 5.4)."""
    if est is None:
        return False, ("W",), {}
    u = est["U"]
    floor = max(U_FLOOR_MPS, SIGMA_FACTOR * est["sigma_v"])
    tol = 2.0 * lane_half_width_m / (max(u, 1e-9) * horizon_s * horizon_s)
    failed = []
    if not u >= floor:
        failed.append("G1")
    if not abs(est["chi_dot"]) <= tol:
        failed.append("G2")
    if not abs(est["a"]) <= ACCEL_TOL_MPS2:
        failed.append("G3")
    return not failed, tuple(failed), {"u_floor_mps": floor, "u_floor_term": "sigma" if floor > U_FLOOR_MPS
                                       else "floor", "chi_dot_tol_rps": tol}


# ------------------------------------------------------------------------------------------- placement --
class LineMover:
    """Constant-velocity disc on its line from release (duck-types a D7 intruder for ttc_linear)."""

    def __init__(self, x0, y0, vx, vy, radius_m, t0, t_stop):
        self.x0, self.y0, self.vx, self.vy = x0, y0, vx, vy
        self.radius_m, self.t0, self.t_stop = radius_m, t0, t_stop

    def position(self, t):
        tau = min(max(float(t) - self.t0, 0.0), self.t_stop)
        return self.x0 + self.vx * tau, self.y0 + self.vy * tau

    def velocity(self, t):
        tau = float(t) - self.t0
        return (self.vx, self.vy) if 0.0 <= tau < self.t_stop else (0.0, 0.0)


def place_dynamic(p, x, y, psi, chi, speed, klass, multiple, T, aim=0.0):
    """Hull-first-contact construction at exactly T (SPEC 6.1.2). Returns a dict (world frame, env-local)."""
    f = p.footprint
    beta = wrap(chi - psi)
    vox, voy = speed * math.cos(beta), speed * math.sin(beta)
    theta = beta + CLASS_HEADING[klass]
    vi = float(multiple) * p.cruise_speed_mps
    bx, by = vi * math.cos(theta), vi * math.sin(theta)
    wx, wy = bx - vox, by - voy
    w = math.hypot(wx, wy)
    if w < 1e-9:
        return {"ok": False, "reason": "not_closing"}
    nx, ny = wx / w, wy / w
    r = p.intruder_radius_m
    half_width = p.hx * abs(ny) + p.hy * abs(nx) + r
    lateral = aim * half_width
    px, py = -ny * lateral, nx * lateral
    back = f.reach_m + math.hypot(p.cx, p.cy) + r + abs(lateral) + 1.0
    entry = rounded_box_entry(px - nx * back, py - ny * back, nx, ny, p.hx, p.hy, r)
    if not math.isfinite(entry):
        return {"ok": False, "reason": "geometry_residual"}
    qx = p.cx + px - nx * back + nx * entry
    qy = p.cy + py - ny * back + ny * entry
    q0x, q0y = qx - wx * T, qy - wy * T
    tau = rounded_box_entry(q0x - p.cx, q0y - p.cy, wx, wy, p.hx, p.hy, r)
    own = Pose(float(x), float(y), float(psi), float(speed))
    ex, ey = to_world(qx, qy, own)
    sx, sy = to_world(q0x, q0y, own)
    c, s = math.cos(psi), math.sin(psi)
    vwx, vwy = c * bx - s * by, s * bx + c * by
    return {"ok": True, "class": klass, "multiple": float(multiple), "intruder_speed_mps": vi,
            "start_xy": [sx, sy], "velocity_xy": [vwx, vwy], "contact_xy": [ex, ey], "radius_m": r,
            "ttc_nominal_s": float(T), "self_check_tau_s": tau, "residual_s": abs(tau - T),
            "relative_speed_mps": w, "dcpa_m": abs(lateral), "beta_rad": beta,
            "range_com_m": math.hypot(q0x, q0y), "range_edge_m": math.hypot(q0x, q0y) - r,
            "start_hull_xy": [q0x, q0y], "contact_hull_xy": [qx, qy]}


def place_appearing(p, x, y, psi, chi, speed, tau, radius_m, delta_m):
    """Cylinder centre on the COG ray with HULL-EDGE gap exactly U_hat x tau (bisection; SPEC 6.2 (ii))."""
    own = Pose(float(x), float(y), float(psi), float(speed))
    d = float(speed) * float(tau)
    ux, uy = math.cos(chi), math.sin(chi)
    nx, ny = -uy, ux

    def gap(s):
        return point_clearance(x + s * ux + delta_m * nx, y + s * uy + delta_m * ny, own, p.footprint) - radius_m

    lo, hi = 0.0, d + p.reach_m + radius_m + abs(delta_m) + 1.0
    if not gap(lo) < d <= gap(hi):
        return {"ok": False, "reason": "geometry_residual"}
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if mid == lo or mid == hi:
            break
        if gap(mid) < d:
            lo = mid
        else:
            hi = mid
    s = hi
    cxw, cyw = x + s * ux + delta_m * nx, y + s * uy + delta_m * ny
    realized = gap(s)
    bxh, byh = to_body(cxw, cyw, own)
    return {"ok": True, "center_xy": [cxw, cyw], "radius_m": float(radius_m), "delta_m": float(delta_m),
            "headway_nominal_s": float(tau), "gap_nominal_m": d, "gap_realized_m": realized,
            "residual_m": abs(realized - d), "along_cog_m": s, "bearing_rad": math.atan2(byh, bxh),
            "beta_rad": wrap(chi - psi), "closing_speed_mps": float(speed) * math.cos(wrap(math.atan2(byh, bxh)))}


def stop_time(start, vel, radius, statics, bounds, margin=STATIC_MARGIN_M, horizon=1e6):
    """First t >= 0 at which the moving disc violates the static margin or leaves the domain (legacy
    certified_segment logic): the intruder is held there."""
    sx, sy = start
    vx, vy = vel
    best = horizon
    a = vx * vx + vy * vy
    for o in statics:
        R = o.radius + radius + margin
        dx, dy = sx - o.x, sy - o.y
        c = dx * dx + dy * dy - R * R
        if c <= 0.0:
            return 0.0
        b = 2.0 * (dx * vx + dy * vy)
        disc = b * b - 4.0 * a * c
        if a > 0.0 and b < 0.0 and disc >= 0.0:
            t = (-b - math.sqrt(disc)) / (2.0 * a)
            best = min(best, max(t, 0.0))
    xmin, xmax, ymin, ymax = bounds
    t_in, t_out = 0.0, horizon                     # the line may start outside the domain (it enters, then exits)
    for p0, v, lo, hi in ((sx, vx, xmin + radius, xmax - radius), (sy, vy, ymin + radius, ymax - radius)):
        if v == 0.0:
            if not lo <= p0 <= hi:
                return 0.0
            continue
        a_, b_ = (lo - p0) / v, (hi - p0) / v
        t_in, t_out = max(t_in, min(a_, b_)), min(t_out, max(a_, b_))
    if t_out < t_in:
        return 0.0
    return min(best, t_out)


# ---------------------------------------------------------------------------------------------- validity --
@dataclass(frozen=True)
class Terrain:
    """The episode's frozen geometry (from the family's D7 TaskContext + docking regions)."""
    bounds: tuple
    statics: tuple
    goal: object
    gates: tuple = ()
    hold: object = None
    natives: tuple = ()
    berth: object = None
    mouth: object = None
    # D01 blocker 3 (moving basin v2, TIME_AWARE_MOVERS_RULE): the runtime movers (position(t), radius_m; the D7
    # objects of the cell's dose) whose time-zero copies are the LAST mover_statics entries of statics, and the
    # episode time t0 of the placement attempt (bound per attempt by terrain_at). Empty movers = every check as before.
    movers: tuple = ()
    mover_statics: int = 0
    t0: object = None


# D01 blocker 3: escape envelope, line of sight and head-on free width see each mover where it IS when the check's
# own nominal hull gets there (line of sight: the attempt time; escape / brake path: attempt time + path time of each
# sampled pose; head-on width: attempt time + T at the contact point). The other checks (static clearance on the
# time-zero copies, native sweep on the whole swept segment, intruder lines) are unchanged.
TIME_AWARE_MOVERS_RULE = "movers_at_check_time_v1"


def terrain_of(context, regions=None):
    flags = context.route_mandatory or (False,) * len(context.route)
    gates = tuple(c for c, keep in zip(context.route, flags) if keep)
    berth = mouth = None
    if regions:
        from ..appearing.placement import _berth_region, _mouth_rule
        if regions.get("berth") is not None:
            berth = _berth_region(regions["berth"])
        if regions.get("mouth") is not None:
            mouth = dict(regions["mouth"])
    statics = tuple(context.static_obstacles)
    movers = tuple(getattr(context, "sa_movers", ()))
    if movers:                      # moving basin v2 (journal_hazard_nav.appearing_basin_context): fail closed
        n = len(movers)
        if len(statics) < n or any(abs(c.x - m.position(0.0)[0]) > 1e-9 or abs(c.y - m.position(0.0)[1]) > 1e-9
                                   or abs(c.radius - m.radius_m) > 1e-12 for c, m in zip(statics[-n:], movers)):
            raise ValueError("time-aware movers must be the context's trailing time-zero statics, in order")
        return Terrain(bounds=tuple(float(v) for v in context.bounds), statics=statics,
                       goal=context.goal, gates=gates, hold=context.hold_circle,
                       natives=tuple(context.native_geometry), berth=berth, mouth=mouth,
                       movers=movers, mover_statics=n)
    return Terrain(bounds=tuple(float(v) for v in context.bounds), statics=statics,
                   goal=context.goal, gates=gates, hold=context.hold_circle,
                   natives=tuple(context.native_geometry), berth=berth, mouth=mouth)


def terrain_at(terrain, t_s):
    """The terrain of one placement attempt at episode time t_s (only a terrain with movers changes)."""
    if not terrain.movers:
        return terrain
    t_s = float(t_s)
    if not math.isfinite(t_s) or t_s < 0.0:
        raise ValueError("placement attempt time must be finite and >= 0")
    from dataclasses import replace
    return replace(terrain, t0=t_s)


def _fixed_statics(terrain):
    """statics without the movers' time-zero copies (terrain with movers only)."""
    return terrain.statics[:len(terrain.statics) - terrain.mover_statics]


def movers_at(terrain, dt_s):
    """Circles of the movers at episode time t0 + dt_s (NativeMotion laws, the cell's runtime speeds)."""
    if terrain.t0 is None:
        raise ValueError("a terrain with movers needs its attempt time (terrain_at) before a time-aware check")
    from ..dynamic.model import Circle
    t = terrain.t0 + float(dt_s)
    return tuple(Circle(*m.position(t), m.radius_m) for m in terrain.movers)


def statics_at(terrain, dt_s=0.0):
    """The obstacles a check sees at t0 + dt_s: fixed statics + movers there (= statics without movers)."""
    if not terrain.movers:
        return terrain.statics
    return _fixed_statics(terrain) + movers_at(terrain, dt_s)


def _box_wall_clearance(pose, p, bounds):
    from ..dynamic.geometry import world_aabb_half_extents
    xmin, xmax, ymin, ymax = bounds
    lo_x, hi_x, lo_y, hi_y = world_aabb_half_extents(pose, p.footprint)
    return min(pose.x + lo_x - xmin, xmax - pose.x - hi_x, pose.y + lo_y - ymin, ymax - pose.y - hi_y)


def _pose_clear(pose, p, terrain, near, c):
    if _box_wall_clearance(pose, p, terrain.bounds) < c:
        return False
    for o in near:
        if point_clearance(o.x, o.y, pose, p.footprint) - o.radius < c:
            return False
    return True


def escape_path(p, x, y, chi, speed, target_xy, y_esc, sigma, samples=ESCAPE_SAMPLES, s_out=None):
    """Poses of the escape manoeuvre (SPEC 6.3 item 5): straight U t_r, arc of radius U / r_max toward sigma until
    the lateral offset reaches y_esc (or a quarter turn, then sideways), then straight until one length past the
    target's along-track coordinate. s_out (a list): receives the path length of every pose (driven at U)."""
    u = max(float(speed), U_FLOOR_MPS)
    R = p.turning_radius_m(u)                           # commit 13: U / r(U), r measured
    ux, uy = math.cos(chi), math.sin(chi)
    along_t = (target_xy[0] - x) * ux + (target_xy[1] - y) * uy
    end_along = along_t + p.length_m
    d1 = u * p.reaction_s
    if y_esc <= R:
        phi = math.acos(max(-1.0, 1.0 - y_esc / R))
        side = 0.0
    else:
        phi = 0.5 * math.pi
        side = y_esc - R
    arc_len = R * phi
    a_arc = d1 + R * math.sin(phi)                      # along-track at the end of the arc
    lat_arc = R * (1.0 - math.cos(phi)) + side
    tail = max(end_along - a_arc, 0.0)
    total = d1 + arc_len + side + tail
    out = []
    for i in range(samples + 1):
        s = total * i / samples
        if s <= d1:
            a, l, h = s, 0.0, 0.0
        elif s <= d1 + arc_len:
            q = (s - d1) / R
            a, l, h = d1 + R * math.sin(q), R * (1.0 - math.cos(q)), q
        elif s <= d1 + arc_len + side:
            a, l, h = d1 + R * math.sin(phi), R * (1.0 - math.cos(phi)) + (s - d1 - arc_len), phi
        else:
            k = s - d1 - arc_len - side
            if phi < 0.5 * math.pi - 1e-12:
                a, l, h = a_arc + k * math.cos(phi), lat_arc + k * math.sin(phi), phi
            else:
                a, l, h = a_arc + k, lat_arc, 0.0
        wxp = x + a * ux - sigma * l * uy
        wyp = y + a * uy + sigma * l * ux
        out.append(Pose(float(wxp), float(wyp), float(wrap(chi + sigma * h)), float(u)))
        if s_out is not None:
            s_out.append(s)
    return out


def _near(terrain, x, y, radius):
    return tuple(o for o in terrain.statics if math.hypot(o.x - x, o.y - y) <= radius + o.radius)


def _movers_clear(pose, p, terrain, dt_s, c):
    """Time-aware part of _pose_clear: every mover at t0 + dt_s keeps the clearance c from the hull at pose."""
    return all(point_clearance(o.x, o.y, pose, p.footprint) - o.radius >= c for o in movers_at(terrain, dt_s))


def _near_fixed(terrain, x, y, radius):
    return tuple(o for o in _fixed_statics(terrain) if math.hypot(o.x - x, o.y - y) <= radius + o.radius)


def escape_side(p, terrain, x, y, chi, speed, target_xy, y_esc):
    """+1 / -1: a clear escape side (port first), None: none."""
    c = max(ESCAPE_CLEARANCE_BEAMS * p.beam_m, ESCAPE_MIN_CLEARANCE_M)
    reach = math.hypot(target_xy[0] - x, target_xy[1] - y) + p.length_m + y_esc + 2.0 * p.reach_m + \
        max(float(speed), U_FLOOR_MPS) * (p.reaction_s + 2.0 / p.yaw_rate_at(max(float(speed), U_FLOOR_MPS)))
    if terrain.movers:              # D01 blocker 3: pose i is reached at t0 + s_i / U (escape_path drives at U)
        near = _near_fixed(terrain, x, y, reach)
        u = max(float(speed), U_FLOOR_MPS)
        for sigma in (1, -1):
            s_of = []
            poses = escape_path(p, x, y, chi, speed, target_xy, y_esc, sigma, s_out=s_of)
            if all(_pose_clear(q, p, terrain, near, c) and _movers_clear(q, p, terrain, s / u, c)
                   for q, s in zip(poses, s_of)):
                return sigma
        return None
    near = _near(terrain, x, y, reach)
    for sigma in (1, -1):
        if all(_pose_clear(q, p, terrain, near, c) for q in escape_path(p, x, y, chi, speed, target_xy, y_esc, sigma)):
            return sigma
    return None


def brake_time_s(p, speed, d):
    """Time after the attempt at which the brake manoeuvre of brake_path_clear (U for reaction_s, then the maximum
    deceleration) has covered the distance d along the course."""
    u = float(speed)
    if not u > 0.0:
        return 0.0
    d1 = u * p.reaction_s
    if d <= d1:
        return d / u
    a = p.max_decel_mps2
    return p.reaction_s + (u - math.sqrt(max(u * u - 2.0 * a * (d - d1), 0.0))) / a


def brake_path_clear(p, terrain, x, y, chi, speed):
    c = max(ESCAPE_CLEARANCE_BEAMS * p.beam_m, ESCAPE_MIN_CLEARANCE_M)
    u = float(speed)
    stop = u * p.reaction_s + u * u / (2.0 * p.max_decel_mps2)
    ux, uy = math.cos(chi), math.sin(chi)
    if terrain.movers:              # D01 blocker 3: the pose at distance d is reached at t0 + brake_time_s(d)
        near = _near_fixed(terrain, x, y, stop + 2.0 * p.reach_m)
        for k in range(11):
            d = stop * k / 10
            q = Pose(x + d * ux, y + d * uy, chi, u)
            if not (_pose_clear(q, p, terrain, near, c) and _movers_clear(q, p, terrain, brake_time_s(p, u, d), c)):
                return False
        return True
    near = _near(terrain, x, y, stop + 2.0 * p.reach_m)
    return all(_pose_clear(Pose(x + stop * k / 10 * ux, y + stop * k / 10 * uy, chi, u), p, terrain, near, c)
               for k in range(11))


def free_width(terrain, px, py, chi, at_s=0.0):
    """Free water across the course through (px, py): nearest static / domain edge on each side along the normal.
    A terrain with movers counts each mover where it is at t0 + at_s (the caller's contact time)."""
    nx, ny = -math.sin(chi), math.cos(chi)
    left = right = math.inf
    for o in statics_at(terrain, at_s):
        dx, dy = o.x - px, o.y - py
        t = dx * nx + dy * ny                                   # along the normal
        d = abs(dx * math.cos(chi) + dy * math.sin(chi))        # distance of the centre from the normal line
        if d >= o.radius:
            continue
        half = math.sqrt(o.radius * o.radius - d * d)
        lo, hi = t - half, t + half
        if lo <= 0.0 <= hi:
            return 0.0
        if lo > 0.0:
            left = min(left, lo)
        else:
            right = min(right, -hi)
    xmin, xmax, ymin, ymax = terrain.bounds
    for (p0, n, a, b) in ((px, nx, xmin, xmax), (py, ny, ymin, ymax)):
        if n > 1e-12:
            left, right = min(left, (b - p0) / n), min(right, (p0 - a) / n)
        elif n < -1e-12:
            left, right = min(left, (a - p0) / n), min(right, (p0 - b) / n)
    return left + right


def _los_clear(terrain, x0, y0, x1, y1):
    # a terrain with movers: the movers where they are at the attempt (the sensor sees the cylinder appear now)
    return all(segment_circle_min_distance(x0, y0, x1, y1, o) > o.radius for o in statics_at(terrain, 0.0))


def _inside(bounds, x, y, margin):
    xmin, xmax, ymin, ymax = bounds
    return xmin + margin <= x <= xmax - margin and ymin + margin <= y <= ymax - margin


def _region_reasons(p, terrain, x, y, r):
    hw = 0.5 * p.beam_m
    out = []
    goal = terrain.goal
    if goal is not None and math.hypot(x - goal.x, y - goal.y) - r - goal.radius < hw:
        out.append("goal_berth")
    elif any(math.hypot(x - g.x, y - g.y) - r - g.radius < hw for g in terrain.gates):
        out.append("goal_berth")
    elif terrain.hold is not None and math.hypot(x - terrain.hold.x, y - terrain.hold.y) - r - terrain.hold.radius < hw:
        out.append("goal_berth")
    elif terrain.berth is not None:
        from ..appearing.placement import berth_axis_x, berth_clearance
        if berth_clearance(terrain.berth, x, y, r) < hw:
            out.append("goal_berth")
        elif terrain.mouth is not None:
            need = float(terrain.mouth["approach_runup_m"]) + r + hw
            if float(terrain.mouth["opening_x_m"]) - berth_axis_x(terrain.berth, x, y) < need - 1e-9:
                out.append("goal_berth")
    return out


def conflict_after_goal(terrain, own_xy, chi, travel_m):
    """True when the own COM, holding its course, would enter the goal circle (the episode's end) before it has
    travelled travel_m (= the distance to the conflict): the dose could never be experienced."""
    goal = terrain.goal if terrain.goal is not None else terrain.hold
    if goal is None:
        return False
    x0, y0 = own_xy
    x1, y1 = x0 + travel_m * math.cos(chi), y0 + travel_m * math.sin(chi)
    return segment_circle_min_distance(x0, y0, x1, y1, goal) <= goal.radius


def validity_dynamic(p, terrain, own_xy, chi, speed, placed):
    """Failing reasons (empty = valid) of a dynamic placement + the escape side / free width / stop time."""
    reasons, info = [], {}
    if not placed["ok"]:
        return [placed["reason"]], info
    if placed["residual_s"] > 1e-9:
        reasons.append("geometry_residual")
    (sx, sy), (ex, ey), (vx, vy) = placed["start_xy"], placed["contact_xy"], placed["velocity_xy"]
    r = placed["radius_m"]
    # the CONTACT point must lie in the task domain; the intruder may enter from outside it (traffic is not
    # confined to the own ship's out-of-bounds box; at m x cruise speed the spawn is 10-90 m away)
    info["spawn_inside_domain"] = _inside(terrain.bounds, sx, sy, r)
    if not _inside(terrain.bounds, ex, ey, r):
        reasons.append("outside_domain")
    if any(segment_circle_min_distance(sx, sy, ex, ey, o) < o.radius + r + STATIC_MARGIN_M for o in terrain.statics):
        reasons.append("static_clearance")
    if terrain.goal is not None and segment_circle_min_distance(sx, sy, ex, ey, terrain.goal) < \
            terrain.goal.radius + r + 0.5 * p.beam_m:
        reasons.append("goal_berth")
    else:
        reasons += [x for x in _region_reasons(p, terrain, ex, ey, r) if x not in reasons]
    if conflict_after_goal(terrain, own_xy, chi, float(speed) * placed["ttc_nominal_s"]):
        reasons.append("conflict_after_goal")
    t_stop = stop_time((sx, sy), (vx, vy), r, terrain.statics, terrain.bounds)
    info["t_stop_s"] = t_stop
    y_esc = p.hy + r + max(ESCAPE_CLEARANCE_BEAMS * p.beam_m, ESCAPE_MIN_CLEARANCE_M)
    side = escape_side(p, terrain, own_xy[0], own_xy[1], chi, speed, (ex, ey), y_esc)
    info["escape_side"] = side
    brake_ok = False
    if placed["class"].startswith("crossing"):
        brake_ok = placed["intruder_speed_mps"] * placed["ttc_nominal_s"] >= \
            2.0 * (p.hy + r) + max(ESCAPE_CLEARANCE_BEAMS * p.beam_m, ESCAPE_MIN_CLEARANCE_M)
        info["brake_ok"] = brake_ok
        if side is None and brake_ok and brake_path_clear(p, terrain, own_xy[0], own_xy[1], chi, speed):
            side = 0
            info["escape_side"] = 0
    if side is None:
        reasons.append("escape_envelope")
    if placed["class"] == "head_on":
        c = max(ESCAPE_CLEARANCE_BEAMS * p.beam_m, ESCAPE_MIN_CLEARANCE_M)
        width = free_width(terrain, ex, ey, chi, at_s=placed["ttc_nominal_s"])
        info["free_width_m"] = width
        if width < HEAD_ON_FREE_WIDTH_BEAMS * p.beam_m + 3.0 * c:
            reasons.append("head_on_free_width")
    if not _los_clear(terrain, own_xy[0], own_xy[1], sx, sy):
        reasons.append("no_line_of_sight")
    return reasons, info


def validity_appearing(p, terrain, own_xy, chi, speed, placed):
    reasons, info = [], {}
    if not placed["ok"]:
        return [placed["reason"]], info
    if placed["residual_m"] > 1e-12:
        reasons.append("geometry_residual")
    (cx, cy), r = placed["center_xy"], placed["radius_m"]
    hw = 0.5 * p.beam_m
    if not _inside(terrain.bounds, cx, cy, r):
        reasons.append("outside_domain")
    if any(math.hypot(cx - o.x, cy - o.y) - r - o.radius < hw for o in terrain.statics):
        reasons.append("static_clearance")
    reasons += _region_reasons(p, terrain, cx, cy, r)
    if conflict_after_goal(terrain, own_xy, chi, placed["gap_nominal_m"] + p.x_bow):
        reasons.append("conflict_after_goal")
    if terrain.natives:
        from ..appearing.placement import native_sweep_clearance
        if any(native_sweep_clearance(n, cx, cy, r) < hw for n in terrain.natives):
            reasons.append("native_sweep")
    y_esc = p.hy + r + max(ESCAPE_CLEARANCE_BEAMS * p.beam_m, ESCAPE_MIN_CLEARANCE_M)
    side = escape_side(p, terrain, own_xy[0], own_xy[1], chi, speed, (cx, cy), y_esc)
    info["escape_side"] = side
    if side is None:
        info["brake_clear"] = brake_path_clear(p, terrain, own_xy[0], own_xy[1], chi, speed)
        if not info["brake_clear"]:
            reasons.append("escape_envelope")
    if not _los_clear(terrain, own_xy[0], own_xy[1], cx, cy):
        reasons.append("no_line_of_sight")
    return reasons, info


def path_enters_goal(terrain, points):
    """Stage 1b: the own predicted COM path (polyline) enters the goal circle (hold circle when no goal)."""
    goal = terrain.goal if terrain.goal is not None else terrain.hold
    if goal is None:
        return False
    return any(segment_circle_min_distance(a[0], a[1], b[0], b[1], goal) <= goal.radius
               for a, b in zip(points, points[1:]))


def validity_dynamic_v2(p, terrain, motion, placed):
    """Stage 1b validity of a dynamic placement on the predicted path. Differences from validity_dynamic:
    goal_berth on the CONTACT point only (owner 14c); conflict_after_goal on the predicted own path to contact
    (arc); head-on free width across the predicted course at contact; the arc self-check is NOT run here
    (self_check_dynamic after every other check passes; residual_s None = not yet checked)."""
    reasons, info = [], {}
    if not placed["ok"]:
        return [placed["reason"]], info
    if placed.get("residual_s") is not None and placed["residual_s"] > 1e-9:
        reasons.append("geometry_residual")
    (sx, sy), (ex, ey), (vx, vy) = placed["start_xy"], placed["contact_xy"], placed["velocity_xy"]
    r = placed["radius_m"]
    T = placed["ttc_nominal_s"]
    info["spawn_inside_domain"] = _inside(terrain.bounds, sx, sy, r)
    if not _inside(terrain.bounds, ex, ey, r):
        reasons.append("outside_domain")
    if any(segment_circle_min_distance(sx, sy, ex, ey, o) < o.radius + r + STATIC_MARGIN_M for o in terrain.statics):
        reasons.append("static_clearance")
    reasons += [x for x in _region_reasons(p, terrain, ex, ey, r) if x not in reasons]
    info["intruder_line_crosses_goal"] = bool(terrain.goal is not None and segment_circle_min_distance(
        sx, sy, ex, ey, terrain.goal) < terrain.goal.radius + r + 0.5 * p.beam_m)
    if path_enters_goal(terrain, motion.path_points(T)):
        reasons.append("conflict_after_goal")
    t_stop = stop_time((sx, sy), (vx, vy), r, terrain.statics, terrain.bounds)
    info["t_stop_s"] = t_stop
    y_esc = p.hy + r + max(ESCAPE_CLEARANCE_BEAMS * p.beam_m, ESCAPE_MIN_CLEARANCE_M)
    side = escape_side(p, terrain, motion.x, motion.y, motion.chi0, motion.U, (ex, ey), y_esc)
    info["escape_side"] = side
    if placed["class"].startswith("crossing"):
        brake_ok = placed["intruder_speed_mps"] * T >= \
            2.0 * (p.hy + r) + max(ESCAPE_CLEARANCE_BEAMS * p.beam_m, ESCAPE_MIN_CLEARANCE_M)
        info["brake_ok"] = brake_ok
        if side is None and brake_ok and brake_path_clear(p, terrain, motion.x, motion.y, motion.chi0, motion.U):
            side = 0
            info["escape_side"] = 0
    if side is None:
        reasons.append("escape_envelope")
    if placed["class"] == "head_on":
        c = max(ESCAPE_CLEARANCE_BEAMS * p.beam_m, ESCAPE_MIN_CLEARANCE_M)
        width = free_width(terrain, ex, ey, motion.chi(T), at_s=T)
        info["free_width_m"] = width
        if width < HEAD_ON_FREE_WIDTH_BEAMS * p.beam_m + 3.0 * c:
            reasons.append("head_on_free_width")
    if not _los_clear(terrain, motion.x, motion.y, sx, sy):
        reasons.append("no_line_of_sight")
    return reasons, info


def validity_appearing_v2(p, terrain, motion, placed):
    """Stage 1b validity of an appearing placement (cylinder = the contact object; goal_berth on the cylinder as
    before); conflict_after_goal on the predicted own path to the bow-contact distance (gap + x_bow)."""
    reasons, info = [], {}
    if not placed["ok"]:
        return [placed["reason"]], info
    if placed["residual_m"] > 1e-12:
        reasons.append("geometry_residual")
    (cx, cy), r = placed["center_xy"], placed["radius_m"]
    hw = 0.5 * p.beam_m
    if not _inside(terrain.bounds, cx, cy, r):
        reasons.append("outside_domain")
    if any(math.hypot(cx - o.x, cy - o.y) - r - o.radius < hw for o in terrain.statics):
        reasons.append("static_clearance")
    reasons += _region_reasons(p, terrain, cx, cy, r)
    t_reach = (placed["gap_nominal_m"] + p.x_bow) / max(motion.U, 1e-9)
    if path_enters_goal(terrain, motion.path_points(t_reach)):
        reasons.append("conflict_after_goal")
    if terrain.natives:
        from ..appearing.placement import native_sweep_clearance
        if any(native_sweep_clearance(n, cx, cy, r) < hw for n in terrain.natives):
            reasons.append("native_sweep")
    y_esc = p.hy + r + max(ESCAPE_CLEARANCE_BEAMS * p.beam_m, ESCAPE_MIN_CLEARANCE_M)
    side = escape_side(p, terrain, motion.x, motion.y, motion.chi0, motion.U, (cx, cy), y_esc)
    info["escape_side"] = side
    if side is None:
        info["brake_clear"] = brake_path_clear(p, terrain, motion.x, motion.y, motion.chi0, motion.U)
        if not info["brake_clear"]:
            reasons.append("escape_envelope")
    if not _los_clear(terrain, motion.x, motion.y, cx, cy):
        reasons.append("no_line_of_sight")
    return reasons, info


def dynamic_avoidability(p, speed, placed):
    y_esc = p.hy + placed["radius_m"]
    t_steer = steer_escape_time_s(p, speed, y_esc)
    out = {"y_esc_m": y_esc, "steer_time_s": t_steer, "avoidable_steer": t_steer <= placed["ttc_nominal_s"],
           "u_trigger_over_top": float(speed) / p.top_speed_mps,
           "ttc_over_t_avoid_at_trigger": placed["ttc_nominal_s"] / t_avoid_at(p, speed)}
    stop =float(speed) * p.reaction_s + float(speed) ** 2 / (2.0 * p.max_decel_mps2)
    out["stop_distance_m"] = stop
    if placed["class"].startswith("crossing"):
        t_b = p.reaction_s + brake_displacement_time(float(speed), p.max_decel_mps2, 2.0 * (p.hy + placed["radius_m"]))
        out["brake_time_s"] = t_b if math.isfinite(t_b) else None
    m = p.manoeuvre
    if m is not None and float(speed) > 0.0:
        # commit 13: the MEASURED parts at this speed (the analytic keys above are the unicycle / a_dec model)
        sw, st = p.reaction_s + m.swerve_at(speed), p.reaction_s + m.stop_at(speed)
        T = placed["ttc_nominal_s"]
        out["measured"] = {"swerve_time_s": sw, "crash_stop_time_s": st, "t_avoid_s": m.t_avoid_at(speed),
                           "avoidable_swerve": sw <= T, "stops_before_conflict": st <= T,
                           "ttc_over_t_avoid": T / m.t_avoid_at(speed)}
    return out


def appearing_avoidability(p, speed, placed):
    gb, gt = d_brake(p, speed), d_turn(p, speed, placed["radius_m"], placed["delta_m"])
    out = {"g_brake_m": gb, "g_turn_m": gt, "g_star_m": min(gb, gt),
           "avoidable_brake": placed["gap_nominal_m"] >= gb, "avoidable_turn": placed["gap_nominal_m"] >= gt,
           "margin_ratio": placed["gap_nominal_m"] / min(gb, gt) if min(gb, gt) > 0 else None,
           "u_trigger_over_top": float(speed) / p.top_speed_mps}
    gm = g_star_measured(p, speed)
    if gm is not None and float(speed) > 0.0:   # commit 13: the measured g*(U) (default cylinder dead ahead; dose basis)
        m = p.manoeuvre
        gtm, gbm = m.g_turn_at(speed), m.g_brake_at(speed)
        out["measured"] = {"g_star_m": gm, "g_turn_m": gtm, "g_brake_m": gbm,
                           "avoidable_turn": placed["gap_nominal_m"] >= gtm,
                           "avoidable_brake": placed["gap_nominal_m"] >= gbm,
                           "margin_ratio": placed["gap_nominal_m"] / gm,
                           "for_default_radius_dead_ahead": (placed["radius_m"] == p.appearing_radius_m
                                                             and placed["delta_m"] == 0.0)}
    return out


def check_finite(*values):
    for v in values:
        check_number("value", v)
