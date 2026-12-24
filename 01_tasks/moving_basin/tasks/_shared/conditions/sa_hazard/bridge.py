"""Env-side SA bridge (CPU reference; one instance per env, many rows). Same clock and tick discipline as the D7
bridge: an integer physics tick per row (time = tick x physics_dt_s), reset to zero only for reset rows.

Call pattern (journal_env_mixin, only when the SA rule is active):
  journal_reset      reset_rows(specs) -> retraction samples (rows whose previous episode published a hazard)
  journal_substep    substep(ticks, poses)  after the D7 step: swept contact + the moving intruder's sample
  journal_pre_dones  control(ticks, poses)  after the D7 final step: contact sweep of the last substep, then the
                     control-rate trigger / prediction / validity / release (a release publishes at once)
  journal_dones      finish(env, reason) -> the per-record ``sa_hazard`` stamp (+ the latched trajectory)
Modes: "live" (one channel = the cell's family and dose; training: the mixture's dose of the row) and "sham"
(every family x dose, observe-only: nothing is published, contact is never latched, no RNG stream other than the
new sa_hazard.<task> group is touched; the would-be releases are stamped).

Stage 1b (owner decision 14; release rule core.RELEASE_RULE): every channel has its OWN trigger fraction f_k (the
key's f mapped into the per-dose shifted window, core.dose_window) and backstop f_k + 0.10; no steady-course gate
(the 1 s gate is stamped as a diagnostic); a release is attempted at every control step from the trigger with the
2 s predicted path; the backstop step is the last attempt (speed floor relaxed); validity is never waived.

Stage 1c (owner decision 15): placement="twin" (EVALUATION) places the hazard on the controller's own calm twin
(twin.py; attach the sidecar with set_twin before the reset); the live state is checked against the twin at every
10 Hz sample tick until the first live release; refused / missing / mismatched twin -> class 4; a twin that ends
before the dose -> per-key NA "twin_ends_before_conflict" (na_kind twin_end). placement="predict" (TRAINING, the
default) is the stage-1b online predictor, unchanged.

Commit 12 (owner decision 2026-11-21, correction A; rule state_anchored_v2): the contact latch of a delivered hazard
is EXACT (contact.py: hull rectangle vs disc on the linearly interpolated motion between consecutive physics samples,
decided to 1 nm); the stage-1c conservative guard (swept_interval_safe with a speed inflation) is still evaluated on
every interval but only stamped ("near miss within the guard", with its inflation in metres); every live delivered
channel stamps the evidence of its first contact and of its closest approach (the two samples around it, the
interpolated instant, the exact gap) so the verdict can be re-judged from the certificate.

Commit 13 (rule state_anchored_v3): the doses come from the measured manoeuvring table (core module docstring); the
appearing latch of this bridge now also ENDS the episode in hazard_nav (reach / iceberg) and path_hazard (their
contract's swept static clearance no longer sees the SA cylinder's slot), as it already did in the other families.
"""
import math

from ..dynamic.adapters import ObstacleSample
from ..dynamic.geometry import point_clearance, swept_interval_safe, ttc_linear
from ..dynamic.kinematics import wrap
from ..dynamic.model import Circle, EpisodeKey, Pose
from . import contact as sa_contact
from . import core
from . import twin

MODES = ("live", "sham")
PLACEMENTS = ("predict", "twin")


def l_ref_fallback(context):
    """Polyline start -> route circle centres -> goal (station keeping: hold circle) when the family passes no
    reference route length (station keeping passes the critical-phase outage start instead)."""
    pts = [(context.initial_pose.x, context.initial_pose.y)] + [(c.x, c.y) for c in context.route]
    end = context.hold_circle if context.hold_circle is not None else context.goal
    if end is not None:
        pts.append((end.x, end.y))
    return sum(math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(pts, pts[1:]))


class RowSpec:
    def __init__(self, key, terrain, l_ref_m, pose0, channels, l_ref_source="family"):
        self.key, self.terrain, self.l_ref_m, self.pose0 = key, terrain, float(l_ref_m), pose0
        self.channels, self.l_ref_source = tuple(channels), l_ref_source


class SAHazardBridge:
    def __init__(self, task, vessel, physics_dt_s, decimation, *, mode, speed_multiple, slots, own_speed_bound_mps,
                 numpy_generator, protocol_version, placement="predict"):
        if placement not in PLACEMENTS:
            raise ValueError("SA placement must be one of %s" % (PLACEMENTS,))
        if mode not in MODES:
            raise ValueError("SA mode must be live or sham")
        if float(speed_multiple) not in core.SPEED_MULTIPLES:
            raise ValueError("SA intruder speed multiple must be one of %s" % (core.SPEED_MULTIPLES,))
        if task not in core.TASK_WINDOWS:
            raise ValueError("no SA window for task %r" % task)
        self.task, self.p, self.dt = task, vessel, float(physics_dt_s)
        self.decimation = int(decimation)
        self.control_dt = self.dt * self.decimation
        self.mode, self.multiple = mode, float(speed_multiple)
        self.slots = dict(slots)
        self.own_bound = float(own_speed_bound_mps)
        self._rng, self._protocol = numpy_generator, int(protocol_version)
        self._na_cache = {}
        self.rows = {}
        # decision 15: "predict" = online 2 s predictor (TRAINING; stage 1b), "twin" = the controller's own calm
        # twin (EVALUATION). The entry point sets it; it is stamped on every record.
        self.placement = placement
        self.twin_book = None
        self.twin_refusal = "twin_not_attached" if placement == "twin" else None

    def set_twin(self, book=None, refusal=None):
        """Attach the calm-twin sidecar (twin.load_sidecar result) or a stamped refusal reason (twin.TwinRefused);
        only in placement "twin"; must precede the first reset of the rows that use it."""
        if self.placement != "twin":
            raise ValueError("set_twin needs placement 'twin'")
        if (book is None) == (refusal is None):
            raise ValueError("give a twin book or a refusal reason")
        self.twin_book, self.twin_refusal = book, refusal

    # ------------------------------------------------------------------------------------------- reset --
    def reset_rows(self, specs):
        out = {"dynamic": {}, "appearing": {}}
        for env, spec in specs.items():
            old = self.rows.get(env)
            if old is not None and not old["finished"]:
                raise ValueError("finish every SA row before its reset")
            if old is not None:                                 # retract a hazard the previous episode published
                for ch in old["channels"]:
                    s = ch.get("last_sample")
                    if s is not None:
                        out[ch["family"]][env] = (ObstacleSample(s.slot, s.x, s.y, s.radius_m, False, False),)
            self.rows[env] = self._new_row(env, spec)
        return out

    def _new_row(self, env, spec):
        p, task = self.p, self.task
        d = core.draws(spec.key, task, self._rng, self._protocol)
        f = d["f"]
        klass = core.class_of(p, self.multiple, d["u_class"])
        radius = core.cylinder_radius(p, task, d["u_radius"])
        goal = spec.terrain.goal if spec.terrain.goal is not None else spec.terrain.hold
        goal_depth = core.goal_clearance_depth_m(p, spec.terrain)
        p0 = spec.pose0
        channels = []
        for family, dose in spec.channels:
            if family == "dynamic":
                horizon = core.ttc_tier_s(p, dose, klass)          # v4: per encounter class (v3: class ignored)
                r_h = p.intruder_radius_m
            else:
                horizon = core.headway_tier_s(p, dose)
                r_h = radius
            window, need = core.dose_window(p, task, family, dose, spec.l_ref_m, goal_depth, r_h,
                                            klass if family == "dynamic" else None)
            f_k = None if window is None else core.f_in_window(f, task, window)
            channels.append({"family": family, "dose": int(dose), "horizon_s": horizon,
                             "lane_half_width_m": p.hy + r_h, "released": False, "release": None,
                             "window": None if window is None else list(window), "need_m": need, "f": f_k,
                             "s_star": None if f_k is None else f_k * spec.l_ref_m,
                             "f_backstop": None if f_k is None else f_k + core.BACKSTOP_FRACTION,
                             "s_backstop": None if f_k is None else (f_k + core.BACKSTOP_FRACTION) * spec.l_ref_m,
                             "armed": None, "arm_odometer": None, "shortcut": False, "attempts": 0,
                             "motion_fail": {"window_2s": 0, "u_floor": 0, "no_chord": 0},
                             "gate_diag_fail": {k: 0 for k in core.GATE_KEYS}, "gate_diag_held": 0,
                             "validity_fail": {}, "first_failure": None, "last_failure": None, "exhausted": False,
                             "backstop_reached": False, "contact": False, "first_contact_s": None,
                             "swept_intervals": 0, "min_gap_m": None, "min_gap_t_s": None, "mover": None,
                             "cyl": None, "last_sample": None, "na": None, "true_conflict": None,
                             "prev_gap": None, "exact": None, "guard": None})
        for ch in channels:
            if ch["family"] == "dynamic":
                ck = (klass, ch["dose"])
                if ck not in self._na_cache:
                    self._na_cache[ck] = na_reason(p, self.multiple, klass, ch["dose"])
                ch["na"] = self._na_cache[ck]
            if ch["na"] is None and ch["window"] is None:
                ch["na"] = "route_too_short_for_dose"
            ch["na_kind"] = None if ch["na"] is None else "by_design"
            ch["twin_block"] = None
        tw = None
        if self.placement == "twin":
            tw = {"sidecar_sha256": None if self.twin_book is None else self.twin_book.sha256, "reason": None,
                  "row": None, "by_tick": {}, "checked": 0, "max_pos_dev_m": 0.0, "max_yaw_dev_rad": 0.0,
                  "first_mismatch": None, "tol_m": twin.STATE_TOL_M, "tol_rad": twin.STATE_TOL_RAD,
                  "verify_open": True}
            if self.twin_book is None:
                tw["reason"] = self.twin_refusal
            else:
                trow, why = self.twin_book.row((spec.key.eval_seed, spec.key.env, spec.key.episode))
                tw["row"], tw["reason"] = trow, why
                if trow is not None:
                    tw["by_tick"] = {int(s[0]): s for s in trow["samples"]}
                    self._twin_check(tw, 0, p0)                       # reset pose = twin sample at tick 0
        return {"env": int(env), "spec": spec, "draws": d, "f": f, "class": klass, "twin": tw,
                "radius_m": radius, "delta_m": d["delta_fraction"] * p.hy,
                "track": core.StateTrack(self.control_dt, core.DEADBAND_LENGTH_FRACTION * p.length_scale),
                "goal": goal, "d_goal0": None if goal is None else math.hypot(p0.x - goal.x, p0.y - goal.y),
                "pre_arm_digest": None, "last_tick": -1, "prev": None,
                "sidecar": [], "finished": False, "stamp": None, "channels": channels, "control_steps": 0,
                "last_est": None}

    # -------------------------------------------------------------------------------------------- steps --
    def substep(self, ticks, poses):
        out = {"dynamic": {}, "appearing": {}}
        for env, tick in ticks.items():
            row = self.rows[env]
            self._consume(row, tick, poses[env], out)
        return out

    def control(self, ticks, poses):
        out = {"dynamic": {}, "appearing": {}}
        for env, tick in ticks.items():
            row = self.rows[env]
            pose = poses[env]
            self._consume(row, tick, pose, out)
            self._control(row, tick, pose, out)
        return out

    def _consume(self, row, tick, pose, out):
        if row["finished"]:
            raise ValueError("SA row finished; reset it before stepping")
        if type(tick) is not int or tick < 0 or tick < row["last_tick"]:
            raise ValueError("SA tick must be a nonnegative, monotone integer")
        if tick == row["last_tick"]:
            return
        t = tick * self.dt
        prev = row["prev"]
        for ch in row["channels"]:
            if not ch["released"] or self.mode != "live":
                continue
            r = ch["release"]
            if ch["family"] == "dynamic":
                x, y = ch["mover"].position(t)
                sample = ObstacleSample(self.slots["dynamic"], x, y, ch["mover"].radius_m, True, True)
                ch["last_sample"] = sample
                out["dynamic"][row["env"]] = (sample,)
                speed_bound = ch["mover"].vx ** 2 + ch["mover"].vy ** 2
                speed_bound = math.sqrt(speed_bound)
            else:
                x, y, _ = ch["cyl"]
                speed_bound = 0.0
            radius = ch["mover"].radius_m if ch["family"] == "dynamic" else ch["cyl"][2]
            gap = point_clearance(x, y, pose, self.p.footprint) - radius
            if ch["min_gap_m"] is None or gap < ch["min_gap_m"]:
                ch["min_gap_m"], ch["min_gap_t_s"] = gap, t
            if prev is not None and prev[0] >= r["tick"]:
                ptick, ppose = prev
                interval = (tick - ptick) * self.dt
                if ch["family"] == "dynamic":
                    bx, by = ch["mover"].position(ptick * self.dt)
                else:
                    bx, by = x, y
                ch["swept_intervals"] += 1
                # stage-1c conservative guard: evaluated exactly as before, stamped only (near miss within the guard)
                deviation = (self.own_bound + speed_bound) * interval * 0.5
                travel = abs(wrap(pose.yaw - ppose.yaw))
                guard_hit = not swept_interval_safe(ppose, pose, self.p.footprint, [Circle(bx, by, radius)],
                                                    [Circle(x, y, radius)], 0.0, travel, deviation)
                inflation = sa_contact.guard_inflation_m(self.p.footprint, travel, deviation)
                g = ch["guard"]
                g["inflation_m_max"] = max(g["inflation_m_max"], inflation)
                if guard_hit:
                    if not g["latched"]:
                        g["latched"], g["first_latch_s"], g["inflation_m_at_first_latch"] = True, ptick * self.dt, \
                            inflation
                    g["latched_intervals"] += 1
                # the exact verdict (contact.py): the only contact latch
                exact_hit = self._exact(ch, ptick, ppose, tick, pose, gap)
                if guard_hit and not exact_hit:
                    g["near_miss_intervals"] += 1
            ch["prev_gap"] = gap
        row["prev"] = (tick, pose)
        row["last_tick"] = tick

    def _exact(self, ch, ptick, ppose, tick, pose, gap):
        """Exact contact on [ptick, tick] (contact.refine); updates the running exact minimum, latches the first
        contact with its evidence. Returns the interval's verdict."""
        ex = ch["exact"]
        t0, t1 = ptick * self.dt, tick * self.dt
        if ch["family"] == "dynamic":
            m = ch["mover"]
            centre, radius, stop, vel = m.position, m.radius_m, m.t0 + m.t_stop, (m.vx, m.vy)
        else:
            cx, cy, radius = ch["cyl"]
            centre, stop, vel = (lambda _t: (cx, cy)), None, (0.0, 0.0)
        seg = sa_contact.Segment(self.p.footprint, t0, ppose, t1, pose, centre, radius, stop)
        res = sa_contact.refine(seg, ch["prev_gap"], gap, target=ex["min_gap_m"])
        ex["intervals"] += 1
        ex["max_nodes_interval"] = max(ex["max_nodes_interval"], res["nodes"])
        ex["unresolved_intervals"] += 1 if res["unresolved"] else 0
        ex["budget_intervals"] += 1 if res["exhausted"] else 0
        ex["min_gap_lower_m"] = min(ex["min_gap_lower_m"], res["lo"])
        stop_stamp = stop if stop is not None and math.isfinite(stop) else None
        if res["hi"] < ex["min_gap_m"]:
            ex["min_gap_m"], ex["min_gap_t_s"] = res["hi"], seg.time(res["f_hi"])
            ex["closest_approach"] = sa_contact.evidence(seg, res["f_hi"], res["hi"], res["lo"], "closest_approach",
                                                         vel, stop_stamp)
        if res["contact"] and not ch["contact"]:
            f_hint = res["f_contact"] if res["f_contact"] is not None else res["f_hi"]
            f = sa_contact.earliest_contact(seg, f_hint)
            ch["contact"], ch["first_contact_s"] = True, t0
            ex["basis"], ex["first_contact_s"] = res["basis"], seg.time(f)
            ex["first_contact"] = sa_contact.evidence(seg, f, seg.gap(f), res["lo"], "first_contact", vel, stop_stamp)
        ex["evaluations"] += seg.evaluations
        return res["contact"]

    @staticmethod
    def _open(ch):
        return not (ch["released"] or ch["exhausted"] or ch["na"] is not None)

    def _control(self, row, tick, pose, out):
        p = self.p
        t = tick * self.dt
        tr = row["track"]
        tr.update(pose.x, pose.y, pose.yaw, pose.speed)
        row["control_steps"] += 1
        tw = row["twin"]
        if tw is not None and tw["row"] is not None and tw["verify_open"]:
            self._twin_check(tw, tick, pose)
        est = pred = None
        d_goal = None if row["goal"] is None else math.hypot(pose.x - row["goal"].x, pose.y - row["goal"].y)
        any_armed = False
        for ch in row["channels"]:
            if not self._open(ch):
                any_armed = any_armed or ch["armed"] is not None
                continue
            if ch["armed"] is None:
                by_odo = tr.odometer >= ch["s_star"]
                by_goal = d_goal is not None and bool(row["d_goal0"]) and d_goal <= (1.0 - ch["f"]) * row["d_goal0"]
                if not (by_odo or by_goal):
                    continue
                if est is None:
                    est = tr.estimate()
                ch["armed"] = {"tick": int(tick), "time_s": t, "condition": "odometer" if by_odo else "shortcut_guard",
                               "odometer_m": tr.odometer, "path_m": tr.path,
                               "d_goal_fraction": None if not row["d_goal0"] or d_goal is None
                               else d_goal / row["d_goal0"],
                               "state": [pose.x, pose.y, pose.yaw, pose.speed], "estimate": est}
                ch["arm_odometer"] = tr.odometer
                ch["shortcut"] = not by_odo
            any_armed = True
            at_backstop = tr.odometer >= ch["s_backstop"] or (
                d_goal is not None and bool(row["d_goal0"]) and d_goal <= (1.0 - ch["f_backstop"]) * row["d_goal0"])
            if est is None:
                est = tr.estimate()
            if pred is None:
                pred = tr.prediction()
            self._attempt(row, ch, tick, pose, est, pred, at_backstop, out)
            if at_backstop and not ch["released"]:
                ch["backstop_reached"] = True
                ch["exhausted"] = True
        if not any_armed:
            row["pre_arm_digest"] = core.pose_digest(pose.x, pose.y, pose.yaw, pose.speed)
        # sham true-conflict bookkeeping (calm path vs the would-be hazard, T + 2 s after release)
        for ch in row["channels"]:
            if ch["released"] and self.mode == "sham":
                rel = ch["release"]
                if t <= rel["time_s"] + ch["horizon_s"] + 2.0:
                    if ch["family"] == "dynamic":
                        x, y = ch["mover"].position(t)
                        r = ch["mover"].radius_m
                    else:
                        x, y, r = ch["cyl"]
                    gap = point_clearance(x, y, pose, p.footprint) - r
                    if ch["min_gap_m"] is None or gap < ch["min_gap_m"]:
                        ch["min_gap_m"], ch["min_gap_t_s"] = gap, t
                    ch["true_conflict"] = bool(ch["min_gap_m"] <= 0.0)
        if (row["control_steps"] - 1) % core.SIDECAR_EVERY_CONTROL_STEPS == 0:
            if est is None:
                est = tr.estimate()
            row["last_est"] = est
            bits = 0
            armed_any = any(ch["armed"] is not None for ch in row["channels"])
            if armed_any and row["channels"]:
                ch0 = row["channels"][0]
                _, failed, _ = core.gate(est, ch0["horizon_s"], ch0["lane_half_width_m"])
                for i, k in enumerate(core.GATE_KEYS):
                    if k in failed:
                        bits |= 1 << i
            released = sum(1 << i for i, ch in enumerate(row["channels"]) if ch["released"])
            row["sidecar"].append([t, pose.x, pose.y, pose.yaw, pose.speed,
                                   None if est is None else est["U"], None if est is None else est["chi"],
                                   bits, 1 if armed_any else 0, released])

    def _attempt(self, row, ch, tick, pose, est, pred, at_backstop, out):
        p = self.p
        if self.placement == "twin":                 # decision 15: refusal / mismatch first, never a silent fallback
            tw = row["twin"]
            if tw["row"] is None:
                ch["twin_block"], ch["exhausted"] = "twin_refused:%s" % tw["reason"], True
                return
            if tw["first_mismatch"] is not None:
                ch["twin_block"], ch["exhausted"] = "twin_state_mismatch", True
                return
        ok, failed, tol = core.gate(est, ch["horizon_s"], ch["lane_half_width_m"])     # DIAGNOSTIC only (14a)
        if ok:
            ch["gate_diag_held"] += 1
        for k in failed:
            ch["gate_diag_fail"][k] += 1
        if pred is None:
            ch["motion_fail"]["window_2s"] += 1
            return
        if pred["chi_mean"] is None:
            ch["motion_fail"]["no_chord"] += 1
            return
        floor = core.U_BACKSTOP_MIN_MPS if at_backstop else core.U_FLOOR_MPS
        if not pred["U"] >= floor:
            ch["motion_fail"]["u_floor"] += 1
            return
        ch["attempts"] += 1
        terrain = core.terrain_at(row["spec"].terrain, tick * self.dt)    # D01 blocker 3: movers at this attempt
        diag = {"ok": ok, "failed": list(failed), "tolerances": tol}
        if self.placement == "twin":
            return self._attempt_twin(row, ch, tick, pose, est, pred, at_backstop, diag, terrain, out)
        motion, minfo = core.motion_from(p, pred, pose.x, pose.y, ch["horizon_s"])
        if ch["family"] == "dynamic":
            first = row["class"]
            tries = [(first, False)] + ([(core.MIRROR[first], True)] if first in core.MIRROR else [])
            for klass, mirrored in tries:
                placed = core.place_dynamic_pred(p, motion, klass, self.multiple, ch["horizon_s"])
                reasons, info = core.validity_dynamic_v2(p, terrain, motion, placed)
                if not reasons and placed.get("residual_s") is None:
                    core.self_check_dynamic(p, motion, placed)
                    if placed["residual_s"] > 1e-9:
                        reasons = ["geometry_residual"]
                if not reasons:
                    return self._release(row, ch, tick, pose, est, pred, motion, minfo, diag, placed, info,
                                         mirrored, at_backstop, out)
                self._fail(ch, reasons, mirrored)
        else:
            delta = row["delta_m"]
            tries = [(delta, False)] + ([(-delta, True)] if delta != 0.0 else [])
            for dl, mirrored in tries:
                placed = core.place_appearing_pred(p, motion, pose.yaw, ch["horizon_s"], row["radius_m"], dl)
                reasons, info = core.validity_appearing_v2(p, terrain, motion, placed)
                if not reasons:
                    return self._release(row, ch, tick, pose, est, pred, motion, minfo, diag, placed, info,
                                         mirrored, at_backstop, out)
                self._fail(ch, reasons, mirrored)

    # ------------------------------------------------------------------------------ decision 15: calm twin --
    @staticmethod
    def _twin_check(tw, tick, pose):
        dev = twin.twin_state_deviation(tw["by_tick"], tick, pose)
        if dev is None:
            return
        tw["checked"] += 1
        tw["max_pos_dev_m"] = max(tw["max_pos_dev_m"], dev[0])
        tw["max_yaw_dev_rad"] = max(tw["max_yaw_dev_rad"], dev[1])
        if tw["first_mismatch"] is None and (dev[0] > tw["tol_m"] or dev[1] > tw["tol_rad"]):
            tw["first_mismatch"] = {"tick": int(tick), "pos_dev_m": dev[0], "yaw_dev_rad": dev[1]}

    def _attempt_twin(self, row, ch, tick, pose, est, pred, at_backstop, diag, terrain, out):
        """Decision 15: placement on the controller's own calm twin (EVALUATION)."""
        p = self.p
        tw = row["twin"]
        if tw["row"] is None:
            ch["twin_block"], ch["exhausted"] = "twin_refused:%s" % tw["reason"], True
            return
        if tw["first_mismatch"] is not None:
            ch["twin_block"], ch["exhausted"] = "twin_state_mismatch", True
            return
        motion = twin.TwinMotion(tw["row"], self.dt, tick, pose.x, pose.y)
        minfo = {"placement": twin.PLACEMENT_RULE}
        T = ch["horizon_s"]
        if T > motion.end_s:                     # the calm twin ends (goal / timeout / collision) before the dose
            ch["na"], ch["na_kind"] = "twin_ends_before_conflict", "twin_end"
            ch["twin_end"] = {"tick": int(tick), "twin_end_s": motion.end_s, "end": dict(tw["row"]["end"])}
            return
        if ch["family"] == "dynamic":
            first = row["class"]
            tries = [(first, False)] + ([(core.MIRROR[first], True)] if first in core.MIRROR else [])
            for klass, mirrored in tries:
                placed = twin.place_dynamic_twin(p, motion, klass, self.multiple, T)
                reasons, info = core.validity_dynamic_v2(p, terrain, motion, placed)
                if not reasons:
                    twin.self_check(p, motion, placed, T)
                    if placed["residual_s"] > 1e-9:
                        reasons = ["geometry_residual"]
                if not reasons:
                    return self._release(row, ch, tick, pose, est, pred, motion, minfo, diag, placed, info,
                                         mirrored, at_backstop, out)
                self._fail(ch, reasons, mirrored)
        else:
            delta = row["delta_m"]
            tries = [(delta, False)] + ([(-delta, True)] if delta != 0.0 else [])
            for dl, mirrored in tries:
                placed = twin.place_appearing_twin(p, motion, pose.yaw, T, row["radius_m"], dl)
                reasons, info = twin.validity_appearing_twin(p, terrain, motion, placed)
                if not reasons:
                    twin.self_check(p, motion, placed, T)
                    if placed["residual_s"] > 1e-9:
                        reasons = ["geometry_residual"]
                if not reasons:
                    return self._release(row, ch, tick, pose, est, pred, motion, minfo, diag, placed, info,
                                         mirrored, at_backstop, out)
                self._fail(ch, reasons, mirrored)

    @staticmethod
    def _fail(ch, reasons, mirrored):
        tag = ("mirror:" if mirrored else "") + reasons[0]
        for r in reasons:
            key = ("mirror:" if mirrored else "") + r
            ch["validity_fail"][key] = ch["validity_fail"].get(key, 0) + 1
        if ch["first_failure"] is None:
            ch["first_failure"] = tag
        ch["last_failure"] = tag

    def _release(self, row, ch, tick, pose, est, pred, motion, minfo, diag, placed, info, mirrored, at_backstop,
                 out):
        p, t = self.p, tick * self.dt
        tr = row["track"]
        rec = {"tick": int(tick), "time_s": t, "delay_m": tr.odometer - ch["arm_odometer"],
               "delay_s": t - ch["armed"]["time_s"], "mirror_used": bool(mirrored),
               "release_mode": "backstop" if at_backstop else "trigger",
               "state": [pose.x, pose.y, pose.yaw, pose.speed], "estimate": None if est is None else dict(est),
               "gate_diagnostic": diag, "prediction": dict(pred, **minfo), "motion": motion.stamp(),
               "placement": placed, "validity": info}
        U = motion.U
        if ch["family"] == "dynamic":
            sx, sy = placed["start_xy"]
            vx, vy = placed["velocity_xy"]
            t_stop = info.get("t_stop_s", 1e6)
            mover = core.LineMover(sx, sy, vx, vy, placed["radius_m"], t, t_stop)
            ch["mover"] = mover
            ttc_head = ttc_linear(Pose(pose.x, pose.y, pose.yaw, pose.speed), p.footprint, mover, at_s=t)
            rec["realized"] = {"ttc_heading_surge_s": None if math.isinf(ttc_head) else ttc_head,
                               "ttc_predicted_path_s": placed["self_check_tau_s"],
                               "in_ray_range": placed["range_edge_m"] <= p.ray_range_m,
                               "los_clear": True}
            rec["avoidability"] = core.dynamic_avoidability(p, U, placed)
            if self.mode == "live":
                sample = ObstacleSample(self.slots["dynamic"], sx, sy, placed["radius_m"], True, True)
                ch["last_sample"] = sample
                out["dynamic"][row["env"]] = (sample,)
        else:
            cx, cy = placed["center_xy"]
            ch["cyl"] = (cx, cy, placed["radius_m"])
            from ..appearing import occlusion
            terrain = core.terrain_at(row["spec"].terrain, t)       # D01 blocker 3: movers where they are now
            occluders = [[o.x, o.y, o.radius] for o in core.statics_at(terrain, 0.0)]
            if terrain.movers:
                rec["time_aware_movers"] = {"rule": core.TIME_AWARE_MOVERS_RULE, "t0_s": t,
                                            "movers": len(terrain.movers)}
            rays = occlusion.visible_rays(pose.x, pose.y, pose.yaw, (cx, cy, placed["radius_m"]), occluders,
                                          p.ray_range_m, p.ray_count)
            closing = placed["closing_speed_mps"]
            tpred = core.first_contact_time(p, motion, (cx, cy), (0.0, 0.0), placed["radius_m"],
                                            3.0 * ch["horizon_s"] + 5.0, samples=600)
            rec["realized"] = {"gap_m": placed["gap_realized_m"], "bearing_rad": placed["bearing_rad"],
                               "visible_rays": int(rays), "closing_speed_mps": closing,
                               "ttc_s": placed["gap_realized_m"] / closing if closing > 1e-9 else None,
                               "ttc_predicted_path_s": tpred if math.isfinite(tpred) else None}
            rec["avoidability"] = core.appearing_avoidability(p, U, placed)
            if self.mode == "live":
                sample = ObstacleSample(self.slots["appearing"], cx, cy, placed["radius_m"], True, True)
                ch["last_sample"] = sample
                out["appearing"][row["env"]] = (sample,)
        ch["released"], ch["release"] = True, rec
        tw = row["twin"]
        if tw is not None:
            rec["twin_verification"] = {k: tw[k] for k in ("checked", "max_pos_dev_m", "max_yaw_dev_rad", "tol_m",
                                                           "tol_rad", "first_mismatch")}
            if self.mode == "live":
                tw["verify_open"] = False            # the controller may now react: the twin no longer applies
        if self.mode == "live":
            radius = placed["radius_m"]
            x, y = (placed["start_xy"] if ch["family"] == "dynamic" else placed["center_xy"])
            gap = point_clearance(x, y, pose, p.footprint) - radius
            ch["min_gap_m"], ch["min_gap_t_s"] = gap, t
            ch["prev_gap"] = gap
            # commit 12: exact contact state (contact.py) and the stamped stage-1c guard
            if ch["family"] == "dynamic":
                m = ch["mover"]
                centre, vel, stop = m.position, (m.vx, m.vy), m.t0 + m.t_stop
            else:
                centre, vel, stop = (lambda _t: (x, y)), (0.0, 0.0), None
            stop = stop if stop is not None and math.isfinite(stop) else None
            seg0 = sa_contact.Segment(p.footprint, t, pose, t, pose, centre, radius, stop)
            at_release = sa_contact.evidence(seg0, 0.0, gap, gap, "closest_approach", vel, stop)
            ch["exact"] = {"basis": None, "first_contact_s": None, "first_contact": None, "min_gap_m": gap,
                           "min_gap_lower_m": gap, "min_gap_t_s": t, "closest_approach": at_release,
                           "intervals": 0, "evaluations": 0, "max_nodes_interval": 0, "unresolved_intervals": 0,
                           "budget_intervals": 0}
            ch["guard"] = {"latched": False, "first_latch_s": None, "inflation_m_at_first_latch": None,
                           "inflation_m_max": 0.0, "latched_intervals": 0, "near_miss_intervals": 0}
            if gap <= 0.0:
                ch["contact"], ch["first_contact_s"] = True, t
                ch["exact"].update(basis="certain", first_contact_s=t,
                                   first_contact=dict(at_release, kind="first_contact_at_release"))

    # ------------------------------------------------------------------------------------------ outputs --
    def contact(self, env, family):
        row = self.rows.get(env)
        if row is None or self.mode != "live":
            return False
        return any(ch["contact"] for ch in row["channels"] if ch["family"] == family)

    def finish(self, env, termination_reason):
        row = self.rows[env]
        if row["finished"]:
            return row["stamp"]
        p, tr = self.p, row["track"]
        est = row["last_est"] if row["last_est"] is not None else tr.estimate()
        chans = []
        for ch in row["channels"]:
            c = {"family": ch["family"], "dose": ch["dose"], "nominal_s": ch["horizon_s"],
                 "nominal_kind": "ttc_to_hull_edge" if ch["family"] == "dynamic" else "time_headway_to_hull_edge",
                 "trigger": {"window": ch["window"], "need_m": ch["need_m"], "f": ch["f"], "s_star_m": ch["s_star"],
                             "f_backstop": ch["f_backstop"], "s_backstop_m": ch["s_backstop"]},
                 "arming": ch["armed"], "shortcut_guard_fired": bool(ch["shortcut"]),
                 "placement_attempts": ch["attempts"], "motion_fail_counts": dict(ch["motion_fail"]),
                 "gate_diagnostic_held_steps": ch["gate_diag_held"],
                 "gate_diagnostic_fail_counts": dict(ch["gate_diag_fail"]),
                 "validity_fail_counts": dict(sorted(ch["validity_fail"].items())),
                 "first_failure": ch["first_failure"], "last_failure": ch["last_failure"],
                 "backstop_reached": ch["backstop_reached"], "release": ch["release"],
                 "not_applicable_by_design": ch["na_kind"] == "by_design", "na_kind": ch["na_kind"],
                 "twin_end": ch.get("twin_end")}
            if ch["na"] is not None:
                c.update(assigned=False, delivered=False, not_delivered_class=None, sub_reason=ch["na"])
            elif ch["twin_block"] is not None:                  # decision 15: refused / mismatched twin
                c.update(assigned=True, delivered=False, not_delivered_class=4, sub_reason=ch["twin_block"])
            elif ch["released"]:
                c.update(assigned=True, delivered=True, not_delivered_class=None, sub_reason=None)
            elif ch["armed"] is None:
                stalled = est is not None and est["U"] < core.U_FLOOR_MPS
                c.update(assigned=True, delivered=False, not_delivered_class=1,
                         sub_reason="stalled" if stalled else "ended_before_trigger")
            elif ch["attempts"] == 0:
                mf = ch["motion_fail"]
                sub = ("below_speed_floor" if mf["u_floor"] else "no_net_displacement" if mf["no_chord"]
                       else "ended_before_2s_window")
                c.update(assigned=True, delivered=False, not_delivered_class=3, sub_reason=sub)
            else:
                c.update(assigned=True, delivered=False, not_delivered_class=2, sub_reason=ch["last_failure"])
            if ch["released"]:
                # commit 12: swept_contact_latched / first_swept_contact_s are the EXACT latch (contact.py; the
                # start of the interval holding the first contact), not the stage-1c guard (now "guard")
                c["realized_after_release"] = {
                    "min_sampled_gap_m": ch["min_gap_m"], "min_sampled_gap_t_s": ch["min_gap_t_s"],
                    "swept_contact_latched": bool(ch["contact"]), "first_swept_contact_s": ch["first_contact_s"],
                    "swept_intervals": ch["swept_intervals"], "true_conflict_sham": ch["true_conflict"]}
                if ch["exact"] is not None:                     # live: exact verdict, evidence, guard
                    ex, g = ch["exact"], ch["guard"]
                    near = bool(g["latched"] and not ch["contact"])
                    c["realized_after_release"]["contact"] = {
                        "rule": sa_contact.CONTACT_RULE, "latched": bool(ch["contact"]), "basis": ex["basis"],
                        "first_contact_s": ex["first_contact_s"], "first_contact": ex["first_contact"],
                        "min_gap_m": ex["min_gap_m"], "min_gap_lower_m": ex["min_gap_lower_m"],
                        "min_gap_t_s": ex["min_gap_t_s"], "closest_approach": ex["closest_approach"],
                        "intervals": ex["intervals"], "evaluations": ex["evaluations"],
                        "max_nodes_interval": ex["max_nodes_interval"],
                        "unresolved_intervals": ex["unresolved_intervals"], "budget_intervals": ex["budget_intervals"]}
                    c["realized_after_release"]["guard"] = dict(g, rule=sa_contact.GUARD_RULE,
                                                                near_miss_within_guard=near)
                    c["realized_after_release"]["outcome_class"] = ("contact" if ch["contact"] else
                                                                    "near_miss_within_guard" if near else "clear")
            chans.append(c)
        key = row["spec"].key
        armings = [ch["armed"] for ch in row["channels"] if ch["armed"] is not None]
        first = min(armings, key=lambda a: a["tick"]) if armings else None
        tw = row["twin"]
        stamp = {"schema": core.STAMP_SCHEMA, "rule_version": core.RULE_VERSION, "release_rule": core.RELEASE_RULE,
                 "placement": twin.PLACEMENT_RULE if self.placement == "twin" else "predict2s_v1",
                 "twin": None if tw is None else {k: tw[k] for k in (
                     "sidecar_sha256", "reason", "checked", "max_pos_dev_m", "max_yaw_dev_rad", "tol_m", "tol_rad",
                     "first_mismatch")},
                 "mode": self.mode, "task": self.task, "vessel_id": p.vessel_id,
                 "termination_reason": termination_reason,
                 "key": {"eval_seed": key.eval_seed, "env": key.env, "episode": key.episode},
                 "l_ref_m": row["spec"].l_ref_m, "l_ref_source": row["spec"].l_ref_source,
                 "draws": dict(row["draws"], encounter_class=row["class"], speed_multiple=self.multiple,
                               cylinder_radius_m=row["radius_m"], delta_m=row["delta_m"]),
                 "arming": first, "shortcut_guard_fired": any(ch["shortcut"] for ch in row["channels"]),
                 "pre_arming_state_sha256": row["pre_arm_digest"],
                 "behaviour": {"odometer_m": tr.odometer, "path_m": tr.path, "stopped_s": tr.stopped_s,
                               "control_steps": row["control_steps"],
                               "displacement_m": math.hypot(row["prev"][1].x - row["spec"].pose0.x,
                                                            row["prev"][1].y - row["spec"].pose0.y)
                               if row["prev"] is not None else 0.0},
                 "channels": chans}
        row["stamp"], row["finished"] = stamp, True
        return stamp

    def trajectory(self, env):
        return self.rows[env]["sidecar"]


def na_reason(p, multiple, klass, dose):
    """Pre-registered NA of a (vessel, speed multiple, class, dose): class not offered, or the intruder at release
    beyond the vessel's ray range at some own speed in [U_floor, U_top] (never depends on the realized state)."""
    if klass not in core.classes_for(p, multiple):
        return "class_not_offered"
    rng = max_release_range_m(p, multiple, klass, dose)
    if rng > p.ray_range_m:
        return "beyond_sensing_range"
    return None


def max_release_range_m(p, multiple, klass, dose, samples=60):
    T = core.ttc_tier_s(p, dose, klass)
    worst = 0.0
    for i in range(samples + 1):
        u = core.U_FLOOR_MPS + (p.top_speed_mps - core.U_FLOOR_MPS) * i / samples
        placed = core.place_dynamic(p, 0.0, 0.0, 0.0, 0.0, u, klass, multiple, T)
        if placed["ok"]:
            worst = max(worst, placed["range_edge_m"])
    return worst


__all__ = ["SAHazardBridge", "RowSpec", "MODES", "na_reason", "max_release_range_m", "l_ref_fallback"]
