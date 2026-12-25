"""A11 stages 1-3 on the harbour-mission journal env (spec 11 'fortress, harbour: only the skeleton'; spec 18, 2026-11-26
night: the harbour progress p). Engine: tasks/_shared/a11_family.py. Built by HarborMissionEnv._journal_init only when
an env-side A11 switch is not old (else env._a11 is None).

Carried (ppo_vnext_a11.CARRIES['harbor_mission']): rw_terminal tiers5, obs_clock, rw_progress_amp, rw_progress_clawback
(A11 v6, spec 18), rw_time_cost, rw_obstacle, rw_astern, rw_circle, rw_astern_event (spec 17), obs_speed_norm,
obs_yawrate_norm.
  * tiers5 takes back the old SUCCESS and FAILURE terms only: the dock pay (version 1: reward_dock_conjunction every
    tick of the stage-2 conjunction; version 2: reward_dock_conjunction x required hold steps x the change of the hold
    fraction) and the collision terms (version 1: contact entry penalty + dwell penalty; version 2: the failure
    charge -P on the failure step).
  * rw_progress_amp vnext (spec 18; RESULT_a11_astern_event_harbour_p_20261126.md): Phi = 20 p with the harbour p below;
    OUT of the bound reward (both reward versions, recomputed exactly as the bound reward computes them): the old
    progress (reward_progress_scale x the step's potential change: version 1 the x-only stage potential, version 2 the
    metres to the active target), the milestone bonuses (reward_milestone_bonus per latch edge m1 / m2 / m3) and the
    stage bonus (reward_stage_goal_bonus + reward_stage_time_bonus x remaining fraction on the success latch) - spec
    18.5 'old per-metre progress, milestone and stage-entry bonuses all removed'. Without the switch they stay (the
    old skeleton).
  * rw_obstacle: old = the quadratic clearance barrier and the per-ray log proximity term (both in the reward);
    new = spec 5.2 over the detected disks (static / appearing: first hit of a reward ray; D7: visible).
  * time cost h = 1 except in the stage-2 dock conjunction (settled in the berth); circling: the progressed length is
    minus the distance to the active target of the mission automaton (gate midpoint / transit exit / berth point),
    a new target restarts the record; the dock conjunction rows are excluded (unchanged by spec 18: the circling
    measure of the abnormal TIER does not depend on a reward switch).
  * obs_speed_norm / obs_yawrate_norm: the kinematic numbers 3..5 of the 49-number journal observation.

Spec 18 harbour progress p (every number in the env-local frame, float64):
  legs (the task's own targets, = the reward-v2 / observation target sequence): 0 start -> departure gate 1,
      1 -> departure gate 2, 2 -> transit exit gate, 3 -> berth point; 4 = mission complete (the oracle's success).
      Spec 18.1 names three phases (departure, transit, berth); the departure phase has two ordered gates, so it is
      split into legs 0 and 1 at departure gate 1 (its interval = legs 0 + 1, each by its own reference length).
  intervals (18.1): leg k owns [lo_k, lo_k + w_k], w_k = L_k / sum L, L_k = the straight reference length of the leg
      (spawn -> gate-1 midpoint -> gate-2 midpoint -> transit-exit midpoint -> berth point); spawn phase 2 (isolated
      dock): leg 3 only, w_3 = 1.
  in-leg progress (18.2): q = clip(1 - d / d0, 0, 1), d = the distance to the leg's target: a gate = its passable
      opening (the segment midpoint +- half width along the gate line), the berth = the berth point; STRAIGHT-LINE
      distance, flagged 'distance field NOT used' (未用距离场): the harbour env has no obstacle-avoiding distance field
      (its legacy route record keeps one geodesic LENGTH per layout, no field). d0 = d at the leg's start.
  leg switch (18.3): ONLY when the mission automaton itself records a valid pass (oracle gate times / transit time /
      success latch, mirrored as env.phase and env._exit_gate_progress): on that tick p = lo of the new leg (the
      interval boundary) and the new leg's d0 = the distance from the ACTUAL position after the pass.
  berth leg (18.4): p = lo_3 + 0.8 w_3 q by distance; the last 20 % of the leg's interval only when the task confirms
      the berth (entered, aligned, slow, held: the oracle success latch, hold_s = 5 s on the journal layouts): p = 1.
  waiting (18.5): p does not change, so the potential pays only its (gamma - 1) Phi drift.
  p is clipped to [0, 1] (spec 16.1).
"""
from __future__ import annotations

import json
import math

import numpy as np
import torch

from .._shared import a11_family as F
from ..hazard_nav import a11_route as ROUTE
from . import a11_harbour_route as HR

ROUTE_CACHE_MAX = 512                    # built route fields kept per layout geometry hash (rw_route max)

HOLD_FRACTION = 0.2                      # spec 18.4: the last 20 % of the berth leg's interval
# harbour obs57 (auto early-stop v2, per start class; 大脑答_堡垒港口_20261212 第 6 问): the training log carries the
# cumulative per-start outcome book every START_LOG_EVERY finished training episodes (= a11_hazard_nav fort_r1 line)
START_LOG_EVERY = 256
SLOW_WINDOW_S = 30.0                     # "last 30 s mean speed" of the 8000-step check
SLOW_MPS = 0.2                           # below this mean ground speed the episode counts as slow30
BOOK_KEYS = ("success", "collision", "timeout", "other", "gate1", "gates3", "berth", "slow30")
LEGS = 4                                 # legs 0..3; 4 = complete
DISTANCE_BASIS = ("straight line to the leg target (gate opening segment / berth point); distance field NOT used "
                  "(未用距离场): the harbour env has no obstacle-avoiding distance field")
PROGRESS_RULE = ("spec 18: p = lo_k + w_k q (berth leg: lo_3 + 0.8 w_3 q, p = 1 at the oracle's confirmed berth), "
                 "q = clip(1 - d / d0, 0, 1), w_k = straight reference length share (spawn -> gate 1 -> gate 2 -> "
                 "transit exit -> berth point), leg switch only on the oracle's valid pass with p = the interval "
                 "boundary and d0 = the distance from the actual pass position")


class A11Harbour(F.A11Family):
    carrier = "harbor_mission"
    d7_slot_offset = 0                   # one storage: D7 slot s is column s

    def __init__(self, env, switches):
        super().__init__(env, switches)
        n, device = self.n, self.device
        self.target_id = torch.full((n,), -1, dtype=torch.long, device=device)
        f64 = dict(dtype=torch.float64, device=device)
        # spec 18 state (allocated always; used only with rw_progress_amp vnext)
        self.hb_lo = torch.zeros((n, LEGS + 1), **f64)
        self.hb_w = torch.zeros((n, LEGS + 1), **f64)
        self.hb_a = torch.zeros((n, 3, 2), **f64)          # gate opening endpoints (env-local)
        self.hb_b = torch.zeros((n, 3, 2), **f64)
        self.hb_berth = torch.zeros((n, 2), **f64)
        self.hb_leg = torch.zeros(n, dtype=torch.long, device=device)
        self.hb_d0 = torch.ones(n, **f64)
        self.hb_ref = torch.zeros((n, LEGS), **f64)          # reference lengths (record)
        self.hb_switches = 0
        self.hb_switch_jump_max = 0.0                        # max |p(switch tick) - p(previous tick)| (record)
        self.hb_d_now = torch.zeros(n, **f64)
        # ---- rw_route max / route_starts (2026-12-10, a11_harbour_route.py; nothing below runs with both off)
        self.route_max = switches.get("rw_route", "off") == "max"
        self.route_starts_on = switches.get("route_starts", "off") == "on"
        self.start_override = {}                             # row -> (x, y, yaw, passed, R, clock factor)
        if self.route_max:
            from .._shared import journal_cfg_v2 as plans
            if int(env._jspawn_phase) != 0:
                raise F.A.A11Error("rw_route max on the harbour needs spawn phase 0 (the full mission)")
            if not self.berth_entered_on:
                # r5 (大脑 12-11 evening report via 总管, item 1): the r4/r5 progress terms (berth B/C/D/E, the success
                # top-up, the crash take-back) exist only with the referee entry latch in the observation; rw_route max
                # with obs_berth_entered off would silently be the r3b reward. Refused, never a fallback.
                raise F.A.A11Error("rw_route max on the harbour needs obs_berth_entered on (r5: the berth progress terms "
                                   "B/C/D/E need the entry latch in the observation; no silent r3b fallback)")
            if not self.dock_align_all:
                # r6 (史进 2026-12-11 night, 大脑 condition 1): the new reward trains with the berth-heading numbers 46-47
                # visible the whole episode; the stage-2-only observation is refused, never a fallback
                raise F.A.A11Error("rw_route max on the harbour needs obs_dock_align_all on (r6: numbers 46-47, bow vs "
                                   "berth heading, the whole episode)")
            rec = plans.vessel_record(self.vessel)
            self.route_lateral = float(rec.geometry.lateral_half_extent_m)
            self.route_seal_gap = float(rec.beam_m)
            self.route_runup = float(rec.geometry.approach_runup_m)
            self.hull_np = env._jhull.detach().to("cpu", torch.float64).numpy()       # the oracle's hull (COM frame)
            self.route_reach = 0.95 * ROUTE.inner_radius(self.hull_np)
            self.route_cache = {}                            # layout geometry hash -> built fields (bounded)
            self.rt_built = [None] * n                       # row -> (fields, origin, cell, consts) of its layout
            self.rt_field = torch.full((n, 1, 1), math.inf, **f64)   # the current leg's field, padded (grown on use)
            self.rt_origin = torch.zeros((n, 2), **f64)
            self.rt_cell = torch.ones(n, **f64)
            self.rt_shape = torch.ones((n, 2), dtype=torch.long, device=device)
            self.rt_const = torch.zeros(n, **f64)            # C_k of the current leg
            self.rt_leg = torch.zeros(n, dtype=torch.long, device=device)
            self.rt_start = torch.ones(n, **f64)             # R0 at the formal spawn
            self.rt_last = torch.ones(n, **f64)              # R, held where the field has no value
            self.rt_held_ticks = 0
            self.rt_paid = torch.zeros((n, 4), dtype=torch.bool, device=device)   # gates 1-3, berth entry
            # stop bonus (史进 2026-12-11, a11_harbour_route.stop_step): the longest referee settle time of the
            # episode and the bonus paid so far (own accumulator, not gate_sum)
            self.stop_record = torch.zeros(n, **f64)
            self.stop_sum = torch.zeros(n, **f64)
            self.stop_void = torch.zeros(n, **f64)       # r3 (史进 12-11 afternoon): stop bonus taken back at a crash
            # r3b (总管 12-11 evening, item 4): the stop bonus carried at the discount as docking's claw-backs
            # (owed = owed / gamma_tick + pay), so the crash take-back clears it exactly under the discount
            self.stop_owed = torch.zeros(n, **f64)
            # r3b (总管 12-11 evening, item 3; docking 42r6L heading=hold, heading_k 3): Q heading during the referee
            # hold, state (owed, paid, dwell_prev, hold_prev) of a11_harbour_route.heading_hold_step
            self.q_state = (torch.zeros(n, **f64), torch.zeros(n, **f64), torch.zeros(n, **f64),
                            torch.zeros(n, dtype=torch.bool, device=device))
            self.q_book = {"paid": 0.0, "taken": 0.0, "breaks": 0}
            # r4 (史进 12-11 decision 4 + option 丙): the berth-interior terms B, C, D, E of docking 42r6L, only with the
            # referee entry latch in the observation (obs_berth_entered on); a11_harbour_berth.py
            self.berth = None
            if self.berth_entered_on:
                from . import a11_harbour_berth as HB
                self.berth = HB.HarbourBerth(self)
            self.start_velocity = {}                     # row -> (vx, vy) layout frame of a moving route start
            self.start_motion_rec = {}                   # row -> a11_harbour_route.start_motion record (r3)
            self.current_pred = {}                       # row -> (current on, flow-to world rad) predicted at the draw
            self.route_draws = {}
            self.arrival_direct = {}                     # row -> T_direct + the required hold (2026-12-10)
            self.arrival_v2 = {}                         # row -> the v2 limit line (06 arrival rule)
            self.route_book = {"formal": 0, "route": 0, "intruder_formal": 0, "no_point": 0, "tries": 0,
                               "segments": [0] * len(HR.SEGMENTS)}
            self.route_outcomes = {}
            self.route_share = None
            # obs57 early-stop book (record only, never a reward): per start class (+ "<class>_calm" for calm
            # episodes) success / collision / timeout / other, gate 1 / all three gates / berth entry (the referee's
            # valid passes as paid: rt_paid), slow30 (mean ground speed of the last 30 s < 0.2 m/s). Kept only on an
            # obs57 run (obs_harbour_guide or rw_pillar_warn on): the r6 run stays exactly as it was
            self.book_on = self.harbour_guide_on or self.pillar_warn_on
            self.start_code_book = {}
            self.start_code_logged = 0
            self.row_calm = [False] * n
            self.sp_k = max(1, int(round(SLOW_WINDOW_S / float(self.control_dt))))
            self.sp_buf = torch.zeros((n, self.sp_k if self.book_on else 1), dtype=torch.float32, device=device)
            self.sp_count = torch.zeros(n, dtype=torch.long, device=device)
        elif self.route_starts_on:
            raise F.A.A11Error("route_starts on the harbour needs rw_route max")

    # ------------------------------------------------------------ geometry
    def reset_geometry(self, ids, geometry):
        self.target_id[ids] = -1
        if not self.progress_on:
            return
        env = self.env
        hj = env._hj
        for i in torch.as_tensor(ids).reshape(-1).tolist():
            layout = env._jlayouts[i]
            sx, sy, _ = hj.spawn_pose(layout, env._jspawn_phase)
            spawn = torch.tensor((float(sx), float(sy)), dtype=torch.float64)
            mid = torch.as_tensor(env._jgate_mid[i, :3], dtype=torch.float64)
            nrm = torch.as_tensor(env._jgate_nrm[i, :3], dtype=torch.float64)
            half = torch.as_tensor(env._jgate_half[i, :3], dtype=torch.float64)
            tangent = torch.stack((-nrm[:, 1], nrm[:, 0]), dim=-1)
            berth = torch.tensor([float(v) for v in layout.extras["berth"]["center_xy"]], dtype=torch.float64)
            if int(env._jspawn_phase) == 2:
                ref = torch.tensor((0.0, 0.0, 0.0, float(torch.linalg.vector_norm(berth - spawn))),
                                   dtype=torch.float64)
                leg, d0 = 3, float(torch.linalg.vector_norm(berth - spawn))
            else:
                pts = torch.stack((spawn, mid[0], mid[1], mid[2], berth))
                ref = torch.linalg.vector_norm(pts[1:] - pts[:-1], dim=-1)
                leg = 0
                d0 = float(_segment_distance(spawn.view(1, 2), (mid[0] - half[0] * tangent[0]).view(1, 2),
                                             (mid[0] + half[0] * tangent[0]).view(1, 2))[0])
            total = float(ref.sum())
            if not total > 0.0:
                raise F.A.A11Error("harbour progress: row %d has a zero reference route" % i)
            w = torch.zeros(LEGS + 1, dtype=torch.float64)
            w[:LEGS] = ref / total
            lo = torch.zeros(LEGS + 1, dtype=torch.float64)
            lo[1:] = torch.cumsum(w[:LEGS], dim=0)
            lo[LEGS] = 1.0
            dev = self.device
            self.hb_w[i] = w.to(dev)
            self.hb_lo[i] = lo.to(dev)
            self.hb_ref[i] = ref.to(dev)
            self.hb_a[i] = (mid - half.unsqueeze(-1) * tangent).to(dev)
            self.hb_b[i] = (mid + half.unsqueeze(-1) * tangent).to(dev)
            self.hb_berth[i] = berth.to(dev)
            self.hb_leg[i] = leg
            self.hb_d0[i] = max(d0, 1.0e-9)

    # ------------------------------------------------------------ rw_route max / route_starts (a11_harbour_route)
    def _route_built(self, layout):
        key = layout.geometry_hash
        built = self.route_cache.get(key)
        if built is None:
            built = HR.build_fields(layout, self.route_lateral, self.route_seal_gap, self.route_reach)
            if len(self.route_cache) >= ROUTE_CACHE_MAX:
                self.route_cache.pop(next(iter(self.route_cache)))
            self.route_cache[key] = built
        return built

    def _route_load(self, i, leg):
        """Row i's field of leg ``leg`` (0..3) into the padded device tensor."""
        fields, origin, cell, consts = self.rt_built[i]
        f = fields[leg]
        h, w = f.shape
        H, W = self.rt_field.shape[1], self.rt_field.shape[2]
        if h > H or w > W:                                   # grow the padded storage (rare: a larger layout)
            grown = torch.full((self.n, max(h, H), max(w, W)), math.inf, dtype=torch.float64, device=self.device)
            grown[:, :H, :W] = self.rt_field
            self.rt_field = grown
        self.rt_field[i] = math.inf
        self.rt_field[i, :h, :w] = torch.as_tensor(f, dtype=torch.float64, device=self.device)
        self.rt_shape[i, 0], self.rt_shape[i, 1] = h, w
        self.rt_origin[i] = torch.as_tensor(origin, dtype=torch.float64, device=self.device)
        self.rt_cell[i] = float(cell)
        self.rt_const[i] = float(consts[leg])
        self.rt_leg[i] = int(leg)

    def _route_local(self):
        env = self.env
        return (env.robot.data.root_link_pose_w[:, :2].to(torch.float64)
                - env.scene.env_origins[:, :2].to(torch.float64)).to(self.device)

    def route_raw(self, local):
        """F_leg (bilinear, corners without a value left out, weights renormalised) + C_leg; NaN off the field."""
        grid = (local - self.rt_origin) / self.rt_cell.unsqueeze(-1)
        col_f, row_f = grid.unbind(-1)
        height, width = self.rt_shape[:, 0], self.rt_shape[:, 1]
        outside = (col_f < 0.0) | (row_f < 0.0) | (col_f > (width - 1).double()) | (row_f > (height - 1).double())
        col_f = torch.minimum(col_f.clamp_min(0.0), (width - 1).double())
        row_f = torch.minimum(row_f.clamp_min(0.0), (height - 1).double())
        col0, row0 = torch.floor(col_f).long(), torch.floor(row_f).long()
        col1, row1 = torch.minimum(col0 + 1, width - 1), torch.minimum(row0 + 1, height - 1)
        ct, rt = col_f - col0.double(), row_f - row0.double()
        rows = torch.arange(self.n, device=self.device)
        num = torch.zeros(self.n, dtype=torch.float64, device=self.device)
        den = torch.zeros_like(num)
        for r, c, wgt in ((row0, col0, (1.0 - rt) * (1.0 - ct)), (row0, col1, (1.0 - rt) * ct),
                          (row1, col0, rt * (1.0 - ct)), (row1, col1, rt * ct)):
            v = self.rt_field[rows, r, c]
            good = torch.isfinite(v) & (wgt > 0.0)
            num = num + torch.where(good, torch.where(good, v, torch.zeros_like(v)) * wgt, torch.zeros_like(v))
            den = den + torch.where(good, wgt, torch.zeros_like(wgt))
        sampled = torch.where(den > 1.0e-6, num / den.clamp_min(1.0e-6), torch.full_like(num, math.nan))
        sampled = torch.where(outside, torch.full_like(sampled, math.nan), sampled)
        return sampled + self.rt_const

    def route_now(self):
        """R of this tick: the leg = the referee's valid virtual-gate passes; held at its last value without one."""
        passed = self.env._oracle.gate_passed()[:, :3].sum(-1).to(self.device)
        switch = passed != self.rt_leg
        for i in switch.nonzero().flatten().tolist():
            self._route_load(i, int(passed[i]))
        raw = self.route_raw(self._route_local())
        held = ~torch.isfinite(raw)
        self.rt_held_ticks += int(held.sum())
        value = torch.where(held, self.rt_last, raw)
        self.rt_last = value
        return value

    def route_phi(self, remaining):
        return HR.PROGRESS * (1.0 - remaining / self.rt_start.clamp_min(1.0e-9))

    def _hull_in_berth(self):
        env = self.env
        forward = env._forward_2d().to(torch.float64).to(self.device)
        yaw = torch.atan2(forward[:, 1], forward[:, 0])
        pose = torch.cat((self._route_local(), yaw.unsqueeze(-1)), -1)
        berth = env._oracle.berth.to(device=self.device, dtype=torch.float64)
        return HR.hull_in_berth(torch.as_tensor(self.hull_np, dtype=torch.float64, device=self.device), pose, berth)

    def route_gate_delta(self):
        """+4 the first tick each virtual gate's valid pass is latched; +5 the first tick the berth entry is latched with
        the whole hull in the slip; a gate passed at the start is never paid."""
        passed = self.env._oracle.gate_passed().to(self.device)
        held = torch.cat((passed[:, :3], (passed[:, 3] & self._hull_in_berth()).unsqueeze(-1)), -1)
        first = held & ~self.rt_paid
        self.rt_paid = self.rt_paid | held
        price = torch.tensor((HR.GATE_PRICE,) * 3 + (HR.BERTH_PRICE,), dtype=torch.float64, device=self.device)
        return (first.to(torch.float64) * price).sum(-1)

    def route_gate_pay(self):
        """The family's gate pay (booked in gate_sum and, rw_crash_clawback, as a one-off) + the stop bonus of this tick
        (booked in stop_sum / stop_owed only: stop_void takes it back on a crash, so it is never a clawback one-off)."""
        return super().route_gate_pay() + self.route_stop_pay()

    def route_stop_pay(self):
        """史进 2026-12-11: the stop bonus by progress on the referee's own settle counter (oracle.dwell, the counter of
        the stop-progress observation and the 5 s success hold), a11_harbour_route.stop_step."""
        dwell = self.env._oracle.dwell.to(device=self.device, dtype=torch.float64)
        self.stop_record, self.stop_sum, pay = HR.stop_step(self.stop_record, self.stop_sum, dwell)
        self.stop_owed = self.stop_owed / float(self.gamma_tick) + pay
        return pay

    def route_draw_starts(self, ids, ordinals, spawn):
        """route_starts on: draw each reset row's start into ``spawn`` [k, 3] (in place, layout frame, bow yaw);
        returns the number of virtual gates each row's start is past (the oracle pre-latch)."""
        env = self.env
        mixture = getattr(getattr(env, "_conditions", None), "training_mixture", None)
        book = self.route_book
        if self.route_share is None:
            # the share of ALL episodes is 1 - formal share: the other episodes make up for the intruder ones
            names = [] if mixture is None else [mixture.component(e, o).split(".")[0] for e in range(64)
                                                for o in range(60)]
            clean = sum(name not in HR.INTRUDER_COMPONENTS for name in names)
            self.route_share = (1.0 - HR.FORMAL_SHARE) * (len(names) / clean if clean else 1.0)
            book["share_without_intruders"] = round(self.route_share, 4)
        passed = [0] * len(ids)
        for row, (i, ordinal) in enumerate(zip(ids, ordinals)):
            i = int(i)
            self.start_override.pop(i, None)
            self.start_velocity.pop(i, None)
            self.start_motion_rec.pop(i, None)
            self.current_pred.pop(i, None)
            rng =np.random.default_rng([int(getattr(env.cfg, "seed", 0) or 0), 20261210, i, int(ordinal)])
            if mixture is not None and mixture.component(i, int(ordinal)).split(".")[0] in HR.INTRUDER_COMPONENTS:
                book["intruder_formal"] += 1
                continue
            if float(rng.random()) >= self.route_share:
                book["formal"] += 1
                continue
            layout = env._jlayouts[i]
            seg = int(rng.integers(len(HR.SEGMENTS)))
            book["segments"][seg] += 1
            start = HR.draw_start(rng, layout, self.hull_np, self._route_built(layout), seg, self.route_runup,
                                  float(layout.extras["gate_approach_m"]))
            if start is None:
                book["no_point"] += 1
                book["tries"] += ROUTE.TRIES
                continue
            x, y, yaw, done, remaining, tries = start
            book["route"] += 1
            book["tries"] += tries
            factor = float(rng.uniform(*ROUTE.CLOCK_FACTOR))
            # 史进 2026-12-11 (+ r3, 12-11 afternoon): after the exit gate / in front of the mouth the start moves toward
            # the berth mouth, bow along the velocity +- 10 deg, a clear 2 s path, at rest in a cross / oblique current
            # (a11_harbour_route.start_motion; drawn LAST, after the clock factor: every other draw of the row unchanged)
            if HR.SEGMENTS[seg] in HR.START_SPEED_SEGMENTS:
                on, flow = self._current_flow(i, int(ordinal))
                self.current_pred[i] = (on, flow)
                heading = float(layout.extras["berth"]["heading_rad"])
                cross = bool(on and HR.is_crossflow(flow, heading))
                vx, vy, yaw, rec = HR.start_motion(rng, layout, self.hull_np, seg, x, y, yaw, done, cross)
                rec["current_on"], rec["flow_to_rad"] = bool(on), flow
                self.start_velocity[i] = (vx, vy)
                self.start_motion_rec[i] = rec
            spawn[row, 0], spawn[row, 1], spawn[row, 2] = x, y, yaw
            passed[row] = done
            self.start_override[i] = (x, y, yaw, done, remaining, factor, seg)
        return passed

    def _current_flow(self, i, ordinal):
        """(current on, flow-to world rad or None) of row i's episode ``ordinal``, as the condition layer will set it at
        this reset (hydro_v2_layer.reset_runtime / current_velocity_world: the suite enabled with a speed, the training
        mixture's 'current' gate, the shared compass-8 stratum of (env, episode) + the suite offset, on the reference
        axis = the row's berth heading, as harbor_mission_env passes it to journal_reset since r5 (docking_env does the
        same); the flow stays a world direction). route_check_current compares it with the layer after the reset."""
        cond = getattr(self.env, "_conditions", None)
        c = getattr(getattr(cond, "cfg", None), "current", None)
        if c is None or not bool(getattr(c, "enabled", False)) or (not getattr(c, "speed_table", ())
                                                                  and float(getattr(c, "speed_mps", 0.0)) == 0.0):
            return False, None
        mixture = getattr(cond, "_mixture", None)
        if mixture is not None:
            gates = mixture.gates(np.array([int(i)]), np.array([int(ordinal)]))
            if not bool(np.asarray(gates["current"]).reshape(-1)[0]):
                return False, None
        mode = getattr(c, "direction_mode", None)
        if mode == "fixed":
            return True, float(c.direction_rad)
        if mode != "strata":
            raise F.A.A11Error("harbour route starts: unknown current direction mode %r (need fixed / strata)" % (mode,))
        from .._shared.conditions import strata as S
        idx = S.stratum_indices(S.scenario_ordinals([int(i)], [int(ordinal)], int(cond.num_envs)), int(cond.cfg.seed))
        axis = float(self.env._jlayouts[int(i)].extras["berth"]["heading_rad"])   # r5: the env's reference axis
        world = axis + float(S.relative_angles(idx)[0])
        offset = float(getattr(c, "direction_offset_rad", 0.0) or 0.0)
        return True, world + offset

    def route_check_current(self, ids):
        """After the condition reset: every predicted current of a moving-start row equals the layer's (on / off, flow-to
        direction); a mismatch is an error (the start would be drawn for the wrong water)."""
        cond = getattr(self.env, "_conditions", None)
        for i in [int(v) for v in ids]:
            pred = self.current_pred.get(i)
            if pred is None:
                continue
            on, flow = pred
            gates = getattr(cond, "_gates", None)
            mixed = getattr(cond, "_mixture", None) is not None and gates is not None
            gate = bool(gates["current"][i]) if mixed else True
            if on:
                world = float(cond._current_direction_world()[i])
                if not gate or abs(math.remainder(world - flow, 2.0 * math.pi)) > 1.0e-9:
                    raise F.A.A11Error("harbour route start row %d: predicted current %.6f rad (on), layer %.6f rad gate %s"
                                       % (i, flow, world, gate))
            elif mixed and gate:
                c = cond.cfg.current
                if bool(c.enabled) and (c.speed_table or float(c.speed_mps) != 0.0):
                    raise F.A.A11Error("harbour route start row %d: predicted no current, the layer's gate is on" % i)

    def reset_rows(self, ids, ordinals, frozen_deadlines, base_deadlines, spawn_yaws, geometry=None):
        deadlines = super().reset_rows(ids, ordinals, frozen_deadlines, base_deadlines, spawn_yaws, geometry)
        if self.pillar_warn_on:
            self.pillar_reset([int(i) for i in ids])
        if not self.route_max:
            return deadlines
        env = self.env
        if self.book_on:
            mixture = getattr(getattr(env, "_conditions", None), "training_mixture", None)
            for i, ordinal in zip([int(i) for i in ids], ordinals):
                self.row_calm[i] = (mixture is not None
                                    and mixture.component(i, int(ordinal)).split(".")[0] == "calm")
            index = torch.as_tensor([int(i) for i in ids], dtype=torch.long, device=self.device)
            self.sp_count[index] = 0
            self.sp_buf[index] = 0.0
        out = []
        for i, deadline in zip([int(i) for i in ids], deadlines):
            layout = env._jlayouts[i]
            built = self._route_built(layout)
            self.rt_built[i] = built
            sx, sy, _ = env._hj.spawn_pose(layout, env._jspawn_phase)
            r0 = HR.remaining(built, (float(sx), float(sy)), 0)
            if not (math.isfinite(r0) and r0 > 0.0):
                raise F.A.A11Error("harbour rw_route: row %d has no route length at the formal spawn" % i)
            override = self.start_override.get(i)
            offset, done, remaining = 0.0, 0, r0
            if override is not None:
                _, _, _, done, remaining, factor, _ = override
                frac = min(1.0, max(0.0, 1.0 - remaining / r0))
                offset = round(frac * float(self.direct[i]) * factor / self.control_dt) * self.control_dt
                offset = min(offset, max(0.0, float(deadline) - self.control_dt))
            self.rt_start[i] = r0
            self.rt_last[i] = remaining
            self._route_load(i, done)
            self.clock_offset[i] = offset
            self.phi_prev[i] = self.phi_best[i] = HR.PROGRESS * (1.0 - remaining / r0)
            self.rt_paid[i] = torch.tensor([j < done for j in range(3)] + [False], dtype=torch.bool)
            self.gate_sum[i] = 0.0
            self.stop_record[i] = 0.0
            self.stop_sum[i] = 0.0
            self.stop_void[i] = 0.0
            self.stop_owed[i] = 0.0
            for t in self.q_state:
                t[i] = 0
            if self.berth is not None:
                self.berth.reset([i])
            hold =float(layout.extras["berth"]["hold_s"])
            if abs(hold - HR.STOP_HOLD_S) > HR.STOP_TOL_S:     # the bonus must end exactly at the referee's hold
                raise F.A.A11Error("harbour stop bonus: STOP_HOLD_S %.3f != the layout's berth hold %.3f s"
                                   % (HR.STOP_HOLD_S, hold))
            # 2026-12-10 (总管): the arrival's direct anchor includes the required final hold (paper: standard time
            # + the required dwell), so a direct arrival can score 65; the v2 line of the 06 rule (new task)
            dwell = ROUTE.required_dwell_s(self.task)
            self.arrival_direct[i] = float(self.direct[i]) + dwell
            self.arrival_v2[i] = ROUTE.v2_line_s(self.task, self.lines[i], self.line_components[i], dwell)
            kind = "formal" if override is None else "route_%s" % HR.SEGMENTS[override[6]]
            self.route_draws[i] = (kind, offset, done)
            out.append(float(deadline) - offset)
        return out

    def progress_potential(self, progress):
        if self.route_max:
            return self.route_phi(progress["route_m"])
        return super().progress_potential(progress)

    # ------------------------------------------------------------ spec 18 progress
    def _leg_now(self):
        env = self.env
        phase = env.phase.to(device=self.device, dtype=torch.long)
        exit_progress = env._exit_gate_progress.to(device=self.device, dtype=torch.long)
        return torch.where(phase == 0, exit_progress.clamp(min=0, max=1), (phase + 1).clamp(max=LEGS))

    def _leg_distance(self, pos, leg):
        rows = torch.arange(self.n, device=self.device)
        gate = leg.clamp(max=2)
        to_gate = _segment_distance(pos, self.hb_a[rows, gate], self.hb_b[rows, gate])
        to_berth = torch.linalg.vector_norm(pos - self.hb_berth, dim=-1)
        d = torch.where(leg <= 2, to_gate, to_berth)
        return torch.where(leg >= LEGS, torch.zeros_like(d), d)

    def harbour_p(self):
        env = self.env
        pos = (env.robot.data.root_link_pose_w[:, :2].to(torch.float64)
               - env.scene.env_origins[:, :2].to(torch.float64)).to(self.device)
        leg = self._leg_now()
        d = self._leg_distance(pos, leg)
        switched = leg != self.hb_leg
        self.hb_d0 = torch.where(switched, d.clamp_min(1.0e-9), self.hb_d0)
        self.hb_leg = leg
        self.hb_d_now = d
        q = torch.clamp(1.0 - d / self.hb_d0, min=0.0, max=1.0)
        rows = torch.arange(self.n, device=self.device)
        lo, w = self.hb_lo[rows, leg], self.hb_w[rows, leg]
        share = torch.where(leg == 3, torch.full_like(q, 1.0 - HOLD_FRACTION), torch.ones_like(q))
        p = torch.where(leg >= LEGS, torch.ones_like(q), lo + w * share * q)
        p = torch.clamp(p, min=0.0, max=1.0)
        if bool(switched.any()):
            self.hb_switches += int(switched.sum())
            jump = (p - self.p_now.to(p.dtype)).abs()[switched & (leg < LEGS)]
            if jump.numel():
                self.hb_switch_jump_max = max(self.hb_switch_jump_max, float(jump.max()))
        return p

    # ------------------------------------------------------------ family hooks
    def outcome(self, i):
        result = self.env._oracle.last_completed[i]
        success = bool(result.episode_success)
        if not success:
            return success, None
        tts = float(result.time_to_success)
        if self.route_max:                               # route_starts: the time on the clock (offset 0 when formal)
            offset = float(self.clock_offset[i])
            tts += offset
            # the deadline is T_ext rounded UP to a tick: an arrival on that last tick counts as T_ext
            ext = float(self.extreme[i])
            tts = ext if 0.0 < tts - ext < self.control_dt else tts
        return success, tts

    def settled(self, i, tier, value):
        """rw_route max: the arrival value by time (a11_route.arrival_for: harbour is a new task, the 06 rule with
        T_direct + the 5 s hold) and the rw_route safe-failure value."""
        if not self.route_max:
            return tier, value
        if tier in F.SUCCESS_TIERS:
            tts = self.outcome(i)[1]
            value = ROUTE.arrival_for(self.task, tts, self.arrival_direct[i], float(self.standard[i]),
                                      float(self.extreme[i]), self.arrival_v2[i])
        elif tier == "safe_failure":
            value = ROUTE.SAFE_FAILURE
        return tier, value

    def settled_record(self, i):
        if self.route_max:
            kind, offset, done = self.route_draws.get(i, ("formal", 0.0, 0))
            # r3 (史进 12-11 afternoon, decision 1): a crash (dangerous tier) voids the stop bonus paid so far; taken
            # back on this terminal tick by post_settle (stop_bonus keeps the amount paid, stop_voided the amount taken);
            # r3b (总管 12-11 evening, item 4): the amount taken is the discount-carried stop_owed (the payments
            # grown by 1 / gamma_tick per tick since), so the discounted episode sum of the bonus is exactly 0
            crash = self.last_outcome[i].get("tier") == "dangerous"
            self.stop_void[i] = float(self.stop_owed[i]) if crash else 0.0
            self.last_outcome[i].update(stop_voided=float(self.stop_void[i]),
                                        start_motion=(dict(self.start_motion_rec[i]) if i in self.start_motion_rec
                                                      else None))
            self.last_outcome[i].update(route_start=kind, clock_offset_s=offset, gates_passed_at_start=done,
                                        gates_paid=[bool(v) for v in self.rt_paid[i].tolist()],
                                        gate_sum=float(self.gate_sum[i]), stop_bonus=float(self.stop_sum[i]),
                                        stop_record_s=float(self.stop_record[i]),
                                        start_velocity_mps=list(self.start_velocity.get(i, (0.0, 0.0))),
                                        direct_time_s=float(self.direct[i]),
                                        arrival_direct_s=self.arrival_direct.get(i), v2_line_s=self.arrival_v2.get(i),
                                        arrival_family=ROUTE.arrival_family(self.task))
            if not self.validating:
                self.route_outcomes.setdefault(kind, {})
                tier = self.last_outcome[i]["tier"]
                self.route_outcomes[kind][tier] = self.route_outcomes[kind].get(tier, 0) + 1
                if self.book_on:
                    self.book_episode(i, kind)

    def post_settle(self, adjust, done):
        """r3 (史进 12-11 afternoon, decision 1): the crash tick takes the stop bonus back (settled_record sets stop_void
        = the discount-carried stop_owed for the rows settled dangerous this tick; 0 for every other row). r3b (总管
        12-11 evening, item 3): + Q heading during the referee hold (heading_step). The family payments first
        (rw_astern_success_cap, rw_crash_clawback: identity when off); the clawback books the gates / berth entry only,
        never the stop bonus taken back here."""
        adjust = super().post_settle(adjust, done)
        if not self.route_max:
            return adjust
        rows = done.to(self.device)
        success = torch.zeros_like(rows)
        danger = torch.zeros_like(rows)
        for i in rows.nonzero().flatten().tolist():
            tier = (self.last_outcome[i] or {}).get("tier")
            success[i] = tier in F.SUCCESS_TIERS
            danger[i] = tier == "dangerous"
        if bool(rows.any()):
            adjust = adjust - torch.where(rows, self.stop_void, torch.zeros_like(self.stop_void)).to(adjust.dtype)
        adjust = adjust + self.heading_step(rows, rows & ~success).to(adjust.dtype)
        if self.berth is not None:              # r4: B, C, D, E (docking 42r6L), success top-up, crash void
            adjust = adjust + self.berth.step(rows, success, danger).to(adjust.dtype)
            for i in rows.nonzero().flatten().tolist():
                if self.last_outcome[i] is not None:
                    self.last_outcome[i]["berth_terms"] = self.berth.record(i)
        return adjust

    def referee_hold(self):
        """[n] bool: the referee's berth conjunction this tick (harbor_journal step: hold_started is set on a
        conjunction tick and cleared on every other observed tick, so it is finite exactly while the hold runs; dwell
        alone is 0 on the hold's first tick)."""
        return torch.isfinite(self.env._oracle.hold_started).to(self.device)

    def heading_step(self, done, fail):
        """r3b Q (docking 42r6L heading=hold, K = 3, a11_harbour_route.heading_hold_step): every tick of the referee
        hold + K x (1 - (theta / head_tol)^2) x (the referee's dwell increment) / hold_s, theta = |yaw - berth heading|;
        the running sum (discount-carried) is taken back when the hold breaks and on any non-success end."""
        oracle = self.env._oracle
        hold = self.referee_hold()
        tol = oracle.tol.to(device=self.device, dtype=torch.float64)
        berth = oracle.berth.to(device=self.device, dtype=torch.float64)
        _, yaw = self.forward_and_yaw()
        yaw = yaw.to(device=self.device, dtype=torch.float64)
        theta = torch.atan2(torch.sin(yaw - berth[:, 2]), torch.cos(yaw - berth[:, 2])).abs()
        dwell = oracle.dwell.to(device=self.device, dtype=torch.float64)
        prev = self.q_state[3]
        pay, take, paid_end, self.q_state = HR.heading_hold_step(self.q_state, hold, dwell, theta, tol[:, 1],
                                                                 tol[:, 3], done, fail, float(self.gamma_tick))
        if not self.validating:
            self.q_book["paid"] += float(pay.sum())
            self.q_book["taken"] += float(take.sum())
            self.q_book["breaks"] += int((prev & ~hold & ~done).sum())
        for i in done.nonzero().flatten().tolist():
            if self.last_outcome[i] is not None:
                self.last_outcome[i].update(heading_hold_kept=float(self.q_state[1][i]),
                                            heading_hold_taken=float(take[i]), heading_hold_paid=float(paid_end[i]))
        return pay - take

    def before_inner(self):
        env = self.env
        return {"contact_prev": env._contact_prev.clone(), "f_prev": env._jdock_f_prev.clone()}

    def old_terminal(self, snap):
        env, cfg = self.env, self.env.cfg
        active = env._phase_at_step_start < 3
        if env._jreward_version == 2:
            hold_fraction = torch.clamp(env.hold_timer / float(cfg.required_hold_time_s), min=0.0, max=1.0)
            dock = cfg.reward_dock_conjunction * float(env.required_hold_steps) * (hold_fraction - snap["f_prev"])
            contact = -cfg.reward_contact_entry_penalty * env._jfailure_now.float()
        else:
            _, _, _, conjunction = env._dock_state()
            dock = cfg.reward_dock_conjunction * (active & (env._phase_at_step_start == 2) & conjunction).float()
            contact_now = env._clearance() < 0.0
            entry = active & contact_now & ~snap["contact_prev"]
            contact = (-cfg.reward_contact_entry_penalty * entry.float()
                       - cfg.reward_contact_dwell_penalty * (active & contact_now).float())
        return (dock + contact).to(torch.float64)

    def old_progress(self, snap):
        """Spec 18.5: the bound reward's old progress + milestone bonuses + stage bonus (both versions; the bound
        reward's own formulas and inputs: the step-start stage / gate index / potential of _journal_pre_physics_step,
        the latches mirrored by _journal_get_dones)."""
        env, cfg = self.env, self.env.cfg
        reward_phase = env._phase_at_step_start
        active = reward_phase < 3
        xy = env._journal_com_xy()
        if env._jreward_version == 2:
            potential = env._journal_target_potential(xy, reward_phase, env._exit_progress_at_step_start)
        else:
            potential = env._phase_potential(xy, reward_phase)
        progress = torch.where(active, potential - env._potential_at_step_start, torch.zeros_like(potential))
        edges = ((env._m1 & ~env._m1_at_step_start).float() + (env._m2 & ~env._m2_at_step_start).float()
                 + (env._m3 & ~env._m3_at_step_start).float())
        remaining_fraction = torch.clamp(
            (env.max_episode_length - env.episode_length_buf.float()) / max(float(env.max_episode_length), 1.0),
            min=0.0, max=1.0)
        stage = env._stage_goal_entry_this_step.float() * (cfg.reward_stage_goal_bonus
                                                           + cfg.reward_stage_time_bonus * remaining_fraction)
        out = cfg.reward_progress_scale * progress + cfg.reward_milestone_bonus * edges + stage
        return out.to(device=self.device, dtype=torch.float64)

    def old_obstacle(self, snap):
        env, cfg = self.env, self.env.cfg
        active = env._phase_at_step_start < 3
        clearance = env._clearance()
        proximity = torch.clamp((cfg.safe_clearance_m - clearance) / cfg.safe_clearance_m, min=0.0, max=1.0)
        barrier = cfg.reward_clearance_scale * env.control_step_s * proximity.square()
        rays = env._ray_ranges_m()
        cap = cfg.safe_clearance_m + cfg.half_beam_m
        prox = (-cfg.reward_prox_scale * env.control_step_s
                * torch.log(rays.clamp(cfg.prox_ray_floor_m, cap) / cap).mean(dim=-1)) * active.float()
        return (-barrier - prox).to(torch.float64)

    def _settled(self):
        env = self.env
        _, _, _, conjunction = env._dock_state()
        return (conjunction & (env.phase == 2)).to(self.device)

    def book_episode(self, i, kind):
        """obs57 early-stop book (record only): one settled training episode of row i into its start class (and
        "<class>_calm" when its mixture component is calm); the cumulative book is printed every START_LOG_EVERY."""
        code = int(self.last_outcome[i]["code"])
        end = {F.A.SUCCESS_CODE: "success", 2: "collision", F.A.TIMEOUT_CODE: "timeout"}.get(code, "other")
        paid = [bool(v) for v in self.rt_paid[i].tolist()]
        k = int(min(int(self.sp_count[i]), self.sp_k))
        mean = float(self.sp_buf[i, :k].double().mean()) if k else 0.0
        self.last_outcome[i]["last30_mean_speed_mps"] = mean
        for name in (kind, kind + "_calm") if self.row_calm[i] else (kind,):
            book = self.start_code_book.setdefault(name, {key: 0 for key in BOOK_KEYS})
            book[end] += 1
            book["gate1"] += int(paid[0])
            book["gates3"] += int(all(paid[:3]))
            book["berth"] += int(paid[3])
            book["slow30"] += int(mean < SLOW_MPS)
        self.start_code_logged += 1
        if self.start_code_logged % START_LOG_EVERY == 0:
            print("A11-START-OUTCOMES episodes=%d %s" % (self.start_code_logged,
                                                         json.dumps(self.start_code_book, sort_keys=True)), flush=True)

    def speed_sample(self):
        """obs57 early-stop book: this tick's ground speed into the row's last-30-s window (record only)."""
        v = self.env.robot.data.root_com_vel_w[:, :2].to(torch.float32)
        speed = torch.linalg.vector_norm(v, dim=-1).to(self.device)
        rows = torch.arange(self.n, device=self.device)
        self.sp_buf[rows, self.sp_count % self.sp_k] = speed
        self.sp_count += 1

    def pillar_reset(self, ids):
        """rw_pillar_warn: row i's pillar columns = its layout's field disks (journal_layouts_v2 field_indices: the
        12 pillars; the structural berth-wall disks are left out); static disks sit in columns 0.. of the env's
        obstacle table in layout order (harbor_mission_env reset); D7 / appearing columns never count."""
        env = self.env
        width = int(env.obstacle_centers.shape[1])
        if getattr(self, "pillar_mask", None) is None or self.pillar_mask.shape[1] != width:
            self.pillar_mask = torch.zeros((self.n, width), dtype=torch.bool, device=self.device)
        for i in ids:
            layout = env._jlayouts[i]
            field = [int(j) for j in layout.field_indices]
            if any(j < 0 or j >= int(layout.obstacle_count) or j >= width for j in field):
                raise F.A.A11Error("rw_pillar_warn: row %d field index outside its static disks" % i)
            self.pillar_mask[i] = False
            if field:
                self.pillar_mask[i, torch.as_tensor(field, dtype=torch.long, device=self.device)] = True

    def progress_now(self):
        env = self.env
        if self.route_max and self.book_on:
            self.speed_sample()
        phase = env.phase
        exit_progress = env._exit_gate_progress
        target = env._journal_reward_target(phase, exit_progress)
        distance = torch.norm(target - env._journal_com_xy(), dim=-1).to(torch.float64)
        target_id = (phase.to(torch.long) * 3 + exit_progress.to(torch.long).clamp(min=0, max=2)).to(self.device)
        restart = target_id != self.target_id
        self.target_id = target_id
        if self.route_max:                               # rw_route max: p = 1 - R / R0 (a11_harbour_route)
            route = self.route_now()
            p = torch.clamp(1.0 - route / self.rt_start.clamp_min(1.0e-9), min=0.0, max=1.0)
            return {"p": p, "progressed_m": -distance, "excluded": self.circling_excluded(), "restart": restart,
                    "route_m": route}
        p = self.harbour_p() if self.progress_on else None
        return {"p": p, "progressed_m": -distance, "excluded": self._settled(), "restart": restart}

    def berth_entered_obs(self, entered):
        """r4 obs_berth_entered (史进 2026-12-11 evening, option 丙): the referee's legal berth-entry latch
        (harbor_journal oracle.entered: set by a clean inward crossing of the mouth through the aperture with the bow
        inward, kept until the reset, cleared only while the transit gate is not yet passed), 0 / 1. ``entered`` = that
        latch already on the device (harbor_mission_env copies it with the other referee numbers in one copy)."""
        if entered is None:
            raise F.A.A11Error("obs_berth_entered needs the referee entry latch")
        return entered.to(torch.float32).reshape(-1, 1)

    def circling_excluded(self):
        """rw_route max, r3b (总管 12-11 evening, item 3; docking 42r6L circle_excl_s = 1.0, a11_dock_r1.circling_excluded):
        only the referee's berth hold whose dwell has reached CIRCLE_EXCL_S seconds restarts the circling sum (the
        referee dwell is > 0 only inside its conjunction). Before r3b: the env's own conjunction in stage 2."""
        dwell = self.env._oracle.dwell.to(device=self.device, dtype=torch.float64)
        return self.referee_hold() & (dwell >= HR.CIRCLE_EXCL_S - 1.0e-9)

    def navigating(self):
        return ~self._settled()

    def obstacle_h(self):
        env = self.env
        pose = env.robot.data.root_link_pose_w
        yaw = F.yaw_of(pose[:, 3:7])
        forward = env._forward_2d().to(torch.float64)
        left = torch.stack((-forward[:, 1], forward[:, 0]), dim=-1)
        cosine = torch.cos(env._ray_angles).view(1, -1, 1).to(torch.float64)
        sine = torch.sin(env._ray_angles).view(1, -1, 1).to(torch.float64)
        directions = cosine * forward.unsqueeze(1) + sine * left.unsqueeze(1)
        point = env._jd7_point_slots.view(1, -1).expand_as(env.obstacle_active)
        seen = env.obstacle_active | env._d7_visible
        centers = env.obstacle_centers.to(torch.float64)
        radii = env.obstacle_radii.to(torch.float64)
        hit = F.TM.first_hit_mask(pose[:, :2].to(torch.float64), directions, centers, radii,
                                  float(env.cfg.ray_max_range_m), seen & ~point)
        detected = hit | (env._d7_visible & point)
        if self.pillar_warn_on:                    # obs57: the 12 pillars only (no berth wall, no D7 / appearing)
            detected = detected & self.pillar_mask.to(detected.device)
        velocity = torch.zeros(centers.shape, dtype=torch.float64, device=self.device)
        rows = (env._d7_visible & detected & point).any(dim=-1).nonzero().flatten().tolist()
        velocity = self.d7_velocities(velocity, rows, centers.shape[1])
        return self.obstacle_intensity(pose[:, :2].to(torch.float64), yaw, centers, radii, velocity, detected)

    def summary(self):
        out = super().summary()
        out["stage3"]["harbour_progress"] = (
            {"rule": PROGRESS_RULE, "distance_basis": DISTANCE_BASIS, "distance_field_used": False,
             "hold_fraction": HOLD_FRACTION, "leg_switches": self.hb_switches,
             "max_switch_jump_p": self.hb_switch_jump_max,
             "removed_old": "reward_progress_scale x potential change, milestone bonuses, stage bonus"}
            if self.progress_on and not self.route_max else None)
        if self.route_max:
            out["stage3"]["route"] = {
                "rule": "a11_harbour_route (2026-12-10, 18 item 6 nos. 3, 9, 10, 13)", "progress": HR.PROGRESS,
                "pay": {"progress": "running maximum", "gate": "once", "seal_gap_m": self.route_seal_gap},
                "gate_price": HR.GATE_PRICE, "berth_price": HR.BERTH_PRICE,
                "stop": {"price": HR.STOP_PRICE, "hold_s": HR.STOP_HOLD_S,
                         "rule": "STOP_PRICE x new record of the referee settle time (oracle.dwell) / hold, once per "
                                 "record, capped, no claw-back, outside gate_sum (史进 2026-12-11); r3: a dangerous "
                                 "end takes the whole paid bonus back on its terminal tick (史进 12-11 afternoon); "
                                 "r3b: taken back discount-compensated (owed / gamma_tick + pay, 总管 12-11 evening)"},
                "heading_hold": {"rule": "r3b (总管 12-11 evening; docking 42r6L heading=hold): + K x (1 - (theta / "
                                         "head_tol)^2) x referee dwell increment / hold_s during the referee hold; "
                                         "taken back discount-compensated at a break and any non-success end",
                                 "k": HR.HEADING_HOLD_K, "paid": self.q_book["paid"], "taken": self.q_book["taken"],
                                 "breaks": self.q_book["breaks"]},
                "berth_terms": None if self.berth is None else self.berth.summary(),
                "circling_exclusion": {"rule": "r3b: referee hold with dwell >= circle_excl_s (docking 42r6L)",
                                       "circle_excl_s": HR.CIRCLE_EXCL_S},
                "start_motion": {"rule": "r3 (史进 12-11 afternoon): bow = velocity +- %.0f deg at >= %.1f m/s, %.0f s "
                                         "path clear of every disk and inside the bounds by the hull circumradius (r3b), "
                                         "at rest in cross / oblique current, "
                                         "redraw <= %d" % (math.degrees(HR.START_HEADING_RAD), HR.START_SLOW_MPS,
                                                           HR.START_PATH_S, HR.START_MOTION_TRIES)},
                "arrival": {"family": ROUTE.arrival_family(self.task), "values": list(ROUTE.ARRIVE_NEW),
                            "past_v2": ROUTE.ARRIVE_PAST_V2, "direct_plus_hold_s": ROUTE.required_dwell_s(self.task),
                            "kext_v2_sha256": ROUTE.KEXT_V2_SHA256},
                "safe_failure": ROUTE.SAFE_FAILURE, "starts_on": self.route_starts_on,
                "formal_share": HR.FORMAL_SHARE, "segments": list(HR.SEGMENTS),
                "intruder_components": list(HR.INTRUDER_COMPONENTS), "clock_factor": list(ROUTE.CLOCK_FACTOR),
                "start_speed_mps": {s: ([0.0, HR.START_SPEED_MAX_MPS] if s in HR.START_SPEED_SEGMENTS else 0.0)
                                    for s in HR.SEGMENTS}, "held_ticks": self.rt_held_ticks, "starts": dict(self.route_book),
                "outcomes_by_start": {k: dict(v) for k, v in self.route_outcomes.items()}}
            if self.book_on:
                out["stage3"]["route"]["start_outcome_book"] = {
                    "rule": "obs57 early-stop book: per start class (+ _calm) success / collision / timeout / other, "
                            "gate1, gates3, berth (rt_paid), slow30 (last %.0f s mean ground speed < %.2f m/s)"
                            % (SLOW_WINDOW_S, SLOW_MPS),
                    "book": {k: dict(v) for k, v in self.start_code_book.items()}}
        return out


def _segment_distance(p, a, b):
    """[n] distance from points p [n, 2] to the segments a -> b ([n, 2] each), float64."""
    e = b - a
    den = (e * e).sum(-1).clamp_min(1.0e-30)
    t = (((p - a) * e).sum(-1) / den).clamp(0.0, 1.0)
    return torch.linalg.vector_norm(p - (a + t.unsqueeze(-1) * e), dim=-1)


def build(env):
    return F.build(env, A11Harbour)


__all__ = ["A11Harbour", "HOLD_FRACTION", "DISTANCE_BASIS", "PROGRESS_RULE", "build"]
