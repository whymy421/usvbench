"""A11 stages 1-3 on the station-keeping journal env (engine: tasks/_shared/a11_family.py; rules and switches:
tasks/_shared/ppo_vnext_a11.py; formulas: tasks/_shared/ppo_vnext_a11_terms.py). Built by
StationKeepingEnv._journal_post_init only when an env-side A11 switch is not old (else env._a11 is None).

Spec 11 / 总待办 1.2 + 1.9 (owner 11-26: station keeping must change):
  * hold rule (the referee's rule 1.2, tracked here per control tick on the TRUE COM, whatever the referee version):
    the first entry time a (distance to the station centre <= the circle radius) is locked once; a .. a+20 s the boat
    may leave; from a+20 the boat must stay inside, leaving = failure; a+80 inside = success, time to success a+80.
    Under rw_terminal tiers5 this rule SETTLES the episode (settle_codes, called by the env between the twin step and
    its latch): success -> code 1 (SUCCESS), leaving in the window -> code 3 (TIMEOUT, a failure that is not
    dangerous; my choice, the contract has no 'left the circle' code), the twin row is ended and latched with that
    result (StationKeepingTwin.a11_end). Otherwise the episode runs as before (no SUCCESS code in this family).
  * old reward = -distance / reference_reward_distance_scale + 1 per step inside (+ the version-2 failure charge -25).
    tiers5 takes back the in-circle +1 (the old success reward; spec 1.9 'delete the +1 per step inside') and the
    failure charge; rw_progress_amp takes back -distance / scale (the old progress shaping) and pays Phi = 20 p with
    p = clip(1 - (d - R) / (d0 - R), 0, 1) before the first entry and p = 1 from the first entry on (spec 3).
  * time cost (spec 5.1): h = 1 before the first entry, 0 in the hold; circling (spec 5.4): the hold rows are
    excluded (never charged, never 'circling').
  * rw_sk_window (spec 11): a+20 .. a+80, every control tick 2 x min(1, (d / R)^2) x dt / 60 (cap 2).
  * obs_sk_timer (spec 8): (t - a_est) / 80 after the first entry, -1 before, appended after the clock. a_est is the
    policy's own first-entry time: the first observation tick whose ESTIMATED position (est.position, the pose PID /
    MPPI read through read_journal_inputs) is inside the circle (总管 12-12: no true-COM bit in the observation). The
    referee's a (true COM, above) still settles and pays; spawn-known entries (in-circle starts) set both the same.
  * obs_speed_norm / obs_yawrate_norm: the three kinematic numbers with U_top / measured r_max as divisors.
  * rw_obstacle: the one D7 slot and the appearing slot (point-return / ray-visible objects: detected = visible);
    D7 velocities from the intruder module, the appearing cylinder is static. No old obstacle term in this reward.
"""
from __future__ import annotations

import math

import numpy as np
import torch

from .._shared import a11_family as F
from .._shared import ppo_vnext_a11 as A
from .._shared import ppo_vnext_a11_terms as TM

from ..hazard_nav import a11_route as ROUTE

SK_GRACE_S = TM.SK_GRACE_S            # 20 s
SK_HOLD_END_S = TM.SK_HOLD_END_S      # 80 s
TOL = 1.0e-9                          # the twin's tick tolerance (journal_station.StationKeepingTwin._vnext_step)
# 总管 12-11: already-holding starts (clock offset S = 20 + U[20, 50] s) in an episode WITH current or wind spawn with the
# bow facing the INCOMING flow (来流) +- 30 deg. Incoming direction = where the water / air comes FROM = the flow-to
# direction (the direction it moves toward; hydro_v2_layer: current_velocity_world = speed x (cos, sin)(flow-to), wind
# psi_from = flow-to + pi) + pi; so the bow points INTO the current / wind. Calm and every other disturbance: the
# random bow of draw_starts, unchanged. Only the spawn heading changes (no reward, observation or ledger term).
FLOW_FACING_HALF_RAD = math.radians(30.0)
FLOW_FACING_STREAM = 20261211          # the jitter's own stream: every earlier draw of the row is unchanged


class A11StationKeeping(F.A11Family):
    carrier = "station_keeping"
    d7_slot_offset = 0

    def __init__(self, env, switches):
        super().__init__(env, switches)
        n, device = self.n, self.device
        f64 = dict(dtype=torch.float64, device=device)
        self.first_entry = torch.full((n,), math.nan, **f64)
        self.obs_first_entry = torch.full((n,), math.nan, **f64)   # a_est: obs_sk_timer only (module docstring)
        self.start_gap = torch.ones(n, **f64)                # d0 - R at the spawn
        self.window_h = torch.zeros(n, **f64)                # this tick's window intensity (0 outside the window)
        self.settled_success = [False] * n
        self.settled_tts = [None] * n
        self.ended_success = 0
        self.ended_window_exit = 0
        self.distance_now = torch.zeros(n, **f64)

        self.route_max = switches.get("rw_route") == "max"
        # WAM-V conversion 12-21 (kext_table wamv): the 50-point line on the WAM-V copy of the tight table
        self.arrive_table = A.load_arrive_table() if self.kext == "wamv" else None
        self.route_starts_on = switches.get("route_starts") == "on"
        self.route_draws = {}
        self.flow_facing = {}                                # the last reset's rows turned to the incoming flow
        self.hold_paid = torch.zeros(n, **f64)
        self.hold_tick = torch.zeros(n, **f64)

    def draw_starts(self, ids, ordinals, starts, headings, stations, radii):
        # 史进 12-10, item 27: formal / just entered / already holding = 1/2, 1/4, 1/4.
        for row, (i, ordinal) in enumerate(zip(ids, ordinals)):
            rng = np.random.default_rng([int(self.env.cfg.seed), 20261210, i, ordinal])
            if self.validating or rng.random() < 0.5:
                self.route_draws[i] = ("formal", 0.0, 0)
                continue
            offset = 0.0 if rng.random() < 0.5 else SK_GRACE_S + rng.uniform(20.0, 50.0)
            r = 0.5 * radii[row] * math.sqrt(rng.random())
            angle = rng.uniform(-math.pi, math.pi)
            x, y = stations[row]
            starts[row] = [x + r * math.cos(angle), y + r * math.sin(angle)]
            headings[row] = rng.uniform(-math.pi, math.pi)
            self.route_draws[i] = ("in_circle", offset, 0)

    def face_flow(self, ids, ordinals, headings, flows):
        """总管 12-11 (constants above): rows drawn 'already holding' (in_circle with a clock offset > 0) whose episode
        has current or wind (flows[row] = (component, flow-to rad) from HydroV2ConditionLayer.preview_flow) get the bow
        incoming direction (flow-to + pi) + U(-30, 30) deg, wrapped to (-pi, pi], from their own keyed stream
        (seed, FLOW_FACING_STREAM, env, ordinal), reproducible per seed. Other rows keep their heading. Returns
        {env: (component, incoming rad, heading rad)} of the rows it turned."""
        turned = {}
        for row, (i, ordinal) in enumerate(zip(ids, ordinals)):
            kind, offset, _ = self.route_draws.get(i, ("formal", 0.0, 0))
            component, flow_to = flows[row]
            if kind != "in_circle" or not offset > 0.0 or component is None:
                continue
            rng = np.random.default_rng([int(self.env.cfg.seed), FLOW_FACING_STREAM, i, ordinal])
            incoming = flow_to + math.pi
            h = incoming + rng.uniform(-FLOW_FACING_HALF_RAD, FLOW_FACING_HALF_RAD)
            headings[row] = math.atan2(math.sin(h), math.cos(h))
            turned[i] = (component, incoming, headings[row])
        return turned

    def reset_rows(self, ids, ordinals, frozen_deadlines, base_deadlines, spawn_yaws, geometry=None):
        deadlines = super().reset_rows(ids, ordinals, frozen_deadlines, base_deadlines, spawn_yaws, geometry)
        if self.route_starts_on:
            for row, i in enumerate(ids):
                kind, offset, _ = self.route_draws[i]
                self.clock_offset[i] = offset
                if kind == "in_circle":
                    self.first_entry[i] = -offset
                    self.obs_first_entry[i] = -offset
                    self.phi_best[i] = self.phi_prev[i] = 10.0
                    deadlines[row] -= offset
                    self.deadline[i] = deadlines[row]
                    # The twin accepts timestamps only up to its cap. End on the first control tick at/after it.
                    deadlines[row] = math.ceil((deadlines[row] - TOL) / self.control_dt) * self.control_dt
        return deadlines

    # ------------------------------------------------------------ geometry
    def reset_geometry(self, ids, geometry):
        start = torch.as_tensor(geometry["start"], dtype=torch.float64, device=self.device).reshape(-1, 2)
        station = torch.as_tensor(geometry["station"], dtype=torch.float64, device=self.device).reshape(-1, 2)
        radius = torch.as_tensor(geometry["radius"], dtype=torch.float64, device=self.device).reshape(-1)
        d0 = torch.linalg.vector_norm(start - station, dim=-1)
        inside = d0 <= radius
        self.first_entry[ids] = torch.where(inside, torch.zeros_like(d0), torch.full_like(d0, math.nan))
        self.obs_first_entry[ids] = self.first_entry[ids]       # a spawn inside the circle is known to the policy
        self.start_gap[ids] = (d0 - radius).clamp_min(0.0)
        self.route_total[ids] = (d0 - radius).clamp_min(1.0e-9)
        self.hold_paid[ids] = 0.0
        self.hold_tick[ids] = 0.0
        self.window_h[ids] = 0.0
        self.distance_now[ids] = d0
        for i in ids.tolist():
            self.settled_success[i] = False
            self.settled_tts[i] = None

    # ------------------------------------------------------------ the rule-1.2 tracker (every control tick)
    def _distance(self):
        env = self.env
        com = (env.robot.data.root_link_pose_w[:, :2] - env.scene.env_origins[:, :2]).to(torch.float64)
        return torch.linalg.vector_norm(com - env._jstation.to(torch.float64), dim=-1)

    def settle_codes(self, codes, time_s):
        """Called by the env right after the twin step (control tick of this step, t = time_s): updates the first
        entry, the window intensity and, under tiers5, ends the rows the hold rule settles (module docstring)."""
        env = self.env
        t = torch.as_tensor(time_s, dtype=torch.float64, device=self.device).reshape(-1)
        r = self._distance()
        self.distance_now = r
        radius = env._jradius.to(torch.float64)
        inside = torch.isfinite(r) & (r <= radius)
        newa = torch.isnan(self.first_entry) & inside
        self.first_entry = torch.where(newa, t, self.first_entry)
        entered = torch.isfinite(self.first_entry)
        since = torch.where(entered, t - self.first_entry, torch.full_like(t, -math.inf))
        in_window = entered & (since >= SK_GRACE_S - TOL)
        charging = in_window & (since < SK_HOLD_END_S - TOL)
        ratio = torch.clamp((r / radius).square(), max=1.0)
        self.window_h = torch.where(charging, ratio, torch.zeros_like(ratio))
        if not self.tiers5:
            return codes
        live = (torch.as_tensor(codes).to(self.device) == 0)
        failed = live & in_window & ~inside
        won = live & entered & (since >= SK_HOLD_END_S - TOL) & inside & ~failed
        if self.route_max:
            # 史进 12-10: only leaving the hold window claws back the accrued hold.
            self.hold_tick = torch.where(charging & inside, 0.25 * self.control_dt, torch.zeros_like(t))
            self.hold_tick = torch.where(failed, -self.hold_paid, self.hold_tick)
        end = failed | won
        if not bool(end.any()):
            return codes
        out = torch.where(won, torch.ones_like(codes), torch.where(failed, torch.full_like(codes, 3), codes))
        env._jtwin.a11_end(end, out.to(env._jtwin.reason.device), won.to(env._jtwin.reason.device),
                           t.to(env._jtwin.reason.device))
        for i in end.nonzero().flatten().tolist():
            self.settled_success[i] = bool(won[i])
            self.settled_tts[i] = float(t[i] + self.clock_offset[i]) if bool(won[i]) else None
        self.ended_success += int(won.sum())
        self.ended_window_exit += int(failed.sum())
        return out

    def entered(self):
        return torch.isfinite(self.first_entry)

    # ------------------------------------------------------------ outcome
    def outcome(self, i):
        twin = self.env._jtwin
        if self.tiers5:
            return self.settled_success[i], self.settled_tts[i]
        if getattr(twin, "referee", "v1") == "vnext":
            success = bool(twin.c_vn["success"][i])
            return success, (float(twin.c_vn["decided"][i]) if success else None)
        success = bool(twin.c_success[i])
        return success, (float(twin.c_tts[i]) if success else None)

    # ------------------------------------------------------------ old terms (the bound reward's formulas)
    def _reward_distance(self):
        env = self.env
        com = env.robot.data.root_link_pose_w[:, :2] - env.scene.env_origins[:, :2]
        distance = torch.norm(env._jstation.to(com.dtype) - com, dim=-1)
        return com, distance

    def old_terminal(self, snap):
        env = self.env
        _, distance = self._reward_distance()
        inside = (distance <= env._jradius.to(distance.dtype)).float()
        return inside.to(torch.float64) + F.failure_charge(env)

    def old_progress(self, snap):
        _, distance = self._reward_distance()
        return (-distance / float(self.env.cfg.reference_reward_distance_scale)).to(torch.float64)

    # ------------------------------------------------------------ new terms
    def progress_potential(self, progress):
        if self.route_max:
            return 10.0 * progress["p"]
        return super().progress_potential(progress)

    def route_gate_delta(self):
        pay = self.hold_tick
        self.hold_paid += pay
        self.hold_tick = torch.zeros_like(pay)
        return pay

    def settled(self, i, tier, value):
        if self.route_max:
            if tier in F.SUCCESS_TIERS:
                dwell = ROUTE.required_dwell_s(self.task)
                tts = self.outcome(i)[1]
                if self.arrive_table is not None:      # a success is at most 1e-9 s past T_ext (judge): count it as on it
                    tts = min(tts, float(self.extreme[i]))
                value = ROUTE.arrival_for(self.task, tts, float(self.direct[i]) + dwell,
                                          float(self.standard[i]), float(self.extreme[i]), self.v2_line(i))
            elif tier == "safe_failure":
                value = ROUTE.SAFE_FAILURE
        return tier, value

    def v2_line(self, i):
        line = ROUTE.v2_line_s(self.task, self.lines[i], self.line_components[i], ROUTE.required_dwell_s(self.task),
                               table=self.arrive_table)
        return line if self.arrive_table is None else ROUTE.capped_v2_line_s(line, float(self.lines[i]["extreme_time_s"]))

    def settled_record(self, i):
        if self.route_max:
            kind, offset, _ = self.route_draws.get(i, ("formal", 0.0, 0))
            direct = float(self.direct[i])
            self.last_outcome[i].update(route_start=kind, clock_offset_s=offset, hold_paid=float(self.hold_paid[i]),
                                        arrival_family=ROUTE.arrival_family(self.task), direct_time_s=direct,
                                        arrival_direct_s=direct + ROUTE.required_dwell_s(self.task),
                                        v2_line_s=self.v2_line(i))

    def progress_now(self):
        r = self.distance_now
        radius = self.env._jradius.to(torch.float64)
        gap = self.start_gap.clamp_min(1.0e-9)
        approach = torch.clamp(1.0 - (r - radius) / gap, min=0.0, max=1.0)
        entered = self.entered()
        p = torch.where(entered | (self.start_gap <= 0.0), torch.ones_like(approach), approach)
        return {"p": p, "progressed_m": p * self.route_total, "excluded": entered}

    def navigating(self):
        return ~self.entered()

    def sk_window_charge(self):
        return TM.CAPS["sk_window"] * self.window_h * self.control_dt / TM.SK_WINDOW_S

    def observe_estimate(self, est_position):
        """Called by the env's observation with est.position [n, 2] (env-local, the observation's own estimate) before
        extra_obs: latches a_est, the first observation tick whose ESTIMATED position is inside the circle (总管 12-12).
        The true COM is never read here."""
        t = self.env.episode_length_buf.to(torch.float64).to(self.device) * self.control_dt
        pos = torch.as_tensor(est_position).to(device=self.device, dtype=torch.float64).reshape(-1, 2)
        d = torch.linalg.vector_norm(pos - self.env._jstation.to(self.device, torch.float64), dim=-1)
        inside = torch.isfinite(d) & (d <= self.env._jradius.to(self.device, torch.float64))
        self.obs_first_entry = torch.where(torch.isnan(self.obs_first_entry) & inside, t, self.obs_first_entry)

    def sk_timer_obs(self):
        t = self.env.episode_length_buf.to(torch.float64).to(self.device) * self.control_dt
        return TM.sk_timer_feature(t, self.obs_first_entry)

    def obstacle_h(self):
        env = self.env
        pose = env.robot.data.root_link_pose_w
        yaw = F.yaw_of(pose[:, 3:7])
        centers = env._d7_centers_w.to(torch.float64)
        radii = env._d7_radii.to(torch.float64)
        detected = env._d7_visible.clone()
        if getattr(env, "_appearing_bridge", None) is not None:
            centers = torch.cat((centers, env._appearing_centers_w.to(torch.float64)), 1)
            radii = torch.cat((radii, env._appearing_radii.to(torch.float64)), 1)
            detected = torch.cat((detected, env._appearing_visible), 1)
        velocity = torch.zeros(centers.shape, dtype=torch.float64, device=self.device)
        rows = env._d7_visible.any(dim=-1).nonzero().flatten().tolist()
        velocity = self.d7_velocities(velocity, rows, env._d7_visible.shape[1])
        return self.obstacle_intensity(pose[:, :2].to(torch.float64), yaw, centers, radii, velocity, detected)

    def summary(self):
        out = super().summary()
        out["station_keeping"] = {"rule": "first entry a locked once; a..a+20 free; a+20..a+80 inside or failure "
                                          "(tiers5: code 3); a+80 inside = success (tiers5: code 1)",
                                  "ended_success": self.ended_success, "ended_window_exit": self.ended_window_exit}
        return out


def build(env):
    return F.build(env, A11StationKeeping)
