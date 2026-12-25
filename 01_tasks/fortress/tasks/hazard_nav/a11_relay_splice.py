"""The three fortress relay policies driving ONE whole-course episode (2026-12-22; brain's plan 大脑回复_堡垒三段接力_20261222.md).

Used by scripts/a11_relay_splice.py only; no env, trainer or evaluator file imports it. The env, its referee, its one clock and its
limits stay the whole course's: nothing here writes to the env.

  leg      0 gate, 1 lane, 2 centre (a11_relay.SEGMENTS): the policy in charge of a row. One way, never back.
  handover = the end of the training segment: every hull vertex inside the pillar-centre circle of the leg's gate minus one hull
             length, as a11_relay.Relay.mark. Looked at on every control tick; the next policy takes over at the next
             decision tick (at most hold - 1 ticks later), so that its first decision is the first decision of a training episode.
             handover_by  true (default, as in training) = the hull at its true place; estimate = at env.journal_estimate.position,
             the boat's own estimate its observation is built from (perception.* suites: noise, bias, latency, dropout). The yaw
             is the true one in both: no suite degrades it and the observation uses it as it is. Without a perception suite the
             estimate IS the true place, bit for bit. Only the moment of the handover depends on the switch; the log's places,
             the referee and the "back outside" count stay true.
  input    = the env's own 44 numbers of the whole course, with the leg's own numbers put in where its training had others:
             gate / lane  cos, sin (lead point 4 m ahead), the way left, both clocks (0 at the takeover, the leg's own lines at the
                          training's k table) - by a11_relay's own functions, on every control tick as in training: from the
                          ESTIMATED position; the true one enters once, at the takeover, as the first middle of the search window
                          along the line (3 m behind .. 6 m ahead; a training reset does the same);
             centre       nothing (the goal, distance / start distance, the whole course's clock, as its own exam);
             every leg    surge, sway and yaw rate divided as in its training when the env divides otherwise.
             The normaliser belongs to the policy's checkpoint and is swapped with it (scripts/a11_relay_splice.py).
  single   = one policy all the way: features() returns the env's own tensor, untouched; only the log is kept.

Per episode: both handovers (time, place, speed, bow and course off the gate axis), the leg that crashed or ran out of time, the zone at
each limit (today's 3.9 and the training's 5.4), whether the hull left a gate again after the lock, a crash within 3 s of a takeover."""
from __future__ import annotations

import math

import numpy as np
import torch

from .._shared import ppo_vnext_a11 as A
from .._shared import ppo_vnext_a11_terms as TM
from . import a11_relay as RELAY
from . import a11_route as ROUTE

VERSION = "fortress-splice-v1"
LEGS = RELAY.SEGMENTS
EARLY_CRASH_S = RELAY.EARLY_CRASH_S
HANDOVER_BY = ("true", "estimate")


class Track(RELAY.Relay):
    """a11_relay.Relay's line, place and lead point of one leg (place_row and look are its own code), without the env hooks."""

    def __init__(self, seg, n, device):
        self.seg, self.name, self.kind, self.short = seg, LEGS[seg], "axis", True
        z = lambda: torch.zeros(n, dtype=torch.float64, device=device)  # noqa: E731
        self.rows = [None] * n
        self.points = torch.zeros((n, 2, 2), dtype=torch.float64, device=device)
        self.place, self.end, self.way, self.line_radius = z(), z() + 1.0, z() + 1.0, z() + 1.0


class Splice:
    """legs: the observation switch obs_speed_norm of the gate, lane and centre policy, or None = single."""

    def __init__(self, base, legs, hold, handover_by="true"):
        if legs is not None and len(legs) != 3:
            raise ValueError("splice: %d legs, not 3" % len(legs))
        if handover_by not in HANDOVER_BY or (legs is None and handover_by != "true"):
            raise ValueError("splice: handover_by %r (single: true only)" % (handover_by,))
        self.by_estimate, self.handover_by = handover_by == "estimate", handover_by
        a11 = getattr(base, "_a11", None)
        if a11 is None or a11.task != "fortress" or not a11.clock:
            raise ValueError("splice: needs the fortress env with obs_clock on")
        if a11.relay is not None or a11.route_on or a11.frames != 1:
            raise ValueError("splice: the env must be the whole-course evaluation env (no relay, no training reward)")
        self.env, self.a11, self.hold = base, a11, int(hold)
        n, device = int(base.num_envs), base.device
        self.n, self.device = n, device
        self.norms = None if legs is None else tuple(legs)
        self.divs = None if legs is None else [TM.speed_divisor(name, a11.top_speed) for name in legs]
        self.env_norm = a11.switches["obs_speed_norm"]
        if a11.switches["obs_yawrate_norm"] != "fixed":
            raise ValueError("splice: every relay policy was trained with obs_yawrate_norm fixed")
        self.tracks = [Track(k, n, device) for k in (0, 1)]
        self.hull_np = base._journal_vertices.detach().to("cpu", torch.float64).numpy()
        self.leg = torch.zeros(n, dtype=torch.long, device=device)           # the policy in charge
        self.t0 = torch.zeros((n, 2), dtype=torch.float64, device=device)    # control ticks at the takeover (gate, lane)
        self.std = torch.ones((n, 2), dtype=torch.float64, device=device)    # the leg's own lines (gate, lane)
        self.ext = torch.ones((n, 2), dtype=torch.float64, device=device)
        self.lines = torch.zeros((n, 2), dtype=torch.float64, device=device)      # handover circles
        self.rings = torch.zeros((n, 2), dtype=torch.float64, device=device)      # pillar-centre circles
        self.rows = [None] * n
        self.ticks = 0

    # ---------------------------------------------------------------- an episode begins
    def begin(self, i):
        from .journal_hazard_nav import quarter_turn_xy
        a11, scenario = self.a11, self.env._journal_scenarios[i]
        ordinal = int(self.env._journal_episode_ordinal[i])
        scene = RELAY.Scene(scenario, a11.route_polyline(scenario), self.hull_np, a11.hull_length, quarter_turn_xy)
        lines = a11.lines[i]
        components = A.components_for(None, i, ordinal, resolved=getattr(self.env.cfg, "journal_conditions", None))
        for k, track in enumerate(self.tracks):
            share = (scene.arcs[k + 1] - scene.arcs[k]) / scene.length
            self.std[i, k], self.ext[i, k] = float(lines["standard_time_s"]) * share, float(lines["extreme_time_s"]) * share
            self.lines[i, k], self.rings[i, k] = scene.lines[k], scene.rings[k]
        self.leg[i] = 0
        self.rows[i] = {"ordinal": ordinal, "scene": scene, "zone": 0, "leg": 0, "handovers": [], "back_ticks": [0, 0],
                        "standard_s": float(lines["standard_time_s"]), "limit_train_s": float(lines["extreme_time_s"]),
                        "limit_now_s": float(ROUTE.v2_line_s("fortress", lines, components)), "zone_at": {"3p9": None, "5p4": None},
                        "start": [round(float(v), 4) for v in (*scenario.start_xy, scenario.start_yaw)], "last": None}
        if self.norms is not None:
            self.take(i, 0, np.asarray(scenario.start_xy, dtype=np.float64), "formal")

    def take(self, i, k, xy, zone):
        """Row i's leg k (gate / lane) starts at the place xy: line, place on it and clock, as a reset of its training."""
        self.tracks[k].place_row(i, self.rows[i]["scene"], zone, xy)
        self.t0[i, k] = float(self.env.episode_length_buf[i])

    # ---------------------------------------------------------------- every control tick
    def look(self):
        """New episodes, the handover lines, the takeovers. Call once per control tick, before the policy."""
        env = self.env
        now = [int(v) for v in env._journal_episode_ordinal]
        for i in range(self.n):
            if self.rows[i] is None or self.rows[i]["ordinal"] != now[i]:
                self.begin(i)
        pose = env._journal_pose(env.robot.data, env.scene.env_origins).to(torch.float64)
        v = torch.as_tensor(self.hull_np, dtype=torch.float64, device=pose.device)
        c, s = torch.cos(pose[:, 2:3]), torch.sin(pose[:, 2:3])                # = a11_relay.Relay.mark
        x, y = pose[:, 0:1] + c * v[:, 0] - s * v[:, 1], pose[:, 1:2] + s * v[:, 0] + c * v[:, 1]
        r = torch.hypot(x, y)
        inside = (r.unsqueeze(-1) < self.lines.to(pose.device).unsqueeze(1)).all(1)                # [n, 2]
        outside = (r.unsqueeze(-1) > self.rings.to(pose.device).unsqueeze(1)).all(1)
        truly = guess = None
        if self.by_estimate:                                                   # the same hull and yaw at the estimated place
            guess = env.journal_estimate.position.to(torch.float64)
            x, y = guess[:, 0:1] + c * v[:, 0] - s * v[:, 1], guess[:, 1:2] + s * v[:, 0] + c * v[:, 1]
            truly, inside = inside.tolist(), (torch.hypot(x, y).unsqueeze(-1) < self.lines.to(pose.device).unsqueeze(1)).all(1)
            guess = guess.tolist()
        velocity = env.robot.data.root_com_vel_w[:, :2].to(torch.float64)
        ticks = env.episode_length_buf
        table = torch.cat((pose[:, :3], velocity, ticks.to(torch.float64).unsqueeze(-1), inside.double(), outside.double()), -1).tolist()
        decide = self.ticks % self.hold == 0
        dt = self.a11.control_dt
        for i, (px, py, yaw, vx, vy, tick, in0, in1, out0, out1) in enumerate(table):
            row, t = self.rows[i], tick * dt
            row["last"] = [px, py, yaw, math.hypot(vx, vy), t]
            for name, limit in (("3p9", row["limit_now_s"]), ("5p4", row["limit_train_s"])):
                if row["zone_at"][name] is None and t > limit + 1.0e-9:        # where the boat was when that limit passed
                    row["zone_at"][name] = LEGS[row["zone"]]
            if row["zone"] < 2 and (in0, in1)[row["zone"]]:                    # locked: only ever the next gate
                k = row["zone"]
                n = row["scene"].axes[k][1]
                axis = math.atan2(n[1], n[0])
                speed = math.hypot(vx, vy)
                row["handovers"].append({
                    "handover": "%s->%s" % (LEGS[k], LEGS[k + 1]), "time_s": round(t, 4), "tick": int(tick),
                    "x": round(px, 4), "y": round(py, 4), "speed_mps": round(speed, 4),
                    "bow_off_axis_deg": round(math.degrees(RELAY.wrap(yaw - axis)), 2),
                    "course_off_axis_deg": round(math.degrees(RELAY.wrap(math.atan2(vy, vx) - axis)), 2), "taken_tick": None})
                if self.by_estimate:
                    row["handovers"][-1].update(est_x=round(guess[i][0], 4), est_y=round(guess[i][1], 4), truly_inside=truly[i][k])
                row["zone"] = k + 1
            for k, out in enumerate((out0, out1)):                             # wholly outside a gate it was locked past
                if row["zone"] > k and out:
                    row["back_ticks"][k] += 1
            if decide and row["leg"] != row["zone"]:
                row["leg"] = row["zone"]
                row["handovers"][-1]["taken_tick"] = int(tick)
                if self.norms is not None:
                    self.leg[i] = row["zone"]
                    if row["zone"] == 1:
                        self.take(i, 1, np.array((px, py)), "handover")
        self.ticks += 1

    # ---------------------------------------------------------------- the policies' inputs
    def features(self, obs):
        """The three policies' own 44 numbers for every row (a row's numbers are meant for its own leg only). single: [obs]."""
        if self.norms is None:
            return [obs]
        env, a11, out = self.env, self.a11, []
        est = env.journal_estimate
        position, forward = est.position.to(torch.float32), env._forward_2d()
        for k in range(3):
            x = obs if k == 2 and self.norms[k] == self.env_norm else obs.clone()
            if self.norms[k] != self.env_norm:
                x[:, 3:6] = torch.hstack(TM.body_motion_features(est.velocity.to(torch.float32), self.divs[k], a11.yaw_div)).to(x)
            if k < 2:                                                          # = HazardNavEnv._journal_get_observations
                lead, way = self.tracks[k].look(est.position)
                to_goal = lead.to(position) - position
                direction = to_goal / torch.norm(to_goal, dim=-1, keepdim=True).clamp_min(1.0e-6)
                x[:, 0:1] = torch.sum(forward * direction, dim=-1, keepdim=True)
                x[:, 1:2] = forward[:, 0:1] * direction[:, 1:2] - forward[:, 1:2] * direction[:, 0:1]
                x[:, 2] = way.to(position)
                t = (env.episode_length_buf.to(torch.float64) - self.t0[:, k]) * a11.control_dt
                x[:, 42:44] = A.clock_features(torch, t, self.std[:, k], self.ext[:, k]).to(torch.float32).to(x)
            out.append(x)
        return out

    def choose(self, actions):
        """Every row's action from its own leg's policy."""
        out = actions[0]
        for k in (1, 2):
            out = torch.where((self.leg == k).to(out.device).unsqueeze(-1), actions[k], out)
        return out

    # ---------------------------------------------------------------- an episode ended
    def finish(self, i, result):
        """The log line of row i's finished episode (call before the next look()). result = the certificate's own record."""
        row, last = self.rows[i], self.rows[i]["last"]
        arrived = bool(result.get("success"))
        reason = str(result.get("termination_reason"))
        t = result.get("tts_s") if arrived else None
        end_s = float(t) if t is not None else last[4] + self.a11.control_dt
        within = {"5p4": arrived and end_s <= row["limit_train_s"] + 0.02, "3p9": arrived and end_s <= row["limit_now_s"] + 1.0e-6}
        referee = (result.get("referee_vnext") or {}).get("success_vnext")
        out = {"env": i, "ep": result.get("ep"), "arrived": arrived, "success_5p4": within["5p4"], "success_3p9": within["3p9"],
               "termination_reason": reason, "outcome": result.get("outcome"), "end_s": round(end_s, 4),
               "standard_s": round(row["standard_s"], 4), "limit_3p9_s": round(row["limit_now_s"], 4),
               "limit_5p4_s": round(row["limit_train_s"], 4), "start": row["start"], "handovers": row["handovers"],
               "end_zone": LEGS[row["zone"]], "end_leg": "single" if self.norms is None else LEGS[row["leg"]],
               "last_x_y_yaw_speed": [round(v, 4) for v in last[:4]], "back_outside_ticks": row["back_ticks"],
               "referee_success": referee, "referee_agrees": referee is None or bool(referee) == within["5p4"],
               "scenario_hashes": result.get("scenario_hashes"), "handover_by": self.handover_by}
        for name, limit in (("5p4", row["limit_train_s"]), ("3p9", row["limit_now_s"])):
            if within[name]:
                how, zone = "success", None
            elif end_s > limit + 1.0e-6 or reason == "timeout":              # that limit came first
                how, zone = "timeout", row["zone_at"][name] or LEGS[row["zone"]]
            else:
                how, zone = "crash" if reason == "collision" else reason, LEGS[row["zone"]]
            out["how_" + name], out["failed_in_" + name] = how, zone
        taken = [h["taken_tick"] for h in row["handovers"] if h["taken_tick"] is not None]
        since = None if not taken else end_s - taken[-1] * self.a11.control_dt
        out["crash_within_3s_of_takeover"] = bool(reason == "collision" and since is not None and since <= EARLY_CRASH_S + 1.0e-9)
        return out


def summary(rows):
    """The counts over the finished episodes; 3.9 is the published number, 5.4 only for ourselves."""
    out = {"version": VERSION, "episodes": len(rows), "published": None,
           "referee_disagrees": [r["env"] for r in rows if not r["referee_agrees"]],
           "handover_by": sorted({r["handover_by"] for r in rows})}
    for name in ("3p9", "5p4"):
        fails = {leg: {} for leg in LEGS}
        for r in rows:
            if not r["success_" + name]:
                cell = fails[r["failed_in_" + name]]
                cell[r["how_" + name]] = cell.get(r["how_" + name], 0) + 1
        out[name] = {"success": sum(r["success_" + name] for r in rows), "failed_in": fails}
    out["published"] = "%d / %d (3.9)" % (out["3p9"]["success"], len(rows))
    legs = {}
    for k in (0, 1):
        got = [r["handovers"][k] for r in rows if len(r["handovers"]) > k]
        q = lambda key: None if not got else [sorted(abs(h[key]) for h in got)[int(p * (len(got) - 1))] for p in (0.1, 0.5, 0.9)]  # noqa: E731
        legs["%s->%s" % (LEGS[k], LEGS[k + 1])] = {
            "reached": len(got), "speed_mps_10_50_90": q("speed_mps"), "bow_off_axis_deg_10_50_90": q("bow_off_axis_deg"),
            "crash_within_3s": sum(r["crash_within_3s_of_takeover"] and len(r["handovers"]) == k + 1 for r in rows),
            "back_outside_after_lock": sum(r["back_outside_ticks"][k] > 0 for r in rows)}
    out["handovers"] = legs
    return out
