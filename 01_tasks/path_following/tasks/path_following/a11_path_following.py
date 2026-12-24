"""A11 stages 1-3 on the path-following journal env (engine: tasks/_shared/a11_family.py; rules and switches:
tasks/_shared/ppo_vnext_a11.py; formulas: tasks/_shared/ppo_vnext_a11_terms.py). Built by
PathFollowingJournalMixin._journal_construct only when an env-side A11 switch is not old (else env._a11 is None).

Spec 3 (line tasks), 5.5, 11 ('path following: the line progress + 5.5; no gate bonus; completion by section 4'):
  * old reward = reference_reward_progress_scale x (distance to the active gate before - after) / s
                 + gate bonus x gate event + terminal success bonus x success event (+ the version-2 failure charge -25).
    tiers5 takes back the success bonus and the failure charge; rw_progress_amp takes back the distance progress AND
    the gate bonus (spec 11: no gate bonus) and pays Phi = 20 p.
  * p (owner answer 2, 2026-11-26, a CONTROLLER-CHOSEN change of spec 16.2): the arc parameter of the point NEAREST to
    the boat on the referee's current required segment (oracle next_gate) or the previous one, over the whole
    polyline start -> gate 1 .. gate 4 (ppo_vnext_a11_terms.line_progress). Continuous at the gate switch; a boat
    cutting INSIDE a corner jumps once per corner by 2 e tan(theta / 2) x 20 / length (RESULT stage-3 wiring part 1,
    section 2; measured again in the part-2 test).
  * rw_offline (spec 5.5): e = the referee's cross-track distance to the current required segment (oracle
    previous_xte, updated at the gate switch), R = the gate radius, h = min(1, (e / R)^2), cap 1.
  * rw_obstacle: the one D7 slot and the appearing slot (point-return proxies: detected = visible); no old term.
  * circling: the progressed route length = the line-progress arc; after the route's end (the last gate) the record is
    the distance to the last gate circle (A04 Q1, a11_family.circling_step 'goal_gap').
  * rw_line (owner 2026-12-07, A11 v17; needs the line rule USVBENCH_PATH_LINE_RULE=line90_2m, line_rule.py): the old
    distance progress and gate bonus out; per NEW metre along the line per_m x (1 - e / 2 m)+, kept whatever the end;
    beyond 2 m off_rate per second, at most off_cap per episode (numbers: env cfg line_params, trainer
    --a11-line-params). An episode that passed every gate with < 90 % of the way on the line settles at 0 (tier name
    safe_failure, last_outcome.line_short); every other end as tiers5.
    A11 v18 (Shi Jin 2026-12-08), training only, default off: outside the band every metre closer to the current
    segment pays back_in and every metre farther costs back_out (>= back_in, so a loop always loses; distances beyond
    back_max metres outside the band do not count, which bounds one trip out at back_out x back_max; no per-episode
    cap, a capped charge would make the way back a profit). start_off = share of ALL training episodes that start
    2-4 m beside leg 1 (first half of it, side and heading random, at rest); never on a dynamic / appearing episode
    (their obstacles are planned from the official start); line_rule counts their 90 % from the first point in the band.
  * obs_line: + [signed offset from the current segment's line / 2 m (clipped to +-5), line direction relative to the
    bow / pi, off-line share of the travelled distance so far] after the clock; position = the policy's own estimate.
  * WAM-V (2026-12-21): the 2 m above is the tracker's tolerance (line_rule.tolerance_m: 8.96 m); line_params are always
    given as the small boat's numbers and converted here, once, with vessel_scale on (line_scale.py), as are the metres of
    the off-line starts. BlueBoat: nothing changes, switch on or off.
  * The observation has no velocity channel (journal_nav7_ray36): the motion divisors are not carried.
"""
from __future__ import annotations

import numpy as np
import torch

from .._shared import a11_family as F
from .._shared import ppo_vnext_a11_terms as TM
from .._shared.scenario_rng import SCENARIO_PROTOCOL_VERSION, stable_stream_seed
from . import line_rule as LR
from . import line_scale as LS

LINE_FIELD = "line_params"                 # = scripts/ppo_vnext_a11.LINE_FIELD
LINE_DEFAULTS = {"per_m": 0.5, "off_rate": 0.2, "off_cap": 6.0, "back_in": 0.0, "back_out": 0.0, "back_max": 20.0,
                 "start_off": 0.0}
START_STREAM = "train.line_start/1"
START_OFFSET_M = (2.0, 4.0)
START_ARC_SHARE = 0.5                      # along the first half of leg 1
START_BOUNDS_MARGIN_M = 2.0
OFFSET_CLIP = 5.0


def check_line_params(given):
    out = dict(LINE_DEFAULTS)
    for k, v in dict(given or {}).items():
        if k not in out:
            raise F.A.A11Error("line_params: unknown %r (known: %s)" % (k, ", ".join(LINE_DEFAULTS)))
        out[k] = float(v)
        if not 0.0 <= out[k] < 1.0e3:
            raise F.A.A11Error("line_params %s=%r is not in [0, 1000)" % (k, v))
    if out["back_out"] < out["back_in"]:
        raise F.A.A11Error("line_params: back_out >= back_in (else swinging off the line pays)")
    if out["start_off"] > 0.5:
        raise F.A.A11Error("line_params start_off=%r is not in [0, 0.5]" % out["start_off"])
    return out


class A11PathFollowing(F.A11Family):
    carrier = "path_following"
    d7_slot_offset = 0

    def __init__(self, env, switches):
        super().__init__(env, switches)
        gates = int(env._journal_oracle.num_gates)
        self.route = torch.zeros((self.n, gates + 1, 2), dtype=torch.float64, device=self.device)
        self.arc_now = torch.zeros(self.n, dtype=torch.float64, device=self.device)
        self.line = env._journal_oracle.line
        if (self.line_on or self.line_obs_on) and self.line is None:
            raise F.A.A11Error("rw_line / obs_line need the line rule (USVBENCH_PATH_LINE_RULE=%s)" % LR.RULE)
        given = getattr(env.cfg, LINE_FIELD, None)
        if given and not self.line_on:
            raise F.A.A11Error("line_params only with rw_line on")
        self.line_params_small = check_line_params(given) if self.line_on else None      # as given (small-boat numbers)
        self.line_params, self.line_scale = self.line_params_small, None                 # in force / conversion record
        self.start_offset_m, self.start_margin_m = START_OFFSET_M, START_BOUNDS_MARGIN_M
        if self.line_on:
            try:
                found = LS.resolve(F.A, self.task, self.vessel, switches.get("vessel_scale", "off"),
                                   self.line_params_small)
            except LS.LineScaleError as exc:
                raise F.A.A11Error(str(exc)) from None
            self.line_params, self.line_scale = found["used"], found["record"]
            if found["scale"] is not None:
                self.start_offset_m = tuple(found["scale"].metres(v) for v in START_OFFSET_M)
                self.start_margin_m = found["scale"].metres(START_BOUNDS_MARGIN_M)
        self.line_charged = torch.zeros(self.n, dtype=torch.float64, device=self.device)
        self.line_counts = {"line_short": 0, "timeouts_before_gate1": 0, "offline_starts": 0,
                            "offline_starts_ended": 0, "offline_start_successes": 0, "offline_start_no_room": 0}
        self.offline_start = [False] * self.n
        if self.line_on and (self.line_params["back_in"] > 0.0 or self.line_params["back_out"] > 0.0):
            self.line.back_max = self.line_params["back_max"]

    def reset_geometry(self, ids, geometry):
        route = torch.as_tensor(geometry["route"], dtype=torch.float64, device=self.device)
        self.route[ids] = route
        self.route_total[ids] = torch.linalg.vector_norm(route[:, 1:] - route[:, :-1], dim=-1).sum(-1)
        self.arc_now[ids] = 0.0
        self.line_charged[ids] = 0.0

    def training_starts(self, ids, episodes, routes, starts, headings, bounds):
        """rw_line start_off: moves ``starts`` / ``headings`` of the chosen rows in place; [bool] per id (None = off).
        Pure function of (seed, env, episode)."""
        share = self.line_params["start_off"] if self.line_on else 0.0
        if share <= 0.0 or self.validating:
            for i in ids:
                self.offline_start[int(i)] = False
            return None
        mixture = getattr(getattr(self.env, "_conditions", None), "training_mixture", None)
        free = 1.0
        if mixture is not None:
            weights = mixture.weights()
            free = 1.0 - float(weights["dynamic"] + weights["appearing"])
        chance = min(1.0, share / free)
        out = []
        for row, (i, episode) in enumerate(zip(ids, episodes)):
            i, episode = int(i), int(episode)
            component = "calm" if mixture is None else mixture.component(i, episode)
            u = np.random.default_rng(stable_stream_seed(SCENARIO_PROTOCOL_VERSION, int(self.env.cfg.seed), i, episode,
                                                         START_STREAM)).random(5)
            chosen = component not in ("dynamic", "appearing") and u[0] < chance
            if chosen:
                a, b = np.asarray(routes[row][0], float), np.asarray(routes[row][1], float)
                leg = float(np.linalg.norm(b - a))
                t = (b - a) / leg
                side = 1.0 if u[1] < 0.5 else -1.0
                offset = self.start_offset_m[0] + (self.start_offset_m[1] - self.start_offset_m[0]) * u[2]
                on = a + t * (START_ARC_SHARE * leg * u[3])
                x0, x1, y0, y1 = bounds[row]
                m = self.start_margin_m
                for s in (side, -side):
                    p = on + s * offset * np.array([-t[1], t[0]])
                    if x0 + m <= p[0] <= x1 - m and y0 + m <= p[1] <= y1 - m:
                        starts[row] = [float(p[0]), float(p[1])]
                        headings[row] = float(2.0 * np.pi * u[4] - np.pi)
                        break
                else:
                    chosen = False
                    self.line_counts["offline_start_no_room"] += 1
            self.offline_start[i] = chosen
            self.line_counts["offline_starts"] += int(chosen)
            out.append(chosen)
        return out

    def outcome(self, i):
        result = self.env.journal_episode_results[i]
        success = bool(result.episode_success)
        return success, (float(result.time_to_success) if success else None)

    def before_inner(self):
        return {"prev_distance": self.env._journal_prev_distance.clone()}

    def old_terminal(self, snap):
        env = self.env
        success = env.cfg.reference_reward_terminal_success * env._journal_success_event.float()
        return success.to(torch.float64) + F.failure_charge(env)

    def old_progress(self, snap):
        env = self.env
        progress = (snap["prev_distance"] - env._journal_pre_distance) / env._journal_length_scale
        term = (env.cfg.reference_reward_progress_scale * progress
                + env._journal_gate_event.float() * env.cfg.reference_reward_gate_bonus)
        return term.to(torch.float64)

    def line_reward(self, snap):
        p = self.line_params
        pay = p["per_m"] * self.line.tick_paid.to(self.device)
        charge = torch.minimum(p["off_rate"] * self.line.tick_off.to(self.device),
                               torch.clamp(p["off_cap"] - self.line_charged, min=0.0))
        self.line_charged = self.line_charged + charge
        pay = pay + p["back_in"] * self.line.tick_back.to(self.device)
        charge = charge + p["back_out"] * self.line.tick_away.to(self.device)
        return pay, charge, self.old_progress(snap)

    def line_obs(self, line):
        position, forward = (v.to(device=self.device, dtype=torch.float64) for v in line)
        a, b = self.line.ends(self.current_segment())
        signed, angle = LR.signed_offset_and_direction(position, forward, a, b)
        return torch.stack((torch.clamp(signed / self.line.tol, -OFFSET_CLIP, OFFSET_CLIP), angle / torch.pi,
                            self.line.off_share()), dim=-1)

    def settled(self, i, tier, value):
        if self.line is not None and tier != "dangerous" and bool(self.env._journal_oracle.line_short[i]):
            return "safe_failure", 0.0
        return tier, value

    def settled_record(self, i):
        if self.line is None:
            return
        oracle, out = self.env._journal_oracle, self.last_outcome[i]
        short = bool(oracle.line_short[i]) and out["tier"] != "dangerous"
        out["line_short"] = short
        out["line_rule"] = self.line.record(i)
        if not self.validating:
            self.line_counts["line_short"] += int(short)
            if self.offline_start[i]:
                self.line_counts["offline_starts_ended"] += 1
                self.line_counts["offline_start_successes"] += int(bool(out["success"]))
            self.line_counts["timeouts_before_gate1"] += int(
                out["code"] == F.A.TIMEOUT_CODE and not short and int(oracle.next_gate[i]) == 1)

    def summary(self):
        out = super().summary()
        if self.line is not None:
            out["line_rule"] = {"rule": LR.RULE, "tolerance_m": self.line.tol, "required_share": LR.SHARE,
                                "reward": self.line_params, **self.line_counts}
            if self.line_scale is not None:                  # WAM-V conversion: both sets of numbers
                out["line_rule"]["conversion"] = dict(self.line_scale, start_offset_m=list(self.start_offset_m),
                                                      start_bounds_margin_m=self.start_margin_m)
        return out

    def current_segment(self):
        oracle = self.env._journal_oracle
        return oracle.next_gate.clamp(min=1, max=oracle.num_gates).to(self.device)

    def progress_now(self):
        env = self.env
        com = (env.robot.data.root_link_pose_w[:, :2] - env.scene.env_origins[:, :2]).to(torch.float64)
        p, arc, _, _ = TM.line_progress(com, self.route, self.current_segment())
        self.arc_now = arc
        return {"p": p, "progressed_m": arc, "excluded": torch.zeros(self.n, dtype=torch.bool, device=self.device),
                "goal_gap_m": self.goal_gap(com)}

    def goal_gap(self, com):
        """A04 Q1: distance from the COM to the LAST gate circle (the goal; radius = the referee's gate radius)."""
        radius = self.env._journal_oracle.gate_radius.to(device=self.device, dtype=torch.float64)
        distance = torch.linalg.vector_norm(com - self.route[:, -1], dim=-1)
        return torch.clamp(distance - radius, min=0.0)

    def offline_h(self):
        oracle = self.env._journal_oracle
        e = oracle.previous_xte.to(self.device)
        return torch.clamp((e / oracle.gate_radius.to(self.device)).square(), max=1.0)   # = TM.offline_h per row R

    def obstacle_h(self):
        env = self.env
        pose = env.robot.data.root_link_pose_w
        yaw = F.yaw_of(pose[:, 3:7])
        com = (pose[:, :2] - env.scene.env_origins[:, :2]).to(torch.float64)
        centers, radii, detected = env._d7_centers_local, env._d7_radii, env._d7_visible.clone()
        if getattr(env, "_appearing_bridge", None) is not None:
            centers = torch.cat((centers, env._appearing_centers_local), 1)
            radii = torch.cat((radii, env._appearing_radii), 1)
            detected = torch.cat((detected, env._appearing_visible), 1)
        velocity = torch.zeros(centers.shape, dtype=torch.float64, device=self.device)
        rows = env._d7_visible.any(dim=-1).nonzero().flatten().tolist()
        velocity = self.d7_velocities(velocity, rows, env._d7_visible.shape[1])
        return self.obstacle_intensity(com, yaw, centers, radii, velocity, detected)


def build(env):
    return F.build(env, A11PathFollowing)
