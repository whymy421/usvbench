"""A11 stages 1-3 on the five journal families that are not hazard_nav (path_following, path_hazard,
station_keeping, docking, harbour mission): the shared engine (todo A11; spec
reward_audit_20261112/SPEC_ppo_reward_v_next_20261125.md sections 3-8, 11, 15, 16; owner answers 2026-11-26 to the
stage-3 questions, 总待办 1.9). hazard_nav keeps its own module (tasks/hazard_nav/a11_hazard_nav.py, commit 8ef0083);
this engine follows the same rules with the family-specific parts in one small subclass per family
(tasks/<family>/a11_<family>.py).

Built by each family env ONLY when an env-side switch is not old (ppo_vnext_a11.ENV_SWITCHES, env cfg attributes read
with getattr); otherwise env._a11 is None and no line of this module runs (old behaviour bit for bit). The family env
calls, in its journal code:
  build(env) at the end of its journal init (AFTER its reward version binding: the A11 wrapper wraps whatever reward
      is bound, like hazard_nav);
  reset_rows(...) in its journal reset BEFORE the contract twin reset: the referee lines of the new episode and, under
      tiers5, the twin deadline = the applied extreme time (first control tick at or after T_ext; never later than
      the frozen deadline under referee v1);
  observation(obs) at the end of its journal observation: + clock (2) / station-keeping timer (1), and the motion
      divisors where the family observation carries surge / sway / yaw rate (or speed);
  station keeping only: settle_codes(codes) in its journal dones, between the twin step and the latch (tiers5: the
      rule-1.2 hold settles the episode, spec 11).

Reward (the bound reward, then):
  tiers5: - the family's OLD terminal terms (its success bonus / hold pay and its collision or failure charge, recomputed
          exactly as the bound reward computed them) + the spec-4 tier on the step the episode ends (once).
  each stage-3 switch: - its old term (family formula, recomputed) + its new term; spec 5 charge = cap x h x dt / T_ext.
Astern run and circling (总待办 1.7, stage 2; answer 10: the circling progress is the ROUTE progress, here the
progressed route length p x D0 of the family's progress measure): as in a11_hazard_nav. Excluded rows (the
station-keeping hold after the first entry, the docking dwell in the berth; spec 5.4) restart the circling sum and
never count as circling (owner answer 12 "as the assistant proposed"; my rule, same accumulator for term and tier).
A04 Q1 (owner 2026-11-26 '改', = failmode.py rules a04-3): on the families whose progress route ends at the goal
circle (path following: the last gate; path hazard: the last gate of the detour route) progress_now also gives
'goal_gap_m'; once the route's end is reached the circling record is the distance to that circle (circling_step).
Spec 17 rw_astern_event vnext (A11 v6): the tick's astern sample of the tier rule (astern_step) feeds
ppo_vnext_a11_terms.AsternEvent (1 s hysteresis, 15 + 0.3 per 1 % of T_direct, cap 30); every family, no exemption
(the tier rule and the spec-5.3 term have none); the settled episode's record is last_outcome[i]['astern_event'].
Spec 19 rw_obstacle hint1 (A11 v8, 2026-11-27): the family's obstacle_h hook builds its disks / detection exactly as
for vnext and calls obstacle_intensity, which (hint1) returns h = terms.hint_intensity(d, L) with d = the hull clearance
to the nearest DETECTED disk; ppo_vnext_a11_terms.ObstacleHint charges 0.75 x each rise of the encounter's peak h (new
encounter once d > 1 L, cap 2); the old obstacle term (if the family has one) is taken out as for vnext; record
last_outcome[i]['obstacle_hint'].
Spec 21 rw_obstacle hint2 (A11 v9, 2026-11-27, controller): the same hook and payment; obstacle_intensity returns
terms.hint2_intensity = max(hint1's h, max over the detected disks of the own-speed time intensity) with tau_j = d_j /
the closing speed of the hull's closest point to disk j from the OWN COM ground velocity (root_com_vel_w) and yaw rate
(disks treated as fixed: the velocities the hook built are not read; tau0 = t_stop); record + 'variant',
'tau_led_charged'.

Pure torch; no simulator import.
"""
from __future__ import annotations

import math

import torch

from . import journal_cfg_v2
from . import ppo_vnext_a11 as A
from . import ppo_vnext_a11_terms as TM

TERM_NAMES = ("progress", "time", "obstacle", "astern", "circle", "offline", "sk_window", "dock_entry", "astern_event",
              "old_removed")
FD_STEP_S = 1.0e-3                       # central difference of a D7 object's position(t) without a velocity(t)
FAILURE_CHARGED_CODES = (2, 4, 5, 6, 7, 8)   # = journal_failure_charge.CHARGED_CODES (checked by a test)
ROUTE_END_TOL_M = 1.0e-6                     # A04 Q1: progressed length within this of D0 = the route end is reached


def yaw_of(quat):
    w, x, y, z = quat.to(torch.float64).unbind(-1)
    return torch.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


class A11Family:
    """Shared state and reward wrapper; a family subclass sets ``carrier`` and implements the hooks below."""

    carrier = None
    d7_slot_offset = 0                   # storage column of D7 slot s = s - d7_slot_offset (family storage layout)

    # ------------------------------------------------------------ family hooks (overridden)
    def frozen_deadline(self, i):
        raise NotImplementedError

    def reset_geometry(self, ids, geometry):
        """Per reset row: the route of the progress measure (route_total_m [n] = its full length D0)."""

    def outcome(self, i):
        """(success, time_to_success_s) of row i's episode that ended THIS step (read before the reset)."""
        raise NotImplementedError

    def before_inner(self):
        """Snapshot of the env state the bound reward updates (read by the old-term recomputations)."""
        return {}

    def old_terminal(self, snap):
        """float64 [n]: the old terminal terms AS THEY APPEAR in the bound reward (subtracted under tiers5)."""
        raise NotImplementedError

    def progress_now(self):
        """dict(p [n] in [0, 1] or None, progressed_m [n], excluded [n] bool, restart [n] bool or None)."""
        raise NotImplementedError

    def old_progress(self, snap):
        return self._zeros()

    def navigating(self):
        return torch.ones(self.n, dtype=torch.bool, device=self.device)

    def old_time(self, snap):
        return self._zeros()

    def obstacle_h(self):
        return self._zeros()

    def old_obstacle(self, snap):
        return self._zeros()

    def old_reverse(self, snap):
        return self._zeros()

    def offline_h(self):
        raise A.A11Error("rw_offline has no %s carrier" % self.carrier)

    def sk_window_charge(self):
        raise A.A11Error("rw_sk_window has no %s carrier" % self.carrier)

    def lag_charge(self, progress):
        """float64 [n]: this tick's behind-schedule charge (path hazard rw_task11; lag_on)."""
        raise A.A11Error("rw_task11 has no %s carrier" % self.carrier)

    def progress_potential(self, progress):
        """Phi of this tick (spec 3: 20 p); docking rw_dock_r1 returns its F instead."""
        return TM.potential(progress["p"])

    def potential_fresh(self, phi_prev):
        """phi_prev as the potential term will use it this tick (docking rw_dock_r1: a new episode's first tick)."""
        return phi_prev

    def post_settle(self, adjust, done):
        """Family payments after this tick's settlement (docking rw_dock_r1); identity elsewhere."""
        return adjust

    def dock_entry_charge(self):
        raise A.A11Error("rw_dock_entry has no %s carrier" % self.carrier)

    def sk_timer_obs(self):
        raise A.A11Error("obs_sk_timer has no %s carrier" % self.carrier)

    def line_obs(self, line):
        raise A.A11Error("obs_line has no %s carrier" % self.carrier)

    def line_reward(self, snap):
        """(pay, charge, old reward taken out) of this tick, float64 [n] each (rw_line)."""
        raise A.A11Error("rw_line has no %s carrier" % self.carrier)

    def settled(self, i, tier, value):
        """Family change of row i's settled (tier, value) (path following line rule); identity elsewhere."""
        return tier, value

    def settled_record(self, i):
        """Family additions to last_outcome[i] (path following line rule); none elsewhere."""

    def dock_motion_obs(self, velocity):
        raise A.A11Error("obs_dock_motion has no %s carrier" % self.carrier)

    def danger_value(self, i):
        """The size of row i's dangerous tier (B2: docking may size it by the curriculum start kind)."""
        return self.dangerous

    # ------------------------------------------------------------ construction
    def __init__(self, env, switches):
        cfg = env.cfg
        task = getattr(cfg, "journal_task", None)
        problems = A.family_problems(self.carrier, task, switches)
        problems.extend(A.dock_danger_problems(switches, switches.get(A.DANGEROUS_FIELD, A.DANGEROUS_DEFAULT),
                                               A.read_dock_danger_values(cfg)))
        if switches["rw_progress_clawback"] != "off" and switches["rw_progress_amp"] != "vnext":
            problems.append("rw_progress_clawback on needs rw_progress_amp vnext (it acts on Phi = 20 p)")
        problems.extend(A.vessel_problems(switches, cfg.vehicle))     # WAM-V conversion 12-21 (wamv table: WAM-V only)
        if problems:
            raise A.A11Error("; ".join(problems))
        self.env = env
        self.switches = dict(switches)
        self.task, self.vessel = task, cfg.vehicle
        self.n, self.device = int(env.num_envs), env.device
        n, device = self.n, self.device
        self.tiers5 = switches["rw_terminal"] == "tiers5"
        self.clock = switches["obs_clock"] == "on"
        self.dangerous = float(switches[A.DANGEROUS_FIELD])
        # kext_table (task 11, 史进 12-15; = dock reward v2b 70c559a): bing = ONE table (丙) for every A11 line of the
        # run, the clock observation included (clock_obs reads self.extreme); the evaluation runs the same switch, so the
        # exam observes the same clock. v1 = referee.load_table(), the rule before
        self.kext_table = switches.get("kext_table", "v1")
        self.table = A.load_train_table(self.kext_table)
        self.uncapped = A.referee.selected_referee(cfg) == "vnext"
        self.control_dt = float(journal_cfg_v2.CONTROL_DT_S)
        # the referee lines exist for every family not in LINES_UNAVAILABLE (empty since
        # RESULT_path_hazard_uncap_a11_20261126); on such a family only the switches that need no line would be
        # accepted (ppo_vnext_a11.family_problems)
        self.has_lines = self.carrier not in A.LINES_UNAVAILABLE
        f64 = dict(dtype=torch.float64, device=device)
        self.standard = torch.ones(n, **f64)
        self.extreme = torch.ones(n, **f64)
        self.deadline = torch.ones(n, **f64)
        self.lines = [None] * n
        self.line_components = [None] * n
        self.astern_run = torch.zeros(n, **f64)
        self.astern_longest = torch.zeros(n, **f64)
        self.astern_limit = A.astern_limit_s(self.vessel)
        self.top_speed = A.top_speed_mps(self.vessel)
        self.astern_speed = A.ASTERN_SPEED_FRACTION * self.top_speed
        self.hull_length = A.hull_length_m(self.vessel)
        self.circle_fresh = torch.ones(n, dtype=torch.bool, device=device)
        self.circle_best = torch.zeros(n, **f64)
        self.circle_acc = torch.zeros(n, **f64)
        self.circle_prev_yaw = torch.zeros(n, **f64)
        self.circle_max_turns = torch.zeros(n, **f64)
        self.circled = torch.zeros(n, dtype=torch.bool, device=device)
        self.circle_h_now = torch.zeros(n, **f64)
        # A04 Q1 (2026-11-26, failmode rules a04-3): the goal-circle distance record and the route-end latch of the
        # families whose progress route ENDS at the goal circle (progress_now gives 'goal_gap_m')
        self.circle_goal_best = torch.zeros(n, **f64)
        self.circle_past_end = torch.zeros(n, dtype=torch.bool, device=device)
        self.circling_episodes = 0
        self.history_cap = 0
        self.history = [[] for _ in range(n)]
        self.terminal_now = torch.zeros(n, **f64)
        self.last_outcome = [None] * n
        self.counts = {name: 0 for name in A.TIER_NAMES}
        self.episodes_started = 0
        # A11 v13 (T-20): a validation arena run (docking dock_promote_by validation) keeps its episodes out of every
        # training count / history (as hazard_nav's T-17 validation); False everywhere else
        self.validating = False
        self.validation_started = 0
        # T-20 GPT review round 3 (D20261202-02 supplement 3, the judge's astern check): one compact row per settled
        # TRAINING episode while the long-astern event and tiers5 are on (record only; never a reward or a count):
        # [start kind, tier, net astern-event charge, return, discounted return, control ticks]; validation and cut
        # episodes never get a row (episode_ledger_rows / episode_ledger)
        self.episode_ledger = []
        self.ledger_pending = []
        self.ledger_non_finite = 0
        self.ep_return = torch.zeros(n, **f64)
        self.ep_return_disc = torch.zeros(n, **f64)
        self.ep_ticks = torch.zeros(n, **f64)
        self.inner = None
        self.reward_calls = 0
        self.astern_rows_abnormal = 0
        # ---- stage 3
        self.progress_on = switches["rw_progress_amp"] == "vnext"
        self.clawback = switches["rw_progress_clawback"] in ("on", "safe_half")
        # D20261202-05 (42q7): safe_half = on + a safe failure keeps half its progress potential (docking only)
        self.claw_half = switches["rw_progress_clawback"] == "safe_half"
        if self.claw_half and self.carrier != "docking":
            raise A.A11Error("rw_progress_clawback safe_half is docking only (D20261202-05); got %s" % self.carrier)
        self.claw_phi_end = torch.zeros(n, dtype=torch.float64, device=device)
        self.claw_half_paid = 0.0
        self.claw_half_episodes = 0
        self.time_on = switches["rw_time_cost"] == "vnext"
        self.obstacle_on = switches["rw_obstacle"] != "old"                  # vnext (spec 5.2) or hint1 / hint2
        self.hint_on = switches["rw_obstacle"] in ("hint1", "hint2")          # spec 19 / 21: ObstacleHint payment
        self.hint2_on = switches["rw_obstacle"] == "hint2"                    # spec 21: + the own-speed time zone
        self.astern_on = switches["rw_astern"] == "vnext"
        self.circle_on = switches["rw_circle"] == "on"
        # D20261202-05 suppl. 2: the record margin of the circling rule (docking dock_circle_rule; 0.5 L elsewhere)
        self.circle_record_L = A.CIRCLE_PROGRESS_L_DOCK[switches.get("dock_circle_rule", "old")]
        self.offline_on = switches["rw_offline"] == "on"
        self.sk_window_on = switches["rw_sk_window"] == "on"
        self.dock_entry_on = switches["rw_dock_entry"] == "on"
        self.sk_timer = switches["obs_sk_timer"] == "on"
        self.dock_motion = switches.get("obs_dock_motion", "off") == "on"     # B2 (docking only, family_problems)
        self.line_on = switches.get("rw_line", "off") == "on"                # path following line reward (A11 v17)
        self.line_obs_on = switches.get("obs_line", "off") == "on"
        self.astern_event_on = switches["rw_astern_event"] == "vnext"         # spec 17 (A11 v6)
        self.pillar_warn_on = switches.get("rw_pillar_warn", "off") == "on"   # task 11 (= harbour obs57 warning)
        self.terms_on = (self.progress_on or self.clawback or self.time_on or self.obstacle_on or self.astern_on
                         or self.circle_on or self.offline_on or self.sk_window_on or self.dock_entry_on
                         or self.astern_event_on or self.line_on)
        # task 11 hooks a family turns on in its own __init__ (path hazard rw_task11; all False / the spec-5 cap here):
        # progress_plain = Phi' - Phi (no discount, no claw-back, no running max); route_gates = the family's
        # route_gate_pay without rw_route max; lag_on = the family's lag_charge(progress) each tick; circle_cap = the
        # rw_circle cap of the spec-5 formula cap x h x dt / T_ext
        self.progress_plain = False
        self.route_gates = False
        self.lag_on = False
        self.circle_cap = TM.CAPS["circle"]
        # rw_pillar_warn: the warning charged so far this episode (raw; capped at TM.WARN_CAP)
        self.warn_charged = torch.zeros(n, dtype=torch.float64, device=device)
        self.warn_book = {"charged": 0.0, "capped_rows": 0}
        constants = TM.vessel_constants(self.vessel)
        self.constants = {k: v for k, v in constants.items() if k != "vertices_com"}
        self.vertices = torch.tensor(constants["vertices_com"], **f64)
        self.stop_time = float(constants["stop_time_s"])
        self.length_scale = float(constants["length_scale"])
        # WAM-V conversion 12-21 (vessel_scale on; off = the small-boat constants; BlueBoat on = identity)
        self.vscale, self.vscale_run_ratio = None, 1.0
        self.warn_band_m, self.warn_rate = TM.WARN_EDGE_BAND_M, TM.WARN_RATE_PER_S
        if switches.get("vessel_scale", "off") == "on":
            VS, ref = A.vessel_scale, A.REFERENCE_VEHICLE
            self.vscale = VS.Scale(self.vessel, constants, TM.vessel_constants(ref))
            if not self.vscale.ref:
                # (T_std - dwell) of this vessel / of the BlueBoat on the same route scaled by s (route: any length
                # without a dwell; 130.7 m otherwise)
                dwell = A.referee.DWELL_S.get(A.referee.task_key(task), 0.0)
                k_std, route_m = A.referee.k_standard(task, self.table), 130.7
                t_std = k_std * route_m / A.referee.U_TOP_MPS[A.referee.vessel_key(self.vessel)] + dwell
                t_ref = k_std * (route_m / self.vscale.s) / A.referee.U_TOP_MPS[A.referee.vessel_key(ref)] + dwell
                self.vscale_run_ratio = VS.run_time_ratio(t_std, t_ref, dwell)
            self.warn_band_m = self.vscale.metres(TM.WARN_EDGE_BAND_M)
            self.warn_rate = self.vscale.rate_per_s(TM.WARN_RATE_PER_S, self.vscale_run_ratio)
        self.speed_div = TM.speed_divisor(switches["obs_speed_norm"], self.top_speed)
        self.yaw_div = TM.yaw_rate_divisor(switches["obs_yawrate_norm"], self.yaw_rate_obs_scale(),
                                           constants["r_max_rps"])
        self.motion_norm = (switches["obs_speed_norm"] != A.DEFAULTS["obs_speed_norm"]
                            or switches["obs_yawrate_norm"] != A.DEFAULTS["obs_yawrate_norm"])
        self.gamma_tick = None
        if self.progress_on or self.astern_event_on:      # spec 17 item 8: the refund is discount-compensated
            value = getattr(cfg, A.PROGRESS_GAMMA_FIELD, None)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0.0 < float(value) <= 1.0:
                raise A.A11Error("rw_progress_amp vnext / rw_astern_event vnext need cfg.%s in (0, 1] (the trainer "
                                 "sets the PPO discount ** (1 / hold ticks)); got %r" % (A.PROGRESS_GAMMA_FIELD, value))
            self.gamma_tick = float(value)
        self.route_total = torch.ones(n, **f64)          # D0: the progress measure's full length (circling metres)
        self.phi_prev = torch.zeros(n, **f64)
        self.p_now = torch.zeros(n, **f64)
        self.astern_distance = torch.zeros(n, **f64)
        self.u_ground = torch.zeros(n, **f64)
        self.u_water = torch.zeros(n, **f64)
        self.astern_now = torch.zeros(n, dtype=torch.bool, device=device)   # the tick's astern sample (tier rule)
        self.astern_event = TM.AsternEvent(n, device=device)                 # spec 17 (state kept even when off)
        self.refund_rows = []                                                # spec 17 item 8 (rows of this tick)
        self.direct = torch.ones(n, **f64)                                   # T_direct = route length / U_top
        self.ep_terms = {name: torch.zeros(n, **f64) for name in TERM_NAMES}
        self.obstacle_detail = None
        self.d7_velocity_rows = 0
        self.hint = TM.ObstacleHint(n, self.hull_length, device=device)       # spec 19 (state kept even when off)
        self.hint_dmin = None                                                # spec 19: d of the tick (obstacle_h)
        self.hint2_tau_led = torch.zeros(n, **f64)                           # spec 21 record (hint2 only)
        # 2026-12-10 (18 item 6 no. 13): seconds already on the clock at a mid-route start (0 everywhere else; a family
        # with route starts sets it at the reset); clock_obs adds it, so the observation sees the true time left
        self.clock_offset = torch.zeros(n, **f64)
        # rw_route max (2026-12-10; harbour, a11_harbour.py): progress paid only on a new running maximum of Phi
        self.route_max = False
        self.phi_best = torch.zeros(n, **f64)
        self.gate_sum = torch.zeros(n, **f64)

    def route_gate_pay(self):
        """Book each row's gate payment and return the same amount to the reward."""
        pay = self.route_gate_delta()
        self.gate_sum += pay
        return pay

    def route_gate_delta(self):
        """float64 [n]: newly earned gate payments for this tick."""
        return self._zeros()

    def yaw_rate_obs_scale(self):
        return float(getattr(self.env.cfg, "yaw_rate_obs_scale_rad_s", 1.0))

    def _zeros(self):
        return torch.zeros(self.n, dtype=torch.float64, device=self.device)

    # ------------------------------------------------------------ binding
    def bind_rewards(self):
        self.inner = self.env._get_rewards
        self.env._get_rewards = self.rewards

    # ------------------------------------------------------------ reset
    def reset_rows(self, ids, ordinals, frozen_deadlines, base_deadlines, spawn_yaws, geometry=None):
        """Lines of the new episodes; returns the twin deadlines (tiers5: the applied extreme time; otherwise
        ``base_deadlines``, the env's runtime caps). ``geometry``: the family's route inputs (reset_geometry)."""
        env = self.env
        mixture = getattr(getattr(env, "_conditions", None), "training_mixture", None)
        resolved = getattr(env.cfg, "journal_conditions", None)
        ids = [int(i) for i in ids]
        deadlines = []
        for i, ordinal, frozen, base, yaw in zip(ids, ordinals, frozen_deadlines, base_deadlines, spawn_yaws):
            deadline = float(base)
            if self.has_lines:
                components = A.components_for(mixture, i, int(ordinal), resolved=resolved)
                lines = A.episode_lines(self.task, self.vessel, float(frozen), components, self.table,
                                        uncapped=self.uncapped)
                if self.tiers5:
                    deadline = A.extreme_deadline(lines["extreme_time_s"], float(frozen), self.control_dt,
                                                  uncapped=self.uncapped)
                lines["episode_deadline_s"] = deadline
                self.lines[i] = lines
                self.line_components[i] = components          # 2026-12-10: the v2 arrival line (a11_route.v2_line_s)
                self.standard[i] = float(lines["standard_time_s"])
                self.extreme[i] = float(lines["extreme_time_s"])
                self.direct[i] = float(lines["route_length_m"]) / self.top_speed     # spec 1: T_direct = L / U
            self.deadline[i] = deadline
            self.circle_prev_yaw[i] = float(yaw)
            deadlines.append(deadline)
        index = torch.as_tensor(ids, dtype=torch.long, device=self.device)
        self.reset_geometry(index, geometry or {})
        self.astern_run[index] = 0.0
        self.astern_longest[index] = 0.0
        self.ep_return[index] = 0.0
        self.ep_return_disc[index] = 0.0
        self.ep_ticks[index] = 0.0
        self.circle_fresh[index] = True
        self.circle_acc[index] = 0.0
        self.circle_max_turns[index] = 0.0
        self.circled[index] = False
        self.circle_h_now[index] = 0.0
        self.circle_past_end[index] = False
        self.phi_prev[index] = 0.0                    # p = 0 at the official start (every family measure)
        self.p_now[index] = 0.0
        self.phi_best[index] = 0.0
        self.gate_sum[index] = 0.0
        self.astern_distance[index] = 0.0
        self.astern_now[index] = False
        self.astern_event.reset(index)
        self.hint.reset(index)
        self.hint2_tau_led[index] = 0.0
        self.warn_charged[index] = 0.0
        for name in TERM_NAMES:
            self.ep_terms[name][index] = 0.0
        if self.validating:
            self.validation_started += len(deadlines)          # never in the training books
        else:
            self.episodes_started += len(deadlines)
        return deadlines

    # ------------------------------------------------------------ observation
    def clock_obs(self):
        t = self.env.episode_length_buf.to(torch.float64) * self.control_dt
        t = t + self.clock_offset.to(t.device)          # 0 except at a mid-route start (18 item 6 no. 13)
        return A.clock_features(torch, t, self.standard.to(t.device), self.extreme.to(t.device)).to(torch.float32)

    def body_motion(self, measurement):
        return TM.body_motion_features(measurement, self.speed_div, self.yaw_div)

    def extra_obs(self, like, velocity=None, line=None):
        """[n, k] numbers appended to the family observation (clock 2, station-keeping timer 1, docking motion 3, in
        this order), dtype of ``like``. ``velocity``: the observation's own-state estimate est.velocity [n, 3]
        (surge, sway, yaw rate), read by obs_dock_motion (B2). ``line``: (estimated position [n, 2], bow unit vector
        [n, 2]), read by obs_line (path following, + 3 last)."""
        parts = []
        if self.clock:
            parts.append(self.clock_obs().to(device=like.device, dtype=like.dtype))
        if self.sk_timer:
            parts.append(self.sk_timer_obs().to(device=like.device, dtype=like.dtype).reshape(-1, 1))
        if self.dock_motion:
            parts.append(self.dock_motion_obs(velocity).to(device=like.device, dtype=like.dtype).reshape(-1, 3))
        if self.line_obs_on:
            parts.append(self.line_obs(line).to(device=like.device, dtype=like.dtype).reshape(-1, 3))
        return torch.cat(parts, dim=-1) if parts else None

    # ------------------------------------------------------------ per-tick state
    def forward_and_yaw(self):
        quat = self.env.robot.data.root_link_pose_w[:, 3:7]
        yaw = yaw_of(quat)
        return torch.stack((torch.cos(yaw), torch.sin(yaw)), dim=-1), yaw

    def astern_step(self, forward):
        env = self.env
        vel = env.robot.data.root_com_vel_w[:, :2].to(torch.float64)
        current = env._conditions.current_velocity_world()[:, :2].to(device=vel.device, dtype=torch.float64)
        u_ground = (vel * forward).sum(-1)
        u_water = ((vel - current) * forward).sum(-1)
        self.u_ground, self.u_water = u_ground, u_water
        astern = torch.maximum(u_ground, u_water) < -self.astern_speed
        self.astern_now = astern
        self.astern_run = torch.where(astern, self.astern_run + self.control_dt, torch.zeros_like(self.astern_run))
        self.astern_longest = torch.maximum(self.astern_longest, self.astern_run)

    def circling_step(self, yaw, progressed, excluded, restart=None, goal_gap=None):
        """One control tick of the circling rule (a11_hazard_nav.circling_step with the progressed route length m =
        p x D0: a record when m > best + 0.5 L; ``restart`` rows (a new target of the progress measure) start a fresh
        record; ``excluded`` rows restart the sum, never charge, never latch).

        ``goal_gap`` (A04 Q1, 2026-11-26 = failmode.py rules a04-3; families whose progress route ends at the goal
        circle): [n] distance from the hull reference point to the goal CIRCLE (max(0, |p - goal| - radius)). Its own
        record (a new record when gap < record - 0.5 L) is tracked from the episode start (and from every fresh row);
        once the progressed length has reached the route's end (m >= D0 - ROUTE_END_TOL_M; latched per episode, from
        the NEXT tick on) only the goal-circle record restarts the sum: past the route's end the route length cannot
        grow, so a boat that misses the circle by decimetres and swings round to enter is not 'circling', while an
        orbit outside the circle still is. ``goal_gap`` None = the rule before Q1, line for line."""
        dpsi = torch.atan2(torch.sin(yaw - self.circle_prev_yaw), torch.cos(yaw - self.circle_prev_yaw))
        fresh = self.circle_fresh | excluded
        if restart is not None:
            fresh = fresh | restart
        record = fresh | (progressed > self.circle_best + self.circle_record_L * self.hull_length)
        self.circle_best = torch.where(record, progressed, self.circle_best)
        if goal_gap is not None:
            gap = goal_gap.to(self.circle_goal_best.dtype)
            goal_record = fresh | (gap < self.circle_goal_best - self.circle_record_L * self.hull_length)
            self.circle_goal_best = torch.where(goal_record, gap, self.circle_goal_best)
            record = torch.where(self.circle_past_end, goal_record, record)
            self.circle_past_end = self.circle_past_end | (progressed >= self.route_total - ROUTE_END_TOL_M)
        acc = torch.where(record, torch.zeros_like(self.circle_acc), self.circle_acc) + dpsi
        acc = torch.where(excluded, torch.zeros_like(acc), acc)
        self.circle_acc = acc
        self.circle_max_turns = torch.maximum(self.circle_max_turns, acc.abs() / (2.0 * torch.pi))
        same_way = (dpsi != 0.0) & ((dpsi > 0) == (acc > 0))
        beyond = (acc.abs() > 2.0 * torch.pi) & same_way & ~excluded
        self.circle_h_now = beyond.to(torch.float64)
        self.circled = self.circled | beyond
        self.circle_prev_yaw = yaw
        self.circle_fresh = torch.zeros_like(self.circle_fresh)

    # ------------------------------------------------------------ obstacle helpers (spec 5.2)
    def obstacle_intensity(self, com_xy, yaw, centers, radii, velocity, detected):
        if self.hint_on:
            # spec 19: distance only (the velocities the hook built are not read)
            points = TM.to_body(centers.to(torch.float64), com_xy.to(torch.float64), yaw.to(torch.float64))
            clearance = TM.polygon_disk_clearance(points, self.vertices, radii.to(torch.float64))
            dmin = TM.min_detected_clearance(clearance, detected)
            self.hint_dmin = dmin
            if self.hint2_on:
                # spec 21: + the own-speed time zone (own COM ground velocity in hull axes and yaw rate; disks fixed)
                vel = self.env.robot.data.root_com_vel_w
                vx, vy = vel[:, 0].to(torch.float64), vel[:, 1].to(torch.float64)
                yaw_rate = (vel[:, 5] if vel.shape[-1] >= 6 else self.env.robot.data.root_ang_vel_w[:, 2]
                            ).to(torch.float64)
                y64 = yaw.to(torch.float64)
                c, s = torch.cos(y64), torch.sin(y64)
                body = torch.stack((c * vx + s * vy, -s * vx + c * vy), dim=-1)
                tau = TM.hint2_closing_time(points, self.vertices, clearance, body, yaw_rate)
                h, h_tau = TM.hint2_intensity(dmin, tau, detected, self.hull_length, self.stop_time)
                self.obstacle_detail = {"detected": detected, "clearance_m": clearance, "dmin": dmin, "h": h,
                                        "tau_s": tau, "h_tau": h_tau, "body_vel": body, "yaw_rate": yaw_rate}
                return h
            h = TM.hint_intensity(dmin, self.hull_length)
            self.obstacle_detail = {"detected": detected, "clearance_m": clearance, "dmin": dmin, "h": h}
            return h
        vel = self.env.robot.data.root_com_vel_w[:, :2].to(torch.float64)
        h, detail = TM.obstacle_intensity(com_xy.to(torch.float64), yaw, vel, self.vertices, centers.to(torch.float64),
                                          radii.to(torch.float64), velocity, detected, self.stop_time,
                                          self.length_scale, warn=self.pillar_warn_on,
                                        warn_band_m=self.warn_band_m)
        self.obstacle_detail = {"detected": detected, "velocity": velocity, **detail}
        return h

    def ray_directions(self, yaw, angles):
        """[n, R, 2] world unit directions of the 36 rays (angles relative to the bow)."""
        a = yaw.unsqueeze(-1) + angles.to(torch.float64).view(1, -1)
        return torch.stack((torch.cos(a), torch.sin(a)), dim=-1)

    def d7_velocities(self, velocity, rows, columns):
        """Write the D7 objects' world velocities into ``velocity`` [n, M, 2] (D7 slot s -> column s -
        d7_slot_offset) for ``rows`` (rows with a detected visible D7 object only: a not-admitted row has none)."""
        if not rows:
            return velocity
        self.d7_velocity_rows += len(rows)
        for i, slot, vx, vy in d7_object_velocities(self.env, rows):
            column = int(slot) - int(self.d7_slot_offset)
            if 0 <= column < columns:
                velocity[i, column, 0] = vx
                velocity[i, column, 1] = vy
        return velocity

    # ------------------------------------------------------------ stage 3
    def stage3_delta(self, snap, progress, done):
        n = self.n
        delta = torch.zeros(n, dtype=torch.float64, device=self.device)
        removed = torch.zeros_like(delta)
        dt = self.control_dt
        t_ext = self.extreme
        if self.progress_on:
            old = self.old_progress(snap)
            phi = self.progress_potential(progress)
            self.phi_prev = self.potential_fresh(self.phi_prev)
            target = torch.where(done, torch.zeros_like(phi), phi) if self.clawback else phi
            if self.claw_half:
                self.claw_phi_end = torch.where(done, phi, torch.zeros_like(phi))   # paid back by tier after settle
            if self.route_max:                                # rw_route max: only a new running maximum pays
                best = torch.maximum(self.phi_best, phi)
                new = best - self.phi_best
                self.phi_best = best
            elif self.progress_plain:                         # task 11: Phi' - Phi, no discount, never reset
                new = phi - self.phi_prev
            else:
                new = self.gamma_tick * target - self.phi_prev
            self.phi_prev = phi
            delta += new - old
            removed += old
            self.ep_terms["progress"] += new
            if self.route_max or self.route_gates:            # gates: each paid once (family hook)
                delta += self.route_gate_pay()
        if self.line_on:
            pay, charge, old = self.line_reward(snap)
            delta += pay - charge - old
            removed += old
            self.ep_terms["progress"] += pay
            self.ep_terms["offline"] += charge
        if self.time_on:
            old = self.old_time(snap)
            charge = TM.step_charge(TM.CAPS["time"], self.navigating().to(torch.float64), dt, t_ext)
            delta += -charge - old
            removed += old
            self.ep_terms["time"] += charge
        if self.obstacle_on:
            old = self.old_obstacle(snap)
            if self.hint_on:                                                 # spec 19 / 21 (cap inside ObstacleHint)
                self.hint_dmin = None
                if self.hint2_on:
                    self.obstacle_detail = None                              # a hook may return without disks
                h = self.obstacle_h()
                dmin = self.hint_dmin if self.hint_dmin is not None else torch.full_like(delta, math.inf)
                charge = self.hint.step(h, dmin)
                detail = self.obstacle_detail if self.hint2_on else None
                if detail is not None and "h_tau" in detail:                 # spec 21 record: time-zone-led charge
                    led = detail["h_tau"] > TM.hint_intensity(dmin, self.hull_length)
                    self.hint2_tau_led += torch.where(led, charge, torch.zeros_like(charge))
            elif self.pillar_warn_on:
                # task 11 (= harbour obs57): WARN_RATE x h per second, at most WARN_CAP per episode (raw units)
                charge = TM.warn_step(self.obstacle_h().to(torch.float64), dt, self.warn_charged, self.warn_rate)
                before = self.warn_charged
                self.warn_charged = self.warn_charged + charge
                if not self.validating:
                    self.warn_book["charged"] += float(charge.sum())
                    self.warn_book["capped_rows"] += int(((before < TM.WARN_CAP)
                                                          & (self.warn_charged >= TM.WARN_CAP - 1.0e-12)).sum())
            else:
                charge = TM.step_charge(TM.CAPS["obstacle"], self.obstacle_h(), dt, t_ext)
            delta += -charge - old
            removed += old
            self.ep_terms["obstacle"] += charge
        if self.astern_on:
            old = self.old_reverse(snap)
            self.astern_distance, h = TM.astern_step(self.astern_distance, self.u_ground, self.u_water,
                                                     self.top_speed, self.hull_length, dt)
            charge = TM.step_charge(TM.CAPS["astern"], h, dt, t_ext)
            delta += -charge - old
            removed += old
            self.ep_terms["astern"] += charge
        if self.circle_on:
            charge = TM.step_charge(self.circle_cap, self.circle_h_now, dt, t_ext)
            delta += -charge
            self.ep_terms["circle"] += charge
        if self.lag_on:                                       # task 11: behind-schedule charge (family hook)
            delta += -self.lag_charge(progress)
        if self.offline_on:
            charge = TM.step_charge(TM.CAPS["offline"], self.offline_h(), dt, t_ext)
            delta += -charge
            self.ep_terms["offline"] += charge
        if self.sk_window_on:
            charge = self.sk_window_charge()
            delta += -charge
            self.ep_terms["sk_window"] += charge
        if self.dock_entry_on:
            charge = self.dock_entry_charge()
            delta += -charge
            self.ep_terms["dock_entry"] += charge
        if self.astern_event_on:
            # spec 17: the tier rule's astern sample of this tick (astern_step ran before), 1 s hysteresis, 15 + 0.3
            # per 1 % of T_direct, cap 30; nothing old is taken out (the spec-5.3 term is rw_astern's)
            t = self.env.episode_length_buf.to(device=self.device, dtype=torch.float64) * dt
            charge = self.astern_event.step(self.astern_now, dt, self.astern_limit, self.direct, time_s=t)
            self.astern_event.carry(charge, self.gamma_tick)                   # spec 17 item 8 (refund balance)
            delta += -charge
            self.ep_terms["astern_event"] += charge
        self.ep_terms["old_removed"] += removed
        return delta

    # ------------------------------------------------------------ reward
    def rewards(self):
        env = self.env
        snap = self.before_inner()
        reward = self.inner()
        adjust = torch.zeros(self.n, dtype=torch.float64, device=self.device)
        if self.tiers5:
            adjust -= self.old_terminal(snap)
        forward, yaw = self.forward_and_yaw()
        progress = self.progress_now()
        if progress.get("p") is not None:
            self.p_now = progress["p"]
        self.astern_step(forward)
        self.circling_step(yaw, progress["progressed_m"], progress["excluded"], progress.get("restart"),
                           progress.get("goal_gap_m"))
        # the rows that end THIS step = the codes the journal dones published (journal_dones -> termination_reason;
        # DirectRLEnv order dones -> rewards); read instead of reset_terminated / reset_time_outs, which a CPU stub
        # env may not keep
        codes_now = torch.as_tensor(env.termination_reason).reshape(-1).to(self.device)
        done_t = codes_now != 0
        if self.terms_on:
            adjust += self.stage3_delta(snap, progress, done_t)
        self.terminal_now.zero_()
        self.refund_rows = []
        done = done_t.detach().to("cpu")
        if bool(done.any()) and self.has_lines:
            self.settle(done.nonzero().flatten().tolist())
        self.reward_calls += 1
        if self.tiers5:
            adjust += self.terminal_now
        if self.astern_event_on and self.refund_rows:
            # spec 17 item 8: a failure tier gets the episode's event charges back (discount-compensated)
            adjust += self.astern_event.refund(self.refund_rows)
        if self.claw_half and bool(done.any()):
            # D20261202-05: a SAFE FAILURE keeps half its progress: gamma x Phi(end) / 2 on its settlement tick (the
            # 'on' claw-back took gamma x Phi(end) back on the same tick); other tiers as 'on'
            for i in done.nonzero().flatten().tolist():
                out = self.last_outcome[i] or {}
                if out.get("tier") == "safe_failure":
                    back = 0.5 * float(self.gamma_tick) * float(self.claw_phi_end[i])
                    adjust[i] += back
                    self.ep_terms["progress"][i] += back
                    if not self.validating:
                        self.claw_half_paid += back
                        self.claw_half_episodes += 1
                    out["progress_half_kept"] = back
        adjust = self.post_settle(adjust, done_t)       # family hook (docking rw_dock_r1); identity elsewhere
        if not (self.tiers5 or self.terms_on):
            return reward                               # observation switches only: the reward is not touched
        total = reward + adjust.to(device=reward.device, dtype=reward.dtype).reshape(reward.shape)
        if self.ledger_on():
            self.ledger_step(total)
        return total

    # ------------------------------------------------------------ per-episode ledger (record only)
    def ledger_on(self):
        return bool(self.tiers5 and self.astern_event_on)

    def ledger_kind(self, i):
        """Row i's start kind name for the episode ledger (None = the family has no start kinds)."""
        return None

    def ledger_step(self, total):
        """Add this control tick's reward (the env reward PPO receives, before any trainer-side scaling) to each
        row's episode sums; the rows settled THIS tick (ledger_pending, from settle) get their ledger row with the
        terminal tick included. The discount per tick is the progress gamma (gamma_tick; 1 without it)."""
        r = total.detach().reshape(-1).to(device=self.device, dtype=torch.float64)
        g = float(self.gamma_tick) if self.gamma_tick else 1.0
        self.ep_return_disc += torch.pow(torch.full_like(self.ep_ticks, g), self.ep_ticks) * r
        self.ep_return += r
        self.ep_ticks += 1.0
        if self.ledger_pending:
            ret = self.ep_return.detach().to("cpu").tolist()
            disc = self.ep_return_disc.detach().to("cpu").tolist()
            ticks = self.ep_ticks.detach().to("cpu").tolist()
            for i, kind, tier, net in self.ledger_pending:
                # GPT review round 4: a tolerated non-finite step (code 9) can make the sums NaN / inf; the row
                # stays and the value is written as null (strict JSON), the episode is counted in non_finite_rows
                vals = [ledger_number(net), ledger_number(ret[i]), ledger_number(disc[i])]
                if any(v is None for v in vals):
                    self.ledger_non_finite += 1
                self.episode_ledger.append([kind, tier] + vals + [int(ticks[i])])
            self.ledger_pending = []

    def settle(self, rows):
        env = self.env
        codes = [int(c) for c in torch.as_tensor(env.termination_reason).reshape(-1).to("cpu").tolist()]
        longest = self.astern_longest.detach().to("cpu").tolist()
        circled = self.circled.detach().to("cpu").tolist()
        turns = self.circle_max_turns.detach().to("cpu").tolist()
        sums = ({name: self.ep_terms[name].detach().to("cpu").tolist() for name in TERM_NAMES} if self.terms_on
                else None)
        for i in rows:
            lines = self.lines[i]
            success, tts = self.outcome(i)
            verdict = A.judge_success(self.task, self.vessel, lines, success, tts if success else None)
            tier = A.terminal_tier(codes[i], verdict, longest[i], self.astern_limit, circling=circled[i])
            value = A.tier_value(tier, self.danger_value(i))
            tier, value = self.settled(i, tier, value)
            if self.tiers5:
                self.terminal_now[i] = value
            if not self.validating:                             # A11 v13: validation episodes stay out
                self.counts[tier] += 1
                self.circling_episodes += int(bool(circled[i]))
                if tier == "abnormal_timeout" and longest[i] > self.astern_limit + 1.0e-9:
                    self.astern_rows_abnormal += 1
            self.last_outcome[i] = {"tier": tier, "value": value, "code": codes[i], "success": bool(success),
                                    "time_to_success_s": tts, "longest_astern_s": longest[i],
                                    "circling": bool(circled[i]), "max_same_direction_turns": turns[i],
                                    "standard_time_s": lines["standard_time_s"],
                                    "extreme_time_s": lines["extreme_time_s"],
                                    "episode_deadline_s": lines["episode_deadline_s"],
                                    "on_time": verdict.get("on_time"), "late": verdict.get("late")}
            if sums is not None:
                self.last_outcome[i]["stage3_terms_raw"] = {name: sums[name][i] for name in TERM_NAMES}
            self.settled_record(i)
            if self.hint_on:                                                    # spec 19 record
                self.last_outcome[i]["obstacle_hint"] = self.hint.record(i)
                if self.hint2_on:                                               # spec 21
                    self.last_outcome[i]["obstacle_hint"].update(variant="hint2",
                                                                 tau_led_charged=float(self.hint2_tau_led[i]))
            if self.astern_event_on:
                refund = tier not in SUCCESS_TIERS                     # spec 17 item 8
                if refund:
                    self.refund_rows.append(i)
                self.last_outcome[i]["astern_event"] = astern_event_record(self.astern_event, i, refund)
            if self.ledger_on() and not self.validating:
                self.ledger_pending.append((i, self.ledger_kind(i), tier,
                                            float(self.last_outcome[i]["astern_event"]["net_charged"])))
            if len(self.history[i]) < self.history_cap and not self.validating:
                self.history[i].append(dict(self.last_outcome[i]))

    # ------------------------------------------------------------ records
    def summary(self):
        return {"version": A.A11_VERSION, "engine": "tasks/_shared/a11_family.py", "carrier": self.carrier,
                "task": self.task, "vessel": self.vessel, "switches": dict(self.switches), "tiers5": self.tiers5,
                "obs_clock": self.clock, "obs_sk_timer": self.sk_timer, "obs_dock_motion": self.dock_motion,
                **({"kext_table": {"name": self.kext_table, "sha256": self.table.get("_sha256"),
                                   "clock": "on the same table"}} if self.kext_table != "v1" else {}),
                **({"pillar_warn": {"rule": "rw_pillar_warn (task 11 = harbour obs57): %.2f x h per second, cap %.1f "
                                            "per episode, h = max(contact spec 5.2, edge %.2f x (1 - clip(d / %.2f m))^2) "
                                            "over the family's detected disks"
                                            % (self.warn_rate, TM.WARN_CAP, TM.WARN_EDGE_WEIGHT, self.warn_band_m),
                                    "charged_total": round(self.warn_book["charged"], 6),
                                    "episodes_reaching_cap": self.warn_book["capped_rows"]}}
                   if self.pillar_warn_on else {}),
                "dangerous": self.dangerous,
                "has_referee_lines": self.has_lines,
                "astern_limit_s": self.astern_limit, "astern_speed_mps": self.astern_speed,
                "kext_table_sha256": self.table.get("_sha256"), "episodes_started": self.episodes_started,
                "outcomes": dict(self.counts), "reward_calls": self.reward_calls,
                "circling": {"rule": "net same-direction yaw since the last progress record (progressed route length "
                                     "0.5 L above the record; owner answer 10) > 2 pi while still turning that way "
                                     "(总待办 1.7, spec 16.3); excluded rows (hold / berth dwell) never count; "
                                     "after the route end the record is the goal-circle distance (A04 Q1, "
                                     "path_following / path_hazard)",
                             "hull_length_m": self.hull_length, "progress_step_L": self.circle_record_L,
                             "episodes_circling": self.circling_episodes},
                "abnormal_with_long_astern": self.astern_rows_abnormal,
                "stage3": {"terms_version": TM.TERMS_VERSION, "terms_on": self.terms_on,
                           "progress_gamma_tick": self.gamma_tick, "clawback": self.clawback,
                           "clawback_safe_half": ({"rule": "D20261202-05: a safe failure keeps half its progress "
                                                           "(gamma x Phi(end) / 2 paid on its settlement tick)",
                                                   "episodes": self.claw_half_episodes,
                                                   "paid_total": round(self.claw_half_paid, 6)}
                                                  if self.claw_half else None),
                           "speed_divisor_mps": self.speed_div, "yaw_rate_divisor_rps": self.yaw_div,
                           "vessel_constants": self.constants, "d7_velocity_rows": self.d7_velocity_rows,
                           "pending": dict(A.PENDING),
                           "astern_event": ASTERN_EVENT_RULE if self.astern_event_on else None,
                           "obstacle_hint": (TM.HINT2_RULE if self.hint2_on else TM.HINT_RULE) if self.hint_on
                           else None},
                **({"episode_ledger": {"rule": EPISODE_LEDGER_RULE, "columns": list(EPISODE_LEDGER_COLUMNS),
                                       "episodes": len(self.episode_ledger),
                                       "non_finite_rows": self.ledger_non_finite,
                                       "rows": list(self.episode_ledger)}}
                   if self.ledger_on() else {})}


ASTERN_EVENT_RULE = ("spec 17 (option 丙): astern sample = the abnormal-tier rule's (max(u_ground, u_water) < -0.03 U); "
                     "runs less than %.1f s apart are joined (gap included in the run); first tick of a joined run > "
                     "N (BlueBoat 3 s, WAM-V 7 s): %.0f once per episode; then each astern tick beyond N: %.1f x dt / "
                     "(%.2f x T_direct), T_direct = referee route length / U_top; cap %.0f per episode; spec 17 item 8: "
                     "on the terminal tick of a NON-success tier (safe failure, abnormal timeout, dangerous) the "
                     "episode's charges are paid back, carried forward at the PPO discount per control tick "
                     "(owed = owed / gamma_tick + charge), so a failure tier's discounted return is the one without "
                     "the event; the success tiers (on time, late) keep the charge"
                     % (TM.ASTERN_EVENT_GAP_S, TM.ASTERN_EVENT_FIRST, TM.ASTERN_EVENT_RATE, TM.ASTERN_EVENT_RATE_UNIT,
                        TM.ASTERN_EVENT_CAP))
def ledger_number(value):
    """A ledger value rounded to 6 decimals, or None (JSON null) when it is not finite."""
    value = float(value)
    return round(value, 6) if math.isfinite(value) else None


EPISODE_LEDGER_COLUMNS = ("start_kind", "tier", "astern_event_net_charged", "return", "return_discounted",
                          "control_ticks")
EPISODE_LEDGER_RULE = ("T-20 (GPT review round 3; D20261202-02 supplement 3): one row per settled TRAINING episode "
                       "while rw_astern_event vnext and tiers5 are on; start_kind = the family's start kind name (docking: "
                       "the curriculum kind; None elsewhere); tier = the referee tier; astern_event_net_charged = the "
                       "spec-17 charge the episode keeps (0 after a failure-tier refund); return = the sum of the env "
                       "reward of every control tick the env ran for the episode incl. the terminal tick (before any "
                       "trainer-side scaling; an episode that starts inside a decision hold counts the hold's remaining "
                       "ticks, which PPO drops); return_discounted = the same with gamma_tick^k (k = 0 at the first "
                       "tick; for an episode starting at a hold boundary it equals the PPO-fed discounted return / the "
                       "reward scale); validation-arena and cut episodes have no row; a non-finite value (a tolerated "
                       "code-9 step) is written as null and counted in non_finite_rows; record only")
SUCCESS_TIERS = ("on_time", "late")                     # spec 17 item 8: the tiers that keep the event charge


def astern_event_record(event, i, refund=False):
    """The settled episode's spec-17 record of row i (read before the reset; ``refund`` = spec 17 item 8 applies:
    'refund_paid' is the discount-compensated amount paid back on the terminal tick, 'charged' stays the gross sum)."""
    first = float(event.first_tick_time[i])
    charged = float(event.total[i])
    owed = float(event.owed[i])
    return {"fired": bool(event.fired[i]), "charged": charged,
            "first_crossing_s": None if math.isnan(first) else first,
            "longest_joined_run_s": float(event.longest[i]),
            "refunded": bool(refund), "refund_paid": owed if refund else 0.0,
            "net_charged": 0.0 if refund else charged}


# ------------------------------------------------------------------ D7 intruder velocities (owner answer 9)
def object_velocity(obj, time_s):
    """(vx, vy) of a D7 runtime object at episode time t: obj.velocity(t) when it has one, else the central difference
    of obj.position (one-sided at t < FD_STEP_S) (= a11_hazard_nav.object_velocity)."""
    method = getattr(obj, "velocity", None)
    if callable(method):
        vx, vy = method(float(time_s))
        return float(vx), float(vy)
    lo = max(0.0, float(time_s) - FD_STEP_S)
    hi = float(time_s) + FD_STEP_S
    x0, y0 = obj.position(lo)
    x1, y1 = obj.position(hi)
    return (float(x1) - float(x0)) / (hi - lo), (float(y1) - float(y0)) / (hi - lo)


def bridge_adapter(bridge):
    """The E4 adapter behind a family's D7 bridge wrapper (wrappers expose .adapter or wrap an .inner bridge)."""
    seen = 0
    while bridge is not None and seen < 6:
        adapter = getattr(bridge, "adapter", None)
        if adapter is not None and getattr(adapter, "episodes", None) is not None:
            return adapter
        bridge = getattr(bridge, "inner", None)
        seen += 1
    return None


def d7_object_velocities(env, rows):
    """[(row, slot, vx, vy)] of the D7-owned slots of ``rows`` (the E4 adapter's runtime episode objects at their last
    update time); fails closed when the bridge exposes no adapter episodes."""
    bridge = env._d7_bridge
    adapter = bridge_adapter(bridge)
    if adapter is None or not callable(getattr(adapter, "_slots", None)):
        raise A.A11Error("rw_obstacle vnext: the D7 bridge exposes no adapter episodes (intruder velocities)")
    out = []
    for i in rows:
        if callable(getattr(bridge, "is_not_admitted", None)) and bridge.is_not_admitted(i):
            continue
        episode = adapter.episodes.get(int(i))
        if episode is None or episode.last_time_s < 0.0:
            continue
        slots = adapter._slots(episode.assignment.candidate)
        for slot, obj in zip(slots, episode.objects):
            vx, vy = object_velocity(obj, episode.last_time_s)
            out.append((int(i), int(slot), vx, vy))
    return out


def failure_charge(env, codes=None):
    """float64 [n]: -journal_failure_charge.CHARGE on the rows the version-2 task failure charge charged this step
    (0 under version 1 or for a family without it)."""
    n = int(env.num_envs)
    if getattr(env, "_jfail_version", 1) != 2:
        return torch.zeros(n, dtype=torch.float64, device=env.device)
    codes = torch.as_tensor(env.termination_reason if codes is None else codes).reshape(-1).to(env.device)
    charged = torch.tensor(FAILURE_CHARGED_CODES, dtype=torch.long, device=env.device)
    fail = (codes.unsqueeze(-1) == charged).any(-1)
    return -float(env._jfail_charge_value) * fail.to(torch.float64)


def build(env, family_class):
    """None when no env-side switch is active (old behaviour); else the bound A11 state."""
    switches = A.read_switches(env.cfg)
    if not A.env_active(switches):
        return None
    state = family_class(env, switches)
    state.bind_rewards()
    return state


__all__ = ["A11Family", "TERM_NAMES", "FAILURE_CHARGED_CODES", "yaw_of", "object_velocity", "bridge_adapter",
           "d7_object_velocities", "failure_charge", "build", "ASTERN_EVENT_RULE", "astern_event_record",
           "SUCCESS_TIERS"]
