"""A11 stages 1-3 on the hazard_nav journal env (tasks/_shared/ppo_vnext_a11.py for the rules and the switches,
tasks/_shared/ppo_vnext_a11_terms.py for the stage-3 formulas).

Built by HazardNavEnv._journal_init ONLY when an env-side switch is not old (ppo_vnext_a11.ENV_SWITCHES, env.cfg
attributes read with getattr); otherwise env._a11 is None and no line of this module runs (old behaviour bit for bit).

Per reset row (HazardNavEnv._journal_reset_idx, before the contract twin reset): the referee lines of the new
episode (journal_referee_vnext via ppo_vnext_a11.episode_lines: route length from the scenario's frozen deadline,
k_standard, k_extreme of the episode's condition component), stored per row for the clock observation and the
terminal settlement; under tiers5 the twin's deadline becomes the applied extreme time (first control tick at or
after T_ext, never after the frozen deadline under the v1 referee), so the episode really ends at T_ext (TIMEOUT
code 3). Stage 3: the row's ROUTE (spec 3 obstacle class): the remaining route length R = the obstacle-avoiding
shortest path to the goal, from a geodesic field of the scenario's STATIC slots built exactly as
HazardNavEnv._journal_write_geodesic builds the env's (same grid cell, same inflation = lateral half extent + planning
margin, same box), kept here in float64 and sampled with the env's bilinear rule; a scenario without a static
obstacle (reach) uses the straight line. R0 = R at the official start. Where the sample falls off the field or on an
inflated (+inf) cell, R is HELD at its last finite value (spec 3: Phi never jumps to a fallback value).

rw_terminal = tiers5 (bound around the env's reward binding, whatever version 1-5 it is):
  reward = bound reward
           - the old goal bonus (50 + 50 x remaining fraction; recomputed exactly as the legacy _get_rewards does)
           + the old collision charge taken back (version 1: the contact-entry -25 and the contact-dwell term of
             the legacy reward; versions 2-5: the failure charge -25 of _journal_get_rewards_v2)
           + the spec-4 terminal tier on the step the episode ends (once per episode).
  Astern run (总待办 1.7): every control tick, astern = max(u_ground, u_water) < -0.03 U_top with u the surge
  component (true heading) of the ground velocity and of the velocity relative to the current
  (conditions.current_velocity_world; wave orbital velocity NOT included); the run grows by one control dt while
  astern and restarts at 0 otherwise; the longest run > N decides 'abnormal'.
  Circling (stage 2 rule; stage 3 owner answer 10: the progress is the ROUTE progress): every control tick,
  yaw = atan2 of the true bow direction, d = the remaining ROUTE length R (above; stage 2 used the straight goal
  distance); a progress record is set at the episode's first tick and renewed whenever d < record - 0.5 L
  (L = hull length), each record restarting the NET signed yaw sum (the tick's yaw change is added after the
  restart, as failmode.py does); the first tick's yaw change is measured from the scenario's spawn yaw; the episode
  is circling (latched) once |sum| > 2 pi while the tick's yaw change has the sum's sign.
  Circling OR the long astern run decides 'abnormal'.
rw_terminal = old with only observation switches on: the wrapper returns the bound reward's tensor UNCHANGED and only
  counts the outcome tier of every finished episode.

Stage 3 reward switches (each: the bound reward MINUS the old term, recomputed with the legacy _get_rewards formula
and the same inputs, PLUS the new term; spec 5: charge = cap x h x dt / T_ext, dt = one control tick; T_ext = the
row's extreme time). All but rw_progress_amp need rw_terminal tiers5 (owner answer 8; the trainer preflight refuses,
this module refuses too):
  rw_progress_amp vnext     old: reward_progress_scale x (Phi_old(s') - Phi_old(s)) (the bound potential, held under
                            versions 4 / 5); new: gamma_tick Phi(s') - Phi(s), Phi = 20 p, p = clip(1 - R / R0, 0, 1),
                            gamma_tick = cfg.a11_progress_gamma_tick (= the PPO discount ** (1 / hold ticks), set by the
                            trainer; the hold's merged reward telescopes to gamma Phi(end) - Phi(start), spec 6).
  rw_progress_clawback on   Phi(s') = 0 on the step the episode ends (every end is true under tiers5).
  rw_time_cost vnext        old: the slow-speed fee (reward_swift_scale ...); the early-arrival part of the goal bonus
                            (50 x remaining fraction, owner answer 7) is already out under tiers5 (which removes the
                            whole goal bonus; the fixed +50 belongs to rw_terminal); new: cap 2, h = 1 (hazard_nav is
                            always navigating).
  rw_obstacle vnext         old: the quadratic clearance tax (reward_clearance_scale, 0 on journal cfgs) and the
                            per-ray log proximity term (reward_prox_scale); new: cap 2, h = max over the DETECTED disks
                            of max(h_contact, h_edge) (terms.obstacle_intensity): static / appearing / moving-basin
                            slots = the FIRST hit of at least one of the 36 reward rays (the unsealed fan of
                            _journal_rays from the COM), D7 intruder (point-return) slots = env._d7_visible (owner
                            answer 9); disk velocities: 0 for static slots, from the intruder module for D7-owned slots
                            (the adapter's runtime objects: obj.velocity(t) when it has one, else the central
                            difference of obj.position at the last update time).
  rw_obstacle hint1         spec 19 (2026-11-27): the same old terms out; new: terms.ObstacleHint on h =
                            terms.hint_intensity(d, L), d = the hull-polygon clearance to the nearest DETECTED disk
                            (the same detection as vnext; no velocity is read), L = hull length: 0.75 x each rise of
                            the encounter's peak h, a new encounter once d > 1 L, cap 2; record
                            last_outcome[i]['obstacle_hint'].
  rw_obstacle hint2         spec 21 (2026-11-27, controller; the calibration's candidate S0.5): as hint1, but h =
                            max(hint1's h, max over the detected disks of terms.hint2_time_intensity(tau_j)), tau_j = d_j
                            / the closing speed of the hull's closest point to disk j from the OWN COM ground velocity
                            (robot root_com_vel_w) and yaw rate (disks treated as fixed; no obstacle velocity is read;
                            tau0 = t_stop); the same payment; record last_outcome[i]['obstacle_hint'] + 'variant' and
                            'tau_led_charged' (the part of the charge paid on ticks where the time zone was larger).
  rw_astern vnext           old: reward_reverse_action_scale x relu(-throttle)^2; new: cap 2, terms.astern_step
                            (D grows with max(0, -u - 0.03 U) dt, u = max(u_ground, u_water), free up to 0.5 L).
  rw_circle on              new: cap 1, h = 1 on a tick where the circling rule's net turn exceeds 2 pi and still turns
                            the same way (the SAME accumulator as the referee rule above, so reward and outcome agree).
  rw_astern_event vnext     spec 17 (A11 v6): terms.AsternEvent on the tier rule's astern sample of the tick (1 s
                            hysteresis; 15 at the first crossing of N, then 0.3 per 1 % of T_direct = route length / U
                            astern beyond N, cap 30); nothing old is taken out; record last_outcome[i]['astern_event'].
  rw_offline, obs_sk_timer  no carrier on hazard_nav (line tasks / station keeping): refused.
curriculum on (A11 v12, T20261201-17; spec 10; tasks/_shared/a11_curriculum.py; forced_crossing, ring, iceberg only):
  training starts drawn per episode (kind easy / middle / full by the stage and the mix) on the layout's witness
  polyline (quarter-turned into the env frame) where a11_curriculum.START_RULES puts the task's kind (D20261201-09:
  iceberg 25 / 50 % to go; forced crossing 25 % to go / 2.5 hull lengths before the gate; ring 1 hull length inside
  the gap / half way from the centre to the gap), bow along the route; a point whose hull clearance to the static
  disks is below the layout's planning margin (the margin the witness route itself keeps), or that lies out of
  bounds, moves back toward the formal start by START_BACKOFF of the route (counted; the formal start at the end). R0 stays the formal start's (write_routes); Phi = 20 (p - p0), p0 = p at the curriculum start (spec 3: shifted
  to 0, priced on the formal route); the circling rule's first yaw sample is the curriculum yaw. The referee lines and
  deadlines stay the formal scenario's. A validation (begin_validation / end_validation, driven by the env and the
  trainer) starts every row at the current stage's kind and keeps its outcomes out of every training book.
obs_speed_norm / obs_yawrate_norm: HazardNavEnv._journal_get_observations replaces the surge / sway / yaw-rate numbers
  by terms.body_motion_features(estimate velocity, U_top or 2.0, r_max or cfg.yaw_rate_obs_scale_rad_s).
obs_clock = on: HazardNavEnv._journal_get_observations appends clock_features(t, T_std, T_ext), 42 -> 44 numbers.
obs_frames = 3 (spec 8; owner 2026-11-25: the moving basin only, every other task refuses it): HazardNavEnv.
  _journal_get_observations appends frames_obs(...) AFTER the 42 (+ 2 clock) numbers: the policy's own ray frames of
  control ticks t - K1 and t - K2 (per-vessel constants since 2026-11-27, terms.FRAME_OFFSETS_S: BlueBoat 12 / 36,
  WAM-V 30 / 84 ticks; before: t - K, t - 2K with K = 0.25 t_stop), each re-projected into the current estimated pose
  and turned back into the 36 rays by the obs_frames_reproject mode (default 'interp_fill'; before the episode start =
  the first frame), / max range: + 72 numbers (42 -> 114, 116 with the clock).
"""
from __future__ import annotations

import math

import numpy as np
import torch

from .._shared import a11_curriculum as CUR
from .._shared import ppo_vnext_a11 as A
from .._shared import ppo_vnext_a11_terms as TM
from . import a11_route as ROUTE
from .hazard_geometry import geodesic_distance_field

TERM_NAMES = ("progress", "time", "obstacle", "astern", "circle", "astern_event", "old_removed")
MW_TERM_NAMES = ("lag", "gap", "guide")  # rw_mw only (moving water 12-15): lag charged (+), gap / goal-guide potential paid (signed)
JITTER_SLACK_M = 0.5                    # rw_mw pre_row1: extra arc window below the far end (the draw rejects the rest)
FD_STEP_S = 1.0e-3                  # central difference of a D7 object's position(t) without a velocity(t)
REPROJECT_FIELD = "obs_frames_reproject"       # env cfg = the A11 switch (2026-11-27; v7: a11_obs_frames_reproject)


class A11HazardNav:
    def __init__(self, env, switches):
        cfg = env.cfg
        task = getattr(cfg, "journal_task", None)
        if task not in A.STAGE1_TASKS:
            raise A.A11Error("A11 stage 1 is wired for the hazard_nav tasks %s, not %r" % (A.STAGE1_TASKS, task))
        problems = A.combination_problems(switches)
        for name, families in A.FAMILY_ONLY.items():
            if switches[name] != A.DEFAULTS[name]:
                problems.append("%s=%s has no hazard_nav carrier (defined for %s; not wired)"
                                % (name, switches[name], ", ".join(families)))
        if switches.get("curriculum", "off") != "off" and task not in A.CURRICULUM_TASKS:
            problems.append(A.curriculum_refusal(task))
        if switches.get("rw_astern_success_cap", "off") != "off" and task not in A.ASTERN_SUCCESS_CAP_TASKS:
            problems.append("rw_astern_success_cap is defined for the new-arrival tasks only, not %s" % task)
        problems.extend(A.route_problems(task, switches))
        problems.extend(A.kext_problems(task, switches, cfg.vehicle))        # the wamv table on the WAM-V only (12-21)
        if switches.get("rw_route", "off") != "off" and getattr(env, "_journal_reward_v3", False):
            problems.append("rw_route on with a reward version that pays its own gate milestone")
        if problems:
            raise A.A11Error("; ".join(problems))
        self.env = env
        self.switches = dict(switches)
        self.task, self.vessel = task, cfg.vehicle
        self.tiers5 = switches["rw_terminal"] == "tiers5"
        self.clock = switches["obs_clock"] == "on"
        self.dangerous = float(switches[A.DANGEROUS_FIELD])
        # kext_table (史进 12-15): v1 = the referee's pinned table (the rule before); bing = the 丙 table for every A11
        # line of the run (tiers5 end, verdict, score, charges, clock observation); the evaluation carries it
        self.kext_table = switches.get("kext_table", "v1")
        self.table = A.load_train_table(self.kext_table)
        # rw_mw (moving water reward 12-15, ledger 489c9177): dangerous 40 (the trainer passes dangerous_for(task,
        # switches) = 40; anything else is refused here so the ledger's crash value cannot drift)
        self.mw_on = switches.get("rw_mw", "off") != "off"
        if self.mw_on and self.dangerous != A.MW_DANGEROUS:
            raise A.A11Error("rw_mw needs the dangerous tier %g (ledger 489c9177), got %g"
                             % (A.MW_DANGEROUS, self.dangerous))
        # deadline uncap (owner decision 2026-11-26): under the v-next referee the lines are the table extreme and the
        # tiers5 end is not capped at the frozen deadline; v1 keeps the old lines (the env ends at the frozen deadline)
        self.uncapped = A.referee.selected_referee(cfg) == "vnext"
        self.control_dt = float(_control_dt(env))
        n, device = env.num_envs, env.device
        self.standard = torch.ones(n, dtype=torch.float64, device=device)
        self.extreme = torch.ones(n, dtype=torch.float64, device=device)
        self.deadline = torch.ones(n, dtype=torch.float64, device=device)
        self.lines = [None] * n
        # the referee lines exist for every hazard_nav task (LINES_UNAVAILABLE is empty); scripts/mix_d2_evidence.py reads
        # this like A11Family.has_lines (tasks/_shared/a11_family.py:187) - 4080 iceberg smoke 12-10 AttributeError
        self.has_lines = A.carrier_of_task(task) not in A.LINES_UNAVAILABLE
        self.astern_run = torch.zeros(n, dtype=torch.float64, device=device)
        self.astern_longest = torch.zeros(n, dtype=torch.float64, device=device)
        self.astern_limit = A.astern_limit_s(self.vessel)
        self.top_speed = A.top_speed_mps(self.vessel)
        self.astern_speed = A.ASTERN_SPEED_FRACTION * self.top_speed
        self.hull_length = A.hull_length_m(self.vessel)                       # stage 2: circling rule
        self.circle_fresh = torch.ones(n, dtype=torch.bool, device=device)
        self.circle_best = torch.zeros(n, dtype=torch.float64, device=device)
        self.circle_acc = torch.zeros(n, dtype=torch.float64, device=device)
        self.circle_prev_yaw = torch.zeros(n, dtype=torch.float64, device=device)
        self.circle_max_turns = torch.zeros(n, dtype=torch.float64, device=device)
        self.circled = torch.zeros(n, dtype=torch.bool, device=device)
        self.circle_h_now = torch.zeros(n, dtype=torch.float64, device=device)   # stage 3: rw_circle intensity
        self.circling_episodes = 0
        # stage 2: per-row outcome history, OFF (cap 0) unless an evaluation asks for it
        # (scripts/a11_eval_policy_io.py: the first episodes of every row = the evaluator's (env, ep) grid)
        self.history_cap = 0
        self.history = [[] for _ in range(n)]
        self.terminal_now = torch.zeros(n, dtype=torch.float32, device=device)
        self.last_outcome = [None] * n
        self.counts = {name: 0 for name in A.TIER_NAMES}
        self.episodes_started = 0
        self.inner = None
        self.reward_calls = 0
        self.astern_rows_abnormal = 0
        # ---- stage 3
        self.progress_on = switches["rw_progress_amp"] == "vnext"
        if switches["rw_progress_clawback"] == "safe_half":
            raise A.A11Error("rw_progress_clawback safe_half is docking only (D20261202-05)")
        self.clawback = switches["rw_progress_clawback"] == "on"
        self.time_on = switches["rw_time_cost"] == "vnext"
        self.obstacle_on = switches["rw_obstacle"] != "old"                  # vnext (spec 5.2) or hint1 / hint2
        self.hint_on = switches["rw_obstacle"] in ("hint1", "hint2")          # spec 19 / 21: ObstacleHint payment
        self.hint2_on = switches["rw_obstacle"] == "hint2"                    # spec 21: + the own-speed time zone
        self.astern_on = switches["rw_astern"] == "vnext"
        self.circle_on = switches["rw_circle"] == "on"
        self.astern_event_on = switches["rw_astern_event"] == "vnext"         # spec 17 (A11 v6)
        self.success_cap_on = switches.get("rw_astern_success_cap", "off") == "on"     # 史进 12-11
        self.terms_on = (self.progress_on or self.clawback or self.time_on or self.obstacle_on or self.astern_on
                         or self.circle_on or self.astern_event_on)
        if self.clawback and not self.progress_on:
            # the claw-back acts on the new potential Phi = 20 p only (the old potential's own terminal rule is the
            # legacy pbrs switch, untouched)
            raise A.A11Error("rw_progress_clawback on needs rw_progress_amp vnext (it acts on Phi = 20 p)")
        constants = TM.vessel_constants(self.vessel)
        self.constants = {k: v for k, v in constants.items() if k != "vertices_com"}
        self.stop_time = float(constants["stop_time_s"])
        # WAM-V conversion 12-21 (vessel_scale on; off = the small-boat constants, bit for bit; BlueBoat on = identity)
        self.vscale, self.vscale_run_ratio = None, 1.0
        self.lag_start_s, self.lag_margin_m, self.lag_rate = ROUTE.mw_lag_numbers()
        self.start_numbers, self.mw_num = ROUTE.start_numbers(), ROUTE.mw_numbers()
        self.jitter_slack_m = JITTER_SLACK_M
        if switches.get("vessel_scale", "off") == "on":
            self.vscale = A.vessel_scale.Scale(self.vessel, constants, TM.vessel_constants(A.REFERENCE_VEHICLE))
            if not self.vscale.ref:
                self.vscale_run_ratio = self.run_time_ratio_of_task()
            self.lag_start_s, self.lag_margin_m, self.lag_rate = ROUTE.mw_lag_numbers(self.vscale,
                                                                                      self.vscale_run_ratio)
            self.start_numbers, self.mw_num = ROUTE.start_numbers(self.vscale), ROUTE.mw_numbers(self.vscale)
            self.jitter_slack_m = self.vscale.metres(JITTER_SLACK_M)
        self.length_scale = float(constants["length_scale"])
        self.speed_div = TM.speed_divisor(switches["obs_speed_norm"], self.top_speed)
        self.yaw_div = TM.yaw_rate_divisor(switches["obs_yawrate_norm"], float(cfg.yaw_rate_obs_scale_rad_s),
                                           constants["r_max_rps"])
        self.motion_norm = (switches["obs_speed_norm"] != A.DEFAULTS["obs_speed_norm"]
                            or switches["obs_yawrate_norm"] != A.DEFAULTS["obs_yawrate_norm"])
        # obs_frames (spec 8, owner 2026-11-25: the moving basin only): the policy's own last ray frames, appended
        # after the 42 (+ clock) numbers; nothing below runs with obs_frames 1
        self.frames = int(switches.get("obs_frames", 1))
        self.frame_buffer = None
        self.frame_extra = 0
        if getattr(cfg, "a11_obs_frames_reproject", None) is not None:
            raise A.A11Error("the env cfg attribute a11_obs_frames_reproject (A11 v7) is replaced by the switch "
                             "obs_frames_reproject (A11 v8, 2026-11-27)")
        if self.frames != 1:
            if task not in A.FRAMES_TASKS:
                raise A.A11Error(A.frames_refusal(task))
            if int(cfg.ray_count) != A.FRAMES_RAY_COUNT:
                raise A.A11Error("obs_frames: the env has %d rays, the observation width assumes %d"
                                 % (int(cfg.ray_count), A.FRAMES_RAY_COUNT))
            # 2026-11-27 (controller): per-vessel frame offsets (terms.FRAME_OFFSETS_S) and the re-projection mode as
            # the switch obs_frames_reproject (default 'interp_fill'; trainer CLI --a11-obs-frames-reproject)
            mode = switches.get("obs_frames_reproject", TM.REPROJECT_MODES[0])
            offsets = TM.frame_offset_ticks(self.vessel, self.control_dt, switches["obs_frames_spacing"])
            self.frame_buffer = RayFrames(n, self.frames, offsets,
                                          int(cfg.ray_count), float(cfg.ray_max_range_m), device, mode=mode)
            self.frame_extra = self.frame_buffer.extra
        # A11 v14 per-episode ledger (record only; = a11_family's, GPT review of the six-task pack 2026-12-02)
        self.episode_ledger = []
        self.ledger_pending = []
        self.ledger_non_finite = 0
        self.ep_return = torch.zeros(n, dtype=torch.float64, device=device)
        self.ep_return_disc = torch.zeros(n, dtype=torch.float64, device=device)
        self.ep_ticks = torch.zeros(n, dtype=torch.float64, device=device)
        self.gamma_tick = None
        if self.progress_on or self.astern_event_on:      # spec 17 item 8: the refund is discount-compensated
            value = getattr(cfg, A.PROGRESS_GAMMA_FIELD, None)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0.0 < float(value) <= 1.0:
                raise A.A11Error("rw_progress_amp vnext / rw_astern_event vnext need cfg.%s in (0, 1] (the trainer "
                                 "sets the PPO discount ** (1 / hold ticks)); got %r" % (A.PROGRESS_GAMMA_FIELD, value))
            self.gamma_tick = float(value)
        # route (every A11 env: the circling rule reads it, owner answer 10)
        self.route_start = torch.ones(n, dtype=torch.float64, device=device)
        self.route_last = torch.ones(n, dtype=torch.float64, device=device)
        self.route_straight = torch.ones(n, dtype=torch.bool, device=device)
        self.route_held_now = torch.zeros(n, dtype=torch.bool, device=device)
        self.route_held_ticks = 0
        self.field = torch.full((n, 1, 1), math.inf, dtype=torch.float64, device=device)
        self.field_origin = torch.zeros((n, 2), dtype=torch.float64, device=device)
        self.field_cell = torch.ones(n, dtype=torch.float64, device=device)
        self.field_shape = torch.ones((n, 2), dtype=torch.long, device=device)
        self.fields_built = 0
        self.phi_prev = torch.zeros(n, dtype=torch.float64, device=device)
        # ---- curriculum (A11 v12; nothing below runs with curriculum off)
        self.curriculum_on = switches.get("curriculum", "off") == "on"
        self.book = None
        self.row_kind = [None] * n
        self.p_offset = torch.zeros(n, dtype=torch.float64, device=device)
        self.start_override = {}
        self.field_cache = {}                           # row -> (scenario id, field, origin, cell) (T-17 review)
        self.validating = False
        self.validation_first = [None] * n
        self.validation_started = 0
        self.validation_fallback_to_formal = 0          # validation rows with no valid curriculum point (T-17 review)
        self.validation_past_last_missed = 0            # validation rows whose iceberg easy search found no point
        if self.curriculum_on:
            mix = getattr(cfg, CUR.MIX_FIELD, CUR.DEFAULT_MIX)
            self.book = CUR.CurriculumBook(mix=mix, promote_on=switches["curriculum_promote_on"])
            self.curr_rng = torch.Generator(device="cpu")
            self.curr_rng.manual_seed(int(cfg.seed) * 1000003 + 1701)     # training starts only (fixed per run)
        self.astern_distance = torch.zeros(n, dtype=torch.float64, device=device)
        self.u_ground = torch.zeros(n, dtype=torch.float64, device=device)
        self.u_water = torch.zeros(n, dtype=torch.float64, device=device)
        self.astern_now = torch.zeros(n, dtype=torch.bool, device=device)   # the tick's astern sample (tier rule)
        self.astern_event = TM.AsternEvent(n, device=device)                 # spec 17
        self.direct = torch.ones(n, dtype=torch.float64, device=device)     # T_direct = route length / U_top
        # rw_mw adds its two terms to the books (the other runs keep the names and records of before)
        self.term_names = TERM_NAMES + (MW_TERM_NAMES if self.mw_on else ())
        self.ep_terms = {name: torch.zeros(n, dtype=torch.float64, device=device) for name in self.term_names}
        self.obstacle_detail = None
        self.d7_velocity_rows = 0
        self.hint = TM.ObstacleHint(n, self.hull_length, device=device)       # spec 19 (state kept even when off)
        self.hint2_tau_led = torch.zeros(n, dtype=torch.float64, device=device)  # spec 21 record (hint2 only)
        # ---- rw_route / route_starts (A11 v19, a11_route.py; nothing below runs with both off)
        self.route_on = switches.get("rw_route", "off") in ("on", "max", "pot_once")
        self.route_v2_line = {}                      # row -> the v2 limit line (new arrival tasks; None for old)
        # 2026-12-10: running-max progress, gate once, seal; pot_once (moving water 12-15) = max's gate once and sealed
        # field with the PLAIN-DIFFERENCE progress (route_pot) at the price a11_route.PROGRESS_POT
        self.route_max = switches.get("rw_route", "off") in ("max", "pot_once")
        self.route_pot = switches.get("rw_route", "off") == "pot_once"
        self.route_starts_on = switches.get("route_starts", "off") == "on"
        self.clock_offset = torch.zeros(n, dtype=torch.float64, device=device)     # s already on the clock at the start
        if self.route_on:
            # rw_route max: gaps narrower than the beam are sealed in the filled field (a11_route.seal_mask)
            self.route_seal_gap = float(env._journal_record.beam_m) if self.route_max else None
            self.phi_best = torch.zeros(n, dtype=torch.float64, device=device)   # max: the episode's best Phi so far
            self.route_price = ROUTE.PROGRESS_POT[task] if self.route_pot else ROUTE.PROGRESS[task]
            self.gate_price = ROUTE.GATE[task]         # the price of EACH gate
            self.gate_count = ROUTE.GATE_COUNT[task]   # 2026-12-10: fortress 2, moving basin 3 gates (a11_route.gates_of)
            g = max(1, self.gate_count)
            self.gate_paid = torch.zeros((n, g), dtype=torch.bool, device=device)  # max: the gates already paid
            self.hull_np = env._journal_vertices.detach().to("cpu", torch.float64).numpy()
            self.hull_reach = 0.95 * ROUTE.inner_radius(self.hull_np)
            self.gate_kinds = None                     # per gate "circle" / "circle_in" / "plane" (fixed per task)
            self.gate_radius = torch.zeros((n, g), dtype=torch.float64, device=device)
            self.gate_point = torch.zeros((n, g, 2), dtype=torch.float64, device=device)
            self.gate_normal = torch.zeros((n, g, 2), dtype=torch.float64, device=device)
            self.gates_held = torch.zeros((n, g), dtype=torch.bool, device=device)
            self.gate_held = torch.zeros(n, dtype=torch.bool, device=device)   # record: every gate held (= the one gate)
            self.gate_sum = torch.zeros(n, dtype=torch.float64, device=device)
            self.route_draws = {}                      # row -> (start, gate) of its running episode
            self.route_book = {"formal": 0, "route": 0, "intruder_formal": 0, "no_point": 0, "tries": 0, "tries_max": 0}
            self.route_outcomes = {}
            self.route_share = None                    # route-start share of an episode without intruders
            if task == "moving_basin":                 # 18 item 16: version 2 locked (the gates are its rows / disc)
                from .._shared import moving_basin_v2 as MB2
                if MB2.resolve_version() != 2:
                    raise A.A11Error("rw_route on the moving basin needs USVBENCH_MOVING_BASIN_VERSION=2 (18 item 16)")
        # ---- rw_mw (moving water reward 12-15; a11_route MW_*; nothing below runs with rw_mw off)
        if self.mw_on:
            if not (self.route_pot and self.route_starts_on and self.kext_table in A.KEXT_TABLES_ALL and self.circle_on
                    and self.obstacle_on and not self.hint_on and self.time_on):
                raise A.A11Error("rw_mw: the combination of ledger 489c9177 is incomplete (combination_problems)")
            k_max = 1
            self.mw_lag_paid = torch.zeros(n, dtype=torch.float64, device=device)
            self.mw_total = torch.ones(n, dtype=torch.float64, device=device)      # R0 - goal radius (formal)
            self.mw_gap_prev = torch.zeros(n, dtype=torch.float64, device=device)
            self.mw_guide_prev = torch.zeros(n, dtype=torch.float64, device=device)
            self.mw_goal_r = torch.zeros(n, dtype=torch.float64, device=device)
            self.mw_gap_fresh = torch.ones(n, dtype=torch.bool, device=device)     # the first tick sets Phi_gap, pays 0
            self.mw_face = torch.zeros((n, ROUTE.MW_GAP_ROWS), dtype=torch.float64, device=device)   # near face along n
            self.mw_n = torch.zeros((n, 2), dtype=torch.float64, device=device)
            self.mw_t = torch.zeros((n, 2), dtype=torch.float64, device=device)    # lateral axis (-n_y, n_x)
            self.mw_limit = torch.zeros(n, dtype=torch.float64, device=device)     # |gap centre line| allowed
            self.mw_period = torch.ones(n, dtype=torch.float64, device=device)
            self.mw_slots = torch.zeros((n, ROUTE.MW_GAP_ROWS, k_max), dtype=torch.long, device=device)
            self.mw_slot_on = torch.zeros((n, ROUTE.MW_GAP_ROWS, k_max), dtype=torch.bool, device=device)
            self.mw_kind = {}                          # row -> its start kind (a11_route.MW_START_KINDS)
            self.mw_book = {kind: 0 for kind in ROUTE.MW_START_KINDS}

    # ---------------------------------------------------------------- binding
    def bind_rewards(self):
        """Wrap the env's bound reward (called by _journal_init after the version binding). Under rw_terminal old
        with no stage-3 reward switch the wrapper returns the bound reward's own tensor unchanged and only COUNTS the
        referee outcome of every finished episode (B05 reports the outcome counts of both arms)."""
        self.inner = self.env._get_rewards
        self.env._get_rewards = self.rewards

    # ---------------------------------------------------------------- reset
    def reset_rows(self, ids, ordinals, scenarios, base_deadlines=None):
        """Lines of the new episodes; returns the twin deadlines (tiers5: the applied extreme time; otherwise
        ``base_deadlines``, the env's runtime caps = the frozen deadlines under v1, or the scenario deadlines)."""
        env = self.env
        mixture = getattr(getattr(env, "_conditions", None), "training_mixture", None)
        resolved = getattr(env.cfg, "journal_conditions", None)
        bases = [float(s.deadline_s) for s in scenarios] if base_deadlines is None else list(base_deadlines)
        deadlines = []
        reset_index = torch.as_tensor([int(i) for i in ids], dtype=torch.long, device=self.ep_ticks.device)
        self.ep_return[reset_index] = 0.0                   # the per-episode ledger sums start clean
        self.ep_return_disc[reset_index] = 0.0
        self.ep_ticks[reset_index] = 0.0
        for i, ordinal, scenario, base in zip(ids, ordinals, scenarios, bases):
            components = A.components_for(mixture, i, ordinal, resolved=resolved)
            lines = A.episode_lines(self.task, self.vessel, float(scenario.deadline_s), components, self.table,
                                    uncapped=self.uncapped)
            if self.tiers5:
                deadline = A.extreme_deadline(lines["extreme_time_s"], scenario.deadline_s, self.control_dt,
                                              uncapped=self.uncapped)
            else:
                deadline = float(base)
            lines["episode_deadline_s"] = deadline
            self.lines[int(i)] = lines
            if self.route_on:                         # 2026-12-10: the new tasks' arrival (06 rule) needs the v2 line
                if self.kext_table in A.KEXT_TABLES_ALL:       # bing, or the WAM-V table (12-21), wired the same
                    # 史进 12-15 (丙): 65 / 60 / 50 at T_direct / T_std / T_ext of the 丙 table, nothing after T_ext
                    # (the episode ends there: no success later); the 50 point is the run's own T_ext
                    self.route_v2_line[int(i)] = float(lines["extreme_time_s"])
                else:
                    self.route_v2_line[int(i)] = (ROUTE.v2_line_s(self.task, lines, components)
                                                  if ROUTE.arrival_family(self.task) == "new" else None)
            override = self.start_override.get(int(i))
            # circling sample 0 = the spawn yaw (the curriculum start's yaw when it moved the start)
            self.circle_prev_yaw[int(i)] = float(scenario.start_yaw if override is None else override[2])
            self.standard[int(i)] = float(lines["standard_time_s"])
            self.extreme[int(i)] = float(lines["extreme_time_s"])
            self.direct[int(i)] = float(lines["route_length_m"]) / self.top_speed    # spec 1: T_direct = L / U
            self.deadline[int(i)] = deadline
            deadlines.append(deadline)
        self.write_routes(ids, scenarios)
        if self.curriculum_on:
            self.write_start_offsets(ids, scenarios)
        if self.route_on:
            deadlines = self.route_reset(ids, scenarios, deadlines)
        index = torch.as_tensor(list(ids), dtype=torch.long, device=self.astern_run.device)
        self.astern_run[index] = 0.0
        self.astern_longest[index] = 0.0
        self.circle_fresh[index] = True
        self.circle_acc[index] = 0.0
        self.circle_max_turns[index] = 0.0
        self.circled[index] = False
        self.circle_h_now[index] = 0.0
        self.phi_prev[index] = 0.0                    # p = 0 at the official start (R = R0 there by construction)
        if self.route_on:                             # rw_route: Phi of the actual start (only the rest of the way pays)
            self.phi_prev[index] = self.route_phi(self.route_last)[index]
            self.phi_best[index] = self.phi_prev[index]
        self.astern_distance[index] = 0.0
        self.astern_now[index] = False
        self.astern_event.reset(index)
        self.hint.reset(index)
        self.hint2_tau_led[index] = 0.0
        self.route_held_now[index] = False
        if self.mw_on:
            self.mw_lag_paid[index] = 0.0
            self.mw_gap_prev[index] = 0.0
            self.mw_guide_prev[index] = 0.0
            self.mw_gap_fresh[index] = True
        for name in self.term_names:
            self.ep_terms[name][index] = 0.0
        if self.validating:
            self.validation_started += len(deadlines)          # never in the training books
        else:
            self.episodes_started += len(deadlines)
        return deadlines

    def run_time_ratio_of_task(self, route_m=130.7):
        """(T_std - dwell) of this vessel / of the BlueBoat on the same route scaled by s (vessel_scale.run_time_ratio; the
        task's on-time line k_std x L / U_top + dwell, both vessels on this run's table). The moving basin has no dwell, so
        the ratio is s x U_top(ref) / U_top (4.478 x 3.0003 / 2.2590 = 5.947) whatever the route length (``route_m`` only
        matters when a dwell exists)."""
        VS, ref = A.vessel_scale, A.REFERENCE_VEHICLE
        dwell = A.referee.DWELL_S.get(A.referee.task_key(self.task), 0.0)
        k_std = A.referee.k_standard(self.task, self.table)
        t_std = k_std * route_m / A.referee.U_TOP_MPS[A.referee.vessel_key(self.vessel)] + dwell
        t_std_ref = k_std * (route_m / self.vscale.s) / A.referee.U_TOP_MPS[A.referee.vessel_key(ref)] + dwell
        return VS.run_time_ratio(t_std, t_std_ref, dwell)

    # ---------------------------------------------------------------- rw_route / route_starts (A11 v19)
    def route_phi(self, remaining):
        return self.route_price * (1.0 - remaining / self.route_start.clamp_min(1.0e-9))

    def route_draw_starts(self, ids, ordinals, scenarios, starts, yaws):
        """Draw every reset row's start (a11_route.draw_start) into ``starts`` / ``yaws`` (in place); returns the speeds."""
        from .journal_hazard_nav import quarter_turn_xy
        mixture = getattr(getattr(self.env, "_conditions", None), "training_mixture", None)
        speeds = np.zeros(len(ids), dtype=np.float64)
        book = self.route_book
        intruders = ROUTE.intruder_components(self.task)
        if self.route_share is None:
            # the share of ALL episodes is 1 - formal share: the other episodes make up for the intruder ones
            names = [] if mixture is None else [mixture.component(e, o).split(".")[0] for e in range(64) for o in range(60)]
            clean = sum(name not in intruders for name in names)
            formal = ROUTE.MW_START_SHARES[0] if self.mw_on else ROUTE.formal_share(self.task)
            self.route_share = (1.0 - formal) * (len(names) / clean if names else 1.0)
            book["share_without_intruders"] = round(self.route_share, 4)
        segments = ROUTE.STARTS_SEGMENTS.get(self.task)
        for row, (i, ordinal, scenario) in enumerate(zip(ids, ordinals, scenarios)):
            i = int(i)
            self.start_override.pop(i, None)
            self.field_cache.pop(i, None)
            if self.mw_on:
                self.mw_kind[i] = "formal"
            rng = np.random.default_rng([int(getattr(self.env.cfg, "seed", 0) or 0), 20261209, i, int(ordinal)])
            intruder = mixture is not None and mixture.component(i, int(ordinal)).split(".")[0] in intruders
            if intruder:
                book["intruder_formal"] += 1
                if self.mw_on:
                    self.mw_book["formal"] += 1
                continue
            u = float(rng.random())
            if u >= self.route_share:
                book["formal"] += 1
                if self.mw_on:
                    self.mw_book["formal"] += 1
                continue
            if self.mw_on:
                # rw_mw (ledger 3.5): the non-formal kinds in the ratio 25 : 20 : 10 : 5 of the same draw u
                kind = ROUTE.mw_pick_kind(ROUTE.MW_START_SHARES[0] + u / self.route_share
                                          * (1.0 - ROUTE.MW_START_SHARES[0]))
                start = self.mw_draw_start(i, rng, scenario, kind)
                self.mw_book[kind] += 1
                if start is None:                    # the formal start, counted
                    book["no_point"] += 1
                    book["tries"] += ROUTE.TRIES
                    book.setdefault("mw_no_point", {k: 0 for k in ROUTE.MW_START_KINDS})[kind] += 1
                    continue
                self.mw_kind[i] = kind
                book["route"] += 1
                book["tries"] += start[5]
                book["tries_max"] = max(book["tries_max"], start[5])
                starts[row], yaws[row], speeds[row] = start[:2], start[2], start[3]
                self.start_override[i] = (start[0], start[1], start[2], start[3], start[4],
                                          float(rng.uniform(*ROUTE.CLOCK_FACTOR)))
                continue
            built = self.scenario_field(scenario)
            if built is not None:
                self.field_cache[i] = (id(scenario),) + built
            line = self.route_polyline(scenario)
            if self.gate_count > 1 or segments:       # 2026-12-10 tasks: every gate, strict sides
                gate = ROUTE.gates_of(self.task, scenario, quarter_turn_xy)
            else:
                gate = ROUTE.gate_of(self.task, scenario, quarter_turn_xy)
            arc = avoid = region = None
            if segments:
                seg = int(rng.integers(segments))
                arc = ROUTE.segments_of(self.task, scenario, quarter_turn_xy, line)[seg]
                book.setdefault("segments", [0] * segments)[seg] += 1
                if self.task == "fortress":
                    region = seg  # FO-P2: the whole hull belongs in the selected region
                else:
                    native = list(scenario.native_slots)
                    avoid = (np.asarray(scenario.centers)[native], np.asarray(scenario.radii)[native])
            if built is None:                          # no static slot: the straight line (scatter always has some)
                goal = np.asarray(scenario.goal_xy, dtype=np.float64)
                remaining = lambda xy: float(np.hypot(*(goal - np.asarray(xy, dtype=np.float64))))  # noqa: E731
            else:
                remaining = lambda xy: _bilinear_np(built[0], built[1], built[2], xy)  # noqa: E731
            start = ROUTE.draw_start(rng, line, scenario, self.hull_np, gate, remaining, arc=arc, avoid=avoid, region=region,
                                     numbers=self.start_numbers)
            if start is None:                        # the formal start, counted
                book["no_point"] += 1
                book["tries"] += ROUTE.TRIES
                continue
            book["route"] += 1
            book["tries"] += start[5]
            book["tries_max"] = max(book["tries_max"], start[5])
            starts[row], yaws[row], speeds[row] = start[:2], start[2], start[3]
            self.start_override[i] = (start[0], start[1], start[2], start[3], start[4],
                                      float(rng.uniform(*ROUTE.CLOCK_FACTOR)))
        return speeds

    def mw_draw_start(self, i, rng, scenario, kind):
        """rw_mw: one row's start of ``kind`` (a11_route.MW_START_KINDS, not formal): (x, y, yaw, speed, R, tries) or
        None. seg0 / seg1 / seg2 = the route-start segments of before (between the rows, row 2 - disc, after the disc;
        speed U(0, 2), heading +-30 deg, CLEARANCE_M from every mover); pre_row1 (ledger 3.5) = the bow 1..3 m before
        row 1's near face, lateral +-2 m, heading +-20 deg, speed U(0.5, 1.5) forward; CLEARANCE_M from the walls and
        the movers of row 2 and the disc; row 1's movers are kept off by the bow gap (>= 1 m)."""
        from .journal_hazard_nav import quarter_turn_xy
        built = self.scenario_field(scenario)
        if built is not None:
            self.field_cache[i] = (id(scenario),) + built
        line = self.route_polyline(scenario)
        gates = ROUTE.gates_of(self.task, scenario, quarter_turn_xy)
        if built is None:
            goal = np.asarray(scenario.goal_xy, dtype=np.float64)
            remaining = lambda xy: float(np.hypot(*(goal - np.asarray(xy, dtype=np.float64))))  # noqa: E731
        else:
            remaining = lambda xy: _bilinear_np(built[0], built[1], built[2], xy)  # noqa: E731
        native = list(scenario.native_slots)
        centers = np.asarray(scenario.centers)[native]
        radii = np.asarray(scenario.radii)[native]
        num = self.mw_num
        if kind == "near_goal":
            total = float(np.hypot(*np.diff(line, axis=0).T).sum())
            far = float(scenario.goal_radius_m) + num["near_edge_m"][1]
            return ROUTE.draw_start(rng, line, scenario, self.hull_np, gates, remaining, arc=(total - far, total),
                                    avoid=(centers, radii), speed_range=num["near_speed_mps"],
                                    goal_edge=num["near_edge_m"], numbers=self.start_numbers)
        if kind != "pre_row1":
            seg = int(kind[3:])
            arc = ROUTE.segments_of(self.task, scenario, quarter_turn_xy, line)[seg]
            return ROUTE.draw_start(rng, line, scenario, self.hull_np, gates, remaining, arc=arc,
                                    avoid=(centers, radii), numbers=self.start_numbers)
        moving = scenario.layout.extras["moving"]
        (x1, r1) = ROUTE.moving_layers(scenario.layout)[0]
        params = np.asarray(moving["params"], dtype=np.float64)
        row1 = [j for j, s in enumerate(native) if abs(float(params[s, 0]) - x1) < 1.0e-9]
        keep = [j for j in range(len(native)) if j not in set(row1)]
        k = int(scenario.quarter_turns)
        normal = quarter_turn_xy(np.array((1.0, 0.0)), k)
        normal = normal / np.hypot(*normal)
        face = quarter_turn_xy(np.array((x1 - r1, 0.0)), k)
        # the arc window: every route point whose bow could be 1..3 m before the face (the draw rejects the rest)
        along = (np.asarray(line, dtype=np.float64) - quarter_turn_xy(np.zeros(2), k)) @ normal
        legs = np.hypot(*np.diff(line, axis=0).T)
        ends = np.concatenate(([0.0], np.cumsum(legs)))

        def arc_at(xv):                              # first arc length where the route's along-row-normal x is xv
            if xv <= along[0]:
                return 0.0
            for j in range(len(legs)):
                a, b = along[j], along[j + 1]
                if (a - xv) * (b - xv) <= 0.0 and a != b:
                    return float(ends[j] + legs[j] * (xv - a) / (b - a))
            raise RuntimeError("rw_mw: the moving basin route never reaches x = %.3f" % xv)
        reach = float(np.hypot(self.hull_np[:, 0], self.hull_np[:, 1]).max())
        arc = (arc_at(x1 - r1 - num["pre_gap_m"][1] - reach - self.jitter_slack_m),
               arc_at(x1 - r1 - num["pre_gap_m"][0]))
        return ROUTE.draw_start(rng, line, scenario, self.hull_np, gates, remaining, arc=arc,
                                avoid=(centers[keep], radii[keep]), heading_rad=ROUTE.MW_PRE_HEADING_RAD,
                                speed_range=num["pre_speed_mps"], numbers=self.start_numbers,
                                bow_gap=((float(face[0]), float(face[1])), (float(normal[0]), float(normal[1])),
                                         num["pre_gap_m"][0], num["pre_gap_m"][1]))

    def route_reset(self, ids, scenarios, deadlines):
        """After write_routes: the filled field, the gate and the clock of every reset row; returns the deadlines counted from
        the start."""
        from .journal_hazard_nav import quarter_turn_xy
        out = []
        for i, scenario, deadline in zip(ids, scenarios, deadlines):
            i = int(i)
            slots = list(scenario.static_slots)
            if slots:
                h, w = int(self.field_shape[i, 0]), int(self.field_shape[i, 1])
                filled = ROUTE.filled_field(self.field[i, :h, :w].detach().to("cpu").numpy(),
                                            self.field_origin[i].detach().to("cpu").numpy(), float(self.field_cell[i]),
                                            np.asarray(scenario.centers)[slots], np.asarray(scenario.radii)[slots],
                                            self.hull_reach, seal_gap_m=self.route_seal_gap)
                self.field[i, :h, :w] = torch.as_tensor(filled, dtype=torch.float64, device=self.field.device)
            override = self.start_override.get(i)
            offset = 0.0
            x, y, yaw = float(scenario.start_xy[0]), float(scenario.start_xy[1]), float(scenario.start_yaw)
            if override is not None:
                x, y, yaw, _, remaining, factor = override
                done = min(1.0, max(0.0, 1.0 - remaining / float(self.route_start[i])))
                offset = done * float(self.direct[i]) * factor
                offset = round(offset / self.control_dt) * self.control_dt
                self.route_last[i] = remaining
            self.clock_offset[i] = offset
            out.append(float(deadline) - offset)
            if self.task == "moving_basin":            # 18 item 16: the version and the layout's mover speed, recorded
                moving = scenario.layout.extras["moving"]
                book = self.route_book.setdefault("moving_basin", {"versions": [], "layout_mover_speed_mps": []})
                version = int(moving.get("moving_basin_version", 1))
                speeds = sorted({round(float(moving["params"][s][5]), 9) for s in moving["base_slots"]})
                top = float(moving["top_speed_m_s"])
                ratios = sorted({round(float(moving["params"][s][5]) / top, 9) for s in moving["base_slots"]})
                if version != 2:
                    raise A.A11Error("rw_route: a moving basin scenario of version %d (18 item 16 locks version 2)"
                                     % version)
                book.setdefault("mover_speed_over_top", [])
                for name, values in (("versions", [version]), ("layout_mover_speed_mps", speeds),
                                     ("mover_speed_over_top", ratios)):
                    book[name] = sorted(set(book[name]) | set(values))
            gates = ROUTE.gates_of(self.task, scenario, quarter_turn_xy)
            hull = ROUTE.hull_at(self.hull_np, x, y, yaw)
            held = [ROUTE.past_gate(g, hull) for g in gates] or [False]
            if gates:
                self.gate_kinds = tuple(g[0] for g in gates)
                for k, gate in enumerate(gates):
                    if gate[0] in ("circle", "circle_in"):
                        self.gate_radius[i, k] = gate[1]
                    else:
                        self.gate_point[i, k] = torch.tensor(gate[1], dtype=torch.float64)
                        self.gate_normal[i, k] = torch.tensor(gate[2], dtype=torch.float64)
            self.gates_held[i] = torch.tensor(held, dtype=torch.bool)
            self.gate_held[i] = all(held)
            self.gate_paid[i] = torch.tensor(held, dtype=torch.bool)   # max: a gate the start is past is not paid (as on)
            self.gate_sum[i] = 0.0
            kind = "formal" if override is None else "past_gate" if any(held) else "route"
            if self.mw_on:
                kind = self.mw_kind.get(i, "formal") if override is not None else "formal"
                self.mw_reset_row(i, scenario, quarter_turn_xy)
            self.route_draws[i] = (kind, offset)
        return out

    def mw_reset_row(self, i, scenario, turn):
        """rw_mw: the row's lag total (R0 - goal radius, R0 = the FORMAL start's route) and the gap geometry of rows 1
        and 2 (env-local): the row normal n (= the gates' normal) and lateral axis t = (-n_y, n_x), each row's near face
        along n (layer x - layer radius), its mover slots (storage slots = layout slots), the row period P and the
        largest allowed |gap centre line| = basin half width - wall pillar radius - half beam - 0.25 m."""
        layout = scenario.layout
        moving = layout.extras["moving"]
        params = np.asarray(moving["params"], dtype=np.float64)
        layers = ROUTE.moving_layers(layout)[:ROUTE.MW_GAP_ROWS]
        k = int(scenario.quarter_turns)
        normal = turn(np.array((1.0, 0.0)), k)
        normal = normal / np.hypot(*normal)
        disc = int(moving.get("disc_slot", -1))
        rows = [[int(s) for s in moving["base_slots"] if int(s) != disc and abs(float(params[s, 0]) - x) < 1.0e-9]
                for x, _ in layers]
        width = max(len(r) for r in rows)
        if width > self.mw_slots.shape[2]:
            grown = torch.zeros((self.mw_slots.shape[0], ROUTE.MW_GAP_ROWS, width), dtype=torch.long,
                                device=self.mw_slots.device)
            grown_on = torch.zeros(grown.shape, dtype=torch.bool, device=self.mw_slots.device)
            grown[:, :, :self.mw_slots.shape[2]] = self.mw_slots
            grown_on[:, :, :self.mw_slots.shape[2]] = self.mw_slot_on
            self.mw_slots, self.mw_slot_on = grown, grown_on
        self.mw_slots[i] = 0
        self.mw_slot_on[i] = False
        for r, slots in enumerate(rows):
            if len(slots) < 2:
                raise RuntimeError("rw_mw: moving basin row %d has %d movers" % (r + 1, len(slots)))
            self.mw_slots[i, r, :len(slots)] = torch.as_tensor(slots, dtype=torch.long)
            self.mw_slot_on[i, r, :len(slots)] = True
            self.mw_face[i, r] = float(layers[r][0] - layers[r][1])
        origin = turn(np.zeros(2), k)
        if float(np.hypot(*origin)) > 1.0e-9:
            raise RuntimeError("rw_mw: the quarter turn moved the layout origin")
        self.mw_n[i] = torch.as_tensor(normal, dtype=torch.float64)
        self.mw_t[i] = torch.as_tensor((-normal[1], normal[0]), dtype=torch.float64)
        p = layout.params
        half_beam = float(self.env._journal_record.geometry.lateral_half_extent_m)
        self.mw_limit[i] = (float(p["basin_half_width_m"]) - float(p["perimeter_radius_m"]) - half_beam
                            - self.mw_num["gap_wall_margin_m"])
        self.mw_period[i] = float(moving["row_period_m"])
        self.mw_total[i] = float(self.route_start[i]) - float(scenario.goal_radius_m)
        self.mw_goal_r[i] = float(scenario.goal_radius_m)

    def mw_guide_phi(self):
        """rw_mw v2: [n] the goal guide of this tick (a11_route.mw_guide_phi): the COM's straight distance to the goal circle's
        edge, counted once row 2 is passed (its line is latched in gate_paid)."""
        env = self.env
        gap = env.robot.data.root_link_pose_w[:, :2].to(torch.float64) - env.target_pos[:, :2].to(torch.float64)
        edge = (torch.linalg.vector_norm(gap, dim=-1) - self.mw_goal_r).clamp_min(0.0)
        phi = ROUTE.MW_GUIDE_A * (1.0 - edge / self.mw_num["guide_d_m"]).clamp(min=0.0, max=1.0)
        return torch.where(self.gate_paid[:, 1], phi, torch.zeros_like(phi))

    def mw_gap_phi(self):
        """rw_mw: [n] the gap-alignment potential of this tick = sum over rows 1, 2 of a11_route.mw_gap_phi_row, with
        the movers at their current positions (env.obstacle_centers, world -> env-local), the hull at the current pose
        (the bow = the hull's most forward point along n) and the COM's lateral coordinate."""
        env = self.env
        origins = env.scene.env_origins[:, :2].to(torch.float64)
        pose = env.robot.data.root_link_pose_w
        local = pose[:, :2].to(torch.float64) - origins
        yaw = _yaw_from_quat(pose[:, 3:7]).to(torch.float64)
        v = env._journal_vertices.to(torch.float64)
        c, s = torch.cos(yaw).unsqueeze(-1), torch.sin(yaw).unsqueeze(-1)
        hx = local[:, 0:1] + c * v[:, 0] - s * v[:, 1]
        hy = local[:, 1:2] + s * v[:, 0] + c * v[:, 1]
        n, t = self.mw_n, self.mw_t
        bow = (hx * n[:, 0:1] + hy * n[:, 1:2]).amax(-1)                              # [n]
        d = self.mw_face - bow.unsqueeze(-1)                                         # [n, rows]
        w = (1.0 - d / self.mw_num["gap_d_m"]).clamp(min=0.0, max=1.0)
        com_lat = (local * t).sum(-1)                                                # [n]
        rows = torch.arange(env.num_envs, device=local.device).view(-1, 1, 1).expand_as(self.mw_slots)
        centres = env.obstacle_centers[rows, self.mw_slots, :2].to(torch.float64) - origins.view(-1, 1, 1, 2)
        lat = (centres * t.view(-1, 1, 1, 2)).sum(-1)                                # [n, rows, K]
        lat = torch.where(self.mw_slot_on, lat, torch.full_like(lat, math.inf))
        lat = torch.sort(lat, dim=-1).values
        mids = 0.5 * (lat[..., 1:] + lat[..., :-1])
        good = torch.isfinite(mids) & (mids.abs() <= self.mw_limit.view(-1, 1, 1))
        e = torch.where(good, (mids - com_lat.view(-1, 1, 1)).abs(), torch.full_like(mids, math.inf)).amin(-1)
        a = (1.0 - e / (0.5 * self.mw_period.view(-1, 1))).clamp(min=0.0)            # inf -> 0
        a = torch.where(torch.isfinite(e), a, torch.zeros_like(a))
        passed = self.gate_paid[:, :ROUTE.MW_GAP_ROWS]
        phi = torch.where(passed, torch.full_like(w, ROUTE.MW_GAP_A), ROUTE.MW_GAP_A * w * a)
        return phi.sum(-1)

    def gate_now(self):
        """[n, gates] bool: the whole hull on the goal's side of each gate."""
        env = self.env
        pose = env.robot.data.root_link_pose_w
        local = pose[:, :2].to(torch.float64) - env.scene.env_origins[:, :2].to(torch.float64)
        yaw = _yaw_from_quat(pose[:, 3:7]).to(torch.float64)
        v = env._journal_vertices.to(torch.float64)
        c, s = torch.cos(yaw).unsqueeze(-1), torch.sin(yaw).unsqueeze(-1)
        x = local[:, 0:1] + c * v[:, 0] - s * v[:, 1]
        y = local[:, 1:2] + s * v[:, 0] + c * v[:, 1]
        out = []
        for k, kind in enumerate(self.gate_kinds):
            if kind == "circle":
                out.append((torch.hypot(x, y) > self.gate_radius[:, k:k + 1]).all(-1))
            elif kind == "circle_in":
                out.append((torch.hypot(x, y) < self.gate_radius[:, k:k + 1]).all(-1))
            else:
                side = ((x - self.gate_point[:, k, 0:1]) * self.gate_normal[:, k, 0:1]
                        + (y - self.gate_point[:, k, 1:2]) * self.gate_normal[:, k, 1:2])
                out.append((side > 0.0).all(-1))
        return torch.stack(out, dim=-1)

    # ---------------------------------------------------------------- curriculum (A11 v12, spec 10)
    def route_polyline(self, scenario):
        """The layout's witness polyline (formal start -> goal) in the env frame (quarter-turned like d7_route)."""
        from .journal_hazard_nav import quarter_turn_xy
        verts = np.asarray(scenario.layout.witness.vertices_m, dtype=np.float64)
        return quarter_turn_xy(verts, int(scenario.quarter_turns))

    def gate_arc(self, scenario, route):
        """Arc length along ``route`` to the first compulsory gate's midpoint (None without a compulsory gate)."""
        from .journal_hazard_nav import quarter_turn_xy
        gates = [g for g in scenario.layout.gates if g.kind == "compulsory"]
        if not gates:
            return None
        mid = quarter_turn_xy(np.asarray(gates[0].midpoint_m, dtype=np.float64), int(scenario.quarter_turns))
        return CUR.polyline_arc(route, (float(mid[0]), float(mid[1])))

    def start_clearance(self, scenario):
        """The clearance a curriculum start keeps: the layout's planning margin (the witness route's own margin)."""
        return float(scenario.layout.params.get("planning_margin_m", CUR.START_MIN_CLEARANCE_M))

    def start_ok(self, scenario, x, y, yaw):
        """A curriculum start keeps start_clearance() from every static disk (hull polygon) and lies in bounds."""
        from . import journal_hazard_nav as J
        b = scenario.bounds
        if not (b[0] < x < b[1] and b[2] < y < b[3]):
            return False
        slots = list(scenario.static_slots)
        if not slots:
            return True
        env = self.env
        dev = env._journal_vertices.device
        f64 = dict(dtype=torch.float64, device=dev)
        centers = torch.as_tensor(np.asarray(scenario.centers)[slots], **f64).unsqueeze(0)
        radii = torch.as_tensor(np.asarray(scenario.radii)[slots], **f64).unsqueeze(0)
        mask = torch.ones(radii.shape, dtype=torch.bool, device=dev)
        clearance = J.polygon_clearance(torch.tensor([[x, y]], **f64), torch.tensor([yaw], **f64),
                                        env._journal_vertices.to(torch.float64), centers, radii, mask)
        return float(clearance[0]) >= self.start_clearance(scenario)

    def curriculum_starts(self, ids, scenarios, starts, yaws):
        """Draw (training) or fix (validation: the current stage) the start kind of every reset row and write the
        curriculum starts into ``starts`` [count, 2] / ``yaws`` [count] (numpy, env-local, in place)."""
        book = self.book
        ids = [int(i) for i in ids]
        draws = torch.rand(len(ids), generator=self.curr_rng).tolist() if not self.validating else None
        for row, (i, scenario) in enumerate(zip(ids, scenarios)):
            kind = book.stage if self.validating else CUR.draw_kind(draws[row], book.stage, book.mix)
            self.row_kind[i] = kind
            self.start_override.pop(i, None)
            self.field_cache.pop(i, None)
            if not self.validating:
                book.record_start(kind)
            if kind == CUR.KIND_FULL:
                continue
            route = self.route_polyline(scenario)
            remaining = CUR.start_remaining(self.task, kind, route, self.gate_arc(scenario, route), self.hull_length)
            # GPT review 2026-12-02: a start must also be finite in the row's geodesic field (the field is built
            # here once and reused by write_routes); an iceberg point next to a berg passed the hull clearance but
            # sat on an infinite field cell and the reset raised
            built = self.scenario_field(scenario)
            self.field_cache[i] = (id(scenario),) + built if built is not None else None

            def valid(r):
                x, y, heading = CUR.polyline_point(route, r)
                return self.start_ok(scenario, x, y, heading) and (built is None or math.isfinite(
                    _bilinear_np(built[0], built[1], built[2], np.asarray((x, y), dtype=np.float64))))

            if kind == 0 and self.task in CUR.PAST_LAST_TASKS:     # D20261202-03: past the last berg first
                # from the rule's point toward the goal: the first valid point with no berg left before the goal;
                # none -> the ordinary back-off from the rule's point below
                r = remaining
                while r > CUR.START_FORWARD - 1e-9:
                    px, py = CUR.polyline_point(route, r)[:2]
                    if self.past_last(scenario, px, py) and self.outside_goal(scenario, px, py) and valid(r):
                        remaining = r
                        break
                    r -= CUR.START_FORWARD
                else:
                    if self.validating:                         # T-17 GPT round 2: counted on the arena too
                        self.validation_past_last_missed += 1
                    else:
                        book.past_last_missed = getattr(book, "past_last_missed", 0) + 1
            moved = False
            while remaining < 1.0 - 1e-9:
                if valid(remaining):
                    break
                x, y, heading = CUR.polyline_point(route, remaining)
                moved = True
                remaining = min(1.0, remaining + CUR.START_BACKOFF)
            x, y, heading = CUR.polyline_point(route, remaining)
            if moved and not self.validating:
                book.fallbacks[kind] += 1
            if remaining >= 1.0 - 1e-9:                 # no valid point left: the formal start
                # GPT review: the episode starts at the formal start, so it is a 'full' episode for the training
                # screen and the books (the drawn kind is still counted in fallback_to_formal)
                if self.validating:
                    self.validation_fallback_to_formal += 1
                else:
                    book.fallback_to_formal[kind] += 1
                self.row_kind[i] = CUR.KIND_FULL
                continue
            starts[row, 0], starts[row, 1], yaws[row] = x, y, heading
            self.start_override[i] = (float(x), float(y), float(heading), kind, float(remaining))

    def write_start_offsets(self, ids, scenarios):
        """p0 = p at the curriculum start of every reset row (0 for a formal start); R0 stays the formal one."""
        for i, scenario in zip(ids, scenarios):
            i = int(i)
            override = self.start_override.get(i)
            if override is None:
                self.p_offset[i] = 0.0
                continue
            xy = np.asarray(override[:2], dtype=np.float64)
            if bool(self.route_straight[i]):
                r = float(np.hypot(*(np.asarray(scenario.goal_xy, dtype=np.float64) - xy)))
            else:
                h, w = int(self.field_shape[i, 0]), int(self.field_shape[i, 1])
                field = self.field[i, :h, :w].detach().to("cpu").numpy()
                r = _bilinear_np(field, self.field_origin[i].detach().to("cpu").numpy(), float(self.field_cell[i]),
                                 xy)
            if not math.isfinite(r):
                raise RuntimeError("A11 curriculum: the start of row %d is not finite in its geodesic field" % i)
            p0 = min(1.0, max(0.0, 1.0 - r / max(float(self.route_start[i]), 1.0e-9)))
            self.p_offset[i] = p0
            self.route_last[i] = r
            self.start_override[i] = override + (r, p0)

    def validation_limits(self, factor):
        """D20261201-04 supplement 3 (2): per row, the validation episode's time limit (s) = factor x the standard time
        of the route still to go from its start = factor x T_std(formal) x (1 - p0) (promotion only)."""
        rem = (1.0 - self.p_offset).clamp(min=0.0, max=1.0)
        return (float(factor) * self.standard * rem).detach().to("cpu").tolist()

    def begin_validation(self):
        if not self.curriculum_on:
            raise A.A11Error("a validation needs curriculum on")
        if self.validating:
            raise A.A11Error("a validation is already running")
        self.validating = True
        self.validation_first = [None] * int(self.env.num_envs)

    def end_validation(self):
        """The first validation episode's outcome of every row (None where it did not finish); leaves validation."""
        if not self.validating:
            raise A.A11Error("no validation is running")
        self.validating = False
        out = list(self.validation_first)
        self.validation_first = [None] * int(self.env.num_envs)
        return out

    # ---------------------------------------------------------------- route (spec 3 obstacle class)
    def write_routes(self, ids, scenarios):
        """Per reset row: straight line (no static slot) or the geodesic field of the static slots, built with the
        env's _journal_write_geodesic rule; R0 = the field (or the straight line) at the scenario start."""
        env = self.env
        record = env._journal_record
        for i, scenario in zip(ids, scenarios):
            i = int(i)
            slots = list(scenario.static_slots)
            start = np.asarray(scenario.start_xy, dtype=np.float64)
            goal = np.asarray(scenario.goal_xy, dtype=np.float64)
            if not slots:
                self.route_straight[i] = True
                r0 = float(np.hypot(*(goal - start)))
            else:
                cached = self.field_cache.pop(i, None)
                if cached is not None and cached[0] == id(scenario):
                    field, origin, cell = cached[1:]
                else:
                    field, origin, cell = self.scenario_field(scenario)
                self._store_field(i, field, origin, cell)
                self.route_straight[i] = False
                r0 = _bilinear_np(field, origin, cell, start)
                if not math.isfinite(r0) or not r0 > 0.0:
                    raise RuntimeError("A11 route: the spawn of row %d is not finite in its geodesic field" % i)
                self.fields_built += 1
            self.route_start[i] = r0
            self.route_last[i] = r0

    def outside_goal(self, scenario, x, y):
        """T-17 GPT round 2: a curriculum start keeps the hull outside the goal circle with the start clearance (the
        past-the-last-berg search walks toward the goal)."""
        g = np.asarray(scenario.goal_xy, dtype=np.float64)
        margin = float(self.env._journal_record.geometry.lateral_half_extent_m) + self.start_clearance(scenario)
        return float(np.hypot(x - g[0], y - g[1])) >= float(scenario.goal_radius_m) + margin

    def past_last(self, scenario, x, y):
        """True when no static disk is left between (x, y) and the goal: the straight segment (x, y) -> goal keeps the
        hull half-beam + the start clearance from every static disk (D20261202-03, iceberg easy start 'past the last
        berg'; the bergs are large enough that an along-axis test can be impossible while the goal is in clear view)."""
        slots = list(scenario.static_slots)
        if not slots:
            return True
        p = np.asarray((x, y), dtype=np.float64)
        g = np.asarray(scenario.goal_xy, dtype=np.float64)
        d = g - p
        n = float(d @ d)
        margin = float(self.env._journal_record.geometry.lateral_half_extent_m) + self.start_clearance(scenario)
        for c, r in zip(np.asarray(scenario.centers, dtype=np.float64)[slots],
                        np.asarray(scenario.radii, dtype=np.float64)[slots]):
            t = 0.0 if n <= 0.0 else min(1.0, max(0.0, float((c - p) @ d) / n))
            if float(np.hypot(*(p + t * d - c))) < float(r) + margin:
                return False
        return True

    def scenario_field(self, scenario):
        """(field, origin, cell) of the scenario's geodesic field (env _journal_write_geodesic rule); None without a
        static slot."""
        slots = list(scenario.static_slots)
        if not slots:
            return None
        record = self.env._journal_record
        goal = np.asarray(scenario.goal_xy, dtype=np.float64)
        params = scenario.layout.params
        cell = float(params["grid_cell_m"])
        inflation = float(record.geometry.lateral_half_extent_m) + float(params["planning_margin_m"])
        b = scenario.bounds
        box = (b[0] - 2.0 * cell, b[1] + 2.0 * cell, b[2] - 2.0 * cell, b[3] + 2.0 * cell)
        field = np.asarray(geodesic_distance_field(np.asarray(scenario.centers)[slots],
                                                   np.asarray(scenario.radii)[slots], goal, box,
                                                   cell_m=cell, half_beam_m=inflation), dtype=np.float64)
        origin = cell * np.floor(np.asarray((box[0], box[2])) / cell)
        return field, origin, cell

    def _store_field(self, i, field, origin, cell):
        h, w = field.shape
        if h > self.field.shape[1] or w > self.field.shape[2]:
            grown = torch.full((self.field.shape[0], max(h, self.field.shape[1]), max(w, self.field.shape[2])),
                               math.inf, dtype=torch.float64, device=self.field.device)
            grown[:, :self.field.shape[1], :self.field.shape[2]] = self.field
            self.field = grown
        self.field[i] = math.inf
        self.field[i, :h, :w] = torch.as_tensor(field, dtype=torch.float64, device=self.field.device)
        self.field_origin[i] = torch.as_tensor(origin, dtype=torch.float64, device=self.field.device)
        self.field_cell[i] = float(cell)
        self.field_shape[i, 0] = h
        self.field_shape[i, 1] = w

    def route_raw(self, local_xy, goal_local):
        """R at env-local points [n, 2] (float64): straight rows |goal - xy|; field rows the env's bilinear rule,
        NaN off the field or where a corner with positive weight is +inf (no fallback value)."""
        straight = torch.linalg.vector_norm(goal_local - local_xy, dim=-1)
        grid = (local_xy - self.field_origin) / self.field_cell.unsqueeze(-1)
        col_f, row_f = grid.unbind(-1)
        height, width = self.field_shape[:, 0], self.field_shape[:, 1]
        outside = (col_f < 0.0) | (row_f < 0.0) | (col_f > (width - 1).double()) | (row_f > (height - 1).double())
        col_f = torch.minimum(col_f.clamp_min(0.0), (width - 1).double())
        row_f = torch.minimum(row_f.clamp_min(0.0), (height - 1).double())
        col0, row0 = torch.floor(col_f).long(), torch.floor(row_f).long()
        col1, row1 = torch.minimum(col0 + 1, width - 1), torch.minimum(row0 + 1, height - 1)
        ct, rt = col_f - col0.double(), row_f - row0.double()
        rows = torch.arange(local_xy.shape[0], device=local_xy.device)

        def weighted(r, c, wgt):
            v = self.field[rows, r, c]
            return torch.where(wgt > 0.0, v * wgt, torch.zeros_like(v))

        sampled = (weighted(row0, col0, (1.0 - rt) * (1.0 - ct)) + weighted(row0, col1, (1.0 - rt) * ct)
                   + weighted(row1, col0, rt * (1.0 - ct)) + weighted(row1, col1, rt * ct))
        if self.route_on:             # rw_route: the corners without a value are left out, the weights renormalised
            num, den = torch.zeros_like(sampled), torch.zeros_like(sampled)
            for r, c, wgt in ((row0, col0, (1.0 - rt) * (1.0 - ct)), (row0, col1, (1.0 - rt) * ct),
                              (row1, col0, rt * (1.0 - ct)), (row1, col1, rt * ct)):
                v = self.field[rows, r, c]
                good = torch.isfinite(v)
                num = num + torch.where(good, torch.where(good, v, torch.zeros_like(v)) * wgt, torch.zeros_like(v))
                den = den + torch.where(good, wgt, torch.zeros_like(wgt))
            sampled = torch.where(den > 1.0e-6, num / den.clamp_min(1.0e-6), torch.full_like(num, math.nan))
        sampled = torch.where(outside | ~torch.isfinite(sampled), torch.full_like(sampled, math.nan), sampled)
        return torch.where(self.route_straight, straight, sampled)

    def route_now(self):
        """The remaining route R at the current COM (journal pose), held at its last finite value (route_held_now)."""
        env = self.env
        origins = env.scene.env_origins[:, :2].to(torch.float64)
        local = env.robot.data.root_link_pose_w[:, :2].to(torch.float64) - origins
        goal = env.target_pos.to(torch.float64) - origins
        raw = self.route_raw(local, goal)
        held = ~torch.isfinite(raw)
        self.route_held_now = held
        self.route_held_ticks += int(held.sum())
        value = torch.where(held, self.route_last, raw)
        self.route_last = value
        return value

    def progress_fraction(self, remaining):
        return torch.clamp(1.0 - remaining / self.route_start.clamp_min(1.0e-9), min=0.0, max=1.0)

    # ---------------------------------------------------------------- observation
    def clock_obs(self):
        env = self.env
        t = env.episode_length_buf.to(torch.float64) * self.control_dt
        if self.route_on:
            t = t + self.clock_offset.to(t.device)             # route_starts: one clock for everything
        return A.clock_features(torch, t, self.standard, self.extreme).to(torch.float32)

    def body_motion(self, measurement):
        """obs_speed_norm / obs_yawrate_norm: the surge, sway, yaw-rate numbers with the switched divisors."""
        return TM.body_motion_features(measurement, self.speed_div, self.yaw_div)

    def frames_obs(self, position, forward, ranges_m):
        """obs_frames 3: the RayFrames numbers of this observation. ``position`` = the observation's estimated COM
        (env-local), ``forward`` = the observation's bow direction (the D5 estimates carry no heading: the observation's
        own dot / cross use the true bow, so does the alignment), ``ranges_m`` = the observation's own (estimated,
        sealed) ray ranges in metres."""
        env = self.env
        fwd = forward.to(torch.float64)
        # mode 'interp': the largest range step bridged between adjacent rays = the row's largest pillar diameter
        # (2 x the largest radius in the env's obstacle table: a layout constant, not a sensor reading)
        jump = 2.0 * env.obstacle_radii.to(torch.float64).amax(dim=-1)
        return self.frame_buffer.observe(env.episode_length_buf, position, torch.atan2(fwd[:, 1], fwd[:, 0]),
                                         ranges_m, env._ray_angles, jump_m=jump)

    @property
    def frames_stale_reads(self):
        return 0 if self.frame_buffer is None else self.frame_buffer.stale_reads

    # ---------------------------------------------------------------- per-tick state
    def astern_step(self):
        env = self.env
        vel = env.robot.data.root_com_vel_w[:, :2].to(torch.float64)
        forward = env._forward_2d().to(torch.float64)
        current = env._conditions.current_velocity_world()[:, :2].to(device=vel.device, dtype=torch.float64)
        u_ground = (vel * forward).sum(-1)
        u_water = ((vel - current) * forward).sum(-1)
        self.u_ground, self.u_water = u_ground, u_water
        astern = torch.maximum(u_ground, u_water) < -self.astern_speed
        self.astern_now = astern
        self.astern_run = torch.where(astern, self.astern_run + self.control_dt, torch.zeros_like(self.astern_run))
        self.astern_longest = torch.maximum(self.astern_longest, self.astern_run)

    def circling_step(self, remaining):
        """One control tick of the circling rule (module docstring; = ppo_vnext_a11.circling_reference with sample 0
        = the spawn yaw stored at reset, sample k = the state after control tick k, and d = the remaining ROUTE
        length, owner answer 10). Also sets circle_h_now (the rw_circle intensity of this tick)."""
        env = self.env
        forward = env._forward_2d().to(torch.float64)
        yaw = torch.atan2(forward[:, 1], forward[:, 0])
        d = remaining
        fresh = self.circle_fresh
        dpsi = torch.atan2(torch.sin(yaw - self.circle_prev_yaw), torch.cos(yaw - self.circle_prev_yaw))
        record = fresh | (d < self.circle_best - A.CIRCLE_PROGRESS_L * self.hull_length)
        self.circle_best = torch.where(record, d, self.circle_best)          # a record is always below the old one
        acc = torch.where(record, torch.zeros_like(self.circle_acc), self.circle_acc) + dpsi
        self.circle_acc = acc
        self.circle_max_turns = torch.maximum(self.circle_max_turns, acc.abs() / (2.0 * torch.pi))
        same_way = (dpsi != 0.0) & ((dpsi > 0) == (acc > 0))
        beyond = (acc.abs() > 2.0 * torch.pi) & same_way
        self.circle_h_now = beyond.to(torch.float64)
        self.circled = self.circled | beyond
        self.circle_prev_yaw = yaw
        self.circle_fresh = torch.zeros_like(fresh)

    def old_terminal_terms(self, contact_before):
        """The old terminal terms the bound reward contains, to be taken back (see module docstring)."""
        env, cfg = self.env, self.env.cfg
        remaining_fraction = torch.clamp(
            (env.max_episode_length - env.episode_length_buf.float()) / max(float(env.max_episode_length), 1.0),
            min=0.0, max=1.0)
        goal_bonus = env._clean_goal_entry_this_step.float() * (
            cfg.reward_goal_entry_bonus + cfg.reward_goal_time_bonus * remaining_fraction)
        if not env._journal_reward_v2:
            contact_now = env._contact_prev
            entry = (contact_now & ~contact_before).float()
            if cfg.reward_contact_dwell_quadratic:
                dwell = (env._ep_contact_run_steps * env.control_step_s / cfg.contact_dwell_tau_s
                         ).square() * contact_now.float()
            else:
                dwell = contact_now.float()
            collision = -cfg.reward_contact_entry_penalty * entry - cfg.reward_contact_dwell_penalty * dwell
        else:
            collision = -cfg.reward_contact_entry_penalty * env._journal_failure_charge.float()
        return goal_bonus, collision

    # ---------------------------------------------------------------- stage 3: old terms (legacy formulas)
    def old_progress(self, potential_before):
        """reward_progress_scale x progress of the legacy _get_rewards, from the bound potential before / after."""
        env, cfg = self.env, self.env.cfg
        before = potential_before.to(torch.float64)
        after = env._previous_potential.to(torch.float64)
        if cfg.pbrs_correct:
            if cfg.pbrs_zero_at_terminal:
                after = torch.where(env.reset_terminated, torch.zeros_like(after), after)
            progress = float(cfg.pbrs_gamma) * after - before
        else:
            progress = after - before
        return float(cfg.reward_progress_scale) * progress

    def old_obstacle(self):
        """safety_cost + prox_cost of the legacy _get_rewards (both are subtracted there)."""
        env, cfg = self.env, self.env.cfg
        dt = float(env.control_step_s)
        clearance = env._clearance().to(torch.float64)
        proximity = torch.clamp((cfg.safe_clearance_m - clearance) / cfg.safe_clearance_m, min=0.0, max=1.0)
        safety = float(cfg.reward_clearance_scale) * dt * proximity.square()
        rays = env._ray_ranges_m()
        cap = cfg.safe_clearance_m + cfg.half_beam_m
        prox = (-cfg.reward_prox_scale * env.control_step_s
                * torch.log(rays.clamp(cfg.prox_ray_floor_m, cap) / cap).mean(dim=-1)).to(torch.float64)
        return safety + prox

    def old_swift(self):
        env, cfg = self.env, self.env.cfg
        if not (cfg.obs_v2 or cfg.obs_v3):
            return torch.zeros(env.num_envs, dtype=torch.float64, device=env.device)
        speed_norm = torch.norm(env.robot.data.root_com_vel_w[:, :2], dim=-1) / TM.SPEED_SCALE_FIXED_MPS
        return (cfg.reward_swift_scale * env.control_step_s * (1.0 - speed_norm.clamp(max=1.0))
                * (~env._reached_goal).float()).to(torch.float64)

    def old_time_bonus(self):
        env, cfg = self.env, self.env.cfg
        remaining_fraction = torch.clamp(
            (env.max_episode_length - env.episode_length_buf.float()) / max(float(env.max_episode_length), 1.0),
            min=0.0, max=1.0)
        return (env._clean_goal_entry_this_step.float() * cfg.reward_goal_time_bonus
                * remaining_fraction).to(torch.float64)

    def old_reverse(self):
        env, cfg = self.env, self.env.cfg
        reverse_action = torch.relu(-env.actions[:, 0])
        return (cfg.reward_reverse_action_scale * env.control_step_s * reverse_action.square()).to(torch.float64)

    # ---------------------------------------------------------------- stage 3: new terms
    def detected_and_velocity(self, with_velocity=True):
        """(detected [n, M] bool, obstacle velocity [n, M, 2] float64 world) of spec 5.2 (module docstring);
        ``with_velocity`` False (spec 19 hint1): the velocity is None and no D7 object is read."""
        env = self.env
        pose = env.robot.data.root_link_pose_w
        forward = env._forward_2d()
        left = torch.stack((-forward[:, 1], forward[:, 0]), dim=-1)
        cosine = torch.cos(env._ray_angles).view(1, -1, 1)
        sine = torch.sin(env._ray_angles).view(1, -1, 1)
        directions = (cosine * forward.unsqueeze(1) + sine * left.unsqueeze(1)).to(torch.float64)
        point = env._jd7_point_slots.view(1, -1).expand_as(env.obstacle_active)
        seen = env.obstacle_active | env._d7_visible
        hit = TM.first_hit_mask(pose[:, :2].to(torch.float64), directions, env.obstacle_centers.to(torch.float64),
                                env.obstacle_radii.to(torch.float64), float(env.cfg.ray_max_range_m), seen & ~point)
        detected = hit | (env._d7_visible & point)
        if not with_velocity:
            return detected, None
        velocity = torch.zeros(env.obstacle_centers.shape, dtype=torch.float64, device=env.device)
        d7_rows = (env._d7_visible & detected).any(dim=-1).nonzero().flatten().tolist()
        if d7_rows:
            self.d7_velocity_rows += len(d7_rows)
            for i, slot, vx, vy in d7_object_velocities(env, d7_rows):
                velocity[i, slot, 0] = vx
                velocity[i, slot, 1] = vy
        return detected, velocity

    def obstacle_h(self):
        env = self.env
        pose = env.robot.data.root_link_pose_w
        yaw = _yaw_from_quat(pose[:, 3:7])
        detected, velocity = self.detected_and_velocity()
        h, detail = TM.obstacle_intensity(pose[:, :2].to(torch.float64), yaw,
                                          env.robot.data.root_com_vel_w[:, :2].to(torch.float64),
                                          env._journal_vertices.to(torch.float64), env.obstacle_centers,
                                          env.obstacle_radii, velocity, detected, self.stop_time, self.length_scale)
        self.obstacle_detail = {"detected": detected, "velocity": velocity, **detail}
        return h

    def obstacle_hint_h(self):
        """Spec 19: (h [n], d [n]) with d = the hull-polygon clearance to the nearest detected disk (+inf: none)."""
        env = self.env
        pose = env.robot.data.root_link_pose_w
        yaw = _yaw_from_quat(pose[:, 3:7])
        detected, _ = self.detected_and_velocity(with_velocity=False)
        points = TM.to_body(env.obstacle_centers.to(torch.float64), pose[:, :2].to(torch.float64), yaw)
        clearance = TM.polygon_disk_clearance(points, env._journal_vertices.to(torch.float64),
                                              env.obstacle_radii.to(torch.float64))
        dmin = TM.min_detected_clearance(clearance, detected)
        if self.hint2_on:
            # spec 21: + the own-speed time zone (own COM ground velocity in hull axes and yaw rate; disks fixed)
            vel = env.robot.data.root_com_vel_w
            vx, vy = vel[:, 0].to(torch.float64), vel[:, 1].to(torch.float64)
            yaw_rate = (vel[:, 5] if vel.shape[-1] >= 6 else env.robot.data.root_ang_vel_w[:, 2]).to(torch.float64)
            c, s = torch.cos(yaw), torch.sin(yaw)
            body = torch.stack((c * vx + s * vy, -s * vx + c * vy), dim=-1)
            tau = TM.hint2_closing_time(points, env._journal_vertices.to(torch.float64), clearance, body, yaw_rate)
            h, h_tau = TM.hint2_intensity(dmin, tau, detected, self.hull_length, self.stop_time)
            self.obstacle_detail = {"detected": detected, "clearance_m": clearance, "dmin": dmin, "h": h,
                                    "tau_s": tau, "h_tau": h_tau, "body_vel": body, "yaw_rate": yaw_rate}
            return h, dmin
        h = TM.hint_intensity(dmin, self.hull_length)
        self.obstacle_detail = {"detected": detected, "clearance_m": clearance, "dmin": dmin, "h": h}
        return h, dmin

    def stage3_delta(self, potential_before, remaining, done):
        """float64 [n]: (new terms) - (old terms) of this control tick (module docstring); accumulates ep_terms."""
        n, device = self.env.num_envs, self.env.device
        delta = torch.zeros(n, dtype=torch.float64, device=device)
        removed = torch.zeros_like(delta)
        dt = self.control_dt
        t_ext = self.extreme
        if self.progress_on:
            old = self.old_progress(potential_before)
            phi = TM.potential(self.progress_fraction(remaining))
            if self.curriculum_on:
                phi = phi - TM.potential(self.p_offset)       # spec 3: Phi = 0 at a curriculum start, formal price
            target = torch.where(done, torch.zeros_like(phi), phi) if self.clawback else phi
            if self.route_pot:                                # pot_once (12-15): the plain difference (a potential)
                phi = self.route_phi(remaining)
                new = phi - self.phi_prev
            elif self.route_max:                              # rw_route max: only a new running maximum pays
                phi = self.route_phi(remaining)
                best = torch.maximum(self.phi_best, phi)
                new = best - self.phi_best
                self.phi_best = best
            elif self.route_on:                               # rw_route: one price per metre, the plain difference
                phi = self.route_phi(remaining)
                new = phi - self.phi_prev
            else:
                new = self.gamma_tick * target - self.phi_prev
            self.phi_prev = phi
            delta += new - old
            removed += old
            self.ep_terms["progress"] += new
            if self.route_on and self.gate_price:
                held = self.gate_now()                        # [n, gates]
                if self.route_max:                            # max: each paid once, the first time held; never taken back
                    first = held & ~self.gate_paid
                    pay = self.gate_price * first.to(torch.float64).sum(-1)
                    self.gate_paid = self.gate_paid | held
                else:
                    pay = self.gate_price * (held.to(torch.float64) - self.gates_held.to(torch.float64)).sum(-1)
                self.gates_held = held
                self.gate_held = held.all(-1)
                delta += pay
                self.gate_sum += pay
        if self.time_on:
            old = -self.old_swift()                                          # the legacy reward subtracts it
            if not self.tiers5:                                              # (refused: answer 8; kept explicit)
                old = old + self.old_time_bonus()
            charge = TM.step_charge(TM.CAPS["time"], 1.0, dt, t_ext)
            if self.mw_on:                                                   # GPT 12-15 item 2: the episode cap
                charge = self.mw_capped("time", charge, TM.CAPS["time"])
            delta += -charge - old
            removed += old
            self.ep_terms["time"] += charge
        if self.obstacle_on:
            old = -self.old_obstacle()
            if self.hint_on:                                                 # spec 19 / 21 (cap inside ObstacleHint)
                h, dmin = self.obstacle_hint_h()
                charge = self.hint.step(h, dmin)
                if self.hint2_on:                                            # spec 21 record: time-zone-led charge
                    led = self.obstacle_detail["h_tau"] > TM.hint_intensity(dmin, self.hull_length)
                    self.hint2_tau_led += torch.where(led, charge, torch.zeros_like(charge))
            else:
                cap = ROUTE.MW_OBSTACLE_CAP if self.mw_on else TM.CAPS["obstacle"]      # rw_mw: 4 (史进 12-15)
                charge = TM.step_charge(cap, self.obstacle_h(), dt, t_ext)
                if self.mw_on:                                               # GPT 12-15 item 2: the episode cap
                    charge = self.mw_capped("obstacle", charge, cap)
            delta += -charge - old
            removed += old
            self.ep_terms["obstacle"] += charge
        if self.astern_on:
            old = -self.old_reverse()
            self.astern_distance, h = TM.astern_step(self.astern_distance, self.u_ground, self.u_water,
                                                     self.top_speed, self.hull_length, dt)
            charge = TM.step_charge(TM.CAPS["astern"], h, dt, t_ext)
            delta += -charge - old
            removed += old
            self.ep_terms["astern"] += charge
        if self.circle_on:
            cap = ROUTE.MW_CIRCLE_CAP if self.mw_on else TM.CAPS["circle"]              # rw_mw: 6 (ledger 3.3)
            charge = TM.step_charge(cap, self.circle_h_now, dt, t_ext)
            if self.mw_on:                                                   # GPT 12-15 item 2: the episode cap
                charge = self.mw_capped("circle", charge, cap)
            delta += -charge
            self.ep_terms["circle"] += charge
        if self.mw_on:
            # lag (v2): 0.6 / s while the standard-time schedule is more than 3 m ahead of the progress (past T_std: at all), the episode
            # capped at 15; the clock includes the route-start offset (the clock the policy observes)
            t = (self.env.episode_length_buf.to(device=device, dtype=torch.float64) * dt
                 + self.clock_offset.to(device))
            span = (self.standard - self.lag_start_s).clamp_min(1.0e-9)
            schedule = self.mw_total * ((t - self.lag_start_s) / span).clamp(min=0.0, max=1.0)
            margin = torch.where(t > self.standard, torch.zeros_like(t), torch.full_like(t, self.lag_margin_m))
            behind = schedule - (self.route_start - remaining) > margin
            charge = torch.where(behind, torch.minimum(torch.full_like(t, self.lag_rate * dt),
                                                       (ROUTE.MW_LAG_CAP - self.mw_lag_paid).clamp_min(0.0)),
                                 torch.zeros_like(t))
            self.mw_lag_paid = self.mw_lag_paid + charge
            delta += -charge
            self.ep_terms["lag"] += charge
            # gap alignment (ledger 3.4): the plain difference of Phi_gap, undiscounted; the first tick of an episode
            # sets Phi_gap and pays nothing (the starting value is not paid)
            phi_gap = self.mw_gap_phi()
            pay = torch.where(self.mw_gap_fresh, torch.zeros_like(phi_gap), phi_gap - self.mw_gap_prev)
            self.mw_gap_prev = phi_gap
            delta += pay
            self.ep_terms["gap"] += pay
            phi_guide = self.mw_guide_phi()                                  # v2 goal guide: same rule, first tick unpaid
            pay = torch.where(self.mw_gap_fresh, torch.zeros_like(phi_guide), phi_guide - self.mw_guide_prev)
            self.mw_guide_prev = phi_guide
            self.mw_gap_fresh = torch.zeros_like(self.mw_gap_fresh)
            delta += pay
            self.ep_terms["guide"] += pay
        if self.astern_event_on:
            # spec 17: the tier rule's astern sample of this tick + 1 s hysteresis; nothing old is taken out
            t = self.env.episode_length_buf.to(device=device, dtype=torch.float64) * dt
            charge = self.astern_event.step(self.astern_now, dt, self.astern_limit, self.direct, time_s=t)
            self.astern_event.carry(charge, self.gamma_tick)                   # spec 17 item 8 (refund balance)
            delta += -charge
            self.ep_terms["astern_event"] += charge
        self.ep_terms["old_removed"] += removed
        return delta

    def mw_capped(self, name, charge, cap):
        """rw_mw (GPT 12-15 item 2, 总管): this tick's charge, at most what is left of the episode's cap (time 2,
        obstacle 4, circling 6): when T_ext is not on the tick grid the last tick would otherwise go past the cap."""
        paid = self.ep_terms[name]
        charge = torch.as_tensor(charge, dtype=paid.dtype, device=paid.device).expand_as(paid)
        return torch.minimum(charge, (float(cap) - paid).clamp_min(0.0))

    # ---------------------------------------------------------------- reward
    def rewards(self):
        env = self.env
        potential_before = env._previous_potential.clone() if self.progress_on else None
        if self.tiers5:
            contact_before = env._contact_prev.clone()
            reward = self.inner()
            goal_bonus, collision = self.old_terminal_terms(contact_before)
            reward = reward - goal_bonus - collision
        else:
            reward = self.inner()                          # observation switches only: the reward is not touched
        remaining = self.route_now()
        self.astern_step()
        self.circling_step(remaining)
        done_t = env.reset_terminated | env.reset_time_outs
        delta = self.stage3_delta(potential_before, remaining, done_t) if self.terms_on else None
        self.terminal_now.zero_()
        refund_rows = []                                                     # spec 17 item 8
        success_cap_rows = []                                                # rw_astern_success_cap
        done = done_t.detach().to("cpu")
        if bool(done.any()):
            twin = env._journal_twin
            rows = done.nonzero().flatten().tolist()
            codes = twin.c_reason.detach().to("cpu").tolist()
            success = twin.c_success.detach().to("cpu").tolist()
            tts = twin.c_time_to_success.detach().to("cpu").tolist()
            longest = self.astern_longest.detach().to("cpu").tolist()
            circled = self.circled.detach().to("cpu").tolist()
            turns = self.circle_max_turns.detach().to("cpu").tolist()
            if self.route_on:                                       # route_starts: the time on the clock
                offs = self.clock_offset.detach().to("cpu").tolist()
                tts = [t + o for t, o in zip(tts, offs)]
                # the deadline is T_ext rounded UP to a tick: an arrival on that last tick counts as T_ext
                # rw_mw (GPT 12-15 item 1, 总管): NOT rounded: the 丙 verdict takes the real arrival time (with the
                # offset); exactly at T_ext = 50, past it = failure (the stop tick itself stays rounded up)
                if not self.mw_on:
                    tts = [x if 0.0 < t - x < self.control_dt else t
                           for t, x in zip(tts, self.extreme.detach().to("cpu").tolist())]
            sums = {name: self.ep_terms[name].detach().to("cpu").tolist() for name in self.term_names} if self.terms_on \
                else None
            for i in rows:
                lines = self.lines[i]
                verdict = A.judge_success(self.task, self.vessel, lines, success[i],
                                          tts[i] if success[i] else None)
                tier = A.terminal_tier(codes[i], verdict, longest[i], self.astern_limit, circling=circled[i])
                value = A.tier_value(tier, self.dangerous)
                if self.route_on:
                    if tier in _family().SUCCESS_TIERS:          # by task family (old 65/60/35, new 06 rule)
                        value = ROUTE.arrival_for(self.task, tts[i], float(self.direct[i]), float(self.standard[i]),
                                                  float(self.extreme[i]), self.route_v2_line.get(i))
                        if self.mw_on and tier == "late":                # segment 2 (12-16)
                            value -= ROUTE.MW_LATE_DROP
                    elif tier == "safe_failure":
                        value = ROUTE.SAFE_FAILURE
                if self.tiers5:
                    self.terminal_now[i] = value
                if not self.validating:                       # A11 v12: validation episodes stay out of the books
                    self.counts[tier] += 1
                    self.circling_episodes += int(bool(circled[i]))
                    if tier == "abnormal_timeout" and longest[i] > self.astern_limit + 1.0e-9:
                        self.astern_rows_abnormal += 1
                self.last_outcome[i] = {"tier": tier, "value": value, "code": int(codes[i]),
                                        "success": bool(success[i]), "time_to_success_s": tts[i],
                                        "longest_astern_s": longest[i], "circling": bool(circled[i]),
                                        "max_same_direction_turns": turns[i],
                                        "standard_time_s": lines["standard_time_s"],
                                        "extreme_time_s": lines["extreme_time_s"],
                                        "episode_deadline_s": lines["episode_deadline_s"],
                                        "on_time": verdict.get("on_time"), "late": verdict.get("late")}
                if self.route_on:
                    kind, offset = self.route_draws[i]
                    self.last_outcome[i].update(arrival_family=ROUTE.arrival_family(self.task),
                                                v2_line_s=self.route_v2_line.get(i), direct_time_s=float(self.direct[i]))
                    self.last_outcome[i].update(route_start=kind, clock_offset_s=offset, gate_held=bool(self.gate_held[i]),
                                                gate_sum=float(self.gate_sum[i]))
                    if not self.validating:
                        cell = self.route_outcomes.setdefault(kind, {name: 0 for name in A.TIER_NAMES})
                        cell[tier] += 1
                        if self.mw_on and sum(self.counts.values()) % 500 == 0:   # kept in the log: a stopped run has no record
                            print("START-OUTCOMES %s" % {k: {a: b for a, b in c.items() if b}
                                                         for k, c in self.route_outcomes.items()}, flush=True)
                if sums is not None:
                    self.last_outcome[i]["stage3_terms_raw"] = {name: sums[name][i] for name in self.term_names}
                if self.hint_on:                                                # spec 19 record
                    self.last_outcome[i]["obstacle_hint"] = self.hint.record(i)
                    if self.hint2_on:                                           # spec 21
                        self.last_outcome[i]["obstacle_hint"].update(
                            variant="hint2", tau_led_charged=float(self.hint2_tau_led[i]))
                if self.astern_event_on:
                    refund = tier not in _family().SUCCESS_TIERS                # spec 17 item 8
                    if refund:
                        refund_rows.append(i)
                    self.last_outcome[i]["astern_event"] = _family().astern_event_record(self.astern_event, i, refund)
                    if self.success_cap_on and not refund:             # 史进 12-11: paid below
                        success_cap_rows.append(i)
                        _family().success_cap_record(self.last_outcome[i]["astern_event"], self.astern_event, i)
                    if self.ledger_on() and not self.validating:
                        kind = self.row_kind[i] if self.curriculum_on else None
                        self.ledger_pending.append((i, None if kind is None else CUR.KIND_NAMES[kind], tier,
                                                    float(self.last_outcome[i]["astern_event"]["net_charged"])))
                if self.curriculum_on and self.row_kind[i] is not None:
                    kind = self.row_kind[i]
                    self.last_outcome[i]["start_kind"] = CUR.KIND_NAMES[kind]
                    if self.validating:
                        if self.validation_first[i] is None:
                            self.validation_first[i] = dict(self.last_outcome[i])
                    else:
                        self.book.record_outcome(kind, tier)
                if len(self.history[i]) < self.history_cap and not self.validating:
                    self.history[i].append(dict(self.last_outcome[i]))
        self.reward_calls += 1
        if self.astern_event_on and refund_rows:
            # spec 17 item 8: a failure tier gets the episode's event charges back (discount-compensated); added to
            # the stage-3 delta (float64) before the single cast to the reward dtype
            delta = delta + self.astern_event.refund(refund_rows)
        if success_cap_rows:
            # rw_astern_success_cap (史进 12-11): a success keeps at most 15 of the event charges; the part above it is
            # paid back on the success tick, discount-compensated (docking 42r1 rev_cap_success method), once
            delta = delta + self.astern_event.success_refund(success_cap_rows)
        if delta is not None:
            reward = reward + delta.to(reward.dtype)
        if not self.tiers5:
            return reward
        total = reward + self.terminal_now.to(reward.dtype)
        if self.ledger_on():
            self.ledger_step(total)
        return total

    # ---------------------------------------------------------------- per-episode ledger (record only)
    def ledger_on(self):
        return bool(self.tiers5 and self.astern_event_on)

    def ledger_step(self, total):
        """= a11_family.A11Family.ledger_step (the rule text there: EPISODE_LEDGER_RULE)."""
        F = _family()
        r = total.detach().reshape(-1).to(device=self.ep_ticks.device, dtype=torch.float64)
        g = float(self.gamma_tick) if self.gamma_tick else 1.0
        self.ep_return_disc += torch.pow(torch.full_like(self.ep_ticks, g), self.ep_ticks) * r
        self.ep_return += r
        self.ep_ticks += 1.0
        if self.ledger_pending:
            ret = self.ep_return.detach().to("cpu").tolist()
            disc = self.ep_return_disc.detach().to("cpu").tolist()
            ticks = self.ep_ticks.detach().to("cpu").tolist()
            for i, kind, tier, net in self.ledger_pending:
                vals = [F.ledger_number(net), F.ledger_number(ret[i]), F.ledger_number(disc[i])]
                if any(v is None for v in vals):
                    self.ledger_non_finite += 1
                self.episode_ledger.append([kind, tier] + vals + [int(ticks[i])])
            self.ledger_pending = []

    # ---------------------------------------------------------------- records
    def summary(self):
        out = self.summary_base()
        if self.kext_table != "v1":                     # listed only off the default (old summaries unchanged)
            out["kext_table"] = self.kext_table
        if self.route_on:
            out["route"] = {"progress": self.route_price, "gate": self.gate_price, "arrival": list(ROUTE.ARRIVE),
                            "safe_failure": ROUTE.SAFE_FAILURE, "starts_on": self.route_starts_on,
                            "formal_share": ROUTE.FORMAL_SHARE, "clock_factor": list(ROUTE.CLOCK_FACTOR),
                            "starts": dict(self.route_book), "outcomes_by_start": {k: dict(v) for k, v in
                                                                                   self.route_outcomes.items()}}
            out["route"]["arrival_family"] = ROUTE.arrival_family(self.task)
            if ROUTE.arrival_family(self.task) == "new":
                out["route"]["arrival"] = {"rule": "06: 65 / 60 / 50 at T_direct / T_std / v2 line, 10 after",
                                           "values": list(ROUTE.ARRIVE_NEW), "past_v2": ROUTE.ARRIVE_PAST_V2,
                                           "kext_v2_sha256": ROUTE.KEXT_V2_SHA256}
            out["route"]["gate_count"] = self.gate_count
            out["route"]["gate_kinds"] = list(self.gate_kinds or ())
            out["route"]["formal_share"] = ROUTE.formal_share(self.task)
            out["route"]["intruder_components"] = list(ROUTE.intruder_components(self.task))
            if self.route_max:
                out["route"]["pay"] = {"progress": "plain difference (pot_once)" if self.route_pot else "running maximum",
                                       "gate": "once", "seal_gap_m": self.route_seal_gap}
            if self.kext_table in A.KEXT_TABLES_ALL:
                out["route"]["arrival"] = {"rule": "丙 (史进 12-15): 65 / 60 / 50 at T_direct / T_std / T_ext of the 丙 "
                                                   "table, linear between; no success after T_ext",
                                           "values": list(ROUTE.ARRIVE_NEW)}
        if self.mw_on:
            out["mw"] = {"rule": "moving water reward, ledger 489c9177 (史进 12-15 via 总管)", "switch": self.switches["rw_mw"],
                         "progress_price": self.route_price, "gate_price": self.gate_price, "dangerous": self.dangerous,
                         "lag": {"start_s": self.lag_start_s, "margin_m": self.lag_margin_m,
                                 "rate_per_s": self.lag_rate, "cap": ROUTE.MW_LAG_CAP, "line": "standard",
                                "margin_past_standard_m": 0.0},
                        "guide": {"price": ROUTE.MW_GUIDE_A, "ramp_m": self.mw_num["guide_d_m"], "after": "row 2"},
                         "circle_cap": ROUTE.MW_CIRCLE_CAP, "obstacle_cap": ROUTE.MW_OBSTACLE_CAP,
                         "gap": {"per_row": ROUTE.MW_GAP_A, "ramp_m": self.mw_num["gap_d_m"], "rows": ROUTE.MW_GAP_ROWS,
                                 "wall_margin_m": self.mw_num["gap_wall_margin_m"]},
                         "start_kinds": list(ROUTE.MW_START_KINDS), "start_shares": list(ROUTE.MW_START_SHARES),
                         "starts_drawn": dict(self.mw_book)}
        if self.vscale is not None:                      # WAM-V conversion 12-21: the numbers this run used
            out["vessel_scale"] = {"scale": self.vscale.summary(), "run_time_ratio": self.vscale_run_ratio,
                                   "mw_lag": {"start_s": self.lag_start_s, "margin_m": self.lag_margin_m,
                                              "rate_per_s": self.lag_rate, "cap": ROUTE.MW_LAG_CAP},
                                   "mw_numbers": dict(self.mw_num), "route_starts": dict(self.start_numbers),
                                   "jitter_slack_m": self.jitter_slack_m,
                                   "turn_measured_s": ROUTE.WAMV_TURN_MEASURED_S}
        if self.ledger_on():
            F = _family()
            out["episode_ledger"] = {"rule": F.EPISODE_LEDGER_RULE, "columns": list(F.EPISODE_LEDGER_COLUMNS),
                                     "episodes": len(self.episode_ledger), "non_finite_rows": self.ledger_non_finite,
                                     "rows": list(self.episode_ledger)}
        return out

    def summary_base(self):
        return {"version": A.A11_VERSION, "task": self.task, "vessel": self.vessel, "switches": dict(self.switches),
                "tiers5": self.tiers5, "obs_clock": self.clock, "dangerous": self.dangerous,
                "astern_limit_s": self.astern_limit, "astern_speed_mps": self.astern_speed,
                "kext_table_sha256": self.table.get("_sha256"), "episodes_started": self.episodes_started,
                "outcomes": dict(self.counts), "reward_calls": self.reward_calls,
                "circling": {"rule": "net same-direction yaw since the last progress record (remaining ROUTE length "
                                     "0.5 L below the record; owner answer 10) > 2 pi while still turning that way "
                                     "(总待办 1.7, spec 16.3)",
                             "hull_length_m": self.hull_length, "progress_step_L": A.CIRCLE_PROGRESS_L,
                             "episodes_circling": self.circling_episodes},
                "abnormal_with_long_astern": self.astern_rows_abnormal,
                "stage3": {"terms_version": TM.TERMS_VERSION, "terms_on": self.terms_on,
                           "progress_gamma_tick": self.gamma_tick, "clawback": self.clawback,
                           "speed_divisor_mps": self.speed_div, "yaw_rate_divisor_rps": self.yaw_div,
                           "vessel_constants": self.constants, "route_fields_built": self.fields_built,
                           "route_held_ticks": self.route_held_ticks, "d7_velocity_rows": self.d7_velocity_rows,
                           "pending": dict(A.PENDING),
                           "astern_event": _family().ASTERN_EVENT_RULE if self.astern_event_on else None,
                           "obstacle_hint": (TM.HINT2_RULE if self.hint2_on else TM.HINT_RULE) if self.hint_on
                           else None},
                "curriculum": None if self.book is None else dict(
                    self.book.summary(), validation_episodes_started=self.validation_started,
                    validation_fallback_to_formal=self.validation_fallback_to_formal,
                    easy_past_last_missed=getattr(self.book, "past_last_missed", 0),
                    validation_easy_past_last_missed=self.validation_past_last_missed,
                    tasks=list(A.CURRICULUM_TASKS)),
                "obs_frames": ({"frames": 1} if self.frame_buffer is None else
                               dict(self.frame_buffer.summary(),
                                    offsets_s=[k * self.control_dt for k in self.frame_buffer.offsets],
                                    offsets_rule=TM.FRAME_OFFSETS_RULE, rule=A.FRAMES_RULE))}


# ------------------------------------------------------------------ obs_frames (spec 8)
class RayFrames:
    """obs_frames (spec 8; controller choices 2026-11-26, RESULT_failmode_q1_obsframes_20261126 section '主控改动';
    2026-11-27: per-vessel offsets): per env row a ring of the last K_last + 1 control ticks' (estimated position, bow
    yaw, ray ranges). Each observation stores its own frame under its episode tick (0 = the first observation after a
    reset, which also fills every older slot: 'frames before the episode start = a copy of the first frame') and returns
    the frames of ticks t - K_1, t - K_2, ... (clamped at 0), each re-projected into the CURRENT pose and turned back
    into the ray fan (terms.reproject_ray_frame), divided by the max range: [n, (frames - 1) x rays] float32, oldest
    last. ``spacing``: a tuple of frames - 1 strictly increasing offsets in ticks (the env: terms.frame_offset_ticks),
    or one int K = the equal spacing K, 2K, ... A requested tick whose slot does not hold it (an observation was
    skipped) is counted in stale_reads (the trainer fails the run's completion check on it; the frame actually in the
    slot is used)."""

    def __init__(self, n, frames, spacing, rays, max_range_m, device, mode=TM.REPROJECT_MODES[0]):
        if isinstance(spacing, (tuple, list)):
            offsets = tuple(int(k) for k in spacing)
        else:
            offsets = tuple(int(spacing) * j for j in range(1, int(frames)))
        if int(frames) < 2 or len(offsets) != int(frames) - 1 or offsets[0] < 1 or \
                any(b <= a for a, b in zip(offsets, offsets[1:])):
            raise A.A11Error("RayFrames needs frames >= 2 and frames - 1 strictly increasing offsets >= 1 tick (got "
                             "%r, %r)" % (frames, spacing))
        if mode not in TM.REPROJECT_MODES:
            raise A.A11Error("obs_frames re-projection mode %r is not one of %r" % (mode, TM.REPROJECT_MODES))
        self.mode = mode                     # 'interp_fill' (default 2026-11-27) | 'interp' | 'nearest' (comparison)
        self.frames, self.offsets, self.rays = int(frames), offsets, int(rays)
        self.ticks = offsets[0]              # the first offset (v7 records: the single interval K)
        self.max_range = float(max_range_m)
        self.slots = offsets[-1] + 1
        self.extra = (self.frames - 1) * self.rays
        f64 = dict(dtype=torch.float64, device=device)
        self.xy = torch.zeros((self.slots, int(n), 2), **f64)
        self.yaw = torch.zeros((self.slots, int(n)), **f64)
        self.ranges = torch.zeros((self.slots, int(n), self.rays), **f64)
        self.tick = torch.full((self.slots, int(n)), -1, dtype=torch.long, device=device)
        self.calls = 0
        self.stale_reads = 0
        self.fills = 0

    def observe(self, tick, xy, yaw, ranges_m, angles, jump_m=None):
        """``jump_m`` [n] (mode 'interp'): the largest range step bridged between two adjacent rays (a pillar
        diameter); ignored by mode 'nearest'."""
        device = self.xy.device
        tick = torch.as_tensor(tick).to(device=device, dtype=torch.long).reshape(-1)
        xy = torch.as_tensor(xy).to(device=device, dtype=torch.float64)
        yaw = torch.as_tensor(yaw).to(device=device, dtype=torch.float64).reshape(-1)
        ranges = torch.as_tensor(ranges_m).to(device=device, dtype=torch.float64)
        rows = torch.arange(tick.numel(), device=device)
        fresh = tick == 0
        if bool(fresh.any()):
            self.xy[:, fresh] = xy[fresh]
            self.yaw[:, fresh] = yaw[fresh]
            self.ranges[:, fresh] = ranges[fresh]
            self.tick[:, fresh] = 0
            self.fills += int(fresh.sum())
        slot = torch.remainder(tick, self.slots)
        self.xy[slot, rows] = xy
        self.yaw[slot, rows] = yaw
        self.ranges[slot, rows] = ranges
        self.tick[slot, rows] = tick
        fan = torch.as_tensor(angles).to(device=device, dtype=torch.float64)
        parts = []
        for offset in self.offsets:
            want = torch.clamp(tick - offset, min=0)
            old = torch.remainder(want, self.slots)
            self.stale_reads += int((self.tick[old, rows] != want).sum())
            seen = TM.reproject_ray_frame(self.ranges[old, rows], self.xy[old, rows], self.yaw[old, rows], xy, yaw, fan,
                                          self.max_range, mode=self.mode, jump_m=jump_m)
            parts.append(seen / self.max_range)
        self.calls += 1
        return torch.cat(parts, dim=-1).to(torch.float32)

    def summary(self):
        return {"frames": self.frames, "offsets_ticks": list(self.offsets), "rays": self.rays,
                "extra_numbers": self.extra,
                "reproject_mode": self.mode,
                "max_range_m": self.max_range, "observation_calls": self.calls, "first_frame_fills": self.fills,
                "stale_reads": self.stale_reads}


# ------------------------------------------------------------------ helpers
def _family():
    """The shared family engine module (spec 17 record / rule text); imported on use (pure torch)."""
    from .._shared import a11_family
    return a11_family


def _control_dt(env):
    from .._shared import journal_cfg_v2
    return journal_cfg_v2.CONTROL_DT_S


def _yaw_from_quat(quat):
    w, x, y, z = quat.to(torch.float64).unbind(-1)
    return torch.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def _bilinear_np(field, origin, cell, xy):
    """The env's bilinear rule at one env-local point (host; +inf corners with positive weight -> inf)."""
    height, width = field.shape
    col_f, row_f = (np.asarray(xy, dtype=np.float64) - np.asarray(origin, dtype=np.float64)) / float(cell)
    if col_f < 0.0 or row_f < 0.0 or col_f > width - 1 or row_f > height - 1:
        return math.inf
    col0, row0 = int(math.floor(col_f)), int(math.floor(row_f))
    col1, row1 = min(col0 + 1, width - 1), min(row0 + 1, height - 1)
    ct, rt = col_f - col0, row_f - row0
    total = 0.0
    for r, c, wgt in ((row0, col0, (1.0 - rt) * (1.0 - ct)), (row0, col1, (1.0 - rt) * ct),
                      (row1, col0, rt * (1.0 - ct)), (row1, col1, rt * ct)):
        if wgt > 0.0:
            total += wgt * float(field[r, c])
    return total


def object_velocity(obj, time_s):
    """(vx, vy) of a D7 runtime object at episode time t: obj.velocity(t) when it has one, else the central difference
    of obj.position (one-sided at t < FD_STEP_S)."""
    method = getattr(obj, "velocity", None)
    if callable(method):
        vx, vy = method(float(time_s))
        return float(vx), float(vy)
    lo = max(0.0, float(time_s) - FD_STEP_S)
    hi = float(time_s) + FD_STEP_S
    x0, y0 = obj.position(lo)
    x1, y1 = obj.position(hi)
    return (float(x1) - float(x0)) / (hi - lo), (float(y1) - float(y0)) / (hi - lo)


def d7_object_velocities(env, rows):
    """[(row, slot, vx, vy)] of the D7-owned slots of ``rows`` from the intruder module (env._d7_bridge: the E4
    adapter's runtime episode objects at their last update time). A not-admitted row (D0: no intruder, or the frozen
    moving-basin natives) has none (velocity 0), except a training row whose moving-basin-v2 natives run at D0
    (train_mbv2_fix, NotAdmittedBridge.moving_row): its movers' velocities at the row's last update time. Fails closed
    when the bridge has no adapter episodes."""
    bridge = env._d7_bridge
    adapter = getattr(bridge, "adapter", None)
    episodes = getattr(adapter, "episodes", None)
    if episodes is None or not callable(getattr(adapter, "_slots", None)):
        raise A.A11Error("rw_obstacle vnext: the D7 bridge exposes no adapter episodes (intruder velocities)")
    moving_row = getattr(bridge, "moving_row", None) if getattr(bridge, "d0_movers", False) else None
    out = []
    for i in rows:
        if callable(getattr(bridge, "is_not_admitted", None)) and bridge.is_not_admitted(i):
            row = moving_row(int(i)) if moving_row is not None else None
            if row is not None and row["last_time_s"] >= 0.0:
                for slot, obj in row["objects"]:
                    vx, vy = object_velocity(obj, row["last_time_s"])
                    out.append((int(i), int(slot), vx, vy))
            continue
        episode = episodes.get(int(i))
        if episode is None or episode.last_time_s < 0.0:
            continue
        slots = adapter._slots(episode.assignment.candidate)
        for slot, obj in zip(slots, episode.objects):
            vx, vy = object_velocity(obj, episode.last_time_s)
            out.append((int(i), int(slot), vx, vy))
    return out


def build(env):
    """None when no env-side switch is active (old behaviour); else the bound A11 state."""
    switches = A.read_switches(env.cfg)
    if not A.env_active(switches):
        return None
    return A11HazardNav(env, switches)
