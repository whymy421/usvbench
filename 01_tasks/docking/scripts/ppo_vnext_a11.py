"""A11 stage 1, trainer side (todo A11 step 3; spec SPEC_ppo_reward_v_next_20261125 sections 4, 6, 7, 8, 14).

Switches (CLI of scripts/train_journal_ppo.py; every one defaults to the OLD behaviour, and with all of them old
NOTHING here runs: no preflight block, no ppo_fix entry, same agent config digests, same env cfg):
  --a11-rw-terminal old|tiers5   env cfg rw_terminal (tasks/hazard_nav/a11_hazard_nav.py). With tiers5 the trainer
                                 ALSO (a) adds no failure penalty of its own (ppo_penalty_g77c is replaced by
                                 TerminalSettled: zero top-up, rows counted), (b) treats the end at the extreme time
                                 as a TRUE terminal: no time-limit bootstrap (ppo_bootstrap_g77d is not installed;
                                 agent._time_limit_bootstrap stays the yaml False, guarded) and every done row reaches
                                 skrl as terminated (a TIMEOUT row's truncated flag is moved to terminated, so no skrl
                                 version can bootstrap it), (c) replaces a code-9 row's non-finite reward by the
                                 dangerous tier (-rw_terminal_dangerous) instead of -25. (Stage 1 also tied the reward
                                 scale 1/50 to tiers5; stage 2 moved it to --a11-rw-scale, controller decision
                                 2026-11-26 no. 1.)
  --a11-rw-scale old|vnext       stage 2: agent.rewards_shaper_scale = the yaml value (old) or 1/50 (vnext), no
                                 per-step clipping; independent of --a11-rw-terminal.
  --budget-timesteps N           stage 2 (controller decision 2026-11-26 no. 3): with --a11-decision-hz 10 the PPO step
                                 budget MUST be given explicitly (one PPO step = 6 control ticks: the old default of
                                 96000 steps would be 6x the simulated time); the block stamps the simulated seconds per
                                 env and their ratio to the vessel's old default (same simulated time = old / 6).
  --a11-rw-dangerous V           env cfg rw_terminal_dangerous (default 60; tiers5 only).
  --a11-obs-clock off|on         env cfg obs_clock; the policy observation space is patched 42 -> 44 after make_env
                                 (before the skrl wrapper: networks and RunningStandardScaler take 44), checked on the
                                 built agent.
  --a11-gamma-rule old|vnext     agent.discount_factor = 0.8 ** (1 / N) (tasks/_shared/ppo_vnext_a11.gamma_vnext),
                                 applied through the G77 step-6 discount machinery (ppo_discount_g77s6: planned config,
                                 g46 gamma, skrl agent, guard); refused together with --g77s6-discount-factor.
  --a11-decision-hz 60|10        StepHold below: one PPO step = 60/hz control ticks with the command held; an episode
                                 ending inside the hold ends there (its row gets the zero command for the remaining
                                 ticks, whose rewards belong to the NEXT episode and are dropped, 疑问 4); the ticks'
                                 rewards are merged as sum_j gamma_tick^j r_j, gamma_tick = gamma ** (1 / ticks)
                                 (physical-time discounting); termination codes are latched per row
                                 (base.a11_macro_termination_codes, read by StepMonitor and ppo_bootstrap_g77d).
Stage 3 (owner answers 2026-11-26, 总待办 1.9; RESULT_ppo_reward_impl_stage3_wiring_20261126.md): every switch of
tasks/_shared/ppo_vnext_a11.SWITCHES has a flag --a11-<name with dashes> (answer 1: CLI -> env cfg attribute, like the
stage-1/2 switches; not eval_protocol.KNOWN_SCIENTIFIC_ENV):
  --a11-rw-progress-amp old|vnext, --a11-rw-progress-clawback off|on, --a11-rw-time-cost old|vnext,
  --a11-rw-obstacle old|vnext, --a11-rw-astern old|vnext, --a11-rw-circle off|on, --a11-rw-offline off|on,
  --a11-obs-sk-timer off|on, --a11-obs-speed-norm fixed2|vessel_top, --a11-obs-yawrate-norm fixed|vessel_rmax
                                 env side (tasks/hazard_nav/a11_hazard_nav.py). The en-route terms and the claw-back
                                 are refused without --a11-rw-terminal tiers5 (answer 8); rw_offline / obs_sk_timer have
                                 no wired carrier (line tasks / station keeping) and are refused. With
                                 rw_progress_amp vnext the block carries progress_gamma_tick = the run's PPO discount
                                 (plan g46.gamma) ** (1 / hold ticks), set as env cfg a11_progress_gamma_tick.
  --a11-budget-rule old|vnext    spec 9 / answer 4 (rule_budget below): PPO steps per env = E x T_std_med(task, vessel)
                                 x decision_hz, E = DEFAULT_BUDGET[blueboat] / (T_std_med(task, blueboat) x 60) (the
                                 BlueBoat's current equivalent episodes), T_std_med = the median referee standard time
                                 over the task x vessel training pool scenarios (POOL_ENVS x POOL_EPISODES keys of the
                                 run's training seed); rounded UP to a multiple of CHECKPOINT_PARTS x rollouts.
                                 Refused together with --budget-timesteps.
  --a11-mixture-exceptions old|calm  answer 6: the J10 exception slots of the training mixture are calm
                                 (TrainingMixture.exceptions_calm); refused where (task, vessel) has no exception (every
                                 hazard_nav task: the three exceptions are BlueBoat station keeping / docking).
  --a11-obs-frames 1|3           spec 8 (owner 2026-11-26 night '做'): env cfg obs_frames; 3 = the policy's own ray frames
                                 of t - K and t - 2K re-projected into the current pose (tasks/hazard_nav/a11_hazard_nav
                                 RayFrames), + 72 observation numbers (42 -> 114, 116 with the clock); moving_basin only
                                 (every other task refuses it: ppo_vnext_a11.frames_refusal). A skipped observation tick
                                 (stale frame) fails the completion check (Installed.problems).
  NOT wired: curriculum (answer 5) - tasks/_shared/ppo_vnext_a11.PENDING.
Stage 1 accepts the switches on the hazard_nav journal tasks only (ppo_vnext_a11.STAGE1_TASKS) and refuses them
together with the G77 step 7 / 8 / 9 / D22 switches (never built or tested together). Pure Python except the
step wrapper (torch passed in by the tensors it receives).
Stage 3 wiring part 2 (RESULT_ppo_reward_impl_stage3_wiring_part2_20261126.md): every journal carrier
(ppo_vnext_a11.CARRIED); the family refusals are ppo_vnext_a11.family_problems (what each family carries; a carrier
without referee lines refuses everything that needs them, gamma_rule and budget_rule included - none since
RESULT_path_hazard_uncap_a11_20261126: path_hazard has its lines, frozen_deadline_of builds its pool deadlines).
Two more switches:
  --a11-rw-sk-window off|on      station keeping: spec 11 window charge (needs tiers5)
  --a11-rw-dock-entry off|on     docking: spec 11 first berth-mouth crossing charge (needs tiers5)
A11 v6 (RESULT_a11_astern_event_harbour_p_20261126.md):
  --a11-rw-astern-event off|vnext  spec 17 long-astern event penalty (every task; needs tiers5)
  --a11-rw-progress-amp vnext on the harbour mission = the spec-18 phase-interval progress p (carried since v6)
A11 v8 (2026-11-27, R/RESULT_obstacle_hint_calibration_20261127.md):
  --a11-rw-obstacle hint1          spec 19 distance hint (needs tiers5; every carrier of rw_obstacle)
  --a11-obs-frames-reproject interp_fill|interp|nearest   obs_frames 3 re-projection (default interp_fill; only with
                                 --a11-obs-frames 3); the per-vessel frame offsets (BlueBoat 12 / 36, WAM-V 30 / 84
                                 ticks) are stamped in the block ('obs_frames_spacing') and the env summary
A11 v9 (2026-11-27, spec 21, controller; the B11 contrast training):
  --a11-rw-obstacle hint2          hint1's distance zone max-combined with the own-speed time zone (calibration
                                 candidate S0.5, tau0 = t_stop, the same payment and cap; needs tiers5)
B2 (2026-12-01, docking; tasks/docking/a11_docking.py):
  --a11-obs-dock-motion off|on     observation + 3 after the clock (obs_extra counts it; the evaluator reproduces it)
  --a11-dock-curriculum off|on|inside   inside = four start kinds (inside the berth first); training only
  --a11-dock-danger-by-stage off|on     dangerous tier 20 / 20 / 40 / 60 by start kind (needs tiers5, a curriculum,
                                 --a11-rw-dangerous 60 = the code-9 replacement); training only
T-20 (2026-12-02, docking; A11 v13):
  --a11-dock-curriculum inside5   five start kinds (inside / 2 m / 5 m / half / full)
  --a11-dock-promote-count journal|referee   promotion counts from the sim result or the referee tier
  --a11-dock-promote-by training|validation  promotion by the training episodes or the validation arena
                                 (--a11-curriculum-validate-every / -screen-min / -time-factor / -early-stop apply)
  --a11-rw-dock-bowl off|on       depth-weighted hold in Phi + a success depth bonus (needs rw_dock_hold on)
The policy observation of a family is its base width + the A11 numbers (clock 2, station-keeping timer 1): the base
width is read from the env's observation space at install time (Installed; docking's base depends on its reward
version) and recorded in the block's obs_dim; budget_rule reads each family's frozen deadlines (pool_deadlines).
"""
from __future__ import annotations

import importlib
import json
import math
import os
import sys
import statistics

A11_TRAINER_VERSION = "a11-trainer-stage3-v11"  # v11 (2026-12-02, T20261201-20): --a11-dock-promote-count /
#                                                  -by (docking validation arena, DOCK_VALIDATION_RULE),
#                                                  --a11-rw-dock-bowl, --a11-dock-curriculum inside5;
#                                                  v10 (2026-12-01, T20261201-17): --a11-curriculum, its
#                                                  promote rule, --a11-curriculum-mix / -validate-every, ValidationGate;
#                                                  v9 (2026-12-01, B2): --a11-obs-dock-motion (obs_extra + 3),
#                                                  --a11-dock-curriculum inside, --a11-dock-danger-by-stage; v2: the five other families; v3: path_hazard lines; v4: obs_frames;
#                                                  v5: --a11-rw-astern-event (spec 17), harbour progress (spec 18);
#                                                  v6: the per-tick discount also stamped for rw_astern_event (17.8);
#                                                  v7: rw_obstacle hint1 (spec 19), --a11-obs-frames-reproject and the
#                                                  per-vessel frame offsets in the block (2026-11-27);
#                                                  v8: rw_obstacle hint2 (spec 21, 2026-11-27)
CLI = {"rw_terminal": "--a11-rw-terminal", "obs_clock": "--a11-obs-clock", "gamma_rule": "--a11-gamma-rule",
       "decision_hz": "--a11-decision-hz", "rw_scale": "--a11-rw-scale", "obs_frames": "--a11-obs-frames",
       "obs_frames_reproject": "--a11-obs-frames-reproject"}
REPROJECT_VALUES = ("interp_fill", "interp", "nearest")   # = ppo_vnext_a11.SWITCHES obs_frames_reproject (tested)
INT_FLAGS = ("decision_hz", "obs_frames")             # = tasks/_shared/ppo_vnext_a11.INT_SWITCHES
STAGE3_HELP = {
    "rw_progress_amp": "spec 3: Phi = 20 p (p = 1 - remaining route / start route, clipped to [0, 1])",
    "rw_progress_clawback": "spec 3: Phi(next) = 0 on the step the episode ends (needs tiers5 and rw_progress_amp)",
    "rw_time_cost": "spec 5.1: old slow fee out, time cost cap 2 in (needs tiers5)",
    "rw_obstacle": "spec 5.2: old proximity terms out, time-to-contact / edge term cap 2 in (vnext) or the spec-19 "
                   "distance hint 0.75 x rise of [1 - d / 0.5 L]^2 per encounter, cap 2 (hint1) or hint1 max-combined "
                   "with the own-speed time zone [1 - tau / t_stop]^2 (hint2, spec 21) (needs tiers5)",
    "rw_astern": "spec 5.3: old reverse-throttle cost out, astern distance term cap 2 in (needs tiers5)",
    "rw_circle": "spec 5.4: circling term cap 1 (needs tiers5)",
    "rw_offline": "spec 5.5: off-the-line term (path following / path hazard; needs tiers5)",
    "obs_sk_timer": "spec 8: station-keeping timer observation (station keeping)",
    "obs_speed_norm": "spec 8: surge / sway observation divided by the vessel's top speed",
    "obs_yawrate_norm": "spec 15: yaw-rate observation divided by the vessel's measured r_max",
    "budget_rule": "spec 9: PPO steps = E episodes x median standard time / dt (refused with --budget-timesteps)",
    "mixture_exceptions": "answer 6 (CHANGED by the owner 11-26 evening: the exceptions stay D2, the default; calm is "
                          "available but NOT the chosen setting): the J10 exception slots of the training mixture "
                          "are calm",
    "rw_sk_window": "spec 11: station-keeping a+20..a+80 window charge, cap 2 (station keeping; needs tiers5)",
    "rw_dock_entry": "spec 11: docking first berth-mouth crossing speed charge, cap 1 (docking; needs tiers5)",
    "rw_dock_hold": "docking pilot 12-01: hold fraction in the potential, Phi = 15 p_path + 5 f (needs progress_amp vnext)",
    "dock_curriculum": "docking pilot 12-01: spec 10 easy-to-hard training starts (training only); on = easy / half / "
                       "full (c25267d), inside = B2 four kinds inside / easy / half / full, inside5 = T-20 five kinds "
                       "inside / easy / 5 m / half / full",
    "dock_promote_count": "T-20 (D20261202-02): the docking curriculum's success counts from the sim's episode result "
                          "(journal, default) or the referee tier (referee; needs a dock curriculum and tiers5)",
    "dock_promote_by": "T-20 (D20261201-04): docking promotion by the training episodes (default) or by the "
                       "validation arena (seed 11003, calm, D0; two consecutive >= 48 / 64; needs dock_promote_count "
                       "referee); training only",
    "dock_circle_rule": "D20261202-05 suppl. 2 (42q7): the circling rule's progress record needs a new episode high by "
                        "0.5 hull lengths (old) or 1.5 (record_1p5L); docking only, training only",
    "rw_dock_r1": "T20261203-02 (D20261203-03 + D20261203-06): the 42r1 docking reward F = A+B+C+D+E+H (0..50) "
                  "instead of Phi, + speed parts V, the hold heading pay and the outcome table; numbers from "
                  "--a11-dock-r1-params; training only",
    "dock_top_mix": "T20261203-02 (owner 2026-12-03 20:05): the docking curriculum's top stage draws its table mix "
                    "(mixed, default; inside5 = 80 %% full / 20 %% half) or every start full (full; needs dock_curriculum "
                    "on / inside / inside5); training only",
    "rw_dock_bowl": "T-20 (D20261201-06): Phi = 15 p_path + 5 f w(d), w = 1 - 0.6 (d / R)^2, + 3 (1 - (d / R)^2) at an "
                    "on-time / late settlement (needs rw_dock_hold on and tiers5); training only",
    "obs_dock_motion": "B2 12-01: docking observation + [surge / U_top, sway / U_top, yaw rate / r_max] of the own-state "
                       "estimate, after the clock (OBSERVATION switch: the evaluator reproduces it)",
    "dock_danger_by_stage": "B2 12-01: docking tiers5 dangerous tier by start kind, inside / easy 20, half 40, full 60 "
                            "(needs tiers5, a dock curriculum, rw_terminal_dangerous 60; training only)",
    "dock_promote_on": "owner 12-01 evening: docking curriculum promotion counts on_time (default) or success (on time "
                       "or late), last 2 x 64 each >= 48 (needs a dock curriculum; training only)",
    "curriculum": "spec 10 (T20261201-17): easy-to-hard training starts on the reference route, rem25 / rem50 / full, "
                  "promoted by a deterministic validation of 64 episodes on seed 11003 (two consecutive >= 48); "
                  "forced_crossing / ring / iceberg; needs tiers5 and rw_progress_amp vnext; training only",
    "curriculum_promote_on": "T20261201-17: a validation episode counts when it is a success (on time or late; "
                             "default) or on_time only (needs curriculum on)",
    "rw_line": "2026-12-07: path following line reward: per new metre on the line, off-line seconds charged, old progress "
               "out; line-short episode 0 (needs tiers5 and USVBENCH_PATH_LINE_RULE; numbers --a11-line-params); training "
               "only",
    "obs_line": "2026-12-07: path following observation + [signed offset / 2 m, line direction / pi, off-line share], "
                "after the clock (OBSERVATION switch: the evaluator reproduces it)",
    "rw_route": "2026-12-09: iceberg / ring / forced crossing route reward: progress 30 / 22 / 22 at one price per metre, whole hull "
                "past the gate 10 (held), arrival 65 / 60 / 35, safe failure -15 (needs tiers5, rw_progress_amp vnext, claw-back "
                "off); training only",
    "route_starts": "2026-12-09: 60 %% formal starts, 40 %% random starts along the formal route with the clock set forward "
                    "(needs rw_route on); training only",
    "rw_astern_event": "spec 17: long-astern event penalty, 15 at the first run > 3 s / 7 s (1 s hysteresis), then 0.3 "
                       "per 1 %% of the direct-run time, cap 30 (every task; needs tiers5)",
    "train_deadline": "总管 12-13: the tiers5 training episode ends at the first tick >= T_ext (extreme, default) or at "
                      "the exam env's runtime cap, a success after T_ext by then settling late (exam; docking only here; "
                      "needs tiers5 and USVBENCH_REFEREE=vnext); training only",
    "kext_table": "总管 12-13: the k table of the training lines: v1 (default, the referee's d696b50e) or v2 (the exam "
                  "yardstick KREFIT fit_r4 922b0da6: T_ext of the episode end / verdict / score / charges; the clock "
                  "observation keeps v1); docking only, needs tiers5; training only. bing (史进 12-15): the 丙 table "
                  "2397dd92 for every A11 line incl. the clock observation; the evaluation must run --a11-kext-table "
                  "bing too (scripts/a11_eval_launch.py); needs tiers5 in training. wamv (WAM-V conversion 12-21): the "
                  "WAM-V table 65e58fe1, wired as bing, WAM-V only; with gamma_rule vnext needs vessel_scale on",
    "vessel_scale": "WAM-V conversion (史进 12-21; tasks/_shared/vessel_scale.py, dock_vessel_scale.py): GAE lambda = "
                    "1 - (1 - lambda) / R, rollouts = round(rollouts x R), gamma_vnext = 0.8 ** (1 / (N_small x R)), R = the "
                    "vessel's on-time line / the BlueBoat's (5 s dwell included), and the docking reward / start speeds "
                    "converted by the env: give the SMALL boat's --a11-dock-r1-params; a no-op on the BlueBoat; training only",
}
# the CLI choices (= tasks/_shared/ppo_vnext_a11.SWITCHES, checked by test_a11_vnext_stage3_wiring; the shared module
# is loaded through the trainer's namespace package, so its table cannot be imported here at parser-build time)
STAGE3_VALUES = {"rw_progress_amp": ("old", "vnext"), "rw_progress_clawback": ("off", "on", "safe_half"),
                 "rw_time_cost": ("old", "vnext"), "rw_obstacle": ("old", "vnext", "hint1", "hint2"),
                 "rw_astern": ("old", "vnext"),
                 "rw_circle": ("off", "on"), "rw_offline": ("off", "on"), "obs_sk_timer": ("off", "on"),
                 "obs_speed_norm": ("fixed2", "vessel_top"), "obs_yawrate_norm": ("fixed", "vessel_rmax"),
                 "budget_rule": ("old", "vnext"), "mixture_exceptions": ("old", "calm"),
                 "rw_sk_window": ("off", "on"), "rw_dock_entry": ("off", "on"),
                 "rw_astern_event": ("off", "vnext"), "rw_dock_hold": ("off", "on"),
                 "dock_curriculum": ("off", "on", "inside", "inside5", "formal"), "obs_dock_motion": ("off", "on"),
                 "dock_danger_by_stage": ("off", "on"), "dock_promote_on": ("on_time", "success"),
                 "curriculum": ("off", "on"), "curriculum_promote_on": ("success", "on_time"),
                 "dock_promote_count": ("journal", "referee"), "dock_promote_by": ("training", "validation"),
                 "rw_dock_bowl": ("off", "on"), "dock_circle_rule": ("old", "record_1p5L"),
                 "rw_line": ("off", "on"), "obs_line": ("off", "on"),
                 "rw_route": ("off", "on"), "route_starts": ("off", "on"),
                 "rw_dock_r1": ("off", "on"), "dock_top_mix": ("mixed", "full"),
                 "train_deadline": ("extreme", "exam"), "kext_table": ("v1", "v2", "bing", "wamv"),
                 "vessel_scale": ("off", "on")}
for _name in STAGE3_HELP:
    CLI[_name] = "--a11-" + _name.replace("_", "-")
CLI_DANGEROUS = "--a11-rw-dangerous"
# B2 (coordinator 2026-12-01): the three dock_danger_by_stage sizes, inside AND easy / half / full (default 20,40,60);
# only with --a11-dock-danger-by-stage on; the full value must equal --a11-rw-dangerous (the code-9 replacement)
CLI_DOCK_DANGER = "--a11-dock-danger-values"
DOCK_DANGER_FIELD = "dock_danger_values"            # = tasks/_shared/ppo_vnext_a11.DOCK_DANGER_FIELD
CLI_DOCK_R1 = "--a11-dock-r1-params"
CLI_LINE = "--a11-line-params"
LINE_FIELD = "line_params"                          # = tasks/path_following/a11_path_following.LINE_FIELD
CLI_DOCK_PROMOTE_MIN = "--a11-dock-promote-min"          # T20261203-02: validation pass line (default 48 / 64)
CLI_DOCK_PROMOTE_STREAK = "--a11-dock-promote-streak"    # consecutive passing validations (default 2)
CLI_DOCK_STAGE_BUDGET = "--a11-dock-stage-budget"        # force the next stage after this budget share (0 = off)
CLI_DOCK_FINAL_FORMAL = "--a11-dock-final-formal"        # the last share of the budget at the top stage (0 = off)
STARTS_SPLIT_SHARE = 0.2                                 # addendum 10 item 4: the record's mark without a final share
CLI_DOCK_VALIDATE_ALWAYS = "--a11-dock-validate-always"  # on = a validation pause at every interval (no screen / top skip)
DOCK_R1_FIELD = "dock_r1_params"                    # = tasks/docking/a11_dock_r1.FIELD (checked by the env at build)


def parse_dock_r1_params(text, flag="--a11-dock-r1-params"):
    """'k=v,k=v' -> {k: v} (strings; the env's a11_dock_r1.check_params checks names and values at build)."""
    out = {}
    for part in [p for p in str(text).split(",") if p.strip()]:
        if "=" not in part:
            raise A11TrainerError("%s: expected k=v, got %r" % (flag, part))
        k, v = (x.strip() for x in part.split("=", 1))
        out[k] = v
    return out
# T20261201-17 (A11 v12): the curriculum's start mix and validation interval (only with --a11-curriculum on)
CLI_CURRICULUM_MIX = "--a11-curriculum-mix"
CLI_CURRICULUM_EVERY = "--a11-curriculum-validate-every"
# D20261201-04 supplement 3 (all with --a11-curriculum on): pre-screen, time limit by stage, early stop
CLI_CURRICULUM_SCREEN = "--a11-curriculum-screen-min"
CLI_CURRICULUM_TIME = "--a11-curriculum-time-factor"
CLI_CURRICULUM_EARLY = "--a11-curriculum-early-stop"
CURRICULUM_FIELD = "curriculum"                     # the plan block's curriculum entry
VALIDATION_RULE = ("A11 v12 curriculum validation (T20261201-17; D20261201-04 supplement 2): every interval_timesteps "
                   "PPO steps (validate_every x budget, a whole number of rollouts) at an iteration end, while the "
                   "stage is not the top one, PPO pauses: every env row is reset onto the validation arena (seed "
                   "11003, calm, D7 at D0, the current stage's curriculum starts), the current policy acts "
                   "deterministically (policy mean, normaliser not updated) with the decision hold until every row "
                   "finished its first episode, the outcomes go to the env's curriculum book (two consecutive >= 48 / "
                   "64 promote), then every row is reset onto new training episodes. The training episodes in flight "
                   "are cut: truncated with code %d, bootstrapped with V(s_t) for that one transition (skrl "
                   "time-limit bootstrap switched on for that record call only), no tier, no claw-back, counted apart. "
                   "Supplement 3: (1) a validation point runs the validation only when the current kind's last 64 "
                   "training episodes hold >= screen_min successes (else training goes on); (2) a validation episode "
                   "passes only within time_factor x the standard time of its remaining route (T_std x (1 - p0)); "
                   "(3) early stop: ends at 48 successes (passed) or > 16 failures (not passed), the rest undecided"
                   % 101)
DOCK_VALIDATION_RULE = ("A11 v13 docking validation promotion (T20261201-20; D20261201-04, D20261202-02): the same "
                        "pause, arena and book as VALIDATION_RULE on the docking curriculum (dock_promote_by "
                        "validation): seed 11003, calm, D7 and appearing at D0 (beyond-grid records), every row starts "
                        "at the CURRENT stage's own start kind (a11_docking: the stage's promotion kind), outcomes = "
                        "referee tiers (dock_promote_count referee); success = the referee's on time or late "
                        "(dock_promote_on success, required by the validation mode); two consecutive >= 48 / 64 "
                        "promote; time limit (D20261202-02 supplement 2) = time_factor (%s) x the FULL route's standard "
                        "time at every stage (not shortened by the remaining route): a success after it fails the "
                        "validation episode; pre-screen and early stop as supplement 3")


def dock_validation_rule(time_factor):
    """DOCK_VALIDATION_RULE with the plan's own time factor (T-20 review round 2: the text follows the run)."""
    return DOCK_VALIDATION_RULE % (repr(float(time_factor)) if time_factor else "none: no time limit")
# budget_rule: training-pool keys env 0..3 x episode 0..4 of the run's seed (20 scenarios per vessel; E5 build_scenario
# costs up to ~9 s per moving-basin key on one CPU thread, 2026-11-26 bench: 20 keys x 2 vessels ~ 6 min there, < 30 s
# on the other hazard_nav tasks; the deadlines of a task x vessel spread by about +-7 % around their median)
POOL_ENVS = 4
POOL_EPISODES = 5
BUDGET_RULE = ("A11 budget_rule vnext (spec 9, owner answer 4): PPO steps per env = E x T_std_med(task, vessel) x "
               "decision_hz, E = DEFAULT_BUDGET[blueboat] / (T_std_med(task, blueboat) x 60); T_std_med = median "
               "referee standard time over the training-pool scenarios (seed, env 0..%d, episode 0..%d); rounded up to "
               "a multiple of checkpoint parts x rollouts" % (POOL_ENVS - 1, POOL_EPISODES - 1))
SCALE_FIELD = "rewards_shaper_scale"
PENALTY_RULE = ("A11 rw_terminal tiers5: the env settles every episode once (spec 4 tiers, dangerous = "
                "-rw_terminal_dangerous); the trainer adds NO failure penalty of its own (ppo_penalty_g77c not "
                "installed); failure rows are only counted")
TERMINAL_RULE = ("A11 rw_terminal tiers5: the episode ends at the applied extreme time and that end is a TRUE "
                 "terminal: agent._time_limit_bootstrap stays False (ppo_bootstrap_g77d not installed) and every done "
                 "row reaches skrl terminated (TIMEOUT rows moved from truncated to terminated by StepHold)")


class A11TrainerError(ValueError):
    """An A11 trainer switch / combination is refused (preflight exit 2) or a wiring check failed."""


def shared_module(root):
    return importlib.import_module(root + "._shared.ppo_vnext_a11")


def add_arguments(parser):
    parser.add_argument(CLI["rw_terminal"], dest="a11_rw_terminal", default=None, choices=("old", "tiers5"),
                        help="A11 spec 4: terminal settlement (old = the task's reward; tiers5 = +60 / +35 / -5 / -25 "
                             "/ -dangerous, the episode ends at the extreme time, no trainer penalty, true terminal); "
                             "hazard_nav only")
    parser.add_argument(CLI["rw_scale"], dest="a11_rw_scale", default=None, choices=("old", "vnext"),
                        help="A11 (stage 2): uniform reward scale, old = the yaml agent.rewards_shaper_scale, vnext = "
                             "1/50 (no per-step clipping); hazard_nav only")
    parser.add_argument(CLI_DANGEROUS, dest="a11_rw_dangerous", default=None, metavar="V",
                        help="A11 spec 4: size of the dangerous tier (default 60; tiers5 only)")
    parser.add_argument(CLI["obs_clock"], dest="a11_obs_clock", default=None, choices=("off", "on"),
                        help="A11 spec 8: two clock numbers appended to the observation (44); hazard_nav only")
    parser.add_argument(CLI["gamma_rule"], dest="a11_gamma_rule", default=None, choices=("old", "vnext"),
                        help="A11 spec 6: discount 0.8 ** (1 / N) per task x vessel; hazard_nav only")
    parser.add_argument(CLI["decision_hz"], dest="a11_decision_hz", default=None, choices=("60", "10"),
                        help="A11 spec 7: policy decisions per second (command held 60/hz ticks); hazard_nav only")
    parser.add_argument(CLI["obs_frames"], dest="a11_obs_frames", default=None, choices=("1", "3"),
                        help="A11 spec 8: ray frames in the observation (3 = + the policy's own frames of t - K1 and "
                             "t - K2 re-projected into the current pose, +72 numbers; BlueBoat 0.2 / 0.6 s, WAM-V "
                             "0.5 / 1.4 s); moving_basin only")
    parser.add_argument(CLI["obs_frames_reproject"], dest="a11_obs_frames_reproject", default=None,
                        choices=REPROJECT_VALUES,
                        help="A11 spec 8: obs_frames 3 re-projection of the older frames (default interp_fill; "
                             "interp / nearest for comparison); only with --a11-obs-frames 3")
    for name, text in STAGE3_HELP.items():          # stage 3 (values = STAGE3_VALUES, checked against the table)
        parser.add_argument(CLI[name], dest="a11_" + name, default=None, choices=STAGE3_VALUES[name],
                            help="A11 stage 3, " + text + "; per family: tasks/_shared/ppo_vnext_a11.CARRIES")
    parser.add_argument(CLI_DOCK_DANGER, dest="a11_dock_danger_values", default=None, metavar="A,B,C",
                        help="B2 docking: dangerous-tier sizes inside+easy / half / full start (default 20,40,60); "
                             "only with --a11-dock-danger-by-stage on; C must equal --a11-rw-dangerous")
    parser.add_argument(CLI_DOCK_R1, dest="a11_dock_r1_params", default=None, metavar="K=V,...",
                        help="T20261203-02 docking 42r1: the reward's numbers (tasks/docking/a11_dock_r1.DEFAULTS: "
                             "center off|p3, center_a, heading off|hold, heading_k, v_back keep|back, v_ref_mps_1/2/3, "
                             "rev_cap_success, ...); only with --a11-rw-dock-r1 on")
    parser.add_argument(CLI_LINE, dest="a11_line_params", default=None, metavar="K=V,...",
                        help="path following rw_line numbers (a11_path_following.LINE_DEFAULTS: per_m 0.5, off_rate 0.2 "
                             "per second, off_cap 6 per episode); only with --a11-rw-line on")
    parser.add_argument(CLI_DOCK_PROMOTE_MIN, dest="a11_dock_promote_min", default=None, metavar="N",
                        help="T20261203-02: validation successes out of 64 to pass (default 48); only with "
                             "--a11-dock-promote-by validation")
    parser.add_argument(CLI_DOCK_PROMOTE_STREAK, dest="a11_dock_promote_streak", default=None, metavar="K",
                        help="T20261203-02: consecutive passing validations to promote (default 2); only with "
                             "--a11-dock-promote-by validation")
    parser.add_argument(CLI_DOCK_STAGE_BUDGET, dest="a11_dock_stage_budget", default=None, metavar="F",
                        help="T20261203-02: a stage held for F of the budget is promoted by force (default 0 = off); "
                             "only with --a11-dock-promote-by validation")
    parser.add_argument(CLI_DOCK_FINAL_FORMAL, dest="a11_dock_final_formal", default=None, metavar="F",
                        help="T20261203-02: from (1 - F) of the budget the top stage whatever the stage (default 0 = "
                             "off); only with --a11-dock-promote-by validation")
    parser.add_argument(CLI_DOCK_VALIDATE_ALWAYS, dest="a11_dock_validate_always", default=None, choices=("on", "off"),
                        help="T20261203-02: on = a validation pause at every interval whatever the screen or the stage "
                             "(validations at the top stage are recorded only; default off); only with "
                             "--a11-dock-promote-by validation")
    parser.add_argument(CLI_CURRICULUM_MIX, dest="a11_curriculum_mix", default=None, metavar="CUR,LEARNED,FORMAL",
                        help="T20261201-17: start shares current / learned / formal (default 0.6,0.2,0.2; spec 10); "
                             "only with --a11-curriculum on")
    parser.add_argument(CLI_CURRICULUM_EVERY, dest="a11_curriculum_validate_every", default=None, metavar="F",
                        help="T20261201-17: validation interval as a fraction of the PPO budget (default 0.05, "
                             "rounded to whole rollouts); only with --a11-curriculum on")
    parser.add_argument(CLI_CURRICULUM_SCREEN, dest="a11_curriculum_screen_min", default=None, metavar="N",
                        help="T20261201-17 supplement 3: a validation runs only when the current kind's last 64 training "
                             "episodes hold >= N successes (default 16; 0 = always); only with --a11-curriculum on")
    parser.add_argument(CLI_CURRICULUM_TIME, dest="a11_curriculum_time_factor", default=None, metavar="F",
                        help="T20261201-17 supplement 3: a validation episode passes only within F x the standard time "
                             "of its remaining route (default 1.5); only with --a11-curriculum on (or --a11-dock-promote-by "
                             "validation: there F x the FULL route's standard time at every stage, T-20 supplement 2)")
    parser.add_argument(CLI_CURRICULUM_EARLY, dest="a11_curriculum_early_stop", default=None, choices=("on", "off"),
                        help="T20261201-17 supplement 3: stop a validation once it is decided (48 successes or > 16 "
                             "failures; default on); only with --a11-curriculum on")
    return parser


def requested(args):
    """{switch: value} as given (None = not given) plus the dangerous size."""
    out = {name: getattr(args, "a11_" + name, None) for name in CLI}
    out["rw_terminal_dangerous"] = getattr(args, "a11_rw_dangerous", None)
    return out


def budget_rule_requested(args):
    return getattr(args, "a11_budget_rule", None) == "vnext"


def mixture_exceptions_calm(args):
    """The TrainingMixture.exceptions_calm flag of the run (answer 6)."""
    return getattr(args, "a11_mixture_exceptions", None) == "calm"


def frozen_deadline_of(root, carrier, task, vehicle, tier, seed, env, episode):
    """The frozen admitted deadline (s) of one scenario key of a journal family: the SAME layout builder each family
    env calls in its journal reset (D16: a key's layout is a pure function of the key)."""
    if carrier == "hazard_nav":
        J = importlib.import_module(root + ".hazard_nav.journal_hazard_nav")
        return float(J.build_scenario(task, vehicle, tier, int(seed), env, episode).deadline_s)
    if carrier == "path_following":
        J = importlib.import_module(root + ".path_following.journal_path_following")
        return float(J.journal_layout(vehicle, tier, int(seed), env, episode).deadline_s)
    if carrier == "path_hazard":
        # the env's own layout builder (path_hazard_env._journal_reset_idx; default scenario protocol as the other
        # families here)
        J = importlib.import_module(root + ".path_hazard.path_hazard_journal")
        return float(J.journal_layout(vehicle, tier, int(seed), env, episode).deadline_s)
    if carrier == "station_keeping":
        J = importlib.import_module(root + ".station_keeping.journal_station")
        return float(J.build_station_layout(tier, vehicle, int(seed), env, episode).deadline_s)
    if carrier == "docking":
        J = importlib.import_module(root + ".docking.journal_docking")
        return float(J.build_scenario(vehicle, tier, int(seed), env, episode, DOCKING_BERTH_WALLS).deadline_s)
    if carrier == "harbor_mission":
        J = importlib.import_module(root + ".harbor_mission.harbor_journal")
        return float(J.journal_layout(vehicle, tier, int(seed), env, episode).deadline_s)
    raise A11TrainerError("%s: no frozen-deadline builder for carrier %r" % (CLI["budget_rule"], carrier))


# the journal docking cfgs build the walled berth (journal_runtime_cfg_v2 DockingBlueBoatWallEnvCfg; checked by the
# part-2 docking test against the template cfg)
DOCKING_BERTH_WALLS = True


def pool_standard_times(task, vehicle, seed, root, num_envs, carrier="hazard_nav"):
    """Referee standard times (s) of the training-pool scenarios: keys (seed, env 0..POOL_ENVS-1 (at most the run's
    envs), episode 0..POOL_EPISODES-1), the family's layout builder (frozen_deadline_of), route length from each
    scenario's frozen deadline (journal_referee_vnext.route_length, k_standard; episode_lines with no condition
    component)."""
    A = shared_module(root)
    table = A.referee.load_table()
    plan_tier = 2
    out = []
    for env in range(min(POOL_ENVS, int(num_envs))):
        for episode in range(POOL_EPISODES):
            deadline = frozen_deadline_of(root, carrier, task, vehicle, plan_tier, seed, env, episode)
            lines = A.episode_lines(task, vehicle, deadline, [], table)
            out.append(float(lines["standard_time_s"]))
    return out


def rule_budget(args, info, root, default_budget, num_envs, checkpoint_parts, rollouts, times=None):
    """Stage 3 budget_rule vnext (module docstring): the block with the rule's PPO step budget per env.
    ``times``: {vehicle: [standard times]} (tests; default = pool_standard_times)."""
    if getattr(args, "budget_timesteps", None) is not None:
        raise A11TrainerError("%s vnext computes the budget: --budget-timesteps is refused with it" % CLI["budget_rule"])
    A = shared_module(root)
    carrier = info["carrier"]
    if carrier not in A.CARRIED or info["journal_task"] not in A.CARRIED[carrier]:
        raise A11TrainerError("%s is wired for the journal tasks of %s only" % (CLI["budget_rule"], sorted(A.CARRIED)))
    if carrier in A.LINES_UNAVAILABLE:
        raise A11TrainerError("%s needs the referee standard time, which %s does not have (journal_referee_vnext."
                              "route_length gives no route length for it)" % (CLI["budget_rule"], info["journal_task"]))
    hz = A.check_switch("decision_hz", 60 if getattr(args, "a11_decision_hz", None) is None
                        else int(args.a11_decision_hz))
    task, vehicle, vessel = info["journal_task"], info["vehicle"], info["vessel"]
    small = "blueboat_v2"
    seed = int(args.training_seed)
    if times is None:
        times = {v: pool_standard_times(task, v, seed, root, num_envs, carrier=carrier)
                 for v in sorted({vehicle, small})}
    med_small = statistics.median(times[small])
    med = statistics.median(times[vehicle])
    episodes = float(default_budget["blueboat"]) / (med_small * A.CONTROL_HZ)
    raw = episodes * med * hz
    unit = int(checkpoint_parts) * int(rollouts)
    steps = int(math.ceil(raw / unit - 1.0e-9)) * unit
    return {"rule": BUDGET_RULE, "task": task, "vehicle": vehicle, "decision_hz": hz,
            "pool": {"seed": seed, "envs": min(POOL_ENVS, int(num_envs)), "episodes": POOL_EPISODES,
                     "count_small": len(times[small]), "count": len(times[vehicle])},
            "standard_time_median_s": med, "standard_time_median_blueboat_s": med_small,
            "episodes_E": episodes, "ppo_steps_raw": raw, "rounding_unit": unit, "ppo_steps_per_env": steps,
            "simulated_s_per_env": steps * (A.CONTROL_HZ // hz) / float(A.CONTROL_HZ),
            "old_default_ppo_steps_per_env": int(default_budget[vessel])}


def budget_block(budget, explicit, default_budget, hold):
    """Stage 2 (controller decision 2026-11-26 no. 3): the PPO step budget of the run in simulated time. With a
    decision hold (> 1 tick) the budget must be given explicitly (refusal otherwise)."""
    if hold > 1 and not explicit:
        raise A11TrainerError("with %s %d one PPO step is %d control ticks: give --budget-timesteps explicitly (same "
                              "simulated time as the old default %d steps = %d)"
                              % (CLI["decision_hz"], 60 // hold, hold, int(default_budget), int(default_budget) // hold))
    simulated = float(budget) * hold / 60.0
    old_simulated = float(default_budget) / 60.0
    return {"ppo_steps_per_env": int(budget), "explicit": bool(explicit), "hold_ticks": int(hold),
            "control_ticks_per_env": int(budget) * int(hold), "simulated_s_per_env": simulated,
            "old_default_ppo_steps_per_env": int(default_budget), "old_default_simulated_s_per_env": old_simulated,
            "simulated_time_ratio_to_old_default": simulated / old_simulated,
            "rule": "simulated seconds per env = PPO steps x hold ticks / 60 Hz; same simulated time as the old runs "
                    "= old default steps / hold ticks (controller decision 2026-11-26 no. 3)"}


def block(args, info, agent_cfg, mods, *, max_deadline_s, others, budget=None, default_budget=None,
          budget_rule=None):
    """The preflight 'a11' block, or None when every switch is old (nothing of A11 runs).

    ``others``: {name: block or None} of the G77 step-6/7/8/9/D22 switches of the same run (refusals).
    ``budget`` / ``default_budget``: the run's PPO step budget per env and the vessel's old default (stage 2).
    ``budget_rule``: the rule_budget block when --a11-budget-rule vnext (stage 3; the budget is already its value)."""
    A = mods.a11
    given = requested(args)
    if set(given) - {"rw_terminal_dangerous"} != set(A.DEFAULTS):
        raise A11TrainerError("the trainer's A11 flags %s differ from the shared switch table %s"
                              % (sorted(set(given) - {"rw_terminal_dangerous"}), sorted(A.DEFAULTS)))
    try:
        switches = {name: A.check_switch(name, A.DEFAULTS[name] if given[name] is None else
                                         (int(given[name]) if name in INT_FLAGS else given[name]))
                    for name in A.DEFAULTS}
        dangerous = A.check_dangerous(A.DANGEROUS_DEFAULT if given["rw_terminal_dangerous"] is None
                                      else given["rw_terminal_dangerous"])
    except A.A11Error as exc:
        raise A11TrainerError(str(exc)) from None
    if given["rw_terminal_dangerous"] is not None and switches["rw_terminal"] != "tiers5":
        raise A11TrainerError("%s needs %s tiers5" % (CLI_DANGEROUS, CLI["rw_terminal"]))
    danger_given = getattr(args, "a11_dock_danger_values", None)
    if danger_given is not None and switches["dock_danger_by_stage"] != "on":
        raise A11TrainerError("%s needs %s on" % (CLI_DOCK_DANGER, CLI["dock_danger_by_stage"]))
    try:
        danger_values = A.check_dock_danger_values(A.DOCK_DANGER_DEFAULT if danger_given is None else danger_given)
    except A.A11Error as exc:
        raise A11TrainerError(str(exc)) from None
    r1_given = getattr(args, "a11_dock_r1_params", None)
    if r1_given is not None and switches.get("rw_dock_r1", "off") != "on":
        raise A11TrainerError("%s needs %s on" % (CLI_DOCK_R1, CLI["rw_dock_r1"]))
    r1_params = (None if switches.get("rw_dock_r1", "off") != "on" else
                 (parse_dock_r1_params(r1_given) if r1_given is not None else {}))
    line_given = getattr(args, "a11_line_params", None)
    if line_given is not None and switches.get("rw_line", "off") != "on":
        raise A11TrainerError("%s needs %s on" % (CLI_LINE, CLI["rw_line"]))
    line_params = (None if switches.get("rw_line", "off") != "on" else
                   (parse_dock_r1_params(line_given, CLI_LINE) if line_given is not None else {}))
    mix_given = getattr(args, "a11_curriculum_mix", None)
    every_given = getattr(args, "a11_curriculum_validate_every", None)
    screen_given = getattr(args, "a11_curriculum_screen_min", None)
    time_given = getattr(args, "a11_curriculum_time_factor", None)
    early_given = getattr(args, "a11_curriculum_early_stop", None)
    # T-20: the docking validation arena takes the validation flags too (not the mix: docking has its own stage mixes)
    dock_validation = switches.get("dock_promote_by", "training") == "validation"
    if mix_given is not None and switches["curriculum"] != "on":
        raise A11TrainerError("%s / %s / %s / %s / %s need %s on" % (       # the T-17 wording (tested)
            CLI_CURRICULUM_MIX, CLI_CURRICULUM_EVERY, CLI_CURRICULUM_SCREEN, CLI_CURRICULUM_TIME, CLI_CURRICULUM_EARLY,
            CLI["curriculum"]))
    if any(v is not None for v in (every_given, screen_given, time_given, early_given)) \
            and switches["curriculum"] != "on" and not dock_validation:
        raise A11TrainerError("%s / %s / %s / %s / %s need %s on (or %s validation)" % (
            CLI_CURRICULUM_MIX, CLI_CURRICULUM_EVERY, CLI_CURRICULUM_SCREEN, CLI_CURRICULUM_TIME, CLI_CURRICULUM_EARLY,
            CLI["curriculum"], CLI["dock_promote_by"]))
    try:
        curr_screen = int(A.curriculum.SCREEN_MIN if screen_given is None else screen_given)
        curr_time = float(A.curriculum.TIME_FACTOR if time_given is None else time_given)
    except (TypeError, ValueError):
        raise A11TrainerError("%s needs an integer and %s a number" % (CLI_CURRICULUM_SCREEN, CLI_CURRICULUM_TIME)) \
            from None
    if not 0 <= curr_screen <= A.curriculum.SCREEN_WINDOW:
        raise A11TrainerError("%s must be in [0, %d] (got %r)" % (CLI_CURRICULUM_SCREEN, A.curriculum.SCREEN_WINDOW,
                                                                   screen_given))
    if not (math.isfinite(curr_time) and curr_time > 0.0):
        raise A11TrainerError("%s must be > 0 (got %r)" % (CLI_CURRICULUM_TIME, time_given))
    curr_early = A.curriculum.EARLY_STOP if early_given is None else early_given == "on"
    dock_given = {k: getattr(args, "a11_dock_" + k, None) for k in ("promote_min", "promote_streak", "stage_budget",
                                                                     "final_formal", "validate_always")}
    if any(v is not None for v in dock_given.values()) and not dock_validation:
        raise A11TrainerError("%s / %s / %s / %s need %s validation" % (CLI_DOCK_PROMOTE_MIN, CLI_DOCK_PROMOTE_STREAK,
                                                                       CLI_DOCK_STAGE_BUDGET, CLI_DOCK_FINAL_FORMAL,
                                                                       CLI["dock_promote_by"]))
    try:
        dock_min = int(A.curriculum.PROMOTE_MIN if dock_given["promote_min"] is None else dock_given["promote_min"])
        dock_streak = int(A.curriculum.PROMOTE_STREAK if dock_given["promote_streak"] is None
                          else dock_given["promote_streak"])
        dock_stage_share = float(0.0 if dock_given["stage_budget"] is None else dock_given["stage_budget"])
        dock_final_share = float(0.0 if dock_given["final_formal"] is None else dock_given["final_formal"])
    except (TypeError, ValueError):
        raise A11TrainerError("%s / %s need integers, %s / %s numbers" % (CLI_DOCK_PROMOTE_MIN, CLI_DOCK_PROMOTE_STREAK,
                                                                         CLI_DOCK_STAGE_BUDGET, CLI_DOCK_FINAL_FORMAL)) \
            from None
    if not (1 <= dock_min <= A.curriculum.VALIDATION_EPISODES and dock_streak >= 1
            and 0.0 <= dock_stage_share < 1.0 and 0.0 <= dock_final_share < 1.0):
        raise A11TrainerError("docking promotion numbers out of range: min %r (1..64), streak %r (>= 1), stage "
                              "share %r and final share %r ([0, 1))" % (dock_min, dock_streak, dock_stage_share,
                                                                        dock_final_share))
    rows = getattr(args, "num_envs", None)
    if (switches["curriculum"] == "on" or dock_validation) and rows is not None \
            and int(rows) != A.curriculum.VALIDATION_EPISODES:
        # T-20 review: a validation is one first episode per env row; the promotion rule is out of exactly 64
        raise A11TrainerError("the validation arena needs --num-envs %d (one validation episode per row; got %s)"
                              % (A.curriculum.VALIDATION_EPISODES, rows))
    try:
        curr_mix = A.curriculum.check_mix(A.curriculum.DEFAULT_MIX if mix_given is None else mix_given)
        curr_every = A.curriculum.check_every(A.curriculum.DEFAULT_VALIDATE_EVERY if every_given is None
                                              else every_given)
    except A.curriculum.CurriculumError as exc:
        raise A11TrainerError(str(exc)) from None
    start_mix = dock_start_mix_block(A, info, switches)
    if not A.any_active(switches):
        return None
    task, vehicle, carrier = info["journal_task"], info["vehicle"], info["carrier"]
    if carrier not in A.CARRIED or task not in A.CARRIED[carrier]:
        raise A11TrainerError("A11 switches are wired for the journal tasks %s only (got %s / %s)"
                              % (", ".join(t for ts in A.CARRIED.values() for t in ts), carrier, task))
    # ---- stage 3 rules (owner answers 2026-11-26) + the family scope (stage 3 wiring part 2)
    problems = A.family_problems(carrier, task, switches, trainer=True)
    if switches.get("train_deadline", "extreme") != "extreme" and A.referee.selected_referee() != "vnext":
        # 总管 12-13: the exam's episode end is the v-next runtime cap; under v1 there is no such cap to train to
        problems.append("%s %s needs USVBENCH_REFEREE=vnext (got %s)" % (CLI["train_deadline"], switches["train_deadline"],
                                                                         A.referee.selected_referee()))
    problems.extend(A.kext_problems(switches, vehicle))              # WAM-V conversion 12-21: wamv table on the WAM-V only
    if switches.get("kext_table", "v1") in A.KEXT_TABLES_ALL and switches["rw_terminal"] != "tiers5":
        # dock reward v2b: the env accepts bing without tiers5 (the evaluation's clock); a training needs tiers5
        problems.append("%s %s only together with %s tiers5 (it moves the tiers5 lines and episode end)"
                        % (CLI["kext_table"], switches["kext_table"], CLI["rw_terminal"]))
    if switches["rw_progress_clawback"] != "off" and switches["rw_progress_amp"] != "vnext":
        problems.append("%s on needs %s vnext (it acts on Phi = 20 p)" % (CLI["rw_progress_clawback"],
                                                                          CLI["rw_progress_amp"]))
    if switches["rw_progress_clawback"] == "safe_half" and carrier != "docking":
        problems.append("%s safe_half is docking only (D20261202-05: a safe failure keeps half its progress); got %s"
                        % (CLI["rw_progress_clawback"], carrier))
    if switches["mixture_exceptions"] != "old":
        exceptions = getattr(mods.mixture, "TRAINING_LEVEL_EXCEPTIONS", {})
        if not any(t == task and v == vehicle for t, v, _ in exceptions):
            problems.append("%s calm: %s / %s has no J10 training-level exception (no effect; the three exceptions "
                            "are BlueBoat station keeping dynamic / appearing and docking appearing)"
                            % (CLI["mixture_exceptions"], task, vehicle))
        if getattr(args, "arm", "mixture") != "mixture":
            problems.append("%s calm needs the mixture arm" % CLI["mixture_exceptions"])
    problems.extend(A.dock_danger_problems(switches, dangerous, danger_values))   # B2: full-start tier = code 9
    if (switches["budget_rule"] == "vnext") != (budget_rule is not None):
        problems.append("internal: budget_rule %s but the rule block is %s"
                        % (switches["budget_rule"], "missing" if budget_rule is None else "present"))
    if problems:
        raise A11TrainerError("; ".join(problems))
    for name, other in sorted(others.items()):
        if other is not None and (name != "g77s6" or switches["gamma_rule"] == "vnext"):
            raise A11TrainerError("A11 stage 1 switches are refused together with %s (never built or tested "
                                  "together)" % name)
    agent = agent_cfg.get("agent") if isinstance(agent_cfg, dict) else None
    if not isinstance(agent, dict) or SCALE_FIELD not in agent or "discount_factor" not in agent:
        raise A11TrainerError("the registration yaml has no agent.%s / agent.discount_factor" % SCALE_FIELD)
    table = A.referee.load_table()
    # dock reward v2b (总管 12-15): with kext_table bing the training episodes end on the 丙 line, so the discount
    # horizon is computed on the same table; v1 / v2 keep the referee's v1 table as before
    kext_name = switches.get("kext_table", "v1")
    gamma_table = A.load_train_table(kext_name) if kext_name in A.KEXT_TABLES_ALL else table
    vscale = vessel_scale_block(A, task, vehicle, max_deadline_s, agent, switches)
    if vscale is not None and not A.vessel_scale.is_reference(vehicle):
        vscale["initial_log_std"] = {"yaml": agent_cfg["models"]["policy"]["initial_log_std"],
                                     "value": SMALL_BOAT_INITIAL_LOG_STD, "rule": "the small boat's (normalised thrust)"}
    dock_scale = dock_scale_block(A, vehicle, switches, r1_params)
    gamma = None
    if switches["gamma_rule"] == "vnext":
        if kext_name == "wamv" and vscale is None:
            raise A11TrainerError("%s wamv with %s vnext needs %s on (gamma = 0.8 ** (1 / (N_small x R)), not the WAM-V "
                                  "table's k_max)" % (CLI["kext_table"], CLI["gamma_rule"], CLI["vessel_scale"]))
        if vscale is not None and not A.vessel_scale.is_reference(vehicle):       # WAM-V conversion: N = N_small x R
            gamma = A.gamma_vnext_scaled(task, vehicle, max_deadline_s, switches["decision_hz"],
                                         route_length_m=vscale["route_length_m"], length_scale=vscale["scale"]["s"],
                                         step_ratio=vscale["step_ratio"])
        else:
            gamma = A.gamma_vnext(task, vehicle, max_deadline_s, switches["decision_hz"], gamma_table)
    tiers5 = switches["rw_terminal"] == "tiers5"
    scaled = switches["rw_scale"] == "vnext"
    yaml_scale = float(agent[SCALE_FIELD])
    hold = A.hold_ticks(switches["decision_hz"])
    if budget is None:
        budget = getattr(args, "budget_timesteps", None) or default_budget
    explicit = getattr(args, "budget_timesteps", None) is not None or budget_rule is not None
    budget_info = None
    if budget is not None and default_budget is not None:
        budget_info = budget_block(budget, explicit, default_budget, hold)
        if budget_rule is not None:
            if int(budget_rule["ppo_steps_per_env"]) != int(budget):
                raise A11TrainerError("internal: the run's budget %d is not the budget rule's %d"
                                      % (int(budget), int(budget_rule["ppo_steps_per_env"])))
            budget_info["rule"] = budget_rule
    elif hold > 1:
        raise A11TrainerError("the decision hold needs the run's budget to be stamped (internal: no budget passed)")
    stage3 = {name: switches[name] for name in A.SWITCHES if name not in A.STAGE12_SWITCHES}
    extra = ((A.CLOCK_DIM if switches["obs_clock"] == "on" else 0) + (1 if switches["obs_sk_timer"] == "on" else 0)
             + A.frames_extra_dim(switches) + A.dock_motion_extra_dim(switches) + A.line_extra_dim(switches))       # B2: docking motion 3
    spacing = {}
    if switches["obs_frames"] != A.DEFAULTS["obs_frames"]:
        # 2026-11-27: the per-vessel frame offsets and the re-projection mode, recorded in the training record
        offsets = A.terms.frame_offset_ticks(vehicle, 1.0 / A.CONTROL_HZ)
        spacing = {"obs_frames_spacing": {"frames": switches["obs_frames"], "offsets_ticks": list(offsets),
                                          "offsets_s": [k / float(A.CONTROL_HZ) for k in offsets],
                                          "reproject": switches["obs_frames_reproject"],
                                          "offsets_rule": A.terms.FRAME_OFFSETS_RULE, "rule": A.FRAMES_RULE}}
    out = {"version": A11_TRAINER_VERSION, "shared_version": A.A11_VERSION, "task": task, "vehicle": vehicle,
            "stage3": {"switches": stage3, "pending": dict(A.PENDING), "env_active": A.env_active(switches),
                       "obs_switches": {k: switches[k] for k in A.OBS_SWITCHES},
                       "rule_answers": "owner answers 2026-11-26 (总待办 1.9): CLI -> cfg attributes; en-route + "
                                       "claw-back only with tiers5; circling on route progress"},
            "progress_gamma_tick": None,             # set_progress_gamma (after g46) when rw_progress_amp vnext
            "carrier": carrier, "switches": switches, "rw_terminal_dangerous": dangerous,
            "requested": {k: (None if v is None else str(v)) for k, v in given.items()},
            "hold_ticks": hold, "control_hz": A.CONTROL_HZ, "budget": budget_info,
            "gamma_vnext": gamma, "yaml_gamma": float(agent["discount_factor"]),
            "reward_scale": {"field": "agent." + SCALE_FIELD, "yaml": yaml_scale,
                             "value": A.REWARD_SCALE_VNEXT if scaled else yaml_scale,
                             "changed": bool(scaled), "switch": CLI["rw_scale"], "per_step_clipping": False},
            "trainer_penalty": "none (env settles; %s)" % PENALTY_RULE if tiers5 else "ppo_penalty_g77c (old)",
            "timeout": ((TERMINAL_RULE if switches.get("train_deadline", "extreme") == "extreme"
                         else TERMINAL_RULE + "; train_deadline exam: " + A.TRAIN_DEADLINE_RULE)
                        if tiers5 else "ppo_bootstrap_g77d (old: truncated + bootstrap)"),
            "code9_reward": -dangerous if tiers5 else None,
            # B2: the dangerous-tier sizes by docking start kind the run uses (None unless dock_danger_by_stage on)
            DOCK_DANGER_FIELD: (None if switches["dock_danger_by_stage"] != "on" else
                                dict(zip(A.DOCK_DANGER_NAMES, danger_values),
                                     requested=None if danger_given is None else str(danger_given))),
            # T20261203-02: the 42r1 numbers asked for (None = switch off; {} = every default); the env fills and
            # checks them, the resolved set is in the env summary (a11.dock_r1)
            DOCK_R1_FIELD: r1_params,
            LINE_FIELD: line_params,                 # 2026-12-07 rw_line numbers asked for (None = switch off)
            # hazard_nav: 42 + clock (unchanged); the other families: the base width is read from the env's
            # observation space at install (Installed) and written here then; obs_extra = the A11 numbers
            "obs_dim": (42 + extra) if carrier == A.STAGE1_CARRIER else None,
            "obs_extra": extra, "obs_base": 42 if carrier == A.STAGE1_CARRIER else None,
            "kext_table_sha256": table.get("_sha256")}
    if switches.get("kext_table", "v1") != "v1":
        # 总管 12-13: the env's training lines use this table (gamma_vnext above keeps the referee's v1 table)
        # bing (dock reward v2b): the clock observation is on the same table; the evaluation carries it
        out["a11_train_kext_table"] = {"name": switches["kext_table"],
                                       "sha256": A.KEXT_TABLE_SHA256[switches["kext_table"]],
                                       "gamma_table_sha256": gamma_table.get("_sha256") if gamma is None
                                       else gamma["kext_table_sha256"]}
        if kext_name in A.KEXT_TABLES_ALL:
            out["a11_train_kext_table"]["clock_table_sha256"] = A.KEXT_TABLE_SHA256[kext_name]
            out["a11_train_kext_table"]["eval_carries"] = True
    out[VESSEL_SCALE_FIELD], out[DOCK_SCALE_FIELD] = vscale, dock_scale
    if start_mix is not None:                            # absent without a f<F>n<N>h<H> start mix (plans as before)
        out[DOCK_START_MIX_FIELD] = start_mix
    out.update(spacing)
    out[CURRICULUM_FIELD] = None
    if switches["curriculum"] == "on":
        rollouts = int((vscale["rollouts"]["value"] if vscale else agent.get("rollouts")) or 1)
        if budget is None:
            raise A11TrainerError("curriculum on needs the run's budget (internal: no budget passed)")
        interval = max(rollouts, int(round(curr_every * int(budget) / rollouts)) * rollouts)
        C = A.curriculum
        out[CURRICULUM_FIELD] = {
            "mix": list(curr_mix), "validate_every": curr_every, "interval_timesteps": interval,
            "validations_at_most": int(budget) // interval, "rollouts": rollouts,
            "validation_seed": C.VALIDATION_SEED, "validation_episodes": C.VALIDATION_EPISODES,
            "promote_min": C.PROMOTE_MIN, "promote_streak": C.PROMOTE_STREAK,
            "promote_on": switches["curriculum_promote_on"], "kinds": list(C.KIND_NAMES),
            "start_rules": {k: [list(r) for r in v] for k, v in C.START_RULES.items()},
            "remaining": list(C.REMAINING), "cut_code": C.VALIDATION_CUT_CODE, "rule": C.RULE,
            "validation_rule": VALIDATION_RULE, "screen_min": curr_screen, "screen_window": C.SCREEN_WINDOW,
            "time_factor": curr_time, "early_stop": bool(curr_early),
            "validation_seed_note": "validation seed 11003 = seed_registry selection-03 (reserve, used by nothing "
                                    "else; the frozen registry is not edited, D20261201-04 supplement 2 amended)",
            "requested": {"mix": None if mix_given is None else str(mix_given),
                          "validate_every": None if every_given is None else str(every_given),
                          "screen_min": None if screen_given is None else str(screen_given),
                          "time_factor": None if time_given is None else str(time_given),
                          "early_stop": early_given}}
    elif dock_validation:
        # T-20 (D20261201-04, D20261202-02): the docking curriculum promoted by the same validation arena; the stage
        # mixes are a11_docking's (mix None); time limit = time_factor (default 1.5) x the FULL route's standard time
        # at every stage (D20261202-02 supplement 2; a11_docking.validation_limits)
        rollouts = int((vscale["rollouts"]["value"] if vscale else agent.get("rollouts")) or 1)
        if budget is None:
            raise A11TrainerError("dock_promote_by validation needs the run's budget (internal: no budget passed)")
        interval = max(rollouts, int(round(curr_every * int(budget) / rollouts)) * rollouts)
        C = A.curriculum
        out[CURRICULUM_FIELD] = {
            "family": "docking", "mix": None, "dock_curriculum": switches["dock_curriculum"],
            "validate_every": curr_every, "interval_timesteps": interval,
            "validations_at_most": int(budget) // interval, "rollouts": rollouts,
            "validation_seed": C.VALIDATION_SEED, "validation_episodes": C.VALIDATION_EPISODES,
            "promote_min": dock_min, "promote_streak": dock_streak,
            # T20261203-02 (D20261203-03 section 2; 0 = off = the rule before)
            "stage_budget_share": dock_stage_share, "final_formal_share": dock_final_share,
            "record_only": switches["dock_curriculum"] == "formal",
            "validate_always": dock_given["validate_always"] == "on",
            "promote_on": "success" if switches["dock_promote_on"] == "success" else "on_time",
            "promote_count": switches["dock_promote_count"],
            "cut_code": C.VALIDATION_CUT_CODE,
            "rule": dock_validation_rule(curr_time) + (
                "" if (dock_min, dock_streak, dock_stage_share, dock_final_share, dock_given["validate_always"])
                == (C.PROMOTE_MIN, C.PROMOTE_STREAK, 0.0, 0.0, None) else
                " | T20261203-02, this run: >= %d / 64, %d in a row; stage budget share %r; final top-stage share %r; "
                "validate always %s; record only %s" % (dock_min, dock_streak, dock_stage_share, dock_final_share,
                                                        dock_given["validate_always"] == "on",
                                                        switches["dock_curriculum"] == "formal")),
            "validation_rule": "the pause / arena / book of VALIDATION_RULE (T-17) with the docking time limit of "
                               "DOCK_VALIDATION_RULE (%s x the FULL route's standard time at every stage; T-17's "
                               "remaining-route limit does not apply to docking)" % (repr(float(curr_time))
                                                                                     if curr_time else "no limit:"),
            "screen_min": curr_screen, "screen_window": C.SCREEN_WINDOW,
            "time_factor": curr_time, "time_limit": "time_factor x the full route's standard time (every stage)",
            "early_stop": bool(curr_early),
            "validation_seed_note": "validation seed 11003 = seed_registry selection-03 (reserve; shared with the "
                                    "T-17 curriculum, a different task's keys)",
            "requested": {"validate_every": None if every_given is None else str(every_given),
                          "screen_min": None if screen_given is None else str(screen_given),
                          "time_factor": None if time_given is None else str(time_given),
                          "early_stop": early_given,
                          "dock": {k: None if v is None else str(v) for k, v in dock_given.items()}}}
    return out


VESSEL_SCALE_FIELD = "a11_vessel_scale"
# docking only (总管 12-22, convert only): the WAM-V yaml (skrl_ppo_cfg.yaml) starts at -1.9, the small boat's
# (skrl_ppo_blueboat_cfg.yaml) at -2.3; the action is normalised thrust, so the WAM-V run takes the small boat's
SMALL_BOAT_INITIAL_LOG_STD = -2.3


def vessel_scale_block(A, task, vehicle, max_deadline_s, agent, switches):
    """vessel_scale on (WAM-V conversion 12-21): the GAE lambda / rollouts conversion block (None when off).
    R = T_std(vessel) / T_std(BlueBoat) on the task's longest route (route length from the frozen deadline; the
    BlueBoat route = that length / s, the routes scale by s), the task's dwell included: the decision-step ratio of
    comparable episodes."""
    if switches.get("vessel_scale", "off") == "off":
        return None
    VS = A.vessel_scale
    ref_vehicle = A.REFERENCE_VEHICLE
    if VS.is_reference(vehicle):
        return VS.trainer_block("on", vehicle, agent["lambda"], agent["rollouts"], 1.0, 1.0)
    length, source = A.referee.route_length(task=task, frozen_deadline_s=float(max_deadline_s))
    if length is None or not length > 0.0:
        raise A11TrainerError("%s: no referee route length for %s (%s)" % (CLI["vessel_scale"], task, source))
    consts, ref = A.terms.vessel_constants(vehicle), A.terms.vessel_constants(ref_vehicle)
    sc = VS.Scale(vehicle, consts, ref)
    dwell = A.referee.DWELL_S.get(A.referee.task_key(task), 0.0)
    k_std = 1.5                                  # the on-time line (k_standard, every regular task; all tables)
    t_std = k_std * length / A.referee.U_TOP_MPS[A.referee.vessel_key(vehicle)] + dwell
    t_std_ref = k_std * (length / sc.s) / A.referee.U_TOP_MPS[A.referee.vessel_key(ref_vehicle)] + dwell
    out = VS.trainer_block("on", vehicle, agent["lambda"], agent["rollouts"], t_std, t_std_ref)
    out.update({"route_length_m": length, "route_length_source": source, "route_length_ref_m": length / sc.s,
                "t_std_s": t_std, "t_std_ref_s": t_std_ref, "dwell_s": dwell, "scale": sc.summary(),
                "ratio_rule": "R = T_std(vessel) / T_std(BlueBoat), same route scaled by s"})
    return out


def apply_vessel_scale(agent_cfg, blk):
    """vessel_scale on: agent.lambda and agent.rollouts to the block's values (the yaml values must be the stamped ones)."""
    vs = None if blk is None else blk.get(VESSEL_SCALE_FIELD)
    if vs is None:
        return agent_cfg
    agent = agent_cfg["agent"]
    for key in ("lambda", "rollouts"):
        if agent[key] != vs[key]["yaml"]:
            raise A11TrainerError("agent.%s %r differs from the preflight yaml %r" % (key, agent[key], vs[key]["yaml"]))
        agent[key] = vs[key]["value"]
    std = vs.get("initial_log_std")
    if std is not None:
        policy = agent_cfg["models"]["policy"]
        if policy["initial_log_std"] != std["yaml"]:
            raise A11TrainerError("models.policy.initial_log_std %r differs from the preflight yaml %r"
                                  % (policy["initial_log_std"], std["yaml"]))
        policy["initial_log_std"] = std["value"]
    return agent_cfg


DOCK_SCALE_FIELD = "a11_dock_vessel_scale"


def dock_scale_block(A, vehicle, switches, r1_params):
    """vessel_scale on, off the reference vessel: the docking numbers before / after (record; the env converts them itself
    from the same small-boat dock_r1_params, Installed compares). None otherwise."""
    if switches.get("vessel_scale", "off") == "off" or A.vessel_scale.is_reference(vehicle):
        return None
    if r1_params is None:
        raise A11TrainerError("%s on (docking) needs %s on" % (CLI["vessel_scale"], CLI["rw_dock_r1"]))
    DVS = A.dock_vessel_scale
    scale, ratio = DVS.dock_ratios(A.terms, A.referee, vehicle, A.REFERENCE_VEHICLE, float(A.referee.DWELL_S["docking"]))
    given = dict(DOCK_R1_CODE_DEFAULTS, **r1_params)
    try:
        _, record = DVS.convert(given, scale, ratio)
    except (DVS.DockScaleError, ValueError) as exc:
        raise A11TrainerError(str(exc)) from None
    return {"run_time_ratio": ratio, "dock_r1": record,
            "rule": "dock_r1_params above are the small boat's; the env runs the 'value' numbers (tasks/_shared/"
                    "dock_vessel_scale.py)"}


DOCK_START_MIX_FIELD = "a11_dock_start_mix"


def dock_start_mix_block(A, info, switches):
    """The docking start mix f<F>n<N>h<H> of $USVBENCH_DOCK_START_MIX (12-22): its shares and the speed-handover start's
    numbers before / after the vessel conversion (record; the env reads the same variable, Installed compares). None for
    the other values and the other tasks; an unknown docking value is refused."""
    if info["carrier"] != "docking":
        return None
    mode, vehicle = os.environ.get(A.DOCK_START_MIX_ENV, "off") or "off", info["vehicle"]
    try:
        shares, bad = A.dock_handover_shares(mode), A.dock_handover_problems(mode, switches, vehicle)
    except A.A11Error as exc:
        raise A11TrainerError(str(exc)) from None
    if bad:
        raise A11TrainerError("; ".join(bad))
    if shares is None:
        return None
    small = {"out_m": list(A.DOCK_HANDOVER_OUT_REF_M), "y_m": A.DOCK_HANDOVER_Y_REF_M,
             "yaw_deg": A.DOCK_HANDOVER_YAW_DEG, "speed_mps": list(A.DOCK_HANDOVER_SPEED_MPS)}
    value = dict(small)
    if not A.vessel_scale.is_reference(vehicle):
        scale = A.vessel_scale.Scale(vehicle, A.terms.vessel_constants(vehicle),
                                     A.terms.vessel_constants(A.REFERENCE_VEHICLE))
        value.update(out_m=[scale.metres(v) for v in small["out_m"]], y_m=scale.metres(small["y_m"]),
                     speed_mps=list(A.dock_vessel_scale.speed_range(small["speed_mps"], scale)))
    return {"env": A.DOCK_START_MIX_ENV, "mode": mode,
            "percent": dict(zip(("formal", "near_door", "speed_handover"), shares)),
            "speed_handover": {"small": small, "value": value},
            "rule": "training starts only (never in the validation arena or an evaluation); out_m from the mouth line, "
                    "yaw from the berth heading, speed along the bow"}


# = tasks/docking/a11_dock_r1.DEFAULTS of the converted keys (that module needs torch; test_a11_wamv_scale compares)
DOCK_R1_CODE_DEFAULTS = {"v_ref_mps_1": 2.09, "v_ref_mps_2": 2.98, "v_ref_mps_3": 2.93, "e_brake_zero": 1.0,
                         "e_stop_v": 0.6, "e_keep_v": 2.5, "e_rate_tol": 0.05, "e_rate_hi": 0.5, "circle_excl_s": 0.0,
                         "gate_soft_m": 0.4, "lag_rate": 0.0, "gate": "off", "e_mode": "zone"}


def g77s6_block(blk, agent_cfg, G77S6):
    """gamma_rule vnext through the step-6 discount machinery (None otherwise)."""
    if blk is None or blk["gamma_vnext"] is None:
        return None
    out = G77S6.block(repr(float(blk["gamma_vnext"]["gamma"])), agent_cfg)
    out["switch"] = CLI["gamma_rule"]
    out["source"] = "A11 gamma_rule vnext (tasks/_shared/ppo_vnext_a11.gamma_vnext)"
    vs = blk.get(VESSEL_SCALE_FIELD)
    if vs is not None and vs["lambda"]["value"] != vs["lambda"]["yaml"]:
        # WAM-V conversion 12-21: the run-time guard (ppo_discount_g77s6.Guard) must expect the scaled GAE lambda
        out["lambda_run"], out["lambda_changed"] = vs["lambda"]["value"], True
    return out


def apply_agent(agent_cfg, blk):
    """tiers5: agent.rewards_shaper_scale = 1/50 (the yaml value must be the one the preflight stamped)."""
    if blk is None or not blk["reward_scale"]["changed"]:
        return agent_cfg
    agent = agent_cfg["agent"]
    if float(agent[SCALE_FIELD]) != blk["reward_scale"]["yaml"]:
        raise A11TrainerError("agent.%s %r differs from the preflight yaml %r"
                              % (SCALE_FIELD, agent[SCALE_FIELD], blk["reward_scale"]["yaml"]))
    agent[SCALE_FIELD] = blk["reward_scale"]["value"]
    return agent_cfg


PROGRESS_GAMMA_FIELD = "a11_progress_gamma_tick"     # = tasks/_shared/ppo_vnext_a11.PROGRESS_GAMMA_FIELD


def set_progress_gamma(blk, gamma):
    """Stage 3 (preflight, after the g46 block): with rw_progress_amp vnext the env's gamma Phi' - Phi uses the
    per-control-tick discount gamma ** (1 / hold ticks) of the run's PPO discount (g46 gamma = what StepHold and the
    agent use), so the hold's merged progress reward is gamma Phi(end) - Phi(start) (spec 3, 6). Spec 17 item 8: with
    rw_astern_event vnext the same per-tick discount carries the event charges to the failure-tier refund (exact
    cancellation in the discounted return). No-op otherwise."""
    if blk is None or (blk["switches"].get("rw_progress_amp", "old") != "vnext"
                       and blk["switches"].get("rw_astern_event", "off") != "vnext"):
        return blk
    g = float(gamma)
    if not 0.0 < g < 1.0:
        raise A11TrainerError("the PPO discount %r is not in (0, 1)" % (gamma,))
    blk["progress_gamma_tick"] = g ** (1.0 / int(blk["hold_ticks"]))
    blk["progress_gamma_source"] = {"g46_gamma": g, "hold_ticks": int(blk["hold_ticks"]),
                                    "rule": "gamma_tick = g46 gamma ** (1 / hold ticks)"}
    return blk


def configure(env_cfg, blk):
    """The env-side switches as env cfg attributes (no-op without the block)."""
    if blk is None:
        return env_cfg
    for name, value in blk["switches"].items():
        setattr(env_cfg, name, value)
    setattr(env_cfg, "rw_terminal_dangerous", blk["rw_terminal_dangerous"])
    values = blk.get(DOCK_DANGER_FIELD)
    if values is not None:                                               # B2: the three docking danger sizes
        setattr(env_cfg, DOCK_DANGER_FIELD, tuple(float(values[k]) for k in ("inside_and_easy", "half", "full")))
    if blk.get(DOCK_R1_FIELD) is not None:                               # T20261203-02: the 42r1 numbers
        setattr(env_cfg, DOCK_R1_FIELD, dict(blk[DOCK_R1_FIELD]))
    if blk.get(LINE_FIELD) is not None:                                  # 2026-12-07: the rw_line numbers
        setattr(env_cfg, LINE_FIELD, dict(blk[LINE_FIELD]))
    if blk.get("progress_gamma_tick") is not None:                       # stage 3: rw_progress_amp vnext
        setattr(env_cfg, PROGRESS_GAMMA_FIELD, float(blk["progress_gamma_tick"]))
    curr = blk.get(CURRICULUM_FIELD)
    if curr is not None and curr.get("mix") is not None:                 # A11 v12: the curriculum start mix
        setattr(env_cfg, "curriculum_mix", tuple(float(v) for v in curr["mix"]))
    return env_cfg


# ------------------------------------------------------------------ env checks / observation space
A_CLOCK_DIM = 2                                       # = tasks/_shared/ppo_vnext_a11.CLOCK_DIM


def observation_width(base):
    """The width of the env's single policy observation space (isaaclab DirectRLEnv single_observation_space)."""
    import ppo_memory_g77s22 as G77S22
    table = G77S22.space_table(getattr(base, "single_observation_space", None))
    if table is None or "policy" not in table:
        raise A11TrainerError("the env has no single_observation_space['policy'] (not an isaaclab DirectRLEnv?)")
    shape = tuple(getattr(table["policy"], "shape", ()) or ())
    if len(shape) != 1:
        raise A11TrainerError("the policy observation space has shape %s, not one dimension" % (shape,))
    return int(shape[0])


class Installed:
    def __init__(self, blk, base, gym=None):
        self.blk, self.base = blk, base
        state = getattr(base, "_a11", "missing")
        stage3 = blk.get("stage3") or {}
        env_on = stage3.get("env_active",
                            blk["switches"]["rw_terminal"] != "old" or blk["switches"]["obs_clock"] != "off")
        if state == "missing":
            raise A11TrainerError("the env has no _a11 attribute (not the A11 hazard_nav env)")
        if env_on and state is None:
            raise A11TrainerError("the env did not build its A11 state (cfg switches not seen)")
        if not env_on and state is not None:
            raise A11TrainerError("the env built an A11 state the plan's env switches do not ask for")
        if state is not None:
            seen = {k: state.switches[k] for k in blk["switches"]}
            if seen != blk["switches"] or float(state.dangerous) != float(blk["rw_terminal_dangerous"]):
                raise A11TrainerError("the env runs A11 switches %r (dangerous %r), the plan %r (%r)"
                                      % (seen, state.dangerous, blk["switches"], blk["rw_terminal_dangerous"]))
            values = blk.get(DOCK_DANGER_FIELD)
            if values is not None:                                       # B2: the docking danger sizes in the env
                want = [float(values[k]) for k in ("inside_and_easy", "half", "full")]
                have = getattr(state, "danger_values", None)
                if have is None or [float(v) for v in have] != want:
                    raise A11TrainerError("the env runs docking danger sizes %r, the plan %r" % (have, want))
            if blk.get(DOCK_R1_FIELD) is not None:                       # T20261203-02: the env runs the 42r1
                r1 = getattr(state, "r1", None)
                if r1 is None:
                    raise A11TrainerError("the plan asks rw_dock_r1, the env has no 42r1 reward")
                want_scale = blk.get(DOCK_SCALE_FIELD)               # WAM-V conversion: the env converted the same numbers
                have_scale = getattr(r1, "scale_record", None)
                if (want_scale is None) != (have_scale is None) or (want_scale is not None and any(
                        have_scale.get(k) != v for k, v in want_scale["dock_r1"].items())):
                    raise A11TrainerError("the env runs converted docking numbers %r, the plan %r" % (have_scale, want_scale))
                for k, v in blk[DOCK_R1_FIELD].items():
                    have = getattr(r1, "given", r1.p).get(k)
                    same = (str(have) == str(v)) if isinstance(have, str) else (have == float(v))
                    if not same:
                        raise A11TrainerError("the env runs 42r1 %s=%r, the plan %r" % (k, have, v))
            if blk.get(LINE_FIELD) is not None:
                have = getattr(state, "line_params", None)
                if have is None or any(have.get(k) != float(v) for k, v in blk[LINE_FIELD].items()):
                    raise A11TrainerError("the env runs rw_line numbers %r, the plan %r" % (have, blk[LINE_FIELD]))
            want_mix = blk.get(DOCK_START_MIX_FIELD)                     # the env read the start mix the plan records
            if want_mix is not None or getattr(state, "handover_shares", None) is not None:
                have = (getattr(state, "start_mix_mode", None), list(getattr(state, "handover_speed", ())))
                want = None if want_mix is None else (want_mix["mode"], want_mix["speed_handover"]["value"]["speed_mps"])
                if have != want:
                    raise A11TrainerError("the env runs the docking start mix %r, the plan %r" % (have, want))
            curr = blk.get(CURRICULUM_FIELD)
            book = getattr(state, "book", None)
            def _mix(m):
                return None if m is None else [float(v) for v in m]
            if (curr is None) != (book is None) or (curr is not None and
                                                    (_mix(book.mix) != _mix(curr["mix"])
                                                     or book.promote_on != curr["promote_on"])):
                raise A11TrainerError("the env's curriculum (%r) differs from the plan's (%r)"
                                      % (None if book is None else list(book.mix), curr))
            want_tick = blk.get("progress_gamma_tick")
            have_tick = getattr(state, "gamma_tick", None)
            if (want_tick is None) != (have_tick is None) or (want_tick is not None and
                                                              float(want_tick) != float(have_tick)):
                raise A11TrainerError("the env's progress discount per tick %r differs from the plan's %r"
                                      % (have_tick, want_tick))
        self.state = state
        self.spaces = None
        extra = int(blk.get("obs_extra", (A_CLOCK_DIM if blk["switches"]["obs_clock"] == "on" else 0)
                            + (3 if blk["switches"].get("obs_dock_motion", "off") == "on" else 0)))
        if blk.get("obs_dim") is None:
            # stage 3 part 2: the family's base width = the env's policy space (before any patch)
            width = observation_width(base)
            blk["obs_base"] = width
            blk["obs_dim"] = width + extra
        if extra:
            import ppo_memory_g77s22 as G77S22
            before = int(blk.get("obs_base") or 42)
            G77S22.patch_spaces(base, blk["obs_dim"], gym=gym, dry=True, before=before)
            self.spaces = G77S22.patch_spaces(base, blk["obs_dim"], gym=gym, before=before)
        self.agent = None
        self.step = None
        self.penalty = None
        self.guard = None
        self.validation = None                    # A11 v12: the curriculum's ValidationGate (install_validation)

    def check_agent(self, agent):
        """The networks and the state normaliser take blk['obs_dim'] inputs (fail closed)."""
        dim = int(self.blk["obs_dim"])
        found = {}
        for name, model in sorted((getattr(agent, "models", None) or {}).items()):
            first = None
            for module in getattr(model, "modules", lambda: [])():
                if hasattr(module, "in_features"):
                    first = int(module.in_features)
                    break
            found[name] = first
        pre = getattr(agent, "_state_preprocessor", None)
        scaler = getattr(pre, "running_mean", None)
        found["state_preprocessor"] = None if scaler is None else int(scaler.numel())
        bad = {k: v for k, v in found.items() if v is not None and v != dim}
        if bad or found["state_preprocessor"] != dim:
            raise A11TrainerError("the agent does not take %d observation numbers: %s" % (dim, found))
        scale = None
        cfg = getattr(agent, "cfg", None)
        if isinstance(cfg, dict) and cfg.get(SCALE_FIELD) is not None:
            scale = float(cfg[SCALE_FIELD])
        self.agent = {"input_features": found, "obs_dim": dim, "agent_cfg_reward_scale": scale}
        return self.agent

    def problems(self):
        out = []
        if self.agent is None:
            out.append("the agent's input size was never checked")
        if self.state is not None and self.state.reward_calls <= 0:
            out.append("the A11 env reward wrapper never ran")
        stale = int(getattr(self.state, "frames_stale_reads", 0) or 0) if self.state is not None else 0
        if stale:
            out.append("obs_frames: %d stale frame reads (an observation tick was skipped)" % stale)
        if self.blk["switches"]["rw_terminal"] == "tiers5":
            if self.penalty is None or self.guard is None:
                out.append("the tiers5 trainer parts (no penalty, true terminal) were not installed")
        if self.blk.get(CURRICULUM_FIELD) is not None and self.validation is None:
            out.append("curriculum on but the validation gate was not installed")
        if self.validation is not None and self.validation.errors:
            out.append("validation errors: %s" % "; ".join(self.validation.errors))
        if self.step is None:
            out.append("the step wrapper was not installed")
        elif self.step.macro_steps <= 0:
            out.append("the step wrapper never ran")
        elif self.step.second_end_in_hold:
            out.append("%d episodes started and ended inside one decision hold (never seen by PPO)"
                       % self.step.second_end_in_hold)
        return out

    def summary(self):
        try:
            bad = self.problems()
            out = {"version": A11_TRAINER_VERSION, "block": self.blk, "spaces": self.spaces, "agent": self.agent,
                   "env": None if self.state is None else self.state.summary(),
                   "step": None if self.step is None else self.step.summary(),
                   "penalty": None if self.penalty is None else self.penalty.summary(),
                   "terminal_guard": None if self.guard is None else self.guard.summary(),
                   "validation": None if self.validation is None else self.validation.summary()}
        except Exception as exc:  # noqa: BLE001 - recorded; effective() then fails the completion check
            bad, out = ["%s: %s" % (type(exc).__name__, exc)], {"version": A11_TRAINER_VERSION}
        out.update(problems=bad, consistent=not bad)
        return out


def install_env(base, plan, gym=None):
    """After make_env, BEFORE the skrl wrapper (observation space): None without the block."""
    blk = plan.get("a11")
    if blk is None:
        if getattr(base, "_a11", None) is not None:
            raise A11TrainerError("the env runs A11 switches the plan does not carry")
        return None
    return Installed(blk, base, gym=gym)


# ------------------------------------------------------------------ step wrapper (hold, latch, true terminal)
def _codes_now(base):
    codes = getattr(base, "termination_reason", None)
    if codes is None:
        codes = getattr(base, "episode_termination_reason", None)
    if codes is None:
        raise A11TrainerError("the env publishes no termination codes")
    try:
        return [int(v) for v in codes.detach().reshape(-1).to("cpu").tolist()]
    except AttributeError:
        return [int(v) for v in codes]


class StepHold:
    """Replaces wrapped.step (installed BEFORE StepMonitor, which then wraps this step)."""

    def __init__(self, wrapped, base, blk, gamma):
        self.wrapped, self.base, self.blk = wrapped, base, blk
        self.ticks = int(blk["hold_ticks"])
        self.tiers5 = blk["switches"]["rw_terminal"] == "tiers5"
        self.gamma = float(gamma)
        if not (0.0 <= self.gamma < 1.0):
            raise A11TrainerError("the discount %r is not in [0, 1)" % (gamma,))
        self.gamma_tick = self.gamma ** (1.0 / self.ticks)
        self.original = wrapped.step
        self.penalty = None
        self.macro_steps = self.ticks_run = 0
        self.mid_hold_ends = 0
        self.dropped_ticks = 0
        self.timeouts_to_terminal = 0
        self.done_rows = 0
        self.second_end_in_hold = 0          # an episode started AND ended inside one hold (never seen by PPO)
        wrapped.step = self.step

    def attach_penalty(self, penalty):
        """The trainer's failure-penalty object (G77C FlatPenalty under rw_terminal old): its per-row 'charged' flag
        is set by every _get_rewards call, so inside a hold it is latched at each row's ending tick."""
        self.penalty = penalty

    def step(self, actions):
        import torch
        n = None
        total = done = term = trunc = None
        codes = charged = None
        factor = 1.0
        out = None
        for tick in range(self.ticks):
            acts = actions
            if done is not None and bool(done.any()):
                mask = done.to(actions.device).reshape(-1, *([1] * (actions.dim() - 1)))
                acts = torch.where(mask, torch.zeros_like(actions), actions)
            out = self.original(acts)
            rew, te, tr = out[1], out[2], out[3]
            te_f = te.reshape(-1).bool()
            tr_f = tr.reshape(-1).bool()
            if n is None:
                n = int(te_f.numel())
                done = torch.zeros(n, dtype=torch.bool, device=te_f.device)
                term = torch.zeros_like(done)
                trunc = torch.zeros_like(done)
                codes = [0] * n
                charged = [False] * n
                total = torch.zeros_like(rew)
            live = ~done
            live_r = live.to(rew.device).reshape(rew.shape)
            total = total + torch.where(live_r, rew * factor, torch.zeros_like(rew))
            new = live & (te_f | tr_f)
            self.second_end_in_hold += int((done & (te_f | tr_f)).sum())   # next episode ended inside the hold
            if bool(new.any()):
                now = _codes_now(self.base)
                flags = getattr(self.penalty, "charged", None) if self.penalty is not None else None
                for i in new.nonzero().flatten().tolist():
                    codes[i] = now[i]
                    if flags is not None and len(flags) == n:
                        charged[i] = bool(flags[i])
                    if tick + 1 < self.ticks:
                        self.mid_hold_ends += 1
                        self.dropped_ticks += self.ticks - 1 - tick
                term = term | (new & te_f)
                trunc = trunc | (new & tr_f)
                done = done | new
            factor *= self.gamma_tick
            self.ticks_run += 1
        self.macro_steps += 1
        self.done_rows += int(done.sum())
        if self.tiers5 and bool(trunc.any()):
            self.timeouts_to_terminal += int(trunc.sum())
            term = term | trunc
            trunc = torch.zeros_like(trunc)
        self.base.a11_macro_termination_codes = codes
        if self.penalty is not None and self.ticks > 1 and hasattr(self.penalty, "charged"):
            self.penalty.charged = [charged[i] if bool(done[i]) else False for i in range(n)]
        te0, tr0 = out[2], out[3]
        return (out[0], total, term.to(te0.device).reshape(te0.shape).to(te0.dtype),
                trunc.to(tr0.device).reshape(tr0.shape).to(tr0.dtype)) + tuple(out[4:])

    def summary(self):
        return {"hold_ticks": self.ticks, "gamma": self.gamma, "gamma_tick": self.gamma_tick,
                "macro_steps": self.macro_steps, "ticks_run": self.ticks_run, "done_rows": self.done_rows,
                "mid_hold_ends": self.mid_hold_ends, "dropped_ticks_after_mid_hold_end": self.dropped_ticks,
                "timeouts_moved_to_terminated": self.timeouts_to_terminal,
                "episodes_started_and_ended_inside_one_hold": self.second_end_in_hold,
                "rule": ("one PPO step = hold_ticks control ticks, command held; merged reward = sum_j gamma_tick^j "
                         "r_j over the ticks of the live episode; a row whose episode ends inside the hold gets the "
                         "zero command for the remaining ticks (next episode, rewards dropped)")}


def install_step(wrapped, base, plan):
    """None without the block; else the StepHold on the skrl-wrapped env (before StepMonitor)."""
    blk = plan.get("a11")
    if blk is None:
        return None
    return StepHold(wrapped, base, blk, plan["g46"]["gamma"])


# ------------------------------------------------------------------ tiers5: no trainer penalty, true terminal
class TerminalSettled:
    """Interface of ppo_training_fixes.FailurePenalty / ppo_penalty_g77c.FlatPenalty (values, refresh, penalties,
    summary): no penalty at all (the env settled every episode); failure rows counted per code."""

    def __init__(self, num_envs, failure_codes):
        self.num_envs = int(num_envs)
        self.codes = tuple(int(c) for c in failure_codes)
        self.values = [0.0] * self.num_envs                 # non-None: StepMonitor's refresh guard
        self.rows = 0
        self.per_code = {}

    def refresh(self, rows_to_update=None):
        return None

    def penalties(self, dones, codes):
        if codes is None:
            raise A11TrainerError("the env publishes no termination codes")
        for i, done in enumerate(dones):
            if done and int(codes[i]) in self.codes:
                key = str(int(codes[i]))
                self.rows += 1
                self.per_code[key] = self.per_code.get(key, 0) + 1
        return {}

    def summary(self):
        return {"rule": PENALTY_RULE, "version": A11_TRAINER_VERSION, "failure_codes": list(self.codes),
                "rows_penalised": 0, "failure_rows_seen": self.rows, "per_code": dict(sorted(self.per_code.items())),
                "per_code_env_already_charged": dict(sorted(self.per_code.items())), "wrapper_topups": 0,
                "env_charge": {"kind": "a11_tiers5_terminal", "attr": "_a11"}}


def install_penalty(g44, num_envs, failure_codes):
    penalty = TerminalSettled(num_envs, failure_codes)
    g44["failure_replaced"] = g44.get("failure")
    g44["failure"] = penalty
    return penalty


class TerminalGuard:
    """tiers5: keeps agent._time_limit_bootstrap False and checks every done row reaches skrl terminated and not
    truncated (StepHold moved the TIMEOUT rows); counts the extreme-time ends."""

    def __init__(self, base):
        self.base = base
        self.agent = None
        self.calls = self.rows_done = self.rows_timeout = self.mismatches = 0
        self.rows_cut = self.bootstrap_calls = 0          # A11 v12 validation cuts

    def attach(self, agent):
        if not hasattr(agent, "_time_limit_bootstrap"):
            raise A11TrainerError("the agent has no _time_limit_bootstrap (not skrl PPO 1.4.x)")
        if agent._time_limit_bootstrap is not False:
            raise A11TrainerError("tiers5 needs time_limit_bootstrap False (got %r)" % (agent._time_limit_bootstrap,))
        rt = getattr(agent, "record_transition", None)
        if not callable(rt):
            raise A11TrainerError("the agent has no record_transition")
        self.agent = agent
        me = self

        def checked(*args, **kwargs):
            cut = me.check(kwargs.get("terminated"), kwargs.get("truncated"))
            if not cut:
                return rt(*args, **kwargs)
            # A11 v12: the rows a validation pause cut are TRUNCATED (time truncation): skrl's time-limit bootstrap
            # (reward += gamma V(s_t) on truncated rows) is on for this one record call only
            agent._time_limit_bootstrap = True
            me.bootstrap_calls += 1
            try:
                return rt(*args, **kwargs)
            finally:
                agent._time_limit_bootstrap = False

        agent.record_transition = checked
        return self

    def check(self, terminated, truncated):
        """Checks the done rows; returns the number of validation-cut rows (truncated, code VALIDATION_CUT_CODE)."""
        if terminated is None or truncated is None:
            raise A11TrainerError("record_transition called without terminated / truncated keywords")
        self.calls += 1
        if getattr(self.agent, "_time_limit_bootstrap", False) is not False:
            raise A11TrainerError("time_limit_bootstrap was switched on under tiers5")
        term = [bool(v) for v in terminated.reshape(-1).tolist()]
        trunc = [bool(v) for v in truncated.reshape(-1).tolist()]
        if not any(term) and not any(trunc):
            return
        codes = getattr(self.base, "a11_macro_termination_codes", None)
        if codes is None:
            raise A11TrainerError("no latched termination codes (StepHold not installed)")
        cut = 0
        for i, (a, b) in enumerate(zip(term, trunc)):
            if not (a or b):
                continue
            if codes[i] == CUT_CODE:                      # A11 v12 validation cut: truncated only, never terminated
                if a or not b:
                    self.mismatches += 1
                    raise A11TrainerError("validation cut row %d must be truncated only (terminated=%s truncated=%s)"
                                          % (i, a, b))
                cut += 1
                self.rows_cut += 1
                continue
            self.rows_done += 1
            self.rows_timeout += int(codes[i] == 3)
            if b or not a or codes[i] == 0:
                self.mismatches += 1
                raise A11TrainerError("tiers5 terminal wiring mismatch: row %d code %d terminated=%s truncated=%s"
                                      % (i, codes[i], a, b))
        return cut

    def summary(self):
        return {"version": A11_TRAINER_VERSION, "rule": TERMINAL_RULE, "bootstrap_installed": False,
                "flag_after_install": None if self.agent is None else bool(self.agent._time_limit_bootstrap),
                "record_calls": self.calls, "done_rows": self.rows_done,
                "extreme_time_end_rows": self.rows_timeout, "mismatches": self.mismatches,
                "validation_cut_rows": self.rows_cut, "bootstrap_record_calls": self.bootstrap_calls}


def install_guard(agent, base):
    return TerminalGuard(base).attach(agent)


# ------------------------------------------------------------------ A11 v12: the curriculum's validation pause
CUT_CODE = 101                                       # = tasks/_shared/a11_curriculum.VALIDATION_CUT_CODE (tested)


def mean_action(agent, obs):
    """The policy's deterministic action (the Gaussian mean, the evaluator's 'mean_actions'), normaliser not updated;
    agent.act is NOT called (G77B / G77E wrap it with training statistics)."""
    states = agent._state_preprocessor(obs)
    _, _, outputs = agent.policy.act({"states": states}, role="policy")
    return outputs["mean_actions"]


class ValidationGate:
    """VALIDATION_RULE. Called by the trainer's StepMonitor right after each env step (before its bookkeeping)."""

    def __init__(self, blk, base, hold, budget, clock=None):
        import time
        curr = blk.get(CURRICULUM_FIELD)
        if curr is None:
            raise A11TrainerError("the validation gate needs the plan's curriculum block")
        self.blk, self.base, self.hold = blk, base, hold
        self.budget = int(budget)
        self.interval = int(curr["interval_timesteps"])
        self.seed = int(curr["validation_seed"])
        self.screen_min = int(curr.get("screen_min", 0))
        self.time_factor = float(curr.get("time_factor") or 0.0) or None    # None / 0 = no time limit
        self.early_stop = bool(curr.get("early_stop", False))
        self.skipped_screen = 0
        self.next_at = self.interval
        self.clock = clock or time.monotonic
        self.records = []
        self.cut_rows = 0
        self.skipped_at_top = 0
        self.errors = []
        self.wall_total_s = 0.0
        self.installed_at = self.clock()           # T-20 (D20261202-02 supplement 1): validation share of the wall
        self.cut_fresh_rows = 0
        # T20261203-02 (D20261203-03 section 2): the docking book's pass line / streak and the budget rules (0 = off)
        asked = (curr.get("requested") or {}).get("dock") or {}
        # only an asked number is set on the book (else it keeps reading the module constants: the rule before)
        self.promote_min = curr.get("promote_min") if asked.get("promote_min") is not None else None
        self.promote_streak = curr.get("promote_streak") if asked.get("promote_streak") is not None else None
        self.always = bool(curr.get("validate_always", False))     # GPT round 1 (2): every interval, no skips
        self.stage_share = float(curr.get("stage_budget_share") or 0.0)
        self.final_share = float(curr.get("final_formal_share") or 0.0)
        self.configured = False
        # T20261203-02 (addendum 10 item 4, record only): the training starts by kind before / after the top-stage
        # mark, (1 - final share) x budget (12800 of 16000); a group without a final share uses the same 80 % mark
        self.split_at = int(round((1.0 - (self.final_share or STARTS_SPLIT_SHARE)) * self.budget))
        self.starts_before = None
        self.rows_before = None                   # GPT final review: dock_r1 episode rows settled before the mark

    def _configure(self, book):
        if self.configured:
            return
        if self.promote_min is not None:
            book.promote_min = int(self.promote_min)
        if self.promote_streak is not None:
            book.promote_streak = int(self.promote_streak)
        book.validate_at_top = self.always
        self.configured = True

    def budget_rules(self, book, timestep_after):
        """D20261203-03 section 2: the last final_share of the budget runs the top stage whatever the stage; a stage
        held for stage_share of the budget is promoted by force. Forced promotions are booked apart (book.force_to)."""
        if book.record_only or book.at_top:
            return None
        rec = None
        if self.final_share and timestep_after >= (1.0 - self.final_share) * self.budget:
            rec = book.force_to(book.max_stage, "budget_final_formal", timestep=timestep_after, budget=self.budget)
        elif self.stage_share and timestep_after - book.stage_entered_at >= self.stage_share * self.budget:
            rec = book.force_to(book.stage + 1, "budget_stage_share", timestep=timestep_after, budget=self.budget)
        if rec is not None:
            print("[A11-VALIDATION] forced %s" % json.dumps(rec), flush=True)
        return rec

    def state(self):
        state = getattr(self.base, "_a11", None)
        if state is None or getattr(state, "book", None) is None:
            raise A11TrainerError("the env has no A11 curriculum book")
        return state

    def _starts_by_kind(self):
        """{kind name: training starts so far} of a docking env (None elsewhere)."""
        state = self.state()
        starts = getattr(state, "curr_starts", None)
        names = getattr(sys.modules.get(type(state).__module__), "KIND_NAMES", None)
        if starts is None or names is None:
            return None
        return {names[k]: int(v) for k, v in enumerate(starts)}

    def starts_split(self):
        """Addendum 10 item 4: training starts by kind before the mark and after it (full = the formal start)."""
        total = self._starts_by_kind()
        if total is None:
            return None
        before = self.starts_before
        out = {"split_at_timestep": self.split_at, "by_kind_total": total, "by_kind_before": before,
               "rule": "the mark = the end of the PPO step whose timestep reaches split_at_timestep: starts drawn and "
                       "episode rows settled up to then (incl. that step's auto-resets, cut by the mark's validation) "
                       "are 'before'; the training resets after that validation are 'after'"}
        if before is not None:
            after = {k: total[k] - before.get(k, 0) for k in total}
            out.update(by_kind_after=after, full_before=before.get("full", 0), full_after=after.get("full", 0))
        rows = getattr(self.state(), "r1_rows", None)
        if rows is not None:
            # dock_r1.episodes[:n] settled before the mark, [n:] after (the mark's validation cuts every row in flight)
            out.update(dock_r1_episode_rows_before=self.rows_before, dock_r1_episode_rows_total=len(rows))
        return out

    def due(self, timestep_after):
        book = self.state().book
        self._configure(book)
        if self.starts_before is None and timestep_after >= self.split_at:
            self.starts_before = self._starts_by_kind()           # before the top-stage force below (record only)
            rows = getattr(self.state(), "r1_rows", None)
            self.rows_before = None if rows is None else len(rows)
        self.budget_rules(book, timestep_after)
        if timestep_after < self.next_at:
            return False
        if self.always:
            # T20261203-02 (GPT round 1 item 2): the pause at every interval whatever the screen or the stage, so the
            # curriculum group and the no-curriculum group are cut at the same timesteps; the screen is still recorded
            _, record = book.screen(0 if book.record_only else self.screen_min, timestep=timestep_after)
            record["validated"] = True                     # GPT round 2: the screen's own verdict stays in 'validate'
            record["validate_always"] = True
            return True
        if book.at_top:
            self.skipped_at_top += 1
            self.next_at += self.interval
            return False
        validate, record = book.screen(0 if book.record_only else self.screen_min, timestep=timestep_after)
        record["validated"] = bool(validate)
        if not validate:
            self.skipped_screen += 1
            self.next_at += self.interval
            print("[A11-VALIDATION] screened out %s" % json.dumps(record), flush=True)
            return False
        return True

    def _reset_policy_obs(self):
        obs, _ = self.base.reset()
        return obs["policy"] if isinstance(obs, dict) else obs

    def run(self, out, agent, timestep_after):
        """One validation; returns the step's output with the cut rows truncated and the fresh training obs."""
        import torch
        t0 = self.clock()
        base, state = self.base, self.state()
        te, tr = out[2], out[3]
        done = (te.reshape(-1).bool() | tr.reshape(-1).bool())
        n = int(done.numel())
        ticks = int(self.hold.ticks) if self.hold is not None else 1
        raw = self.hold.original if self.hold is not None else None
        if raw is None:
            raise A11TrainerError("the validation pause needs the A11 decision hold (StepHold)")
        book = state.book
        from_shared = sys.modules[type(book).__module__]                 # tasks/_shared/a11_curriculum (loaded)
        promote_min, episodes = int(book.promote_min), int(from_shared.VALIDATION_EPISODES)
        base.journal_validation_enter(self.seed)
        decided = [None] * n                     # per row: the judged outcome of its FIRST validation episode
        successes = failures = 0
        control_ticks = 0
        stopped_early = None
        try:
            obs = self._reset_policy_obs()
            cap = int(math.ceil(float(state.deadline.max()) / float(state.control_dt))) + 2 * ticks
            limits = state.validation_limits(self.time_factor) if self.time_factor else [math.inf] * n
            dt = float(state.control_dt)
            agent.set_running_mode("eval")
            try:
                with torch.no_grad():
                    while control_ticks < cap:
                        act = mean_action(agent, obs)
                        for _ in range(ticks):
                            done_rows = torch.tensor([d is not None for d in decided], dtype=torch.bool)
                            mask = done_rows.to(act.device).reshape(-1, *([1] * (act.dim() - 1)))
                            o = raw(torch.where(mask, torch.zeros_like(act), act))
                            control_ticks += 1
                            elapsed = control_ticks * dt
                            for i in range(n):
                                if decided[i] is not None:
                                    continue
                                first = state.validation_first[i]
                                if first is not None:
                                    decided[i] = judge_validation_first(first, limits[i], from_shared.is_success,
                                                                        book.promote_on)
                                elif elapsed > limits[i]:              # supplement 3 (2): over the stage's limit
                                    decided[i] = {"tier": "over_time_limit", "promotion_success": False,
                                                  "time_limit_s": limits[i], "within_time_limit": False}
                                else:
                                    continue
                                successes += int(decided[i]["promotion_success"])
                                failures += int(not decided[i]["promotion_success"])
                        obs = o[0]
                        if all(d is not None for d in decided):
                            break
                        if self.early_stop and (successes >= promote_min or failures > episodes - promote_min):
                            stopped_early = "passed" if successes >= promote_min else "not_passed"
                            break
            finally:
                agent.set_running_mode("train")
        finally:
            base.journal_validation_exit()
        outcomes = decided
        undecided = int(sum(1 for v in outcomes if v is None))
        if undecided and stopped_early is None:
            self.errors.append("validation %d: %d rows undecided after %d control ticks (cap)"
                               % (len(self.records), undecided, control_ticks))
        wall = self.clock() - t0
        record = state.book.record_validation(outcomes, timestep=timestep_after, budget=self.budget,
                                              wall_s=round(wall, 3), seed=self.seed)
        fresh = self._reset_policy_obs()
        wall_all = self.clock() - t0
        record = dict(record, control_ticks=control_ticks, wall_with_resets_s=round(wall_all, 3),
                      simulated_s=round(control_ticks * float(state.control_dt), 3), stopped_early=stopped_early,
                      undecided=undecided, time_factor=self.time_factor,
                      # no outcome by the limit, or a referee success after it (T-20 review: both count)
                      over_time_limit=int(sum(1 for v in outcomes if v and (v.get("tier") == "over_time_limit"
                                                                             or v.get("past_time_limit")))))
        self.records.append(record)
        self.wall_total_s += wall_all
        cut = ~done
        codes = list(getattr(base, "a11_macro_termination_codes", None) or [0] * n)
        for i in cut.nonzero().flatten().tolist():
            codes[i] = CUT_CODE
        base.a11_macro_termination_codes = codes
        ncut = int(cut.sum())
        # T-20 review: a row that ended on this very step was auto-reset into a NEW training episode (counted as
        # started) before the pause; the arena's reset discards that episode too. Its step keeps its own natural end
        # (no truncation, no code change); the discarded fresh episode is booked as cut so that started = finished +
        # cut + in flight balances (cut_fresh_rows).
        nfresh = int(done.sum())
        self.cut_rows += ncut + nfresh
        self.cut_fresh_rows += nfresh
        state.book.cut_rows += ncut + nfresh
        record["cut_rows"], record["cut_fresh_rows"] = ncut, nfresh
        self.next_at += self.interval
        line = {k: record[k] for k in (
            "index", "timestep", "stage", "kind", "successes", "episodes", "passed", "streak", "promoted",
            "wall_s", "wall_with_resets_s", "simulated_s", "stopped_early", "undecided", "over_time_limit")}
        line.update(wall_total_s=round(self.wall_total_s, 3), wall_share=self.wall_share(),
                    validation_over_training=self.validation_over_training(), errors=len(self.errors))
        print("[A11-VALIDATION] %s" % json.dumps(line), flush=True)
        trunc = tr | cut.to(tr.device).reshape(tr.shape).to(tr.dtype)
        return (fresh, out[1], te, trunc) + tuple(out[4:])

    def wall_share(self):
        """Validation wall (with resets) / the wall since the gate was installed (training + validations)."""
        elapsed = float(self.clock()) - float(self.installed_at)
        return round(self.wall_total_s / elapsed, 4) if elapsed > 0 else None

    def validation_over_training(self):
        """Validation wall / the training wall alone since the gate was installed (V / T; wall_share = V / (T + V)).
        D20261202-02 supplement 1 names 'the training time'; both are written, the reader picks the one the decision
        means (V / T <= 0.30 <=> V / (T + V) <= 0.2308)."""
        training = float(self.clock()) - float(self.installed_at) - self.wall_total_s
        return round(self.wall_total_s / training, 4) if training > 0 else None

    def rule(self):
        """The rule text of THIS run: docking's own (its time factor) or T-17's (T-20 review round 2)."""
        if (self.blk.get(CURRICULUM_FIELD) or {}).get("family") == "docking":
            return dock_validation_rule(self.time_factor)
        return VALIDATION_RULE

    def ledger(self):
        """Training episodes: started = finished + cut (in-flight rows cut at a pause, and fresh episodes discarded
        at a pause) + in flight (one per row)."""
        state = self.state()
        started = int(getattr(state, "episodes_started", 0))
        finished = int(sum(getattr(state, "counts", {}).values()))
        n = getattr(state, "n", None)              # docking keeps its row count; hazard_nav (T-17) does not
        if n is None:
            n = getattr(self.base, "num_envs", 0)
        in_flight = int(n or 0)
        return {"started": started, "finished": finished, "cut": self.cut_rows, "cut_fresh": self.cut_fresh_rows,
                "in_flight": in_flight, "balanced": started == finished + self.cut_rows + in_flight}

    def summary(self):
        try:
            ledger = self.ledger()
        except Exception as exc:                   # the record must still write
            ledger = {"error": repr(exc)}
        return {"wall_share": self.wall_share(), "wall_since_install_s": round(float(self.clock()) - float(
                    self.installed_at), 3), "validation_over_training": self.validation_over_training(),
                "ledger": ledger, "cut_fresh_rows": self.cut_fresh_rows,
                "rule": self.rule(), "interval_timesteps": self.interval, "seed": self.seed,
                "validations": len(self.records), "records": list(self.records), "cut_rows": self.cut_rows,
                "skipped_at_top": self.skipped_at_top, "skipped_screen": self.skipped_screen,
                "screen_min": self.screen_min, "time_factor": self.time_factor, "early_stop": self.early_stop, "wall_total_s": round(self.wall_total_s, 3),
                "errors": list(self.errors), "training_starts_split": self._safe_split()}

    def _safe_split(self):
        try:
            return self.starts_split()
        except Exception as exc:                   # the record must still write
            return {"error": repr(exc)}


def judge_validation_first(first, limit, is_success, promote_on):
    """One row's FIRST validation episode (its settled outcome dict) against the time limit: a promotion success =
    a sim success within ``limit`` whose tier counts under ``promote_on``; past_time_limit = a success after the limit
    (counted in the record's over_time_limit, T-20 review)."""
    tts = first.get("time_to_success_s")
    within = bool(first.get("success")) and tts is not None and float(tts) <= limit
    ok = within and is_success({"tier": first.get("tier")}, promote_on)
    return dict(first, promotion_success=ok, time_limit_s=limit, within_time_limit=within,
                past_time_limit=bool(first.get("success")) and not within)


def install_validation(plan, base, hold, installed=None):
    """None unless the plan's A11 block runs the curriculum; else the ValidationGate (StepMonitor.validation)."""
    blk = plan.get("a11")
    if blk is None or blk.get(CURRICULUM_FIELD) is None:
        return None
    gate = ValidationGate(blk, base, hold, plan["budget_timesteps"])
    if installed is not None:
        installed.validation = gate
    return gate


def tiers5(plan):
    blk = plan.get("a11")
    return blk is not None and blk["switches"]["rw_terminal"] == "tiers5"


def effective(fix):
    """Completion check: ppo_fix.json carries a consistent a11_vnext entry."""
    entry = fix.get("a11_vnext") or {}
    return entry.get("consistent") is True and not entry.get("problems")


def finite(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)
