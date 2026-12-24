"""A11 stage 1: PPO reward / training settings v-next, the parts GPU smoke B05 needs (todo A11; spec
reward_audit_20261112/SPEC_ppo_reward_v_next_20261125.md sections 4, 6, 7, 8, 14; 总待办 A11 step 3).

Four switches, each a separate env-cfg attribute read with getattr (the cfg classes gain NO field, so a cfg
without them, i.e. every existing cfg, keeps its old behaviour and its old digests). Default = OLD:

  rw_terminal  old | tiers5   spec 4: one terminal settlement per episode, decided by the referee outcome
                              (dangerous first, then success on time / late, then abnormal-manoeuvre timeout,
                              then safe failure); the episode ENDS at the applied extreme time T_ext.
  obs_clock    off | on       spec 8: two clocks (T_std - t)/T_std in [-1, 1] and (T_ext - t)/T_ext in [0, 1]
                              appended to the policy observation (42 -> 44 numbers on hazard_nav).
  gamma_rule   old | vnext    spec 6: gamma = 0.8 ** (1 / N), N = the task x vessel's longest extreme time /
                              decision dt (trainer side: the agent discount).
  decision_hz  60 | 10        spec 7: the policy acts every 1/hz s, the command is held for 60/hz control ticks
                              (trainer side: scripts/ppo_vnext_a11.py; env, collision and referee stay at 60 Hz).
  rw_terminal_dangerous       the size of the dangerous tier (default 60; spec 4: configurable, up to 157).
  rw_scale     old | vnext    stage 2 (controller decision 2026-11-26 no. 1): the uniform reward scale as its own
                              switch, independent of rw_terminal; old = the registration yaml's
                              agent.rewards_shaper_scale (1 on hazard_nav), vnext = 1/50 (trainer side).

Stage 2 adds the circling rule of 总待办 1.7 / spec 16 item 3 (controller decision 2026-11-26 no. 2; reference
reward_audit_20261112/FAILMODE_system_20261126/failmode.py run 2): since the last progress record (a new record each
time the goal distance falls 0.5 L below the previous record, L = the vessel's hull length) the NET signed yaw change
is summed; the episode is 'circling' once that net turn exceeds one full turn (2 pi) while the boat is still turning
the same way. Circling enters the abnormal-manoeuvre tier (-25) of spec 4 (circling_reference() is the scalar
reference of the per-tick tensor stepper in tasks/hazard_nav/a11_hazard_nav.py).

Times reuse the A02 referee (tasks/_shared/journal_referee_vnext.py, commit 15): route length from the frozen
admitted deadline (route_length), k_standard, k_extreme over the episode's condition components, and judge() for
the standard / extreme lines and for on time / late. Nothing here re-derives those lines. Deadline uncap (owner
decision 2026-11-26): under the v-next referee the lines are the table extreme and the tiers5 episode end is not
capped at the frozen deadline; under the v1 referee (the env still ends at the frozen deadline) the old option-甲
lines are kept unchanged (episode_lines / extreme_deadline ``uncapped``).

Stage 3 wiring (owner answers 2026-11-26 to RESULT_ppo_reward_impl_stage3_20261126 section 4; 总待办 1.9): the
stage-3 switches (ppo_vnext_a11_terms.SWITCHES3) plus budget_rule and mixture_exceptions join the SAME table as the
stage-1/2 switches: training CLI flags (scripts/ppo_vnext_a11.py, --a11-<name with dashes>) -> env cfg attributes
read with getattr (answer 1; NOT eval_protocol.KNOWN_SCIENTIFIC_ENV). Defaults = old; with every switch old nothing of
A11 runs. Rules from the answers:
  * answer 8: the en-route terms (EN_ROUTE below) and the progress claw-back only together with rw_terminal tiers5
    (the preflight refuses otherwise; spec 5 caps hold only for episodes that end by T_ext).
  * answer 10: the circling progress is the ROUTE progress (the same remaining route length as the progress
    potential: the obstacle-avoiding shortest path, the straight line where the scenario has no static obstacle),
    in the stage-2 referee rule (abnormal tier) AND in the rw_circle term (a11_hazard_nav circling_step).
  * answer 3: obs_frames was NOT wired in stage 3; wired 2026-11-26 night (owner '做', moving basin only; FRAMES_RULE,
    tasks/hazard_nav/a11_hazard_nav.RayFrames; RESULT_failmode_q1_obsframes_20261126.md): 1 (default) | 3, every
    other task refuses 3 (frames_refusal). Answer 5: curriculum is NOT in this round (PENDING, owner: do not forget).
  * answer 6: mixture_exceptions calm keeps the J10 exception slot and makes it calm (block length unchanged;
    conditions/training_mixture.TrainingMixture.exceptions_calm). OWNER CHANGED ANSWER 6 (2026-11-26 evening): the
    three exceptions stay at D2 (the lowest dose those cells offer counts as their light dose); the default stays
    'old' (D2) and 'calm' is NOT the chosen setting - kept only as an available switch, never recommended.
  * answer 4: budget_rule vnext = E episodes x the median standard time of the task x vessel training pool / dt
    (scripts/ppo_vnext_a11.rule_budget).
Family scope (stage 3 wiring part 1, commit 8ef0083): every env-side switch was wired on the hazard_nav family only.
Stage 3 wiring part 2 (RESULT_ppo_reward_impl_stage3_wiring_part2_20261126.md): the five other families carry the
switches listed in CARRIES (shared engine tasks/_shared/a11_family.py + one subclass per family); family_problems()
is the ONE refusal table (env and trainer): a switch whose new value the family does not carry is refused, and on a
carrier in LINES_UNAVAILABLE (no referee route length: no standard / extreme time) every switch that needs the
referee lines (LINE_SWITCHES and LINE_TRAINER_SWITCHES) is refused. LINES_UNAVAILABLE is empty since
RESULT_path_hazard_uncap_a11_20261126: path_hazard has its referee route length (frozen deadline / 2 = the witness
L_nom, commit 678dac1) and its env runs the deadline uncap, so tiers5, obs_clock, gamma_rule and budget_rule are
accepted there; its en-route time / obstacle / astern / circling / offline terms are still not carried (CARRIES).
Two routes on path_hazard, kept separate by design: the REFEREE route (L_nom, the times) and the PPO PROGRESS route
(spec 11 trapezoid detour, a11_path_hazard.detour_tables; only the progress potential uses it). Two switches the spec names
in sections 5 / 11 but not in its section-2 table were added (default old): rw_sk_window (station keeping, spec 11
window charge) and rw_dock_entry (docking, spec 11 first berth entry charge), both en-route (answer 8: tiers5 only).
A11 v6 (RESULT_a11_astern_event_harbour_p_20261126.md):
  * rw_astern_event off | vnext (spec 17, owner option 丙): the long-astern EVENT penalty (ppo_vnext_a11_terms.
    AsternEvent: the abnormal-tier astern sample + a 1 s forward-gap hysteresis; 15 at the episode's first crossing of
    N = 3 s / 7 s, then 0.3 per 1 % of the direct-run time astern beyond N, cap 30). En-route (tiers5 only, spec 17.6);
    every carrier; the spec-5.3 rw_astern term is independent of it. The abnormal-TIER rule itself is unchanged (no
    hysteresis there).
  * rw_astern_success_cap off | on (史进 12-11; needs rw_astern_event vnext and tiers5; the new-arrival tasks
    ASTERN_SUCCESS_CAP_TASKS; hazard_nav, path_hazard, station_keeping, harbour): on a SUCCESS tier the episode keeps at
    most 15 of the long-astern event charges, the part charged above 15 is paid back on the success tick, carried at the
    PPO discount (docking 42r1's rev_cap_success method). Rationale: a success that needed long astern must never score
    below the same astern without arriving.
  * harbour rw_progress_amp vnext (spec 18): the harbour progress p of tasks/harbor_mission/a11_harbour.py replaces the
    old per-metre progress, the milestone bonuses and the stage bonus.
A11 v8 (2026-11-27, R/RESULT_obstacle_hint_calibration_20261127.md):
  * rw_obstacle hint1 (spec 19): the distance hint (ppo_vnext_a11_terms.ObstacleHint) instead of the spec-5.2 term;
    old / vnext unchanged; en-route (tiers5 only); every carrier of rw_obstacle.
  * obs_frames 3: per-vessel frame offsets (ppo_vnext_a11_terms.FRAME_OFFSETS_S: BlueBoat t - 12 / t - 36 ticks, WAM-V
    t - 30 / t - 84) and the re-projection mode as a switch obs_frames_reproject (interp_fill = default | interp |
    nearest; only with obs_frames 3), replacing the env cfg attribute of v7.
A11 v9 (2026-11-27, controller; spec 21):
  * rw_obstacle hint2: hint1's distance zone max-combined with the own-speed time zone (the calibration's candidate
    S0.5: tau_j = clearance / own closing speed of the hull's closest point, disks treated as fixed, tau0 = t_stop),
    hint1's payment unchanged (0.75 x rise, cap 2); old / vnext / hint1 unchanged; en-route (tiers5 only); every
    carrier of rw_obstacle.
A11 v10 (2026-12-01, taskbook B2, docking only; R/RESULT_B2_dock_code_20261201.md):
  * obs_dock_motion off | on: OBSERVATION switch (OBS_SWITCHES; the evaluator reproduces it): + 3 numbers after the
    clock (DOCK_MOTION_DIM).
  * dock_curriculum off | on | inside: 'inside' = four start kinds (inside the berth, 2 m x s outside the mouth, half
    way, full) over four stages; 'on' unchanged. Training only (never in an evaluation).
  * dock_danger_by_stage off | on: tiers5 dangerous tier by the episode's start kind, the three numbers of env cfg
    dock_danger_values (inside AND outside the mouth, half, full; default 20, 40, 60; trainer --a11-dock-danger-values);
    needs tiers5, a curriculum, and the full value = rw_terminal_dangerous (combination_problems,
    dock_danger_problems). Training only.
  * dock_promote_on on_time | success (owner 2026-12-01 evening): the curriculum promotion counts on-time successes
    (default, the rule before) or every success (on time or late); threshold unchanged. Training only.
  * the easy-start progress fix (an easy start is latched to the inner segment at the reset) applies to
    dock_curriculum 'on' too since the commit after 3557c6d (coordinator 2026-12-01: a bug, not a design).
A11 v11 (2026-12-01, task card T20261201-05, taskbook B4; R/RESULT_B4_followline_terms_20261201.md):
  * path_hazard (line avoid) carries the five en-route terms rw_time_cost, rw_obstacle (vnext / hint1 / hint2),
    rw_astern, rw_circle and rw_offline (CARRIES); each takes back the old reward's matching term
    (tasks/path_hazard/a11_path_hazard.py); rw_offline is 0 inside a detour corridor (spec 11). Defaults unchanged.
A11 v12 (2026-12-01, task card T20261201-17; D20261201-04 + supplements; R/RESULT_B4_curriculum_generic_20261201.md):
  * curriculum off | on (spec 10; no longer PENDING): easy-to-hard TRAINING starts on the reference route (rem25 / rem50
    / full, tasks/_shared/a11_curriculum.py) on forced_crossing, ring and iceberg (CURRICULUM_TASKS); promotion by the
    trainer's deterministic validation on seed 11003 (scripts/ppo_vnext_a11.ValidationGate); needs tiers5 and
    rw_progress_amp vnext; training only. curriculum_promote_on success | on_time (only with curriculum on).
A11 v13 (2026-12-02, task card T20261201-20; D20261202-02, D20261201-06 / -10; docking only, training only, every
default = the behaviour before; R/RESULT_dock_validation_promote_20261202.md):
  * dock_curriculum inside5: 'inside' + a middle start 4 s outside the mouth, halfway between the 2 s and the half-way
    kinds (five stages, a11_docking.CURR_MIX_INSIDE5; D20261202-02 supplement 3).
  * dock_promote_count journal | referee: the curriculum's success / on-time counts from the sim's episode result (the
    rule before) or from the referee tier of the settled episode; needs a dock curriculum and tiers5.
  * dock_promote_by training | validation: promotion by the training episodes (the rule before) or by the trainer's
    validation arena (scripts/ppo_vnext_a11.ValidationGate, shared with T-17); validation needs dock_promote_count
    referee.
  * rw_dock_bowl off | on: Phi = 15 p_path + 5 f w(d), w = 1 - 0.6 (d / R)^2, + 3 (1 - (d / R)^2) at an on-time /
    late settlement; needs rw_dock_hold on and tiers5.

Pure Python + torch only where tensors are passed in; no simulator import.
"""
from __future__ import annotations

import math
import os

from . import journal_referee_vnext as referee
from . import ppo_vnext_a11_terms as terms
from . import a11_curriculum as curriculum
from . import vessel_scale                                  # WAM-V conversion 12-21 (trainer side + the narrow-gate env)

A11_VERSION = "a11-vnext-stage3-v21"           # v21 (2026-12-11): rw_astern_success_cap (史进 12-11, default off; v20 = the PH line branch's ph_line, not on this line); v19 (2026-12-09): hazard_nav rw_route / route_starts (default off); v18 (2026-12-08): rw_line numbers back_in / back_out / back_max / start_off (default off); v17 (2026-12-07): path following rw_line / obs_line; v16 (2026-12-03, T20261203-02): docking rw_dock_r1 (42r1), dock_top_mix; v15 (2026-12-02, D20261202-05): rw_progress_clawback safe_half
#                                                 (docking); v14 (2026-12-02, T-20 GPT review round 3): record only, the
#                                                 per-episode ledger (a11_family.episode_ledger: rw_astern_event
#                                                 vnext + tiers5); v13 (2026-12-02, T20261201-20): docking dock_curriculum 'inside5',
#                                                 dock_promote_count, dock_promote_by (validation arena), rw_dock_bowl;
#                                                 v12 (2026-12-01, T20261201-17): curriculum (spec 10) on
#                                                 forced_crossing / ring / iceberg + validation promotion;
#                                                 v11 (2026-12-01, T20261201-05 / B4): path_hazard carries the five
#                                                 en-route terms (time, obstacle, astern, circle, offline);
#                                                 v10 (2026-12-01, taskbook B2): docking obs_dock_motion (observation
#                                                 + 3), dock_curriculum 'inside' (4 start kinds), dock_danger_by_stage;
#                                                 v2: the five other families; v3: path_hazard lines (tiers5, clock);
#                                                 v4: A04 Q1 circling record after the route end (a11_family);
#                                                 v5: obs_frames (moving basin); v6: spec 17 rw_astern_event (every
#                                                 carrier) + spec 18 harbour progress p (rw_progress_amp on harbour);
#                                                 v7: spec 17 item 8 failure-tier refund of the event charge +
#                                                 obs_frames interpolating re-projection (default);
#                                                 v8: spec 19 rw_obstacle hint1 + obs_frames per-vessel offsets and
#                                                 the obs_frames_reproject switch (default interp_fill);
#                                                 v9: spec 21 rw_obstacle hint2 (S0.5, contrast training B11)
SWITCHES = {"rw_terminal": ("old", "tiers5"),
            "obs_clock": ("off", "on"),
            "gamma_rule": ("old", "vnext"),
            "decision_hz": (60, 10),
            "rw_scale": ("old", "vnext")}
SWITCHES.update(terms.SWITCHES3)                      # stage 3 (spec 2, 8, 15): reward terms + observation divisors
SWITCHES.update({"budget_rule": ("old", "vnext"),     # spec 9 / answer 4 (trainer side)
                 "mixture_exceptions": ("old", "calm")})  # answer 6 (trainer side: the training mixture)
SWITCHES["obs_frames"] = (1, 3)                      # spec 8 (owner 2026-11-25 / '做' 11-26): moving basin only
# obs_frames re-projection (2026-11-27, controller: default interp_fill, exposed in the trainer CLI; was the env cfg
# attribute a11_obs_frames_reproject with default interp in v7); only with obs_frames 3 (combination_problems)
SWITCHES["obs_frames_reproject"] = tuple(terms.REPROJECT_MODES)
SWITCHES["obs_frames_spacing"] = tuple(terms.FRAME_SPACINGS)
INT_SWITCHES = ("decision_hz", "obs_frames")
DEFAULTS = {name: values[0] for name, values in SWITCHES.items()}
STAGE12_SWITCHES = ("rw_terminal", "obs_clock", "gamma_rule", "decision_hz", "rw_scale")
# the switches the ENV acts on (trainer-side: gamma_rule, decision_hz, rw_scale, budget_rule, mixture_exceptions)
ENV_SWITCHES = ("rw_terminal", "obs_clock") + tuple(terms.SWITCHES3) + ("obs_frames", "obs_frames_reproject", "obs_frames_spacing")
# answer 8: only together with rw_terminal tiers5
EN_ROUTE = ("rw_progress_clawback", "rw_time_cost", "rw_obstacle", "rw_astern", "rw_circle", "rw_offline",
            "rw_sk_window", "rw_dock_entry", "rw_line", "rw_route", "rw_astern_event",       # rw_astern_event: spec 17.6 'only with tiers5'
            "rw_astern_success_cap")
# observation switches (the policy input changes: an evaluation must reproduce them, a11_eval_policy_io)
OBS_SWITCHES = ("obs_clock", "obs_speed_norm", "obs_yawrate_norm", "obs_sk_timer", "obs_frames", "obs_frames_reproject", "obs_frames_spacing",
                "obs_dock_motion", "obs_line")
LINE_OBS_DIM = 3                             # obs_line: signed offset, line direction, off-line share (last)
# B2 (2026-12-01) obs_dock_motion on: + [surge / U_top, sway / U_top, yaw rate / r_max] (each clipped to [-1, 1], the
# hazard_nav body-motion ops) of the own-state ESTIMATE est.velocity, appended AFTER the clock (the A11 order: native,
# clock, station-keeping timer, docking motion); U_top = the referee top speed, r_max = vessel_constants r_max_rps
DOCK_MOTION_DIM = 3
# B2 dock_danger_by_stage on: the dangerous tier's size by the episode's curriculum start kind, the three numbers
# (inside the berth AND outside the mouth, half way, full) of env cfg field dock_danger_values (trainer
# --a11-dock-danger-values A,B,C; default 20, 40, 60; coordinator 2026-12-01: configurable, e.g. 30, 45, 60). The FULL
# value must equal the run's rw_terminal_dangerous (= the trainer's code-9 replacement, scripts/ppo_training_record.py)
DOCK_DANGER_FULL = 60.0
DOCK_DANGER_FIELD = "dock_danger_values"
DOCK_DANGER_DEFAULT = (20.0, 40.0, 60.0)
DOCK_DANGER_NAMES = ("inside_and_easy", "half", "full")
# obs_frames (spec 8; owner 2026-11-25: 'only the moving basin, one frame vs three'): the ONE task that accepts 3;
# every other task refuses it with frames_refusal (family_problems, the trainer preflight, the env)
FRAMES_TASKS = ("moving_basin",)
FRAMES_RAY_COUNT = 36                        # the journal ray fan (hazard_nav cfg.ray_count; checked by the env)
FRAMES_RULE = ("obs_frames 3 (spec 8; controller choices 2026-11-26 and 2026-11-27): the policy's own ray frames of "
               "control ticks t - K1 and t - K2 with vessel-default offsets (BlueBoat 0.2 s / 0.6 s = 12 / 36 ticks, "
               "WAM-V 0.5 s / 1.4 s = 30 / 84 ticks) or fixed 0.5 s / 1.5 s offsets, each frame's hit points "
               "re-projected into the CURRENT estimated pose (estimated COM + the observation's bow); switch "
               "obs_frames_reproject (default 'interp_fill': each of the 36 rays intersected with the segments between "
               "hit points of source-adjacent rays (both hit, range step <= the largest pillar diameter; nearest "
               "intersection), and where no segment supports a ray the nearest-angle re-binning value; 'interp' = no "
               "segment -> max range; 'nearest' = the 800ceea re-binning, comparison only), / max range, appended after "
               "the 42 (+ 2 clock) numbers; before the episode start = copies of the first frame")
# switches whose new value belongs to one family task only (refused on hazard_nav, which carries none of them)
FAMILY_ONLY = {"rw_offline": ("path_following", "path_hazard"), "obs_sk_timer": ("station_keeping",),
               "rw_sk_window": ("station_keeping",), "rw_dock_entry": ("docking",), "rw_dock_hold": ("docking",),
               "dock_curriculum": ("docking",), "obs_dock_motion": ("docking",), "dock_danger_by_stage": ("docking",),
               "dock_promote_on": ("docking",), "dock_promote_count": ("docking",), "dock_promote_by": ("docking",),
               "rw_dock_bowl": ("docking",), "dock_circle_rule": ("docking",), "rw_dock_r1": ("docking",),
               "dock_top_mix": ("docking",), "rw_line": ("path_following",), "obs_line": ("path_following",),
               }
# rw_route / route_starts (hazard_nav: = hazard_nav/a11_route.TASKS; harbour: tasks/harbor_mission/a11_harbour_route.py).
# 2026-12-10 (总管 approved PPO_DESIGN_20261210/18 item 6): reach, scatter, fortress, moving basin, harbour added, rw_route
# max only on them (ROUTE_MAX_ONLY); route_starts only where its start rule is decided (ROUTE_STARTS_TASKS: not reach,
# 06 'no mid-route starts'; not fortress, item 22 open)
ROUTE_TASKS = ("iceberg", "ring", "forced_crossing", "reach", "scatter", "fortress", "moving_basin", "harbour_mission", "station_keeping", "path_hazard")
ROUTE_MAX_ONLY = ("reach", "scatter", "fortress", "moving_basin", "harbour_mission", "station_keeping", "path_hazard")
# rw_astern_success_cap (史进 12-11): the tasks with the new arrival value (= hazard_nav/a11_route.NEW_ARRIVAL_TASKS)
ASTERN_SUCCESS_CAP_TASKS = ROUTE_MAX_ONLY
ROUTE_STARTS_TASKS = ("fortress", "iceberg", "ring", "forced_crossing", "scatter", "moving_basin", "harbour_mission", "station_keeping")


def route_problems(task, switches):
    """Refusal texts of rw_route / route_starts on ``task`` (empty = acceptable); also the moving-water switches
    (rw_route pot_once, kext_table bing, rw_mw: MW_TASKS only)."""
    out = []
    route, starts = switches.get("rw_route", "off"), switches.get("route_starts", "off")
    for name, value, tasks in (("rw_route", route, ROUTE_TASKS), ("route_starts", starts, ROUTE_STARTS_TASKS)):
        if value != "off" and task not in tasks:
            out.append("%s=%s is defined for %s only (got %s)" % (name, value, ", ".join(tasks), task))
    if route == "on" and task in ROUTE_MAX_ONLY:
        out.append("rw_route=on is not defined for %s: rw_route=max only (2026-12-10)" % task)
    for name, value in (("rw_route", route if route == "pot_once" else "off"),
                        ("kext_table", switches.get("kext_table", "v1") if switches.get("kext_table", "v1") != "v1"
                         else "off"),
                        ("rw_mw", switches.get("rw_mw", "off"))):
        if value != "off" and task not in MW_TASKS:
            out.append("%s=%s is defined for %s only (moving water reward 12-15; got %s)"
                       % (name, value, ", ".join(MW_TASKS), task))
    return out


# moving water reward (史进 12-15 via 总管; ledger moving_water_reward_20261215/移动水域奖励_新设计和账本_20261215.md
# sha256 489c9177): rw_route pot_once, kext_table bing and rw_mw bing1 are wired on the moving basin only
MW_TASKS = ("moving_basin",)
MW_DANGEROUS = 40.0                            # 史进 12-15: the moving basin crash -80 -> -40 under rw_mw
# kext_table bing (史进 12-15): the 丙 table, pinned here (same bytes as
# C:\usvb\newmix_src\kext_bing_20261215\referee_kext_bing_v1.json and the docking v2b tree, LF). The table of EVERY A11
# line of the run, the clock observation included; the evaluation carries it (training and exam on one table)
KEXT_BING_TABLE_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "referee_kext_bing_v1.json")
KEXT_BING_TABLE_SHA256 = "2397dd92547b63967a5e48c91682e87351aee39e6ff08e742bb437e34ae99a5a"
# WAM-V conversion (史进 2026-12-21 via 总管): kext_table wamv = the per-vessel WAM-V table (the same table as the narrow
# gate's WAM-V run), the table of EVERY A11 line of the run. It runs on the WAM-V only (kext_problems vessel check).
KEXT_WAMV_TABLE_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "referee_kext_wamv_v2.json")
KEXT_WAMV_TABLE_SHA256 = "65e58fe184448753009cab5e98e0d3622a61901d561bbda03da4e827df7af0a5"
KEXT_TABLE_SHA256 = {"bing": KEXT_BING_TABLE_SHA256, "wamv": KEXT_WAMV_TABLE_SHA256}   # the pinned non-default tables
KEXT_TABLE_VESSELS = {"wamv": "wamv"}                         # table -> the only vessel it may run on
KEXT_TABLES_ALL = ("bing", "wamv")                            # the non-default kext_table values
REFERENCE_VEHICLE = "blueboat_v2"                             # the vessel_scale reference (vessel_scale.REFERENCE_VESSEL)


def load_train_table(name):
    """kext_table: 'v1' = the referee's pinned table (referee.load_table(), the rule before); 'bing' = the 丙 table
    (KEXT_BING_TABLE_FILE, refused unless its sha256 is KEXT_BING_TABLE_SHA256); 'wamv' = the WAM-V table
    (KEXT_WAMV_TABLE_FILE, refused unless its sha256 is KEXT_WAMV_TABLE_SHA256)."""
    if name == "v1":
        return referee.load_table()
    if name == "bing":
        return referee.load_table(KEXT_BING_TABLE_FILE, expected_sha256=KEXT_BING_TABLE_SHA256)
    if name == "wamv":
        return referee.load_table(KEXT_WAMV_TABLE_FILE, expected_sha256=KEXT_WAMV_TABLE_SHA256)
    raise A11Error("kext_table must be v1, bing or wamv (got %r)" % (name,))


def kext_problems(task, switches, vessel=None):
    """Refusal texts of the vessel-bound tables on ``vessel`` (empty = acceptable): wamv runs on the WAM-V only
    (WAM-V conversion 12-21). Which task carries a table = route_problems."""
    name = switches.get("kext_table", "v1")
    if vessel is not None and name in KEXT_TABLE_VESSELS and referee.vessel_key(vessel) != KEXT_TABLE_VESSELS[name]:
        return ["kext_table=%s is the %s table; got vessel %r" % (name, KEXT_TABLE_VESSELS[name], vessel)]
    return []
# NOT wired (owner answers 3 and 5): listed so the switch table says what is missing
PENDING = {}                                 # A11 v12: curriculum (spec 10) wired (T20261201-17)
# spec 10 curriculum (A11 v12): the tasks that carry it (hazard_nav family; docking / station keeping have their own)
CURRICULUM_TASKS = curriculum.CURRICULUM_TASKS
PROGRESS_GAMMA_FIELD = "a11_progress_gamma_tick"      # env cfg: the per-control-tick discount of gamma Phi' - Phi
DANGEROUS_FIELD = "rw_terminal_dangerous"
# 史进 12-10: fixed for the six new tasks; legacy tasks still allow overrides.
DANGEROUS_DEFAULT = 60.0
DANGEROUS_BY_TASK = {"harbour_mission": 85.0, "moving_basin": 80.0, "fortress": 65.0}
NEW_TRAINING_TASKS = ("scatter", "fortress", "station_keeping", "path_hazard", "moving_basin", "harbour_mission")


def dangerous_for(task, switches=None):
    """The task's fixed dangerous-tier size; moving water reward (rw_mw on, 史进 12-15): 40 on the moving basin."""
    if switches is not None and switches.get("rw_mw", "off") != "off" and task in MW_TASKS:
        return MW_DANGEROUS
    return DANGEROUS_BY_TASK.get("harbour_mission" if task == "harbor_mission" else task, DANGEROUS_DEFAULT)

# spec 4 table (raw reward units, before the trainer's reward scale)
TIERS5 = {"on_time": 60.0, "late": 35.0, "safe_failure": -5.0, "abnormal_timeout": -25.0}
TIER_NAMES = ("on_time", "late", "safe_failure", "abnormal_timeout", "dangerous")
# journal termination codes that are the 'dangerous' outcome (collision 2, out of bounds 4, failure 5, capsize 6,
# sinking 7, airborne 8, non-finite state 9 = scripts/ppo_training_fixes.FAILURE_CODES)
DANGER_CODES = (2, 4, 5, 6, 7, 8, 9)
SUCCESS_CODE = 1
TIMEOUT_CODE = 3
# 总待办 1.7: astern = BOTH the water-relative and the ground-relative surge below -0.03 x top speed; abnormal when the
# episode's longest continuous astern run exceeds N (BlueBoat 3 s, WAM-V 7 s)
ASTERN_SPEED_FRACTION = 0.03
ASTERN_LIMIT_S = {"blueboat": 3.0, "wamv": 7.0}
# 总待办 1.7 / spec 16 item 3 circling (stage 2): NET same-direction turn since the last progress record > one full
# turn while still turning the same way; a new progress record = goal distance 0.5 L below the previous record
CIRCLING_LIMIT_TURNS = 1.0
CIRCLE_PROGRESS_L = 0.5                      # = failmode.py CIRCLE_PROGRESS_L
CIRCLE_PROGRESS_L_DOCK = {"old": CIRCLE_PROGRESS_L, "record_1p5L": 1.5}   # dock_circle_rule (D20261202-05 suppl. 2)
GAMMA_HORIZON_DISCOUNT = 0.8                 # spec 6
CONTROL_HZ = 60                              # the env / referee rate (1 / journal_cfg_v2.CONTROL_DT_S)
REWARD_SCALE_VNEXT = 1.0 / 50.0              # 总待办 A11 step 3: uniform 1/50, no per-step clipping (rw_scale vnext)
CLOCK_DIM = 2
# stage 1 wires the reward / observation for the hazard_nav family only (journal_hazard_nav.CARRIED_TASKS)
STAGE1_CARRIER = "hazard_nav"
STAGE1_TASKS = ("reach", "scatter", "forced_crossing", "moving_basin", "ring", "iceberg", "fortress")
# stage 3 wiring part 2: every journal carrier and its tasks (journal_cfg_v2.TASK_TABLE carriers)
CARRIED = {"hazard_nav": STAGE1_TASKS, "path_following": ("path_following",), "path_hazard": ("path_hazard",),
           "station_keeping": ("station_keeping",), "docking": ("docking",), "harbor_mission": ("harbour_mission",)}
_COMMON = ("rw_terminal", "obs_clock", "rw_progress_amp", "rw_progress_clawback", "rw_time_cost", "rw_obstacle",
           "rw_astern", "rw_circle", "rw_astern_event")
# spec 17 rw_astern_event: carried wherever the abnormal-tier astern rule runs (every carrier: hazard_nav and the
# a11_family engine compute the SAME astern sample every control tick; no exemption exists in that rule or in the
# spec-5.3 term, spec 5.3: braking while gliding ahead is not astern, so docking needs no blanket exemption)
# the env-side switches whose NEW value each carrier implements (any other env-side switch not old is refused)
CARRIES = {
    # obs_frames: hazard_nav carries it, on FRAMES_TASKS (moving_basin) only (family_problems)
    "hazard_nav": _COMMON + ("obs_speed_norm", "obs_yawrate_norm", "obs_frames", "obs_frames_reproject", "obs_frames_spacing",
                             "curriculum", "curriculum_promote_on", "rw_route", "route_starts",       # curriculum: CURRICULUM_TASKS only
                             "rw_astern_success_cap",                          # ASTERN_SUCCESS_CAP_TASKS only
                             "kext_table", "rw_mw",                            # MW_TASKS only (moving water 12-15)
                             "vessel_scale"),                                  # WAM-V conversion (12-21): rw_mw numbers
    # the path-following observation has no velocity channel (journal_nav7_ray36): no motion divisors
    "path_following": _COMMON + ("rw_offline", "rw_line", "obs_line"),
    # path_hazard (RESULT_path_hazard_uncap_a11_20261126): tiers5 and the clock on the referee lines (route length =
    # frozen deadline / 2, the witness L_nom), the progress on the SPEC-11 detour route (answers 2 + 11; a different
    # route from the referee's, by design) with its claw-back, and the motion divisors; since A11 v11 (T20261201-05 /
    # taskbook B4) also the five en-route terms, each taking back the old reward's matching term (a11_path_hazard.py),
    # rw_offline with e = 0 inside a detour corridor (spec 11)
    "path_hazard": _COMMON + ("rw_route", "rw_offline", "obs_speed_norm", "obs_yawrate_norm", "rw_astern_success_cap"),
    "station_keeping": _COMMON + ("obs_sk_timer", "rw_sk_window", "obs_speed_norm", "obs_yawrate_norm", "rw_route", "route_starts",
                                  "rw_astern_success_cap"),
    # the docking observation has one speed channel (|v| / observation_speed_scale_mps) and no yaw rate
    "docking": _COMMON + ("rw_dock_entry", "obs_speed_norm", "rw_dock_hold", "dock_curriculum", "obs_dock_motion",
                          "dock_danger_by_stage", "dock_promote_on", "dock_promote_count", "dock_promote_by",
                          "rw_dock_bowl", "dock_circle_rule", "rw_dock_r1", "dock_top_mix"),
    # harbour: spec 11 'skeleton only'; spec 18 (2026-11-26 night) defines its progress p (phase intervals; rw_progress_amp
    # vnext there = spec-18 p and the old per-metre progress, milestone and stage bonuses OUT; tasks/harbor_mission/
    # a11_harbour.py), so rw_progress_amp / rw_progress_clawback are carried since A11 v6
    "harbor_mission": ("rw_terminal", "obs_clock", "rw_progress_amp", "rw_progress_clawback", "rw_time_cost",
                       "rw_obstacle", "rw_astern", "rw_circle", "obs_speed_norm", "obs_yawrate_norm", "rw_astern_event",
                       "rw_route", "route_starts",       # 2026-12-10: a11_harbour_route.py (rw_route max only)
                       "rw_astern_success_cap"),
}
# carriers with no referee route length (journal_referee_vnext.route_length): no standard / extreme time. Empty since
# RESULT_path_hazard_uncap_a11_20261126 (path_hazard: frozen deadline / 2 since commit 678dac1)
LINES_UNAVAILABLE = ()
LINE_SWITCHES = ("rw_terminal", "obs_clock")
# trainer-side switches that need the referee lines too (refused on LINES_UNAVAILABLE)
LINE_TRAINER_SWITCHES = ("gamma_rule", "budget_rule")


def carrier_of_task(task):
    for carrier, tasks in CARRIED.items():
        if task in tasks:
            return carrier
    return None


def family_problems(carrier, task, switches, trainer=False):
    """Refusal texts of a switch set on (carrier, task) (empty = acceptable): the family scope of stage 3 part 2, the
    answer-8 combination rule, and (path_hazard) the switches that need the referee lines. ``trainer``: also check
    the trainer-side switches that need the lines."""
    out = []
    if carrier not in CARRIED:
        return ["A11 is not wired on carrier %r" % (carrier,)]
    if task not in CARRIED[carrier]:
        return ["A11 is wired for the %s journal tasks %s, not %r" % (carrier, ", ".join(CARRIED[carrier]), task)]
    out.extend(combination_problems(switches))
    if switches["obs_frames"] != DEFAULTS["obs_frames"] and task not in FRAMES_TASKS:
        out.append(frames_refusal(task))
    if switches.get("curriculum", "off") != "off" and task not in CURRICULUM_TASKS:
        out.append(curriculum_refusal(task))
    out.extend(route_problems(task, switches))
    if switches.get("rw_astern_success_cap", "off") != "off" and task not in ASTERN_SUCCESS_CAP_TASKS:
        out.append("rw_astern_success_cap=%s is defined for the new-arrival tasks %s only (got %s)"
                   % (switches["rw_astern_success_cap"], ", ".join(ASTERN_SUCCESS_CAP_TASKS), task))
    for name in ENV_SWITCHES:
        if name in ("obs_frames", "obs_frames_reproject", "obs_frames_spacing"):     # frames: FRAMES_TASKS; reproject: combination_problems
            continue
        if switches[name] != DEFAULTS[name] and name not in CARRIES[carrier]:
            owners = FAMILY_ONLY.get(name) or ()
            if task in owners:
                out.append("%s=%s is defined for %s but NOT wired there yet" % (name, switches[name], task))
            else:
                out.append("%s=%s has no %s carrier%s" % (name, switches[name], carrier,
                                                          " (defined for %s)" % ", ".join(owners) if owners else ""))
    if carrier in LINES_UNAVAILABLE:
        names = LINE_SWITCHES + (LINE_TRAINER_SWITCHES if trainer else ())
        for name in names:
            if switches[name] != DEFAULTS[name]:
                out.append("%s=%s needs the referee's standard / extreme time, which %s does not have (journal_"
                           "referee_vnext.route_length gives no route length for it)" % (name, switches[name], task))
    return out


def curriculum_refusal(task):
    return ("curriculum=on is wired for %s only (T20261201-17; docking and station keeping have their own); refused "
            "on %r" % (", ".join(CURRICULUM_TASKS), task))


def frames_refusal(task):
    return ("obs_frames=3 is wired for the moving-obstacle task (%s) only (spec 8, owner 2026-11-25: the one-frame vs "
            "three-frame comparison runs on the moving basin first); refused on %r"
            % (", ".join(FRAMES_TASKS), task))


def frames_extra_dim(switches):
    """The observation numbers obs_frames adds: (frames - 1) x 36 (0 with obs_frames 1)."""
    return (int(switches.get("obs_frames", 1)) - 1) * FRAMES_RAY_COUNT


class A11Error(ValueError):
    """An A11 switch value or combination is not acceptable."""


# ------------------------------------------------------------------ switches
def check_switch(name, value):
    if name not in SWITCHES:
        raise A11Error("unknown A11 switch %r" % (name,))
    allowed = SWITCHES[name]
    if name in INT_SWITCHES:
        if isinstance(value, bool):
            raise A11Error("%s must be one of %r (got %r)" % (name, allowed, value))
        try:
            number = int(value)
            exact = float(value) == float(number)
        except (TypeError, ValueError):
            raise A11Error("%s must be one of %r (got %r)" % (name, allowed, value)) from None
        if number not in allowed or not exact:
            raise A11Error("%s must be one of %r (got %r)" % (name, allowed, value))
        return number
    if value not in allowed:
        raise A11Error("%s must be one of %r (got %r)" % (name, allowed, value))
    return value


def check_dangerous(value):
    if isinstance(value, bool):
        raise A11Error("%s must be a positive finite number (got %r)" % (DANGEROUS_FIELD, value))
    try:
        number = float(value)
    except (TypeError, ValueError):
        raise A11Error("%s must be a positive finite number (got %r)" % (DANGEROUS_FIELD, value)) from None
    if not math.isfinite(number) or number <= 0.0:
        raise A11Error("%s must be a positive finite number (got %r)" % (DANGEROUS_FIELD, value))
    return number


def read_switches(cfg):
    """The validated switch values of an env cfg (getattr; absent = old)."""
    out = {name: check_switch(name, getattr(cfg, name, default)) for name, default in DEFAULTS.items()}
    out[DANGEROUS_FIELD] = check_dangerous(getattr(cfg, DANGEROUS_FIELD,
                                                   dangerous_for(getattr(cfg, "journal_task", None), out)))
    return out


def any_active(switches):
    return any(switches[name] != DEFAULTS[name] for name in DEFAULTS)


def env_active(switches):
    """The switches the ENV itself acts on (gamma_rule, decision_hz, rw_scale, budget_rule and mixture_exceptions
    are trainer-side)."""
    return any(switches[name] != DEFAULTS[name] for name in ENV_SWITCHES)


def combination_problems(switches):
    """Refusal texts of a switch combination (stage 3 rules; empty = acceptable). Family scope is checked by the
    trainer (it knows the task)."""
    out = []
    if switches["rw_terminal"] != "tiers5":
        on = [name for name in EN_ROUTE if switches[name] != DEFAULTS[name]]
        if on:
            out.append("%s only together with rw_terminal tiers5 (owner answer 8, 2026-11-26: the spec-5 caps and "
                       "the claw-back need the episode to end by the extreme time)" % ", ".join(on))
    if switches.get("rw_astern_success_cap", "off") != "off" and switches.get("rw_astern_event") != "vnext":
        out.append("rw_astern_success_cap on only together with rw_astern_event vnext (it caps that event's charge)")
    if switches.get("obs_frames_spacing", "vessel") != "vessel" and switches.get("obs_frames", 1) != 3:
        out.append("obs_frames_spacing requires obs_frames 3")
    reproject = switches.get("obs_frames_reproject", DEFAULTS["obs_frames_reproject"])
    if reproject != DEFAULTS["obs_frames_reproject"] and int(switches.get("obs_frames", 1)) == 1:
        out.append("obs_frames_reproject=%s only together with obs_frames 3 (it re-projects the older frames)"
                   % reproject)
    if switches.get("dock_danger_by_stage", "off") != "off":
        # B2: the tier is sized by the curriculum start kind (no curriculum = every start full = the plain tier)
        if switches.get("rw_terminal") != "tiers5":
            out.append("dock_danger_by_stage on only together with rw_terminal tiers5 (it sizes the tiers5 dangerous "
                       "tier)")
        if switches.get("dock_curriculum", "off") == "off":
            out.append("dock_danger_by_stage on only together with dock_curriculum on / inside (it reads the episode's "
                       "curriculum start kind)")
    if switches.get("curriculum", "off") != "off":
        # T20261201-17: Phi is shifted to 0 at a curriculum start (spec 3) and the episode is settled in tiers
        if switches.get("rw_terminal") != "tiers5":
            out.append("curriculum on only together with rw_terminal tiers5 (the validation counts tiers5 outcomes)")
        if switches.get("rw_progress_amp") != "vnext":
            out.append("curriculum on only together with rw_progress_amp vnext (Phi = 20 p on the formal route, "
                       "shifted to 0 at the curriculum start)")
    if switches.get("curriculum_promote_on", "success") != "success" and switches.get("curriculum", "off") == "off":
        out.append("curriculum_promote_on=%s only together with curriculum on (it is the curriculum's promotion "
                   "rule)" % switches["curriculum_promote_on"])
    if switches.get("dock_promote_on", "on_time") != "on_time" and switches.get("dock_curriculum", "off") == "off":
        out.append("dock_promote_on=%s only together with dock_curriculum on / inside (it is the curriculum's "
                   "promotion rule)" % switches["dock_promote_on"])
    # T20261201-20 (A11 v13)
    curr_dock = switches.get("dock_curriculum", "off") != "off"
    for name, old in (("dock_promote_count", "journal"), ("dock_promote_by", "training")):
        if switches.get(name, old) != old:
            if not curr_dock:
                out.append("%s=%s only together with dock_curriculum on / inside / inside5 (it is the curriculum's "
                           "promotion rule)" % (name, switches[name]))
            if switches.get("rw_terminal") != "tiers5":
                out.append("%s=%s only together with rw_terminal tiers5 (it counts the referee tiers)"
                           % (name, switches[name]))
    if switches.get("dock_promote_by", "training") == "validation" and switches.get("dock_promote_count",
                                                                                   "journal") != "referee":
        out.append("dock_promote_by=validation only together with dock_promote_count=referee (a validation episode "
                   "is judged by the referee tier; D20261202-02)")
    if switches.get("dock_promote_by", "training") == "validation" and switches.get("dock_promote_on",
                                                                                   "on_time") != "success":
        out.append("dock_promote_by=validation only together with dock_promote_on=success (a validation success is "
                   "the referee's on time or late; D20261202-02 supplement 2)")
    if switches.get("rw_dock_bowl", "off") != "off":
        if switches.get("rw_dock_hold", "off") != "on":
            out.append("rw_dock_bowl on only together with rw_dock_hold on (it weights the hold part of Phi)")
        if switches.get("rw_terminal") != "tiers5":
            out.append("rw_dock_bowl on only together with rw_terminal tiers5 (its bonus is paid at the success "
                       "settlement)")
    if switches.get("dock_top_mix", "mixed") != "mixed" and switches.get("dock_curriculum", "off") in ("off", "formal"):
        out.append("dock_top_mix=%s only together with dock_curriculum on / inside / inside5 (it is the curriculum's "
                   "top-stage start mix)" % switches["dock_top_mix"])
    if switches.get("rw_line", "off") != "off":
        for k, v in (("rw_progress_amp", "old"), ("rw_progress_clawback", "off"), ("rw_offline", "off")):
            if switches.get(k, DEFAULTS.get(k)) != v:
                out.append("rw_line on only together with %s=%s (it replaces the progress and off-line terms)" % (k, v))
    if switches.get("rw_route", "off") != "off":
        for k, v in (("rw_progress_amp", "vnext"), ("rw_progress_clawback", "off"), ("rw_terminal", "tiers5")):
            if switches.get(k, DEFAULTS.get(k)) != v:
                out.append("rw_route on only together with %s=%s" % (k, v))
    if switches.get("route_starts", "off") != "off":
        if switches.get("rw_route", DEFAULTS.get("rw_route")) not in ("on", "max", "pot_once"):
            out.append("route_starts on only together with rw_route=on / max / pot_once")
        if switches.get("curriculum", DEFAULTS.get("curriculum")) != "off":
            out.append("route_starts on only together with curriculum=off")
    if switches.get("rw_mw", "off") != "off":
        # moving water reward (ledger 489c9177): the whole approved combination, nothing less
        need = {"rw_terminal": "tiers5", "rw_route": "pot_once", "route_starts": "on", "kext_table": "bing",
                "rw_circle": "on", "rw_progress_amp": "vnext", "rw_progress_clawback": "off", "rw_time_cost": "vnext",
                "rw_obstacle": "vnext", "rw_astern": "vnext", "rw_astern_event": "vnext",
                "rw_astern_success_cap": "on", "curriculum": "off"}
        for k, v in need.items():
            have = switches.get(k, DEFAULTS.get(k))
            if k == "kext_table" and have in KEXT_TABLES_ALL:          # bing, or wamv (WAM-V, 12-21)
                continue
            if have != v:
                out.append("rw_mw=%s only together with %s=%s (moving water ledger 489c9177)"
                           % (switches["rw_mw"], k, v))
    if switches.get("rw_route", "off") == "pot_once" and switches.get("rw_mw", "off") == "off":
        out.append("rw_route=pot_once only together with rw_mw bing1 (its progress price and gate rule were approved "
                   "with the moving water reward only)")
    if switches.get("rw_dock_r1", "off") != "off":
        need = {"rw_progress_amp": "vnext", "rw_progress_clawback": "off", "rw_dock_hold": "off",
                "rw_dock_bowl": "off", "rw_terminal": "tiers5", "rw_astern_event": "vnext", "rw_dock_entry": "off",
                "dock_danger_by_stage": "off"}
        for k, v in need.items():
            if switches.get(k, DEFAULTS.get(k)) != v:
                out.append("rw_dock_r1 on only together with %s=%s (D20261203-03 switch table / tasks/docking/"
                           "a11_dock_r1.py)" % (k, v))
    return out


def dock_motion_extra_dim(switches):
    """The observation numbers obs_dock_motion adds (3 when on, else 0)."""
    return DOCK_MOTION_DIM if switches.get("obs_dock_motion", "off") == "on" else 0


def line_extra_dim(switches):
    """The observation numbers obs_line adds (3 when on, else 0)."""
    return LINE_OBS_DIM if switches.get("obs_line", "off") == "on" else 0


def check_dock_danger_values(value):
    """The three dangerous-tier sizes (inside / easy, half, full) as a tuple of positive finite floats; accepts a
    sequence of 3 numbers or the CLI text 'A,B,C'."""
    given = value
    items = [v.strip() for v in value.split(",")] if isinstance(value, str) else value
    try:
        items = list(items)
        if any(isinstance(v, bool) for v in items):
            raise ValueError
        out = tuple(float(v) for v in items)
    except (TypeError, ValueError):
        raise A11Error("%s must be three positive numbers 'A,B,C' (got %r)" % (DOCK_DANGER_FIELD, given)) from None
    if len(out) != 3 or not all(math.isfinite(v) and v > 0.0 for v in out):
        raise A11Error("%s must be three positive numbers 'A,B,C' (got %r)" % (DOCK_DANGER_FIELD, given))
    return out


def read_dock_danger_values(cfg):
    """The env cfg's dock_danger_values (absent = the default 20, 40, 60)."""
    return check_dock_danger_values(getattr(cfg, DOCK_DANGER_FIELD, DOCK_DANGER_DEFAULT))


def dock_danger_problems(switches, dangerous, values=DOCK_DANGER_DEFAULT):
    """B2: with dock_danger_by_stage on, the full-start value of the three must be the run's dangerous size (the
    trainer's code-9 replacement -rw_terminal_dangerous stays the full-start tier)."""
    if switches.get("dock_danger_by_stage", "off") != "off":
        values = check_dock_danger_values(values)
        if float(dangerous) != values[2]:
            return ["dock_danger_by_stage on: the full-start value %g of %s must equal %s %g (the code-9 replacement)"
                    % (values[2], DOCK_DANGER_FIELD, DANGEROUS_FIELD, float(dangerous))]
    return []


def hold_ticks(decision_hz):
    hz = check_switch("decision_hz", decision_hz)
    if CONTROL_HZ % hz:
        raise A11Error("decision_hz %d does not divide the %d Hz control rate" % (hz, CONTROL_HZ))
    return CONTROL_HZ // hz


# ------------------------------------------------------------------ referee times (A02 module reused)
def k_extreme_max(task, table):
    """Spec 6: the largest extreme multiple the task can get = max over every k_extreme column value (5.3 now);
    fortress: its own temporary calm column (5.4) also enters k_extreme(), so it enters here (疑问 1)."""
    values = [float(v) for column in table["k_extreme"].values() for v in column.values()]
    values += [float(v) for v in table.get("k_extreme_named_combinations", {}).values()]
    if referee.task_key(task) == "fortress":
        values.append(float(table["k_extreme_fortress_calm"]))
    return max(values)


def gamma_vnext(task, vessel, max_deadline_s, decision_hz, table):
    """Spec 6: gamma = 0.8 ** (1 / N), N = T_ext_max / dt, T_ext_max = k_max x L_max / U + dwell with
    L_max = the referee route length of the task x vessel's LONGEST frozen deadline (the plan's max_deadline_s,
    the env's episode cap) and the TABLE extreme (not capped at the deadline: 疑问 2). One gamma per task x vessel."""
    hz = check_switch("decision_hz", decision_hz)
    length, source = referee.route_length(task=task, frozen_deadline_s=float(max_deadline_s))
    if length is None or not length > 0.0:
        raise A11Error("no referee route length for %s (%s)" % (task, source))
    k_max = k_extreme_max(task, table)
    u_top = referee.U_TOP_MPS[referee.vessel_key(vessel)]
    dwell = referee.DWELL_S.get(referee.task_key(task), 0.0)
    t_ext_max = k_max * (length / u_top) + dwell
    n_steps = t_ext_max * hz
    gamma = GAMMA_HORIZON_DISCOUNT ** (1.0 / n_steps)
    return {"rule": "gamma = %.1f ** (1 / N), N = T_ext_max x decision_hz; T_ext_max = k_max x L_max / U_top + dwell"
                    % GAMMA_HORIZON_DISCOUNT,
            "task": referee.task_key(task), "vessel": referee.vessel_key(vessel), "decision_hz": hz,
            "max_deadline_s": float(max_deadline_s), "route_length_max_m": length, "route_length_source": source,
            "k_extreme_max": k_max, "top_speed_mps": u_top, "dwell_s": dwell, "extreme_time_max_s": t_ext_max,
            "N": n_steps, "gamma": gamma, "kext_table_sha256": table.get("_sha256")}


# WAM-V conversion (lead 2026-12-21): with vessel_scale on another vessel's gamma is NOT its own table's k_max; it is the
# small boat's real training horizon times the episode step ratio R: N = N_small x R, gamma = 0.8 ** (1 / N). N_small comes
# from the table the SMALL boat's training of this task really used, listed per task (an unlisted task is refused).
GAMMA_REFERENCE_TABLE = {"moving_basin": "bing"}              # plan MWN-BB-43M2: gamma 0.9996586925424357 (N 653.678857)


def gamma_vnext_scaled(task, vessel, max_deadline_s, decision_hz, *, route_length_m, length_scale, step_ratio):
    """The gamma record of a vessel_scale run off the reference vessel. ``route_length_m`` / ``length_scale`` /
    ``step_ratio``: L, s and R of the trainer's vessel_scale block; the reference's max deadline = 2 x (L / s) + dwell."""
    key = referee.task_key(task)
    name = GAMMA_REFERENCE_TABLE.get(key)
    if name is None:
        raise A11Error("vessel_scale gamma: no small-boat training table listed for task %r (known: %s)"
                       % (key, ", ".join(sorted(GAMMA_REFERENCE_TABLE))))
    table = load_train_table(name)
    dwell = referee.DWELL_S.get(key, 0.0)
    deadline_ref = 2.0 * (float(route_length_m) / float(length_scale)) + dwell
    ref = gamma_vnext(task, REFERENCE_VEHICLE, deadline_ref, decision_hz, table)
    n_steps = ref["N"] * float(step_ratio)
    hz = ref["decision_hz"]
    return {"rule": "vessel_scale: gamma = %.1f ** (1 / N), N = N_ref x R; N_ref = the reference vessel's gamma_vnext on "
                    "its training table (%s), max deadline 2 x (L / s) + dwell; R = the vessel_scale step ratio"
                    % (GAMMA_HORIZON_DISCOUNT, name),
            "task": key, "vessel": referee.vessel_key(vessel), "decision_hz": hz,
            "max_deadline_s": float(max_deadline_s), "max_deadline_ref_s": deadline_ref,
            "route_length_max_m": float(route_length_m), "route_length_ref_m": ref["route_length_max_m"],
            "dwell_s": dwell, "N_ref": ref["N"], "R": float(step_ratio), "N": n_steps,
            "gamma_ref": ref["gamma"], "gamma": GAMMA_HORIZON_DISCOUNT ** (1.0 / n_steps),
            "extreme_time_max_s": n_steps / hz, "k_extreme_max": ref["k_extreme_max"],
            "top_speed_mps": referee.U_TOP_MPS[referee.vessel_key(vessel)],
            "reference_table": name, "reference_table_sha256": table.get("_sha256"),
            "kext_table_sha256": table.get("_sha256")}


def components_for(mixture, env_id, episode, resolved=None):
    """[(axis, dose)] of one episode: the training mixture's ONE component at its training dose when a mixture is
    attached, else the resolved stack's levels (all stacked; journal_config levels form)."""
    if mixture is not None:
        name = mixture.component(int(env_id), int(episode))
        if name == "calm":
            return []
        return referee.level_components({name: int(mixture.component_level(int(env_id), int(episode)))})
    levels = dict(getattr(resolved, "levels", ()) or ()) if resolved is not None else {}
    return referee.level_components(levels)


def episode_lines(task, vessel, frozen_deadline_s, components, table, uncapped=False):
    """The referee's lines of one episode (judge() with no success: only the times are read).

    ``uncapped`` (deadline uncap, owner decision 2026-11-26): True when the run's referee is v-next (the env then
    runs past the frozen deadline, journal_env_mixin.journal_runtime_deadline_s): the extreme is the table extreme.
    False (referee v1, the default): the old option-甲 lines (extreme capped at the frozen deadline), unchanged."""
    task = referee.task_key(task)
    length, source = referee.route_length(task=task, frozen_deadline_s=frozen_deadline_s)
    if length is None:
        raise A11Error("no referee route length for %s (%s)" % (task, source))
    k_std = referee.k_standard(task, table)
    k_ext, k_source = referee.k_extreme(components, task=task, table=table)
    verdict = referee.judge(task=task, vessel=vessel, route_length_m=length, k_std=k_std, k_ext=k_ext,
                            frozen_deadline_s=frozen_deadline_s, success=False, time_to_success_s=None,
                            episode_elapsed_s=None, cap_at_frozen_deadline=not uncapped)
    out = {"route_length_m": length, "k_standard": k_std, "k_extreme": k_ext, "k_source": k_source,
           "standard_time_s": verdict["standard_time_s"], "extreme_time_s": verdict["extreme_time_s"],
           "extreme_time_table_s": verdict["extreme_time_table_s"], "extreme_capped": verdict["extreme_capped"],
           "frozen_deadline_s": float(frozen_deadline_s)}
    if uncapped:                      # absent under v1: the v1 lines stay byte-identical
        out["extreme_uncapped"] = True
    return out


def extreme_deadline(extreme_time_s, frozen_deadline_s, control_dt_s, uncapped=False):
    """The env's episode end under tiers5: the first control tick at or after T_ext (the contract twin needs a
    sample exactly at its deadline); under the v1 referee never later than the frozen deadline (already on the tick
    grid); ``uncapped`` (referee v-next, owner decision 2026-11-26): no frozen-deadline cap."""
    ticks = int(math.ceil(float(extreme_time_s) / float(control_dt_s) - 1.0e-9))
    if uncapped:
        return ticks * float(control_dt_s)
    return min(ticks * float(control_dt_s), float(frozen_deadline_s))


def judge_success(task, vessel, lines, success, time_to_success_s):
    """judge() of a finished episode with the stored lines (on_time / late / success_vnext)."""
    return referee.judge(task=task, vessel=vessel, route_length_m=lines["route_length_m"],
                         k_std=lines["k_standard"], k_ext=lines["k_extreme"],
                         frozen_deadline_s=lines["frozen_deadline_s"], success=bool(success),
                         time_to_success_s=time_to_success_s,
                         cap_at_frozen_deadline=not lines.get("extreme_uncapped", False))


def terminal_tier(code, verdict, longest_astern_s, astern_limit_s, extra_turns=0.0, circling=None):
    """Spec 4 order: dangerous first, then success (on time / late, the referee's verdict), then the
    abnormal-manoeuvre timeout (longest continuous astern > N, or circling), else safe failure.
    ``circling`` (stage 2): the episode's circling flag (总待办 1.7 rule, latched by the env); when None the
    stage-1 form ``extra_turns > 1`` decides."""
    if int(code) in DANGER_CODES:
        return "dangerous"
    if verdict is not None and verdict.get("success_vnext"):
        return "on_time" if verdict.get("on_time") else "late"
    circled = bool(circling) if circling is not None else float(extra_turns) > CIRCLING_LIMIT_TURNS
    if float(longest_astern_s) > float(astern_limit_s) + 1.0e-9 or circled:
        return "abnormal_timeout"
    return "safe_failure"


def tier_value(tier, dangerous=DANGEROUS_DEFAULT):
    if tier == "dangerous":
        return -float(dangerous)
    return TIERS5[tier]


def astern_limit_s(vessel):
    return ASTERN_LIMIT_S[referee.vessel_key(vessel)]


def top_speed_mps(vessel):
    return referee.U_TOP_MPS[referee.vessel_key(vessel)]


def clock_features(torch, t_s, standard_s, extreme_s):
    """Spec 8: [(T_std - t) / T_std clipped to [-1, 1], (T_ext - t) / T_ext clipped to [0, 1]] per row."""
    first = torch.clamp((standard_s - t_s) / standard_s, min=-1.0, max=1.0)
    second = torch.clamp((extreme_s - t_s) / extreme_s, min=0.0, max=1.0)
    return torch.stack((first, second), dim=-1)


def hull_length_m(vehicle):
    """L of the circling rule: the bow-to-stern extent of the vessel's collision footprint
    (journal_cfg_v2.vessel_record(vehicle).polygon_com_xy_m), the same L the failure-mode program reads from a trace's
    hull_polygon_body_m (BlueBoat 1.2008 m, WAM-V 5.3772 m)."""
    from . import journal_cfg_v2
    poly = journal_cfg_v2.vessel_record(vehicle).polygon_com_xy_m
    xs = [float(p[0]) for p in poly]
    return max(xs) - min(xs)


def wrap_angle(a):
    return math.atan2(math.sin(a), math.cos(a))


def circling_reference(yaws, distances, hull_length):
    """Scalar reference of the circling rule (= failmode.py metrics() step 4, run 2): samples i = 0..n-1 of one
    episode (yaw rad, goal distance m). Returns (circled, max_same_direction_turns)."""
    best = None
    acc = 0.0
    max_turns = 0.0
    circled = False
    for i in range(1, len(yaws)):
        d = float(distances[i])
        if best is None or d < best - CIRCLE_PROGRESS_L * hull_length:
            best = d if best is None or d < best else best
            acc = 0.0
        dpsi = wrap_angle(float(yaws[i]) - float(yaws[i - 1]))
        acc += dpsi
        max_turns = max(max_turns, abs(acc) / (2.0 * math.pi))
        if abs(acc) > 2.0 * math.pi and dpsi != 0.0 and (dpsi > 0) == (acc > 0):
            circled = True
    return circled, max_turns


def discounted_return(rewards, gamma):
    """sum_k gamma^k r_k (test helper; the trainer's per-PPO-step rewards)."""
    total, factor = 0.0, 1.0
    for value in rewards:
        total += factor * float(value)
        factor *= float(gamma)
    return total


__all__ = ["A11_VERSION", "SWITCHES", "DEFAULTS", "DANGEROUS_FIELD", "DANGEROUS_DEFAULT", "DANGEROUS_BY_TASK", "dangerous_for", "TIERS5", "TIER_NAMES",
           "DANGER_CODES", "ASTERN_SPEED_FRACTION", "ASTERN_LIMIT_S", "GAMMA_HORIZON_DISCOUNT", "CONTROL_HZ",
           "REWARD_SCALE_VNEXT", "CLOCK_DIM", "STAGE1_CARRIER", "STAGE1_TASKS", "A11Error", "check_switch",
           "check_dangerous", "read_switches", "any_active", "env_active", "hold_ticks", "k_extreme_max",
           "gamma_vnext", "gamma_vnext_scaled", "GAMMA_REFERENCE_TABLE", "components_for", "episode_lines", "extreme_deadline", "judge_success", "terminal_tier",
           "tier_value", "astern_limit_s", "top_speed_mps", "clock_features", "CIRCLE_PROGRESS_L", "hull_length_m",
           "MW_TASKS", "MW_DANGEROUS", "KEXT_WAMV_TABLE_FILE", "KEXT_WAMV_TABLE_SHA256", "KEXT_TABLE_VESSELS",
           "KEXT_TABLES_ALL", "REFERENCE_VEHICLE", "kext_problems", "KEXT_BING_TABLE_FILE", "KEXT_BING_TABLE_SHA256", "KEXT_TABLE_SHA256", "load_train_table", "wrap_angle", "circling_reference", "discounted_return", "STAGE12_SWITCHES", "ENV_SWITCHES", "EN_ROUTE",
           "OBS_SWITCHES", "FAMILY_ONLY", "PENDING", "PROGRESS_GAMMA_FIELD", "combination_problems", "CARRIED",
           "CARRIES", "LINES_UNAVAILABLE", "LINE_SWITCHES", "LINE_TRAINER_SWITCHES", "carrier_of_task",
           "family_problems", "DOCK_MOTION_DIM", "DOCK_DANGER_FULL", "dock_motion_extra_dim", "dock_danger_problems",
           "DOCK_DANGER_FIELD", "DOCK_DANGER_DEFAULT", "DOCK_DANGER_NAMES", "check_dock_danger_values",
           "read_dock_danger_values"]
