# CHANGES_06_harbour (harbour_mission; USVB 5070 window, 2026-12-11)

Decision followed: 作者 2026-12-11, `R\ORG_20261201\DECISION_作者_20261211.md` (record sha eaf0ac49), relayed by USVB·总管.
It supersedes `06_harbour.md` HB-P1 ("+5 once after 1 s, < 0.2 m/s"); HB-P2 (outside gate_sum) and HB-P3 (pure step rule)
are kept in the new form. Not committed. Pre-edit copies of every `tasks/harbor_mission/*.py` (+ the pre-edit
`git diff` of that folder) are in `W\newtasks_codex_out\harbour_pre_edit_backup_20261211\`.

The killed GPT run (02:07:28Z) changed nothing in the harbour files: the newest harbour mtime before this run was
`a11_harbour.py` 00:53 (UTC = machine time, GMT), and the pre-edit `git diff` of `tasks/harbor_mission` held only the
00_shared / earlier runs' edits (route_gate_pay -> route_gate_delta rename, two test interval edits, past_v2 test, the
training_pool D0 gate).

## Files changed (line numbers = the working tree after this run)
| File : line | Change |
|---|---|
| `tasks/harbor_mission/a11_harbour_route.py:20-21` | docstring: the stop paragraph |
| `a11_harbour_route.py:31-32` | docstring: route-start speed rule |
| `a11_harbour_route.py:51-58` | `STOP_PRICE = 10.0`, `STOP_HOLD_S = 5.0`, `STOP_TOL_S = 1e-9` (the referee's own hold tolerance), decision comment |
| `a11_harbour_route.py:62-65` | `START_SPEED_SEGMENTS = ("after_exit", "before_mouth")`, `START_SPEED_MAX_MPS = 2.5` |
| `a11_harbour_route.py:213-247` | `start_velocity(rng, layout, segment, x, y)`, `stop_value(record_s)`, `stop_step(record_s, paid, dwell_s) -> (record_s, paid, pay)` (pure; floats or tensors) |
| `tasks/harbor_mission/a11_harbour.py:117-121` | state `stop_record` [n] f64, `stop_sum` [n] f64 (own accumulator), `start_velocity` {row: (vx, vy)} |
| `a11_harbour.py:268-277` | `route_gate_pay` override = family gate pay (booked in gate_sum, unchanged 17) + `route_stop_pay()` (booked in stop_sum only); `route_stop_pay` reads `env._oracle.dwell` |
| `a11_harbour.py:296, 319-322` | route_draw_starts: clear / draw the start velocity (after_exit, before_mouth only; drawn AFTER the clock factor so every earlier draw of the row is unchanged) |
| `a11_harbour.py:353-358` | reset_rows: stop_record = stop_sum = 0; refuse a layout whose berth hold_s != STOP_HOLD_S (the bonus must end on the referee's success tick) |
| `a11_harbour.py:445-447` | outcome keys `stop_bonus` (total paid), `stop_record_s`, `start_velocity_mps` |
| `a11_harbour.py:570-572, 579-580` | summary: stop rule; `start_speed_mps` per segment (was the constant 0.0) |
| `tasks/harbor_mission/harbor_mission_env.py:2106-2112` | journal reset: with route_starts on, a row with a start velocity gets root lin vel x / y = (vx, vy) before the root write (layout frame = world axes: the harbour is never rotated). route_starts off: no line runs. |
| new `acceptance/test_accept_harbour_r2.py`, `acceptance/_harbour_ledger_margin_r2.py` (in D, not in the tree) | the r2 acceptance test and its read-only ledger helper. `test_accept_harbour.py` / `_harbour_ledger_margin.py` untouched. |

`git diff --stat tasks/harbor_mission` after this run: a11_harbour.py 42 (incl. the earlier 1-line rename), a11_harbour_route.py 52, harbor_mission_env.py 7 lines; the test / training_pool lines are earlier runs'. No other file of the tree changed; no other task's file touched; no existing repo test edited. LF endings (the two
CRLF working copies `a11_harbour_route.py`, `harbor_mission_env.py` were written back LF = the index; core.autocrlf=true).

## Decisions
1. **Stop bonus** = `STOP_PRICE x (new record of oracle.dwell) / STOP_HOLD_S`, paid as `stop_value(new record) - paid`;
   so only a new record pays, the pay is never negative (no claw-back), the total never exceeds 10, and `stop_sum` is
   exactly 10.0 from `dwell >= 5 - 1e-9` (the referee's own success test) on. "Settled" = `oracle.dwell` itself: the
   same tensor the stop-progress observation reads (`harbor_mission_env.py` obs: `dwell_dev = self._oracle.dwell` :2224-2226,
   then `/ required_hold_time_s` :2256-2257) and the one the referee's 5 s success test uses (`harbor_journal.py:770-771`). No
   second definition (the old "whole hull in berth and < 0.2 m/s" timer is not implemented).
2. Counting detail (the referee's, not ours): the referee's dwell is `t - hold start`, i.e. **0 on the first settled tick**.
   So "150 settled ticks -> +5" in the brief means 150 ticks of settle TIME = the 151st consecutive settled sample
   (dwell 2.5 s); the success tick is the 301st settled sample (dwell 5.0 s), and the bonus is paid in 300 steps of
   1/30. The r2 test pins exactly this.
3. Kept OUT of gate_sum: gate_sum stays 3 x 4 + 5 = 17 (checked in the scripted episode).
4. **Route-start speed**: segments `after_exit` and `before_mouth` (= after the exit gate / in front of the berth mouth)
   get speed U(0, 2.5) m/s, direction = the unit vector from the start point to the berth-mouth gate midpoint. The bow
   keeps its existing draw (toward the berth point +- 30 deg), so the velocity can be up to ~30 deg off the bow (a sway
   component); I did not change the heading rule (not asked). `before_field`, `mid_field`, formal starts and intruder
   (formal) episodes: speed 0 as before. Clock pre-advance unchanged. The speed draw comes last in the row's RNG
   stream, so positions / headings / clock factors / segment choices are identical to before.
5. **Berth-entry score by entry speed**: NOT implemented (deferred option, per decision item 3).
6. Unchanged and verified: crash 85 (60 refused), smoothed arrival with T_direct + 5 s hold (00_shared), training mix
   5 suites calm 4 / D1 5 / D2 5 per 14-episode block (R7), no dynamic / appearing, obs 51.

## Checks asked by the design window
a) Referee settle rule (`harbor_journal.py:615-625, 764-771`; berth params `journal_cfg_v2.py:537-541`): settled on a
   tick = berth entered through the mouth (directional entry: crossing inward, bow in, fits the width) AND whole hull
   inside the slip AND COM within 2.5 m of the berth point AND heading error <= 15 deg (0.2618 rad) AND ground speed
   (hypot of COM linear velocity) **<= 0.3 m/s (inclusive)** AND clean (no contact) AND a valid state. Counter: the hold
   starts at the first settled tick (dwell 0), dwell = t - start, any unsettled tick resets to 0; success when
   dwell >= 5 s - 1e-9 (+ transit before entry). At 60 Hz: the 301st consecutive settled tick.
b) BlueBoat stopping distance from 2.5 m/s (registry model `journal_cfg_v2.stop_distance_m`, a = reverse thrust 40.14 N /
   17.26 kg = 2.325 m/s^2, motor tau 0, drag ignored = conservative): **1.34 m** (from cruise 1.0 m/s: 0.215 m). Slip:
   mouth at -7.0 m, back face at +0.857 m (berth frame), so 7.86 m from the mouth line to the back face; a hull wholly in
   the slip still has 6.66 m of COM travel before the bow touches the back face. The settle box itself (COM within
   2.5 m of the berth point, bow <= back face) is 2.75 m long. A start at 2.5 m/s just before the mouth can stop inside
   the berth with a wide margin (registry model; physical braking "UNVERIFIED (D6 braking test)" per the registry).
c) Same berth as docking: yes. Both tasks take one parameter block (`journal_cfg_v2.py:536-541`); measured for
   blueboat_v2 tier 2: docking and harbour both opening -7.0 m, back 0.857 m, half width 1.465 m (free width 2.93 m),
   wall radius 0.35 m, tolerances 2.5 m / 15 deg / 0.3 m/s, hold 5 s. Only the placement differs (harbour berth point
   at (72, 0)).

## Ledger (hard constraint 1 and the crash order), `_harbour_ledger_margin_r2.py` on `ledger14b_raw.json` (read-only)
Model: crash cases + (-85 - -60) at their tick; every arrival + 10 paid 0.2 per tick over its last 50 ticks (the 5 s
hold at the ledger's 0.1 s step); "last-tick crash with every positive" and the assumed "settled in the berth, then
timeout" get the full + 10 as an upper bound, paid on the earliest possible ticks. Real ledger positives at the formal
start are 45.0 raw (not 47: the ledger's own time costs), so the best crash is 45 + 10 - 85 = **-30.0 raw**.

| start | arrival - failure, raw / disc | best crash raw / disc | lowest non-crash failure raw / disc (原地绕圈 = abnormal tier -25) | crash margin raw / disc |
|---|---|---|---|---|
| 正式起点 | 25.00 / 21.97 | -30.00 / -24.94 | -28.00 / -26.16 | 2.00 / **-1.20** |
| 门前(门1前) | 25.00 / 22.04 | -31.12 / -26.11 | -27.97 / -26.16 | 3.16 / **-0.03** |
| 障碍区前 | 25.00 / 22.41 | -45.40 / -40.69 | -27.78 / -26.14 | 17.63 / 14.56 |
| 障碍区中间 | 25.00 / 22.78 | -52.08 / -47.77 | -27.57 / -26.13 | 24.51 / 21.65 |
| 泊位前(泊口外) | 25.00 / 23.49 | -67.42 / -63.85 | -27.23 / -26.10 | 40.20 / 37.76 |

(before this change, i.e. no stop bonus and crash -60: arrival - failure 25.90 raw, 23.23-24.73 disc.)

**STOP POINT (not worked around): with stop 10 and crash -85 the crash order fails in the discounted measure.**
"Every failure below every arrival" holds everywhere (min 25.00 raw, 21.97 disc). "Every crash below every non-crash
failure" holds raw everywhere and against the safe failures (不动 -17.0 raw / -15.9 disc), but NOT against the abnormal
tier's "circling in place" (原地绕圈, -28.0 raw / -26.16 disc): the last-tick crash after every positive + the stop bonus
is -24.94 disc at formal starts (margin -1.20) and -26.11 at gate-1 starts (margin -0.03). Cause: the crash comes on the
last tick (tick 683, weight gamma^682 = 0.932), so -85 counts only -79.2, while the + 10 is paid early (weight ~0.97).
With the old + 5 the same case was about -29.8 disc (margin ~ +3.6). The brief's estimate (best crash -28 vs safe -15)
did not include the abnormal tier. A real failure earns < 10 (the record hits 5 s only on the success tick), which
does not change this. Options for the lead (not implemented): crash 87 (formal margin ~ +0.66 disc, gate-1 ~ +1.83),
crash 90 (~ +3.46); or a stop total of about 8.7 or less at crash -85; or exempt the abnormal tier from this order.
test_accept_harbour_r2 test_L2_margins stays FAILING on purpose until this is decided.

## Tests run (raw output in CHANGES_06_harbour_test_output.txt)
All on big4090 CPU, `python -B`, cwd = the worktree, USVB_TREE = the worktree, Idle priority, affinity 0xFFFF0000
(logical processors 16-31), OMP_NUM_THREADS=1. No GPU.

| Test | Result |
|---|---|
| acceptance `test_accept_harbour_r2.py` (new) | 11 / 12 pass; **test_L2_margins FAILS** (crash order, disc -1.20; see the stop point) |
| acceptance `test_accept_old_exam_fingerprints.py` | OK (1 test) |
| acceptance `test_accept_harbour.py` (old, unchanged) | 3 pass (crash 85, ledger with the old +5, rollout); 7 errors = the superseded +5 stop rule (stop_step signature / STOP_PRICE / stop_paid); 1 fail = `lvl[1] == lvl[2]` over 240 episodes (5489 vs 5483: 240 = 17 x 14 + 2, a partial R7 block; already failing before this run). r2 replaces both. |
| `tasks/harbor_mission/test_a11_harbour_route.py` | OK (9; incl. route starts, mid-route starts sailed to success) |
| `tasks/harbor_mission/test_a11_harbour_progress.py` | OK (7) |
| `tasks/harbor_mission/test_a11_harbour.py` | OK (5) |
| `tasks/harbor_mission/test_a11_harbour_astern_refund.py` | OK (1) |
| `tasks/harbor_mission/test_a11_eval_harbour.py` | OK (5) |
| `tasks/harbor_mission/test_spawn_phase.py` | OK |
| `tasks/hazard_nav/test_a11_astern_event.py`, `test_a11_astern_refund.py` | OK (8, 4) |
| `tasks/_shared/test_obs_superset.py`, `test_hazard_env_wiring.py`, `test_scenario_wiring_hazard.py` | exit 0 |
| `tasks/harbor_mission/test_journal_harbour_env.py` | 5 fail + 1 error (dynamic-dose tests) — **identical on the pre-edit code** |
| `tasks/harbor_mission/test_g19b_training_pool.py` | 1 fail (dynamic component) — **identical on the pre-edit code** |
| `tasks/_shared/test_episode_latch_families.py` | 5 hazard_nav fails — **identical on the pre-edit code** |

Pre-edit comparison: a copy of the tree's tasks/ scripts/ assets_v2/ with the three harbour files restored from the
backup (`W\newtasks_codex_out\harbour_baseline_tree`, 171 MB, scratch; can be removed) gave the same failures (the
"BASELINE" section of the test output). Those failures belong to the dynamic-exclusion work of earlier runs, not to this
one. No existing repo test was edited.

Result of the scripted episode (r2 test_K2_scripted_docking): stop_bonus [10.0, 10.0], gate_sum [17.0, 17.0], 300 paying
ticks each, tier on_time; at every tick stop_sum = 10 x the running max of the stop-progress observation (+-1e-4).
Route-start speeds seen (48 rows): moving [1.934, 2.024, 1.777, 2.037, 0.142, 0.49, 1.127, 2.499, 0.765, 0.552, 1.593],
37 at rest; direction toward the mouth midpoint (cos > 1 - 1e-6).

Files in the run output folder: `W\newtasks_codex_out\harbour_runs\` (final1_*, final2_*, base_pre_*).
