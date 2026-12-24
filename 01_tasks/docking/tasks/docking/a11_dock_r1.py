"""42r1 docking reward (D20261203-03 sections 1 and 3; T20261203-02; T20261203-06 round 2 = 'P3'), switch rw_dock_r1.

Built and driven by tasks/docking/a11_docking.A11Docking when rw_dock_r1 is on; nothing here runs when it is off
(default off = the behaviour before, bit for bit). Units: metres, seconds, radians; one call per CONTROL tick (60 Hz).

F = 'how close to done', 0..50, is the potential that REPLACES Phi = 20 p (a11_family.stage3_delta pays
gamma_tick x F(next) - F(prev) every tick; rw_progress_clawback must be off: F is NOT cleared at the episode end):
  A approach  20 x clip(1 - r / L_full, 0, 1); r = route metres still to go to the mouth line (the existing route
              measure start -> alignment point -> centre, its lateral band latch included: a boat beside the outer
              wall is held at the alignment point's credit); L_full = the FULL-start route's metres to the mouth (one
              price per metre at every curriculum stage; a near start begins with its A already counted)
  B mouth     5 x long(x) x lat; long = 0 -> 1 linearly over b_ramp_m centred on the mouth line (berth x of the
              COM); lat = 0 outside the walls (|y| > half width), else 1 ('center' off) or, 'center' p3, the lateral
              weight l(e) of the FIRST valid inward crossing (COM through the aperture), e = |y| / u, u = half width
              - half beam: l = 1 - a e^2 for e <= 1, then linear to 0 at the wall face; before that crossing the
              current l; an inside start latches its start offset. B is NOT topped up at a success in p3.
  C circle    10 x w, w = clip((R + c_ramp_m - d) / c_ramp_m, 0, 1), d = COM distance to the berth centre, R = the
              referee's position tolerance; c_from 'mouth' (42r3n, needs gate r2): C alone uses wc = clip((d_M - d) /
              (d_M - R), 0, 1), d_M = the mouth midpoint's distance to the centre (C from 0 at the legal entry to 10)
  D align     5 x w x clip(1 - theta / 45 deg, 0, 1), theta = |heading - berth heading| (true pose)
  E slow      5 x w x clip((v_hi - v) / (v_hi - v_tol), 0, 1), v = COM planar speed, v_tol = referee speed tolerance
  H hold      h_weight (5; 42r4n 20) x dwell / hold_s (the referee's TRUE dwell timer, 0..5 s); 'h_keep' success:
              taken back at every non-success end
  (42r4n: 'e_yaw' rate multiplies E by a yaw-rate factor; 'circle_excl_s' > 0: only a referee conjunction whose
              dwell reached that many seconds restarts the circling sum)
  (42r5: 'e_mode' brake replaces E by E_brake + E_stop, see DEFAULTS; F max = 45 + e_brake_w + e_stop_w + h_weight)
  (42r6: 'e_depth_pow' > 0 weights E_brake by C's mouth ramp wc ** e_depth_pow; 'e_stop_full' zero = E_stop full only at v = 0)
Outside F (paid as a plain reward on its tick):
  V speed     the approach split in three equal parts of L_full; the first passage of each end point (r <= 2/3 L,
              r <= 1/3 L, a valid inward mouth crossing for the last) pays 5 x min(1, t_ref / t_seg), t_ref = L_full
              / 3 / v_ref_k (the PID part speeds); only the parts that start at or after the episode start count. 'v_back' keep (D20261203-03)
              | back: a boat back behind a paid end point has that payment taken back (discount-compensated) and can
              earn it again (time still counted from the part's first start).
  Q heading   'heading' hold (P3): every tick the referee dwell runs, + K x (1 - (theta / head_tol)^2) x dt / hold_s;
              the running sum is taken back, discount-compensated (as the long-astern refund), when the dwell breaks
              and on any non-success ending; over a full unbroken hold it sums to K x (1 - (theta_rms / 15)^2).
Outcome (tiers5 terminal, replaces tier_value for docking):
  success     F topped up: A, C, D, E, H to full (and B too when 'center' off); + success score s_std at or before
              the standard time, falling linearly to s_ext at the extreme time ('s_curve' reach, dock reward v2b:
              s_direct 65 at T_direct + dwell, s_std 60 at T_std, s_ext 50 at T_ext, linear; arrival_reach)
  dangerous   crash: -2 and C + D + E + H of this tick taken away (A, B, V kept; 'crash_take_b' on: B taken too)
  other       0 (F kept)
  (dock reward v2, 史进 12-13: 'a_funnel' on reshapes A's front lateral term; 'e_stop_ctr' b weights E_stop by
   1 - b (d / R)^2, its gap not topped up at a success; see DEFAULTS)
  long astern a success keeps at most rev_cap_success of long-astern event charges (the part after the first 15 is
              paid back, discount-compensated); failures: the existing full refund
"""
from __future__ import annotations

import math

import torch

from .._shared import dock_vessel_scale as DVS

R1_VERSION = "dock-r1-v1"
W_A, W_B, W_C, W_D, W_E, W_H, W_V = 20.0, 5.0, 10.0, 5.0, 5.0, 5.0, 5.0
F_MAX = W_A + W_B + W_C + W_D + W_E + W_H            # 50
D_ZERO_RAD = math.radians(45.0)
V_PARTS = 3
DEFAULTS = {
    "center": "p3",          # off (D20261203-03 as written) | p3 (T20261203-06 round 2)
    "center_a": 0.4,         # l(e) = 1 - a e^2 (edge of the usable band keeps 1 - a)
    "heading": "hold",       # off | hold (P3: paid during the hold, taken back on a break / non-success end)
    "heading_k": 3.0,
    "v_back": "keep",        # keep (D20261203-03) | back (pending: the brain)
    # D20261204-01 (42r2): 'off' = 42r1 bit for bit; 'r2' = the parts inside the mouth need a legal entry:
    #   ok = the referee's entered latch AND the COM in the berth rectangle (opening <= x <= back face, |y| <= hw)
    #   A  = 20 x clip(1 - R / L), R from the CURRENT position only (no segment latch): ok -> 0; x <= mouth -> the
    #        distance along the alignment point -> mouth piece P->M to its nearest point Q plus |boat - Q|; else
    #        (past the mouth line but not ok: beside / behind the walls, or inside without a legal entry) |boat - M|
    #        + |P - M| (backend's adjustment: A there <= the first-leg cap; an illegal crossing drops A by ~3.3)
    #   B  = as before, its part past the mouth line (x > mouth) times ok
    #   C, D, E: w x ok
    # V, H, the heading-hold pay, the success top-up and the crash void are unchanged; V and the circling rule keep
    # reading the old route measure (progress_now's arc / r_now), which this switch does not touch.
    "gate": "off",
    # 史进 12-04 (42r3n, the decision's fallback 'C ramp from the mouth'): 'circle' = 42r2 bit for bit (C's weight w
    # ramps over c_ramp_m outside the success circle); 'mouth' (needs gate r2) = C's own weight ramps from the mouth
    # midpoint M to the circle: wc = clip((d_M - d) / (d_M - R), 0, 1) x ok, d_M = |M - berth centre| (the opening's
    # distance, 7 m here), so C is 0 at the legal entry and climbs to 10 at the circle; span never shorter than
    # c_ramp_m (wc >= the 42r2 w everywhere). D and E keep the 42r2 w. Still a potential (F): no gain from in / out.
    "c_from": "circle",
    # 史进 12-05 (42r4n, 'arrived but cannot stop'; the defaults = 42r3n bit for bit):
    # circle_excl_s: the circling rule's exclusion. 0 = every tick of the referee conjunction restarts the circling
    #   sum (before); > 0 = only conjunction ticks whose referee dwell has reached circle_excl_s seconds do (a boat
    #   spinning in the berth sweeps the heading band for 0.2-0.5 s per turn and no longer restarts the sum)
    "circle_excl_s": 0.0,
    # e_yaw: off = E reads the planar speed only (before); rate = E is also multiplied by the yaw-rate factor
    #   clip((e_rate_hi - |r|) / (e_rate_hi - e_rate_tol), 0, 1), r = the true yaw rate (rad/s)
    "e_yaw": "off",
    "e_rate_tol": 0.05,
    "e_rate_hi": 0.5,
    # h_weight: H's full value (F max = 45 + h_weight); h_keep: end = H stays in F at every end but a crash (before);
    #   success = H is taken back (discount-compensated, like the crash void) at every non-success end
    "h_weight": 5.0,
    "h_keep": "end",
    # 史进 12-05 (42r5, 'no reward for braking on the spot'; 总管 12-05 approved the keep cap 3.5): e_mode zone = E as
    # above (42r4n bit for bit); brake (needs gate r2) = E = E_brake + E_stop, both x ok (legal entry AND in the berth):
    #   E_brake = e_brake_w x clip(1 - max(0, v - v_allow(d)) / e_brake_zero, 0, 1); v_allow = V_ALLOW_KNOTS (about
    #     1.2 x the D01 calm PID curve, capped 3.0 at the door, floored 0.3 near the centre), d = COM distance to the
    #     berth centre / scale; no distance weight, no yaw factor
    #   E_stop = e_stop_w x [d <= R] x clip((e_stop_v - v) / (e_stop_v - v_tol), 0, 1) x the yaw-rate factor
    #     clip((e_rate_hi - |r|) / (e_rate_hi - e_rate_tol), 0, 1) (whatever 'e_yaw' says)
    #   crash (a referee COLLISION, termination code 2; any other dangerous end takes E back whole as before): E_stop is
    #     taken back with C, D, H; E_brake keeps min(E_brake of this tick, of the tick before,
    #     e_keep_w x clip(1 - v_c / e_keep_v, 0, 1)), v_c = max(planar speed of this tick, of the tick before)
    "e_mode": "zone",
    "e_brake_w": 7.0,
    "e_brake_zero": 1.0,
    "e_stop_w": 3.0,
    "e_stop_v": 0.6,
    "e_keep_w": 3.5,
    "e_keep_v": 2.5,
    # 史进 12-05 (42r6, 'the door pit': 42r5n stopped ~1 m past the mouth with E_brake full): e_depth_pow > 0 multiplies
    #   E_brake by wc ** e_depth_pow, wc = C's mouth ramp clip((d_mouth - d) / (d_mouth - R), 0, 1) (needs c_from
    #   mouth): ~0 just past the mouth, full from the circle edge; 0 = no weight (42r5 bit for bit)
    #   e_stop_full: tol = E_stop's 'slow' is full at the referee tolerance v_tol (42r5); zero = full only at v = 0,
    #   clip((e_stop_v - v) / e_stop_v, 0, 1)
    "e_depth_pow": 0.0,
    "e_stop_full": "tol",
    # 史进 12-05 (42r6 third version): e_vallow r6 = V_ALLOW_KNOTS_R6 (falls from the mouth line: coast-only stopping
    #   distance + the PID calm speeds); e_stop_out > 0 (m): E_stop's [d <= R] becomes 1 inside R, linear 1 -> 0 from R
    #   to R + e_stop_out (scaled like d); 0 = the hard gate (42r5)
    "e_vallow": "r5",
    "e_stop_out": 0.0,
    #   e_stop_band > 0 (m; GPT 42r6 values r2 (2)): with e_stop_full zero, E_stop's 'slow' keeps the referee tolerance
    #   v_tol (full at v <= v_tol) outside the circle and in its outer band, the tolerance falling linearly to 0 at
    #   R - e_stop_band (no loss when a boat at rest outside starts inward; no jump at the circle line)
    "e_stop_band": 0.0,
    #   e_stop_radial on (GPT 42r6 values r3 (1), needs e_stop_band > 0): the band's tolerance excuses only the INWARD
    #   radial speed (towards the berth centre); sideways / outward speed counts in full, so v = 0 stays the best
    #   everywhere except moving inward near the circle: v_pen = |v - min(v_in+, tol(d)) u| (the excused part is at
    #   most tol <= v_tol = 0.3 m/s; tol = 0 inside R - band, so there v_pen = |v| and the direction u never matters
    #   near the centre), slow = clip((e_stop_v - v_pen) / e_stop_v, 0, 1)
    "e_stop_radial": "off",
    # reference speed per approach part (m/s): the PID medians of D01 calm small boat, 64 traces (R/IMPL_42r1_20261203/
    # pid_part_times.json: 1.95 / 1.35 / 1.39 s over 12.14 / 3 m); the card's fallback was 2.0 m/s for every part
    "v_ref_mps_1": 2.09,
    "v_ref_mps_2": 2.98,
    "v_ref_mps_3": 2.93,
    "rev_cap_success": 15.0, # owner 12-03 09:0x
    "b_ramp_m": 1.0,
    "gate_soft_m": 0.4,       # B's lateral gate: 1 inside hw - 0.4 m, linear to 0 at the wall line, 0 outside
    "c_ramp_m": 1.0,
    "e_speed_hi": 1.5,
    "crash": -2.0,
    "s_std": 60.0,
    "s_ext": 35.0,
    # 史进 12-06 (42r7, 'on time'; 总管 12-06 reading B, the pot unchanged): outside the mouth only.
    #   v_w: V's pay per approach part (W_V = 5 = 42r6n bit for bit; 42r7 10), reference speeds unchanged
    #   s_late0 < 0 = off (42r6n bit for bit: s_std at or before the standard time, linear to s_ext at the extreme);
    #   s_late0 >= 0: a step at the standard line: an on-time success (the referee's on_time) scores s_std, a late one
    #   s_late0 just past the line, linear to s_ext at the extreme time (needs s_ext <= s_late0 <= s_std)
    #   v_w3 < 0 = part 3 (the part ending at the mouth crossing) pays v_w like the others; >= 0: part 3's own pay
    #   (GPT 42r7 values r1 (1)/(4): part 3 is paid on the crossing tick and kept on a crash)
    "v_w": 5.0,
    "v_w3": -1.0,
    #   v3_gate: com = part 3 ends at the COM crossing through the aperture (42r6n bit for bit); referee = at the
    #   referee's legal entry latch, and not on a tick the row ends dangerous (option, off for 42r7 by 总管 12-06)
    "v3_gate": "com",
    "s_late0": -1.0,
    #   s_late_ramp_s (with s_late0 on; 总管 12-06): 0 = the step (late scores s_late0 just past the line); > 0 = a steep
    #   slope: s_std falling linearly to s_late0 over s_late_ramp_s seconds past the line, then linear to s_ext at the
    #   extreme time (docking late windows are ~7 s, ramps 1.5-2 s)
    "s_late_ramp_s": 0.0,
    #   s_late_top (with s_late_ramp_s > 0; GPT 42r7 values r2 (2): a pure slope lets a fast entry that settles just past
    #   the line outscore the slowest on-time success): the slope starts from s_late_top just past the line instead of
    #   s_std (a small step, then the slope); -1 = s_std (the pure slope); needs s_late0 <= s_late_top <= s_std
    "s_late_top": -1.0,
    # 史进 12-13 (dock reward v2; the brain's docking answer 20261213 items 1-2 + points 3 / 7 of the v2 page). Every
    # default = 43M2SM bit for bit.
    #   a_funnel on (needs gate r2): A's front measure r_front (boat at or before the mouth line) counts the lateral
    #     offset |y| inside a funnel of half width a_funnel_w0 + a_funnel_slope x (metres outside the mouth line) (x s)
    #     one for one, and the part beyond it a_funnel_k for one: y_eff = min(|y|, w) + k max(0, |y| - w); A's full
    #     value (20) and the past-the-mouth measure r_past are unchanged. off = the 1-for-1 lateral term
    "a_funnel": "off",
    "a_funnel_w0": 0.5,
    "a_funnel_slope": 0.2,
    "a_funnel_k": 3.0,
    #   crash_take_b on: a dangerous end also takes back B of this tick (with C, D, E, H; A and V still kept)
    "crash_take_b": "off",
    #   e_stop_ctr = b in [0, 1] (needs e_mode brake): E_stop x (1 - b clip(d / R, 0, 1)^2) (higher nearer the
    #     centre); the part this takes away is NOT topped up at a success. 0 = E_stop as before
    "e_stop_ctr": 0.0,
    # 史进 12-15 via 总管 (dock reward v2b): the success score copies the REACH arrival rule. s_curve line = the score
    #   above (s_std at or before the standard time, linear to s_ext at the extreme; bit for bit); reach = arrival_reach:
    #   s_direct at or before T_direct + dwell (t_d = (T_std - dwell) / k_standard, the reach code's own t_d), s_std at
    #   T_std, s_ext at T_ext (the run's kext_table: bing = the 丙 line), linear between; a success after T_ext is no
    #   success (the referee's verdict; the tiers5 episode ends there). Config: s_curve=reach,s_direct=65,s_std=60,s_ext=50
    "s_curve": "line",
    "s_direct": 65.0,
    # 史进 12-15 via 总管 (dock reward v2b, 'a timeout must cost'): the terminal value of a non-success, non-dangerous
    #   end (tier safe_failure / abnormal_timeout = journal code 3 timeout, or a success event judged past T_ext; every
    #   other end code is dangerous, ppo_vnext_a11.DANGER_CODES). 0 = as before. Config: timeout=-10
    "timeout": 0.0,
    # 总管 12-15 (dock reward v2c, after the 43V2B early stop: the policy crept at 0.23 m/s): a BEHIND-SCHEDULE charge.
    #   Reference progress along the episode's own route = min(route length, pace x t), pace = the FORMAL full-start
    #   route length / T_std (the on-time line's speed, the same for formal and near-door starts); on a billed tick
    #   (not a referee hold-conjunction tick, a11_docking.navigating) with (reference - progress) > lag_allow_m (x s)
    #   the row pays lag_rate x dt; the episode's sum is capped at lag_cap. lag_rate 0 = off (v2b bit for bit).
    #   Config v2c: lag_rate=1.0,lag_allow_m=4,lag_cap=15
    "lag_rate": 0.0,
    "lag_allow_m": 4.0,
    "lag_cap": 15.0,
}
CHOICES = {"center": ("off", "p3"), "heading": ("off", "hold"), "v_back": ("keep", "back"), "gate": ("off", "r2"),
           "c_from": ("circle", "mouth"), "e_yaw": ("off", "rate"), "h_keep": ("end", "success"),
           "e_mode": ("zone", "brake"), "e_stop_full": ("tol", "zero"), "e_vallow": ("r5", "r6"), "e_stop_radial": ("off", "on"),
           "v3_gate": ("com", "referee"), "a_funnel": ("off", "on"), "crash_take_b": ("off", "on"),
           "s_curve": ("line", "reach")}
# 42r5 E_brake allowed speed (d m -> v m/s), linear between knots, flat beyond the ends (RESULT_dock_42r5_prechecks
# 3a: PID calm first reach 3.5 m 2.25, 2.5 m 1.64, 1.0 m 0.41; 1.5-2 m bin 0.97; x 1.2)
COLLISION_CODE = 2          # journal termination code 'collision' (ppo_vnext_a11.DANGER_CODES: 2 of 2, 4, 5, 6, 7, 8, 9)
V_ALLOW_KNOTS = ((0.0, 0.3), (0.6, 0.3), (1.0, 0.5), (1.75, 1.15), (2.5, 2.0), (3.5, 2.7), (4.5, 3.0))
# 42r6 (史进 12-05 third version): from the mouth line (7 m) 3.0; 5.0 m 2.9 (coast-only 2.9 -> 0.3 takes 2.57 m: a
# cruising boat past 5 m cannot slow down by the circle edge without astern); 3.5 m 2.3 and 2.5 m 1.7 (PID calm 2.25 /
# 1.64); inside 2.5 m as 42r5 (coast-only from 1.7 stays under them). IMPL_42r6_20261205/accounts_42r6_说明.md
V_ALLOW_KNOTS_R6 = ((0.0, 0.3), (0.6, 0.3), (1.0, 0.5), (1.75, 1.15), (2.5, 1.7), (3.5, 2.3), (5.0, 2.9), (7.0, 3.0))
ALIGN_OUT_REF_M = 2.0       # the alignment point P, x s outside the mouth line (= a11_docking.ALIGN_OUTSIDE_REF_M)
FIELD = "dock_r1_params"


class R1Error(ValueError):
    pass


def check_params(value):
    """dict / 'k=v,k=v' / None -> a full, checked parameter dict (DEFAULTS filled in)."""
    out = dict(DEFAULTS)
    if value is None:
        return out
    if isinstance(value, str):
        given = {}
        for part in [p for p in value.split(",") if p.strip()]:
            if "=" not in part:
                raise R1Error("%s: expected k=v, got %r" % (FIELD, part))
            k, v = (s.strip() for s in part.split("=", 1))
            given[k] = v
    elif isinstance(value, dict):
        given = dict(value)
    else:
        raise R1Error("%s must be a dict or 'k=v,...' (got %r)" % (FIELD, value))
    for k, v in given.items():
        if k not in DEFAULTS:
            raise R1Error("%s: unknown key %r (known: %s)" % (FIELD, k, ", ".join(sorted(DEFAULTS))))
        if k in CHOICES:
            if v not in CHOICES[k]:
                raise R1Error("%s %s must be one of %s (got %r)" % (FIELD, k, CHOICES[k], v))
            out[k] = v
        else:
            try:
                x = float(v)
            except (TypeError, ValueError):
                raise R1Error("%s %s must be a number (got %r)" % (FIELD, k, v)) from None
            if not math.isfinite(x):
                raise R1Error("%s %s must be finite" % (FIELD, k))
            out[k] = x
    if not 0.0 <= out["center_a"] <= 1.0:
        raise R1Error("center_a must be in [0, 1]")
    for k in ("heading_k", "rev_cap_success"):
        if out[k] < 0.0:
            raise R1Error("%s must be >= 0" % k)
    for k in ("v_ref_mps_1", "v_ref_mps_2", "v_ref_mps_3", "b_ramp_m", "c_ramp_m", "gate_soft_m"):
        if out[k] <= 0.0:
            raise R1Error("%s must be > 0" % k)
    if out["circle_excl_s"] < 0.0:
        raise R1Error("circle_excl_s must be >= 0")
    if out["h_weight"] <= 0.0:
        raise R1Error("h_weight must be > 0")
    if not 0.0 <= out["e_rate_tol"] < out["e_rate_hi"]:
        raise R1Error("need 0 <= e_rate_tol < e_rate_hi")
    for k in ("e_brake_w", "e_stop_w", "e_keep_w"):
        if out[k] < 0.0:
            raise R1Error("%s must be >= 0" % k)
    for k in ("e_brake_zero", "e_stop_v", "e_keep_v"):
        if out[k] <= 0.0:
            raise R1Error("%s must be > 0" % k)
    if out["e_keep_w"] > out["e_brake_w"]:
        raise R1Error("e_keep_w must be <= e_brake_w")
    if out["e_depth_pow"] < 0.0:
        raise R1Error("e_depth_pow must be >= 0")
    if out["e_depth_pow"] > 0.0 and (out["e_mode"] != "brake" or out["c_from"] != "mouth"):
        raise R1Error("e_depth_pow > 0 needs e_mode=brake and c_from=mouth (it reuses C's mouth ramp)")
    if out["e_stop_radial"] == "on" and out["e_stop_band"] <= 0.0:
        raise R1Error("e_stop_radial on needs e_stop_band > 0")
    if out["e_stop_band"] < 0.0:
        raise R1Error("e_stop_band must be >= 0")
    if out["e_stop_band"] > 1.0:      # GPT 42r6 impl r1 (4): the band must stay near the circle edge (the success radius
        raise R1Error("e_stop_band must be <= 1.0 (m, before scaling)")   # is 2.5 m before scaling): full speed near the centre
    if out["e_stop_band"] > 0.0 and (out["e_mode"] != "brake" or out["e_stop_full"] != "zero"):
        raise R1Error("e_stop_band needs e_mode=brake and e_stop_full=zero")
    if out["e_stop_out"] < 0.0:
        raise R1Error("e_stop_out must be >= 0")
    if (out["e_vallow"] != "r5" or out["e_stop_out"] > 0.0) and out["e_mode"] != "brake":
        raise R1Error("e_vallow / e_stop_out need e_mode=brake")
    if out["e_stop_full"] != "tol" and out["e_mode"] != "brake":
        raise R1Error("e_stop_full needs e_mode=brake")
    if out["e_mode"] == "brake" and out["gate"] != "r2":
        raise R1Error("e_mode=brake needs gate=r2 (E only after a legal entry, inside the berth)")
    if out["c_from"] == "mouth" and out["gate"] != "r2":
        raise R1Error("c_from=mouth needs gate=r2 (C past the mouth only after a legal entry)")
    if out["s_ext"] > out["s_std"]:
        raise R1Error("s_ext must be <= s_std")
    if out["v_w"] < 0.0:
        raise R1Error("v_w must be >= 0")
    if out["v_w3"] < 0.0 and out["v_w3"] != -1.0:
        raise R1Error("v_w3 must be -1 (= v_w) or >= 0")
    if out["s_late0"] >= 0.0 and not out["s_ext"] <= out["s_late0"] <= out["s_std"]:
        raise R1Error("s_late0 (on) must satisfy s_ext <= s_late0 <= s_std")
    if out["s_late_ramp_s"] < 0.0:
        raise R1Error("s_late_ramp_s must be >= 0")
    if out["s_late_ramp_s"] > 0.0 and out["s_late0"] < 0.0:
        raise R1Error("s_late_ramp_s > 0 needs s_late0 >= 0")
    if out["s_late_top"] != -1.0:
        if out["s_late_ramp_s"] <= 0.0:
            raise R1Error("s_late_top needs s_late_ramp_s > 0")
        if not out["s_late0"] <= out["s_late_top"] <= out["s_std"]:
            raise R1Error("s_late_top must satisfy s_late0 <= s_late_top <= s_std")
    # dock reward v2 (史进 12-13)
    if out["a_funnel"] == "on" and out["gate"] != "r2":
        raise R1Error("a_funnel on needs gate=r2 (it reshapes the r2 front measure)")
    if out["a_funnel_w0"] <= 0.0 or out["a_funnel_slope"] < 0.0:
        raise R1Error("need a_funnel_w0 > 0 and a_funnel_slope >= 0")
    if out["a_funnel_k"] < 1.0:
        raise R1Error("a_funnel_k must be >= 1 (outside the funnel never cheaper than inside)")
    if not 0.0 <= out["e_stop_ctr"] <= 1.0:
        raise R1Error("e_stop_ctr must be in [0, 1]")
    if out["e_stop_ctr"] > 0.0 and out["e_mode"] != "brake":
        raise R1Error("e_stop_ctr > 0 needs e_mode=brake (it weights E_stop)")
    # dock reward v2b (史进 12-15)
    if out["s_curve"] == "reach":
        if out["s_late0"] >= 0.0 or out["s_late_ramp_s"] > 0.0 or out["s_late_top"] != -1.0:
            raise R1Error("s_curve reach replaces the late step / ramp: s_late0, s_late_ramp_s, s_late_top must be off")
        if not out["s_direct"] >= out["s_std"]:
            raise R1Error("s_curve reach needs s_direct >= s_std")
    elif out["s_direct"] != DEFAULTS["s_direct"]:
        raise R1Error("s_direct is read only with s_curve reach")
    if not out["crash"] <= out["timeout"] <= 0.0:
        raise R1Error("timeout must be in [crash, 0] (a timeout never pays, never costs more than a crash)")
    # dock reward v2c (总管 12-15)
    if out["lag_rate"] < 0.0 or out["lag_allow_m"] < 0.0 or out["lag_cap"] < 0.0:
        raise R1Error("lag_rate, lag_allow_m and lag_cap must be >= 0")
    return out


def lag_step(progress_m, route_m, full_m, standard_s, t_s, navigating, paid, rate, allow_m, cap, dt):
    """dock reward v2c behind-schedule charge of ONE control tick (tensors, float64; pure, tests use it).
    reference = min(route_m, (full_m / standard_s) t_s); behind = reference - progress_m; a billed tick (navigating)
    with behind > allow_m pays rate dt, never past cap per episode (paid = this episode's sum before the tick).
    Returns the charge (>= 0)."""
    f64 = dict(dtype=torch.float64)
    route = torch.as_tensor(route_m, **f64)
    pace = torch.as_tensor(full_m, **f64) / torch.as_tensor(standard_s, **f64).clamp_min(1.0e-9)
    ref = torch.minimum(route, pace * torch.as_tensor(t_s, **f64))
    behind = ref - torch.as_tensor(progress_m, **f64)
    due = (behind > allow_m) & torch.as_tensor(navigating, dtype=torch.bool)
    room = (cap - torch.as_tensor(paid, **f64)).clamp_min(0.0)
    return torch.where(due, torch.clamp(torch.full_like(behind, rate * dt), max=room), torch.zeros_like(behind))


def funnel_lateral(y_abs, out_m, w0, slope, k):
    """a_funnel: the effective lateral metres y_eff = min(|y|, w) + k max(0, |y| - w), w = w0 + slope x out_m
    (all already scaled; out_m = metres outside the mouth line, >= 0)."""
    y = torch.as_tensor(y_abs, dtype=torch.float64)
    w = w0 + slope * torch.as_tensor(out_m, dtype=torch.float64).clamp_min(0.0)
    return torch.minimum(y, w) + k * (y - w).clamp_min(0.0)


def centre_weight(d, radius, b):
    """e_stop_ctr: 1 - b clip(d / R, 0, 1)^2 (tensors)."""
    q = (torch.as_tensor(d, dtype=torch.float64) / radius).clamp(0.0, 1.0)
    return 1.0 - b * q * q


# ------------------------------------------------------------------ pure formulas (tests use these)
def lateral_weight(y_abs, half_width, half_beam, a):
    """l(|y|): 1 - a e^2 up to e = |y| / u = 1 (u = half width - half beam), then linear to 0 at the wall face."""
    y = torch.as_tensor(y_abs, dtype=torch.float64)
    hw = torch.as_tensor(half_width, dtype=torch.float64, device=y.device)
    u = (hw - half_beam).clamp_min(1.0e-6)
    e = y / u
    inner = 1.0 - a * e * e
    outer = (1.0 - a) * ((hw - y) / (hw - u).clamp_min(1.0e-6)).clamp(0.0, 1.0)
    return torch.where(e <= 1.0, inner, torch.where(y < hw, outer, torch.zeros_like(y)))


def success_score(t, standard, extreme, s_std=60.0, s_ext=35.0, s_late0=-1.0, on_time=None, ramp_s=0.0, late_top=-1.0):
    """s_std at or before the standard time, linear to s_ext at the extreme time (scalar).
    42r7: s_late0 >= 0 puts a step at the standard line: on time -> s_std; late -> s_late0 just past the line, linear to
    s_ext at the extreme time. on_time = the referee's verdict (journal_referee_vnext: t <= standard + 1e-9) when given,
    else that same test; with s_late0 < 0 the old formula runs unchanged (on_time ignored)."""
    if s_late0 is None or float(s_late0) < 0.0:
        if t <= standard:
            return float(s_std)
        span = max(1.0e-9, float(extreme) - float(standard))
        return float(s_std) - (float(s_std) - float(s_ext)) * min(1.0, (float(t) - float(standard)) / span)
    if on_time is None:
        on_time = float(t) <= float(standard) + 1.0e-9
    if on_time:
        return float(s_std)
    late = max(0.0, float(t) - float(standard))
    span = max(1.0e-9, float(extreme) - float(standard))
    w = float(ramp_s or 0.0)
    if w > 0.0:
        # steep slope: s_std -> s_late0 over w s past the line, then s_late0 -> s_ext over the rest to the extreme time.
        # A late window shorter than w (extreme - standard <= w) only runs the first segment: the score stays above
        # s_late0 (no success is scored past the extreme time anyway)
        top = float(s_std) if (late_top is None or float(late_top) < 0.0) else float(late_top)
        if late <= w:
            return top - (top - float(s_late0)) * late / w
        rest = max(1.0e-9, span - w)
        frac = min(1.0, (late - w) / rest)
        return float(s_late0) - (float(s_late0) - float(s_ext)) * frac
    frac = min(1.0, late / span)
    return float(s_late0) - (float(s_late0) - float(s_ext)) * frac


DOCK_DWELL_S = 5.0          # = journal_referee_vnext.DWELL_S["docking"] (checked by test_dock_v2b_bing_20261215)


def arrival_reach(t, direct, standard, extreme, s_direct=65.0, s_std=60.0, s_ext=50.0):
    """dock reward v2b (史进 12-15: the docking success score copies the REACH rule): s_direct at or before ``direct``
    (= T_direct + dwell), s_std at ``standard``, s_ext at ``extreme``, linear between (scalar). The same piecewise
    line as the reach code's arrival_new within its limit line (tasks/hazard_nav/a11_route.py of the scatter / reach
    tree sc_tree, sha256 f468c7d4..., lines 95 ARRIVE_NEW = (65, 60, 50) and 141-145 np.interp over (T_direct,
    T_std, v2 line)); after ``extreme`` there is no success score (the referee fails it; reach's past_v2 tail is not
    copied: docking ends the training episode at T_ext). Written out (no numpy): np.interp holds the end values."""
    t, d, s, e = float(t), float(direct), float(standard), float(extreme)
    if not d <= s <= e:
        raise R1Error("arrival_reach needs direct <= standard <= extreme (got %r, %r, %r)" % (d, s, e))
    if t <= d:
        return float(s_direct)
    if t <= s:
        return float(s_direct) + (float(s_std) - float(s_direct)) * (t - d) / max(1.0e-12, s - d)
    if t <= e:
        return float(s_std) + (float(s_ext) - float(s_std)) * (t - s) / max(1.0e-12, e - s)
    return float(s_ext)


def direct_time_s(lines, dwell=DOCK_DWELL_S):
    """T_direct + dwell of one episode from its referee lines: t_d = (T_std - dwell) / k_standard (the reach code's
    v2_line_s, a11_route.py f468c7d4 line 128), + dwell."""
    return float(dwell) + (float(lines["standard_time_s"]) - float(dwell)) / float(lines["k_standard"])


def v_allow(d, knots=V_ALLOW_KNOTS):
    """42r5: the allowed speed at COM distance d (m) to the berth centre, knots piecewise linear (tensor), flat beyond
    the ends (42r6: knots V_ALLOW_KNOTS_R6)."""
    d = torch.as_tensor(d, dtype=torch.float64)
    out = torch.full_like(d, knots[-1][1])
    for (d0, v0), (d1, v1) in reversed(list(zip(knots, knots[1:]))):
        seg = v0 + (v1 - v0) * ((d - d0) / (d1 - d0)).clamp(0.0, 1.0)
        out = torch.where(d <= d1, seg, out)
    return out


def heading_shape(theta, tol):
    x = (torch.as_tensor(theta, dtype=torch.float64).abs() / tol).clamp(max=1.0)
    return 1.0 - x * x


class DockR1:
    """Per-row state of the 42r1 reward. ``host`` = the A11Docking engine (geometry, env, gamma_tick)."""

    def __init__(self, host, params, vscale=None, run_ratio=1.0):
        """``vscale`` (WAM-V conversion 12-21; None = every number as given): the vessel's vessel_scale.Scale. ``params``
        stay the small boat's (self.given); self.p holds the converted ones, self.scale_record both."""
        self.h = host
        self.given = check_params(params)
        self.p, self.vscale, self.scale_record = self.given, vscale, None
        self.knots = V_ALLOW_KNOTS_R6 if self.p["e_vallow"] == "r6" else V_ALLOW_KNOTS
        if vscale is not None:
            try:
                new, self.scale_record = DVS.convert(self.given, vscale, run_ratio)
            except DVS.DockScaleError as exc:
                raise R1Error(str(exc)) from None
            self.p = check_params(new)
            self.scale_record["v_allow_mps"] = {"small": [list(k) for k in self.knots],
                                                "value": [list(k) for k in DVS.allow_knots(self.knots, vscale)],
                                                "rule": "speed x U_top ratio, floor 0.3 kept; distance read at d / s"}
            self.knots = DVS.allow_knots(self.knots, vscale)
        n, dev = host.n, host.device
        f64 = dict(dtype=torch.float64, device=dev)
        b = dict(dtype=torch.bool, device=dev)
        self.n = n
        self.fresh = torch.ones(n, **b)
        self.full_total = torch.ones(n, **f64)
        self.parts = {k: torch.zeros(n, **f64) for k in "ABCDEH"}
        self.F = torch.zeros(n, **f64)
        self.lat_frozen = torch.full((n,), math.nan, **f64)
        self.prev_lx = torch.zeros(n, **f64)
        self.prev_ly = torch.zeros(n, **f64)
        self.r_start = torch.zeros(n, **f64)
        self.v_paid = torch.zeros((n, V_PARTS), **f64)        # amount currently held per part
        self.v_owed = torch.zeros((n, V_PARTS), **f64)        # discount-compensated balance (v_back back)
        self.v_t_start = torch.full((n, V_PARTS), math.nan, **f64)
        self.v_passed_ever = torch.zeros((n, V_PARTS), **b)
        self.v_counts = torch.zeros((n, V_PARTS), **b)
        self.v_pay_count = torch.zeros((n, V_PARTS), **f64)    # payments per part this episode (keep: <= 1, checked)
        self.v_behind = torch.zeros((n, V_PARTS), **b)
        self.v_double_paid_ticks = torch.zeros((), dtype=torch.long, device=dev)   # run total, never reset: must stay 0
        self.v_retreats = torch.zeros(n, **f64)
        self.q_owed = torch.zeros(n, **f64)
        self.q_paid_total = torch.zeros(n, **f64)
        self.q_breaks = torch.zeros(n, **f64)
        self.hold_prev = torch.zeros(n, **b)
        self.hold_prev_q = torch.zeros(n, **b)
        self.dwell_prev = torch.zeros(n, **f64)
        self.hold_first_t = torch.full((n,), math.nan, **f64)
        self.break_kind = [[] for _ in range(n)]
        self.mouth_in = torch.zeros(n, **f64)
        self.mouth_out = torch.zeros(n, **f64)
        self.circle_in = torch.zeros(n, **f64)
        self.circle_out = torch.zeros(n, **f64)
        self.in_circle_prev = torch.zeros(n, **b)
        self.rev_total_prev = torch.zeros(n, **f64)
        self.rev_fired_prev = torch.zeros(n, **b)
        self.rev_tail_owed = torch.zeros(n, **f64)
        self.theta = torch.zeros(n, **f64)
        self.ok_now = torch.zeros(n, **b)            # gate r2: legal entry AND inside the berth (record)
        self.paid = {"V": torch.zeros(n, **f64), "Q": torch.zeros(n, **f64), "topup": torch.zeros(n, **f64),
                     "crash_void": torch.zeros(n, **f64), "rev_cap_refund": torch.zeros(n, **f64)}
        verts = host.vertices
        self.half_beam = float((verts[:, 1].max() - verts[:, 1].min()) / 2.0)
        self.scale = host.scale
        self.w_h = float(self.p["h_weight"])
        self.brake = self.p["e_mode"] == "brake"
        self.w_e = (float(self.p["e_brake_w"]) + float(self.p["e_stop_w"])) if self.brake else W_E
        self.f_max = W_A + W_B + W_C + W_D + self.w_e + self.w_h     # 50 at the defaults; 42r5 (brake 7 + 3, H 20) 70
        self.e_brake = torch.zeros(n, **f64)          # 42r5 records: E_brake / E_stop of this tick and the tick before
        self.e_brake_prev = torch.zeros(n, **f64)
        self.e_stop = torch.zeros(n, **f64)
        self.v_now = torch.zeros(n, **f64)
        self.v_prev = torch.zeros(n, **f64)
        self.crash_keep = torch.zeros(n, **f64)
        self.e_ctr_gap = torch.zeros(n, **f64)              # dock reward v2 e_stop_ctr: e_stop_w x (1 - centre weight)
        self.end_code = torch.full((n,), -1.0, **f64)      # 42r5 record: the settled outcome's termination code

    # ------------------------------------------------------------ reset
    def reset(self, index, full_total):
        self.fresh[index] = True
        self.full_total[index] = full_total
        for t in list(self.parts.values()) + [self.F, self.prev_lx, self.prev_ly, self.r_start, self.v_retreats,
                                               self.q_owed, self.q_paid_total, self.q_breaks, self.mouth_in,
                                               self.mouth_out, self.circle_in, self.circle_out, self.rev_total_prev,
                                               self.rev_tail_owed, self.theta, self.e_brake, self.e_brake_prev,
                                               self.e_stop, self.v_now, self.v_prev,
                                               self.crash_keep, self.e_ctr_gap] + list(self.paid.values()):
            t[index] = 0.0
        self.end_code[index] = -1.0
        self.lat_frozen[index] = math.nan
        self.v_paid[index] = 0.0
        self.v_owed[index] = 0.0
        self.v_t_start[index] = math.nan
        self.v_passed_ever[index] = False
        self.v_counts[index] = False
        self.v_pay_count[index] = 0.0
        self.v_behind[index] = False
        self.hold_prev[index] = False
        self.hold_prev_q[index] = False
        self.dwell_prev[index] = 0.0
        self.hold_first_t[index] = math.nan
        self.in_circle_prev[index] = False
        self.rev_fired_prev[index] = False
        for i in torch.as_tensor(index).reshape(-1).tolist():
            self.break_kind[int(i)] = []

    # ------------------------------------------------------------ geometry helpers
    def _mouth_len(self, route_total):
        """route metres from the start to the mouth line (negative = the start is inside the berth)."""
        return route_total + self.h.berth_opening              # opening = berth x of the mouth (< 0)

    def _lat_now(self, y_abs):
        hw = self.h.berth_half_width
        if self.p["center"] == "off":
            return torch.ones_like(y_abs)
        return lateral_weight(y_abs, hw, self.half_beam, self.p["center_a"])

    # ------------------------------------------------------------ F (called from progress_now, before settle)
    def potential(self, com, arc, route_total):
        h, env = self.h, self.h.env
        hw = h.berth_half_width
        lx = h._berth_local_x(com)
        ly = h._berth_local_y(com)
        oracle = env._jd_oracle
        # --- first tick of an episode: latch the start state (no income for what the start already has)
        if bool(self.fresh.any()):
            rows = self.fresh
            # r0 = the route metres to the mouth AT THE START (waypoint 0, arc 0), not after the first tick's motion
            r0 = self._mouth_len(route_total).clamp_min(0.0)
            self.r_start = torch.where(rows, r0, self.r_start)
            self.prev_lx = torch.where(rows, lx, self.prev_lx)
            self.prev_ly = torch.where(rows, ly, self.prev_ly)
            inside = rows & (lx >= h.berth_opening) & (ly.abs() <= hw)
            self.lat_frozen = torch.where(inside, self._lat_now(ly.abs()), self.lat_frozen)
            t0 = torch.zeros_like(r0)
            L = self.full_total_mouth()
            for k in range(V_PARTS):
                start_r = L * (1.0 - k / V_PARTS)
                counts = rows & (r0 >= start_r - 1.0e-6)
                self.v_counts[:, k] = torch.where(rows, counts, self.v_counts[:, k])
                if k == 0:
                    self.v_t_start[:, 0] = torch.where(counts, t0, self.v_t_start[:, 0])
        # --- A
        L = self.full_total_mouth()
        r = (self._mouth_len(route_total) - arc).clamp_min(0.0)       # the old route measure: V and the records
        gate_r2 = self.p["gate"] == "r2"
        if gate_r2:
            ok = self.legal_inside(lx, ly)
            self.ok_now = ok
            xm = h.berth_opening
            xa = xm - ALIGN_OUT_REF_M * self.scale
            qx = torch.minimum(torch.maximum(lx, xa), xm)                # nearest point of P -> M (on the axis)
            if self.p["a_funnel"] == "on":    # dock reward v2: lateral offset beyond the funnel counts k for one
                ly_f = funnel_lateral(ly.abs(), xm - lx, float(self.p["a_funnel_w0"]) * self.scale,
                                      float(self.p["a_funnel_slope"]), float(self.p["a_funnel_k"]))
                r_front = (xm - qx) + torch.sqrt((lx - qx) ** 2 + ly_f ** 2)
            else:
                r_front = (xm - qx) + torch.sqrt((lx - qx) ** 2 + ly ** 2)
            # past the mouth line without ok (beside / behind the walls, or inside without a legal entry, e.g. astern):
            # |boat - M| PLUS the alignment leg P -> M, so A there never exceeds the first-leg cap 20 (1 - 2 s / L)
            # (run-sheet line 8.1; the decision's three floor rules hold: no latch, falls away from M, <= the cap)
            r_past = torch.sqrt((lx - xm) ** 2 + ly ** 2) + (xm - xa)
            R2 = torch.where(ok, torch.zeros_like(lx), torch.where(lx <= xm, r_front, r_past))
            A = W_A * (1.0 - R2 / L).clamp(0.0, 1.0)
        else:
            A = W_A * (1.0 - r / L).clamp(0.0, 1.0)
        # --- mouth crossings (COM; valid = inward through the aperture)
        dx = lx - self.prev_lx
        cross_in = (self.prev_lx < h.berth_opening) & (h.berth_opening <= lx) & (dx > 0.0)
        cross_out = (self.prev_lx >= h.berth_opening) & (lx < h.berth_opening)
        frac = (h.berth_opening - self.prev_lx) / torch.where(dx.abs() > 0.0, dx, torch.ones_like(dx))
        y_cross = self.prev_ly + frac.clamp(0.0, 1.0) * (ly - self.prev_ly)
        valid_in = cross_in & (y_cross.abs() <= hw)
        self.mouth_in += valid_in.to(torch.float64)
        self.mouth_out += cross_out.to(torch.float64)
        if gate_r2:
            # GPT review r1 (block 1): under gate r2 B's lateral weight is latched by the referee's FIRST legal entry
            # (its entered latch; the COM crossing of this tick gives the offset), never by a geometric COM crossing
            # the referee did not accept (e.g. astern); inside starts keep the start-offset latch of the first tick.
            # mouth_in / V part 3 keep the COM crossing (V unchanged by decision).
            entered = h.env._jd_oracle.entered.to(device=lx.device)
            first = entered & torch.isnan(self.lat_frozen)
            y_at = torch.where(valid_in, y_cross, ly)
            self.lat_frozen = torch.where(first, self._lat_now(y_at.abs()), self.lat_frozen)
        else:
            first = valid_in & torch.isnan(self.lat_frozen)
            self.lat_frozen = torch.where(first, self._lat_now(y_cross.abs()), self.lat_frozen)
        self.valid_in_now = valid_in
        self.cross_out_now = cross_out
        # --- B
        ramp = float(self.p["b_ramp_m"]) * self.scale
        longi = ((lx - (h.berth_opening - 0.5 * ramp)) / ramp).clamp(0.0, 1.0)
        # GPT rounds 1 (3) and 2: a soft gate INSIDE the wall line (1 at |y| <= hw - gate_soft_m, linear to 0 AT the
        # wall line, 0 outside: 'outside the walls 0' holds) instead of a hard 0 / 1: no jump when a boat with a
        # latched weight slides sideways to the wall line in the ramp ahead of the mouth. Inside the berth a straight
        # hull's centre stays within hw - half beam (1.0 m < hw - 0.4 m), so a latched B stays fixed there
        soft = float(self.p["gate_soft_m"]) * self.scale
        if self.vscale is not None:            # WAM-V conversion: the small boat's share of its berth half width
            soft = DVS.GATE_SOFT_HALF_WIDTHS * hw
        gate = ((hw - ly.abs()) / soft).clamp(0.0, 1.0)
        lat = torch.where(torch.isnan(self.lat_frozen), self._lat_now(ly.abs()), self.lat_frozen)
        B = W_B * longi * gate * lat
        if gate_r2:                       # the half past the mouth line only after a legal entry, inside the berth
            B = torch.where((lx > h.berth_opening) & ~ok, torch.zeros_like(B), B)
        # --- C, D, E, H
        d = torch.linalg.vector_norm(com - h.berth_centre, dim=-1)
        R = h.success_radius()
        cr = float(self.p["c_ramp_m"]) * self.scale
        w = ((R + cr - d) / cr).clamp(0.0, 1.0)
        wc = w
        if self.p["c_from"] == "mouth":   # 42r3n: C's ramp starts at the mouth midpoint (berth frame: centre = origin)
            d_m = h.berth_opening.abs()
            span = torch.maximum(d_m - R, torch.full_like(d_m, cr))
            wc = ((R + span - d) / span).clamp(0.0, 1.0)
        if gate_r2:
            w = torch.where(ok, w, torch.zeros_like(w))
            wc = torch.where(ok, wc, torch.zeros_like(wc))
        _, yaw = h.forward_and_yaw()
        theta = torch.atan2(torch.sin(yaw - h.berth_heading), torch.cos(yaw - h.berth_heading)).abs()
        self.theta = theta
        C = W_C * wc
        D = W_D * w * (1.0 - theta / D_ZERO_RAD).clamp(0.0, 1.0)
        v = torch.linalg.vector_norm(env.robot.data.root_com_vel_w[:, :2].to(torch.float64), dim=-1)
        v_tol = oracle.speed_tol.to(device=h.device, dtype=torch.float64)
        hi = float(self.p["e_speed_hi"])
        E = W_E * w * ((hi - v) / (hi - v_tol).clamp_min(1.0e-6)).clamp(0.0, 1.0)
        if self.p["e_yaw"] == "rate":     # 42r4n: a boat turning on the spot no longer keeps E
            vel6 = env.robot.data.root_com_vel_w        # [lin xyz, ang xyz] (the a11_family hint2 convention)
            yr = (vel6[:, 5] if vel6.shape[-1] >= 6 else env.robot.data.root_ang_vel_w[:, 2])
            yr = yr.to(device=h.device, dtype=torch.float64).abs()
            r_hi, r_tol = float(self.p["e_rate_hi"]), float(self.p["e_rate_tol"])
            E = E * ((r_hi - yr) / (r_hi - r_tol)).clamp(0.0, 1.0)
        if self.brake:                    # 42r5: E = E_brake + E_stop (gate r2 holds: check_params)
            vel6 = env.robot.data.root_com_vel_w
            yr = (vel6[:, 5] if vel6.shape[-1] >= 6 else env.robot.data.root_ang_vel_w[:, 2])
            yr = yr.to(device=h.device, dtype=torch.float64).abs()
            r_hi, r_tol = float(self.p["e_rate_hi"]), float(self.p["e_rate_tol"])
            yfac = ((r_hi - yr) / (r_hi - r_tol)).clamp(0.0, 1.0)
            excess = (v - v_allow(d / self.scale, self.knots)).clamp_min(0.0)
            Eb = float(self.p["e_brake_w"]) * (1.0 - excess / float(self.p["e_brake_zero"])).clamp(0.0, 1.0)
            if float(self.p["e_depth_pow"]) > 0.0:      # 42r6: ~0 past the mouth, full from the circle edge
                Eb = Eb * wc.pow(float(self.p["e_depth_pow"]))
            sv = float(self.p["e_stop_v"])
            if self.vscale is not None:        # WAM-V conversion: 2 x the referee's settle speed
                sv = DVS.E_STOP_V_TOLS * v_tol
            if self.p["e_stop_full"] == "zero" and float(self.p["e_stop_band"]) > 0.0:   # 42r6 v4: tolerance band
                band = float(self.p["e_stop_band"]) * self.scale
                tol = v_tol * ((d - (R - band)) / band).clamp(0.0, 1.0)
                if self.p["e_stop_radial"] == "on":     # 42r6 v5: only the inward radial speed is excused
                    vxy = env.robot.data.root_com_vel_w[:, :2].to(device=h.device, dtype=torch.float64)
                    u_in = (h.berth_centre - com) / d.clamp_min(1.0e-6).unsqueeze(-1)
                    v_in = (vxy * u_in).sum(-1).clamp_min(0.0)
                    excused = torch.minimum(v_in, tol)          # 0 where tol = 0 (d <= R - band): v_pen = |v|
                    v_pen = torch.linalg.vector_norm(vxy - excused.unsqueeze(-1) * u_in, dim=-1)
                    self.v_pen = v_pen
                    slow = ((sv - v_pen) / sv).clamp(0.0, 1.0)
                else:
                    slow = ((sv - v) / (sv - tol).clamp_min(1.0e-6)).clamp(0.0, 1.0)
            elif self.p["e_stop_full"] == "zero":       # 42r6: full only at v = 0
                slow = ((sv - v) / sv).clamp(0.0, 1.0)
            else:
                slow = ((sv - v) / (sv - v_tol).clamp_min(1.0e-6)).clamp(0.0, 1.0)
            so = float(self.p["e_stop_out"]) * self.scale
            if so > 0.0:                                 # 42r6: from R + e_stop_out, linear to 1 at R
                ws = ((R + so - d) / so).clamp(0.0, 1.0)
            else:
                ws = (d <= R).to(torch.float64)
            Es = float(self.p["e_stop_w"]) * ws * slow * yfac
            b_ctr = float(self.p["e_stop_ctr"])
            if b_ctr > 0.0:                              # dock reward v2 (point 7): higher nearer the centre
                cw = centre_weight(d, R, b_ctr)
                self.e_ctr_gap = torch.where(ok, float(self.p["e_stop_w"]) * (1.0 - cw), torch.zeros_like(cw))
                Es = Es * cw
            Eb = torch.where(ok, Eb, torch.zeros_like(Eb))
            Es = torch.where(ok, Es, torch.zeros_like(Es))
            self.e_brake_prev = torch.where(self.fresh, Eb, self.e_brake)
            self.v_prev = torch.where(self.fresh, v, self.v_now)
            self.e_brake, self.e_stop, self.v_now = Eb, Es, v
            E = Eb + Es
        hold_s = oracle.hold_s.to(device=h.device, dtype=torch.float64).clamp_min(1.0e-6)
        dwell = oracle.dwell_s.to(device=h.device, dtype=torch.float64)
        H = self.w_h * (dwell / hold_s).clamp(0.0, 1.0)
        # --- records: circle edge in / out
        inside_c = d <= R
        self.circle_in += (inside_c & ~self.in_circle_prev & ~self.fresh).to(torch.float64)
        self.circle_out += (~inside_c & self.in_circle_prev).to(torch.float64)
        self.in_circle_prev = inside_c
        self.r_now = r
        self.prev_lx, self.prev_ly = lx, ly
        for k, t in zip("ABCDEH", (A, B, C, D, E, H)):
            self.parts[k] = t
        F = A + B + C + D + E + H
        self.F = F
        return F

    def legal_inside(self, lx, ly):
        """D20261204-01: the referee's entered latch (legal inward entry through the mouth, set at t = 0 for the inside
        starts) AND the COM in the berth rectangle opening <= x <= back face, |y| <= half width (scenario values: the
        referee's own berth record)."""
        o = self.h.env._jd_oracle
        entered = o.entered.to(device=lx.device)
        back = o.back.to(device=lx.device, dtype=torch.float64)
        hw = self.h.berth_half_width
        return entered & (lx >= self.h.berth_opening) & (lx <= back) & (ly.abs() <= hw)

    def circling_excluded(self):
        """The circling rule's excluded rows (a11_docking.progress_now): the referee conjunction, and with
        circle_excl_s > 0 only once its dwell has reached circle_excl_s seconds."""
        o = self.h.env._jd_oracle
        conj = o.conjunction.to(self.h.device)
        t = float(self.p["circle_excl_s"])
        if t <= 0.0:
            return conj
        return conj & (o.dwell_s.to(device=self.h.device, dtype=torch.float64) >= t - 1.0e-9)

    def full_total_mouth(self):
        return (self.full_total + self.h.berth_opening).clamp_min(1.0e-6)

    def consume_fresh(self, phi_prev, gamma):
        """First tick of an episode: phi_prev := gamma x F so this tick pays nothing for the start's own F."""
        rows = self.fresh
        if bool(rows.any()):
            phi_prev = torch.where(rows, gamma * self.F, phi_prev)
            self.fresh = torch.zeros_like(self.fresh)
        return phi_prev

    # ------------------------------------------------------------ per tick, after settle
    def after_settle(self, adjust, done, last_outcome, t_now):
        """Plain (non-potential) payments of this tick + the outcome adjustments of the rows settled this tick.
        ``done`` bool [N]; ``t_now`` [N] episode seconds; returns adjust."""
        h, env, p = self.h, self.h.env, self.p
        g = float(h.gamma_tick)
        dt = float(h.control_dt)
        oracle = env._jd_oracle
        success_rows = torch.zeros_like(done)
        danger_rows = torch.zeros_like(done)
        collide_rows = torch.zeros_like(done)          # 42r5 (GPT impl r1): the keep only for a referee COLLISION
        for i in done.nonzero().flatten().tolist():
            tier = (last_outcome[i] or {}).get("tier")
            code = (last_outcome[i] or {}).get("code")
            success_rows[i] = tier in ("on_time", "late")
            danger_rows[i] = tier == "dangerous"
            collide_rows[i] = tier == "dangerous" and code is not None and int(code) == COLLISION_CODE
            self.end_code[i] = -1.0 if code is None else float(int(code))
        fail_rows = done & ~success_rows
        start_adjust = adjust.clone()
        tick = {k: torch.zeros_like(self.F) for k in ("V", "Q", "rev_cap_refund", "topup", "crash_void")}
        # --- V
        L = self.full_total_mouth()
        r = self.r_now
        if p["v3_gate"] == "referee":
            # 42r7 option (GPT 42r7 values r1 (4); 总管 12-06: a switch, default off): part 3 ends at the referee's legal
            # entry latch (its hull / heading / inward-speed checks), never on a tick the row ends dangerous
            v3_end = oracle.entered.to(device=r.device) & ~danger_rows.to(device=r.device)
        else:
            v3_end = self.valid_in_now                       # the COM crossing through the aperture (42r1 .. 42r6n)
        reached = [r <= L * (1.0 - (k + 1) / V_PARTS) + 1.0e-9 for k in range(V_PARTS - 1)] + [v3_end]
        retreat = [r > L * (1.0 - (k + 1) / V_PARTS) + 1.0e-9 for k in range(V_PARTS - 1)] + [self.cross_out_now]
        for k in range(V_PARTS):
            t_ref = L / V_PARTS / float(p["v_ref_mps_%d" % (k + 1)])
            first_pass = reached[k] & ~self.v_passed_ever[:, k]
            if k + 1 < V_PARTS:   # the next part starts at this end point (first passage)
                self.v_t_start[:, k + 1] = torch.where(first_pass & self.v_counts[:, k + 1] & torch.isnan(
                    self.v_t_start[:, k + 1]), t_now, self.v_t_start[:, k + 1])
            if k > 0:
                # a part counts only if it started at or after the episode start; its own start time is the first
                # passage of the previous end point (set above on that tick)
                pass
            pay_now = reached[k] & self.v_counts[:, k] & (self.v_paid[:, k] == 0.0) & ~torch.isnan(self.v_t_start[:, k])
            if p["v_back"] == "keep":
                pay_now = pay_now & ~self.v_passed_ever[:, k]
            tseg = (t_now - self.v_t_start[:, k]).clamp_min(1.0e-6)
            w_k = float(p["v_w3"]) if (k == V_PARTS - 1 and float(p["v_w3"]) >= 0.0) else float(p["v_w"])
            amount = torch.where(pay_now, w_k * (t_ref / tseg).clamp(max=1.0), torch.zeros_like(tseg))
            self.v_paid[:, k] += amount
            self.v_owed[:, k] = self.v_owed[:, k] / g + amount
            adjust += amount
            tick["V"] += amount
            self.paid["V"] += amount
            self.v_pay_count[:, k] += pay_now.to(torch.float64)
            if p["v_back"] == "keep":
                # D20261203-06 2 hard check, per tick (also rows a validation later cuts, which get no episode row)
                # kept on the device (GPT round 2: no host sync per tick); read once by the summary
                self.v_double_paid_ticks += ((self.v_pay_count[:, k] > 1.0) & pay_now).sum()
            self.v_passed_ever[:, k] |= reached[k]
            # record (D20261203-06 2): 'back behind a part's end point after its V was paid', both v_back modes;
            # one count per retreat event (behind -> the flag clears when the end point is reached again)
            behind = retreat[k] & self.v_passed_ever[:, k] & (self.v_pay_count[:, k] > 0) & ~self.v_behind[:, k]
            self.v_retreats += behind.to(torch.float64)
            self.v_behind[:, k] = (self.v_behind[:, k] | behind) & ~reached[k]
            if p["v_back"] == "back":
                back = retreat[k] & (self.v_paid[:, k] > 0.0) & ~done
                take = torch.where(back, self.v_owed[:, k], torch.zeros_like(tseg))
                adjust -= take
                tick["V"] -= take
                self.paid["V"] -= torch.where(back, self.v_paid[:, k], torch.zeros_like(tseg))
                self.v_paid[:, k] = torch.where(back, torch.zeros_like(tseg), self.v_paid[:, k])
                self.v_owed[:, k] = torch.where(back, torch.zeros_like(tseg), self.v_owed[:, k])
        # --- Q heading during the hold
        hold = oracle.conjunction.to(h.device)
        start = hold & ~self.hold_prev
        self.hold_first_t = torch.where(start & torch.isnan(self.hold_first_t), t_now, self.hold_first_t)
        broke = self.hold_prev & ~hold & ~done
        if bool(broke.any()):
            self._record_breaks(broke)
        self.q_breaks += broke.to(torch.float64)
        self.hold_prev = hold
        if p["heading"] == "hold":
            tol = oracle.head_tol.to(device=h.device, dtype=torch.float64)
            hold_s = oracle.hold_s.to(device=h.device, dtype=torch.float64).clamp_min(1.0e-6)
            dwell = oracle.dwell_s.to(device=h.device, dtype=torch.float64).clamp(max=hold_s)
            step = torch.where(hold & self.hold_prev_q, (dwell - self.dwell_prev).clamp_min(0.0),
                               torch.zeros_like(dwell))     # the referee's own dwell increment (sums to hold_s)
            self.dwell_prev = torch.where(hold, dwell, torch.zeros_like(dwell))
            self.hold_prev_q = hold
            pay = float(p["heading_k"]) * heading_shape(self.theta, tol) * step / hold_s
            self.q_owed = self.q_owed / g + pay
            adjust += pay
            tick["Q"] += pay
            self.q_paid_total += pay
            back = (~hold & ~done) | fail_rows
            take = torch.where(back, self.q_owed, torch.zeros_like(pay))
            adjust -= take
            tick["Q"] -= take
            self.q_paid_total -= torch.where(back, self.q_paid_total, torch.zeros_like(pay))
            self.q_owed = torch.where(back, torch.zeros_like(pay), self.q_owed)
            self.paid["Q"] = self.q_paid_total
        # --- long-astern: a success keeps at most rev_cap_success
        ev = h.astern_event
        total = ev.total.to(device=h.device, dtype=torch.float64)
        charge = total - self.rev_total_prev
        # the part of the episode's long-astern charges beyond rev_cap_success, charged THIS tick (exact for any cap;
        # GPT round 1 item 6): beyond(total) - beyond(total before this tick)
        cap = float(p["rev_cap_success"])
        tail = (total - cap).clamp_min(0.0) - (self.rev_total_prev - cap).clamp_min(0.0)
        self.rev_tail_owed = self.rev_tail_owed / g + tail
        self.rev_total_prev = total.clone()
        self.rev_fired_prev = ev.fired.clone()
        refund = torch.where(success_rows, self.rev_tail_owed, torch.zeros_like(charge))
        adjust += refund
        tick["rev_cap_refund"] += refund
        self.paid["rev_cap_refund"] += refund
        # --- outcome: success top-up, crash void (this tick's stage3 paid gamma F - F_prev; F is the end value)
        if bool(done.any()):
            full = torch.full_like(self.F, self.f_max)
            if p["center"] == "p3":
                full = (self.f_max - W_B) + self.parts["B"]
            if float(p["e_stop_ctr"]) > 0.0:   # dock reward v2: the centre weight's gap is not topped up
                full = full - self.e_ctr_gap
            top = torch.where(success_rows, g * (full - self.F), torch.zeros_like(self.F))
            lost_e = self.parts["E"]
            if self.brake:                # 42r5: E_brake keeps a share bounded by the speed at contact
                vc = torch.maximum(self.v_now, self.v_prev)
                cap = float(self.p["e_keep_w"]) * (1.0 - vc / float(self.p["e_keep_v"])).clamp(0.0, 1.0)
                keep = torch.minimum(torch.minimum(self.e_brake, self.e_brake_prev), cap)
                keep = torch.where(collide_rows, keep, torch.zeros_like(keep))
                self.crash_keep = torch.where(done, keep, self.crash_keep)
                lost_e = self.parts["E"] - keep
            void = torch.where(danger_rows, -g * (self.parts["C"] + self.parts["D"] + lost_e
                                                  + self.parts["H"]), torch.zeros_like(self.F))
            if p["crash_take_b"] == "on":      # dock reward v2: a dangerous end takes B back too (A, V kept)
                void = void + torch.where(danger_rows, -g * self.parts["B"], torch.zeros_like(self.F))
            if p["h_keep"] == "success":  # 42r4n: H only stays at a success (the crash void above already takes it)
                void = void + torch.where(fail_rows & ~danger_rows, -g * self.parts["H"], torch.zeros_like(self.F))
            adjust += top + void
            tick["topup"] += top
            tick["crash_void"] += void
            self.paid["topup"] += top
            self.paid["crash_void"] += void
            for i in done.nonzero().flatten().tolist():
                out = last_outcome[i]
                if out is not None:
                    out["dock_r1"] = self.record(i, float(t_now[i]))
        # per-tick ledger (tests / the start-line accounts): this tick's 42r1 payments outside F
        self.last_tick = {k: v.clone() for k, v in tick.items()}
        self.last_tick["total"] = adjust - start_adjust
        return adjust

    def _record_breaks(self, rows):
        h, env = self.h, self.h.env
        oracle = env._jd_oracle
        d = torch.linalg.vector_norm(h._com() - h.berth_centre, dim=-1)
        v = torch.linalg.vector_norm(env.robot.data.root_com_vel_w[:, :2].to(torch.float64), dim=-1)
        for i in rows.nonzero().flatten().tolist():
            why = []
            if float(d[i]) > float(oracle.pos_tol[i]):
                why.append("distance")
            if float(self.theta[i]) > float(oracle.head_tol[i]):
                why.append("heading")
            if float(v[i]) > float(oracle.speed_tol[i]):
                why.append("speed")
            self.break_kind[i].append("+".join(why) or "other")

    def terminal_value(self, tier, tts, lines):
        if tier in ("on_time", "late") and self.p["s_curve"] == "reach":     # dock reward v2b (史进 12-15)
            return arrival_reach(float(tts), direct_time_s(lines), lines["standard_time_s"], lines["extreme_time_s"],
                                 self.p["s_direct"], self.p["s_std"], self.p["s_ext"])
        if tier in ("on_time", "late"):
            return success_score(float(tts), lines["standard_time_s"], lines["extreme_time_s"],
                                 self.p["s_std"], self.p["s_ext"], self.p["s_late0"], on_time=(tier == "on_time"),
                                 ramp_s=self.p["s_late_ramp_s"], late_top=self.p["s_late_top"])
        if tier == "dangerous":
            return float(self.p["crash"])
        if tier in ("safe_failure", "abnormal_timeout"):     # dock reward v2b: timeout (default 0 = as before)
            return float(self.p["timeout"])
        return 0.0

    def record(self, i, t_end=None):
        est = None
        try:
            est = float(self.h.env._journal_hold_fraction()[i]) * float(self.h.env._jd_oracle.hold_s[i])
        except Exception:                       # noqa: BLE001 - record only
            est = None
        return {"version": R1_VERSION, "params": dict(self.p),
                "F_end": {k: float(self.parts[k][i]) for k in "ABCDEH"},
                "V_paid": [float(x) for x in self.v_paid[i].tolist()],
                "V_counted_parts": [bool(x) for x in self.v_counts[i].tolist()],
                "V_pay_count": [int(x) for x in self.v_pay_count[i].tolist()],
                "V_retreats_after_paid": int(self.v_retreats[i]),
                "heading_hold_paid_kept": float(self.q_paid_total[i]),
                "hold_breaks": int(self.q_breaks[i]), "hold_break_kinds": list(self.break_kind[i]),
                "first_hold_start_s": None if math.isnan(float(self.hold_first_t[i])) else float(self.hold_first_t[i]),
                "mouth_in": int(self.mouth_in[i]), "mouth_out": int(self.mouth_out[i]),
                "circle_in": int(self.circle_in[i]), "circle_out": int(self.circle_out[i]),
                "lat_weight": None if math.isnan(float(self.lat_frozen[i])) else float(self.lat_frozen[i]),
                "heading_end_deg": math.degrees(float(self.theta[i])),
                "hold_true_s": float(self.h.env._jd_oracle.dwell_s[i]), "hold_estimate_s": est,
                "topup": float(self.paid["topup"][i]), "crash_void": float(self.paid["crash_void"][i]),
                "rev_cap_refund": float(self.paid["rev_cap_refund"][i]),
                # D20261204-01 2.3 / 2.4 (records only): the referee's legal-entry latch next to the V part-3 payment
                # and the estimate-side 'entered' observation; the simulation stop time apart from the success time
                "referee_entered": bool(self.h.env._jd_oracle.entered[i]),
                "v3_paid": bool(self.v_pay_count[i, V_PARTS - 1] > 0),
                "obs_entered": (None if getattr(self.h.env, "_jd_memory", None) is None
                                else bool(self.h.env._jd_memory.entered[i])),
                "legal_inside_end": bool(self.ok_now[i]) if self.p["gate"] == "r2" else None,
                "sim_stop_s": t_end,
                # 42r5 records (None in e_mode zone): the two E parts at the end and the crash keep
                "E_brake_end": float(self.e_brake[i]) if self.brake else None,
                "E_stop_end": float(self.e_stop[i]) if self.brake else None,
                "crash_keep": float(self.crash_keep[i]) if self.brake else None,
                "end_code": int(self.end_code[i]) if float(self.end_code[i]) >= 0 else None}


ROW_COLUMNS = ("start_kind", "tier", "time_to_success_s", "A", "B", "C", "D", "E", "H", "V1", "V2", "V3", "V_pay_count_max",
               "V_retreats_after_paid", "heading_hold_kept", "hold_breaks", "hold_break_kinds", "first_hold_start_s",
               "heading_end_deg", "hold_true_s", "hold_estimate_s", "lat_weight", "mouth_in", "mouth_out",
               "circle_in", "circle_out", "topup", "crash_void", "rev_cap_refund",
               "referee_entered", "v3_paid", "obs_entered", "legal_inside_end", "sim_stop_s",
               "E_brake", "E_stop", "crash_keep", "end_code")


def _num(v, nd=4):
    if v is None:
        return None
    v = float(v)
    return round(v, nd) if math.isfinite(v) else None


def episode_row(out, kind):
    """The compact per-episode row (ROW_COLUMNS) of a settled outcome carrying 'dock_r1' (record only; strict JSON:
    a non-finite value is null)."""
    r = out["dock_r1"]
    f = r["F_end"]
    v = r["V_paid"]
    return [kind, out["tier"], _num(out.get("time_to_success_s")),
            _num(f["A"]), _num(f["B"]), _num(f["C"]), _num(f["D"]), _num(f["E"]), _num(f["H"]),
            _num(v[0]), _num(v[1]), _num(v[2]), max(r["V_pay_count"]), r["V_retreats_after_paid"],
            _num(r["heading_hold_paid_kept"]), r["hold_breaks"], "|".join(r["hold_break_kinds"]),
            _num(r["first_hold_start_s"]), _num(r["heading_end_deg"], 3), _num(r["hold_true_s"]),
            _num(r["hold_estimate_s"]), _num(r["lat_weight"]), r["mouth_in"], r["mouth_out"], r["circle_in"],
            r["circle_out"], _num(r["topup"]), _num(r["crash_void"]), _num(r["rev_cap_refund"]),
            r["referee_entered"], r["v3_paid"], r["obs_entered"], r["legal_inside_end"], _num(r["sim_stop_s"]),
            _num(r.get("E_brake_end")), _num(r.get("E_stop_end")), _num(r.get("crash_keep")), r.get("end_code")]
