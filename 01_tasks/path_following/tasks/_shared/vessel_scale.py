"""Per-vessel conversion of the small-boat (BlueBoat) training recipe to another vessel (WAM-V).

Owner 史进 2026-12-21 (总管 work order, 大脑 reply 2026-12-21): convert only, do not redesign.
Switch: vessel_scale off | on (default off). With off nothing here is called; with on AND the reference
vessel (BlueBoat) every function returns its input unchanged, so the small boat stays bit-identical either way.

Every converted number is tied to the kind of "slowness" it belongs to (总结 第二节):
  metres            x s                      s = length_scale(vessel) / length_scale(ref)            (4.478)
  speeds            x U_top / U_top_ref                                                             (0.753)
  per-second rates  / run-time ratio         run-time ratio of THIS task, computed (never the literal 5.95):
                                             (T_std(vessel) - dwell) / (T_std(ref) - dwell)
  start grace       pi / r_max(vessel)       (the small boat keeps its own constant, e.g. 2.0 s)
  turn times        x r_max_ref / r_max      (e.g. docking spin exemption 1.0 s -> 4.59 s)
  turn rates        x r_max / r_max_ref      (e.g. docking turn thresholds 0.5 / 0.05 rad/s x 0.218)
  GAE lambda        1 - (1 - lambda) / R     R = decision steps of the vessel's longest episode / the reference's
  rollouts          round(rollouts x R)
Unchanged by rule: fixed rewards, contract seconds (station-keeping 80 s / 60 s / 20 s, docking 5 s settle), the
per-episode-normalised per-step charges, the referee (0.3 m/s settle, long-astern 3 s / 7 s, 1 s merge gap),
disturbance strengths, the iceberg arrival tiers 65 / 60 / 35.
"""
import math

REFERENCE_VESSEL = "blueboat"
SWITCH_VALUES = ("off", "on")
VERSION = "vessel_scale v1 (2026-12-21)"


class VesselScaleError(ValueError):
    pass


def vessel_key(name):
    n = str(name).lower().replace("-", "").replace("_", "")
    if n in ("blueboat", "bb") or n.startswith("blueboat"):
        return "blueboat"
    if n in ("wamv", "wamvvrxv2opt1", "wamvvrx"):
        return "wamv"
    if n.startswith("wamv"):
        return "wamv"
    raise VesselScaleError("unknown vessel %r" % (name,))


def is_reference(vessel):
    return vessel_key(vessel) == REFERENCE_VESSEL


def check_switch(value):
    if value not in SWITCH_VALUES:
        raise VesselScaleError("vessel_scale must be one of %s, got %r" % (SWITCH_VALUES, value))
    return value


class Scale:
    """The conversion factors of ``vessel`` against the reference vessel.

    ``consts`` / ``ref_consts``: dicts with top_speed_mps, r_max_rps, length_scale, stop_time_s
    (= ppo_vnext_a11_terms.vessel_constants of each vessel)."""

    def __init__(self, vessel, consts, ref_consts):
        self.vessel = vessel_key(vessel)
        self.ref = is_reference(vessel)
        for d in (consts, ref_consts):
            for k in ("top_speed_mps", "r_max_rps", "length_scale", "stop_time_s"):
                if not (isinstance(d.get(k), (int, float)) and float(d[k]) > 0.0):
                    raise VesselScaleError("vessel constants need a positive %s, got %r" % (k, d.get(k)))
        self.c, self.cr = dict(consts), dict(ref_consts)
        self.s = 1.0 if self.ref else float(consts["length_scale"]) / float(ref_consts["length_scale"])
        self.speed_ratio = 1.0 if self.ref else float(consts["top_speed_mps"]) / float(ref_consts["top_speed_mps"])
        self.turn_ratio = 1.0 if self.ref else float(ref_consts["r_max_rps"]) / float(consts["r_max_rps"])
        self.stop_ratio = 1.0 if self.ref else float(consts["stop_time_s"]) / float(ref_consts["stop_time_s"])

    # --- metres and speeds
    def metres(self, x):
        return float(x) * self.s

    def speed(self, x):
        return float(x) * self.speed_ratio

    # --- per-second rates tied to "falling behind the schedule / off the line"
    def rate_per_s(self, rate, run_time_ratio):
        """rate / the task's run-time ratio (run_time_ratio from run_time_ratio(); 1 on the reference)."""
        return float(rate) if self.ref else float(rate) / float(run_time_ratio)

    # --- turning
    def half_turn_s(self):
        return math.pi / float(self.c["r_max_rps"])

    def start_grace_s(self, x, measured_s=None):
        """Start grace given for the opening turn: the reference keeps x; another vessel gets pi / r_max, or
        ``measured_s`` (大脑: the measured worst-heading turn, when it is more than 1 s longer)."""
        if self.ref:
            return float(x)
        theory = self.half_turn_s()
        if measured_s is not None and float(measured_s) > theory + 1.0:
            return float(measured_s)
        return theory

    def turn_time(self, x):
        return float(x) * self.turn_ratio

    def turn_rate(self, x):
        return float(x) / self.turn_ratio

    def summary(self):
        return {"vessel": self.vessel, "reference": REFERENCE_VESSEL, "is_reference": self.ref, "s": self.s,
                "speed_ratio": self.speed_ratio, "turn_time_ratio": self.turn_ratio, "stop_ratio": self.stop_ratio,
                "half_turn_s": self.half_turn_s(), "version": VERSION}


def run_time_ratio(t_std_s, t_std_ref_s, dwell_s=0.0):
    """(T_std - dwell) / (T_std_ref - dwell): the running part of the task's on-time line, vessel over reference."""
    a, b = float(t_std_s) - float(dwell_s), float(t_std_ref_s) - float(dwell_s)
    if a <= 0.0 or b <= 0.0:
        raise VesselScaleError("on-time line not longer than the dwell (%r, %r, dwell %r)"
                               % (t_std_s, t_std_ref_s, dwell_s))
    return a / b


def step_ratio(n_steps, n_steps_ref):
    """R = decision steps of the vessel's longest episode / the reference's (gamma_vnext 'N' of each)."""
    if not (n_steps > 0 and n_steps_ref > 0):
        raise VesselScaleError("step counts must be positive (%r, %r)" % (n_steps, n_steps_ref))
    return float(n_steps) / float(n_steps_ref)


def gae_lambda(lam, ratio):
    """lambda_vessel = 1 - (1 - lambda) / R (same horizon in episode fractions)."""
    lam = float(lam)
    if not 0.0 < lam <= 1.0:
        raise VesselScaleError("lambda must be in (0, 1], got %r" % lam)
    return 1.0 - (1.0 - lam) / float(ratio)


def rollouts(n, ratio):
    """rollouts_vessel = round(n x R), at least n."""
    return max(int(n), int(round(int(n) * float(ratio))))


def trainer_block(switch, vessel, lam, n_rollouts, n_steps, n_steps_ref):
    """The record block of the trainer-side conversion (None with the switch off)."""
    check_switch(switch)
    if switch == "off":
        return None
    if is_reference(vessel):
        return {"switch": "on", "vessel": vessel_key(vessel), "is_reference": True, "step_ratio": 1.0,
                "lambda": {"yaml": float(lam), "value": float(lam)},
                "rollouts": {"yaml": int(n_rollouts), "value": int(n_rollouts)}, "version": VERSION}
    r = step_ratio(n_steps, n_steps_ref)
    return {"switch": "on", "vessel": vessel_key(vessel), "is_reference": False, "step_ratio": r,
            "N": n_steps, "N_ref": n_steps_ref,
            "lambda": {"yaml": float(lam), "value": gae_lambda(lam, r), "rule": "1 - (1 - lambda) / R"},
            "rollouts": {"yaml": int(n_rollouts), "value": rollouts(n_rollouts, r), "rule": "round(rollouts x R)"},
            "version": VERSION}
