"""G77 step 2 (NC 76 section 6 step 2; controller go 2026-11-07): the failure terminal penalty is LOWERED to one
contact-entry charge, and out-of-bounds costs the same as a collision. DEV CANDIDATE on top of step 1b; training only.

Rule (replaces the v2.6.4 discounted bound -(H x L + E) = -194.32 on scatter BlueBoat): every row that terminates with
a failure code (ppo_training_fixes.FAILURE_CODES: collision 2, out_of_bounds 4, 5-9) is charged EXACTLY ONE
contact-entry penalty in total at that step: TARGET = -env_cfg.reward_contact_entry_penalty (-25 on hazard_nav
v3). The env's own reward already charges -reward_contact_entry_penalty on the step where the footprint clearance first
becomes negative (tasks/hazard_nav/hazard_nav_env.py:1590 and :1690); collisions found by the journal oracle without
that charge (e.g. swept / D7 contact) and every out-of-bounds or other failure row receive the top-up TARGET from this
wrapper, rows already charged by the env receive 0. So out-of-bounds and collision cost the same -25 (the dwell term
-1 per contact step is left as the env computes it).
How the env charge is seen without editing tasks/: the env instance's _get_rewards is wrapped (instance attribute) to
compare a per-row env buffer before / after the call; DirectRLEnv.step calls _get_rewards before the auto-reset,
so the per-row flag is read by the training wrapper (StepMonitor.step) after env.step for the rows that just ended.
Interface = ppo_training_fixes.FailurePenalty (values, refresh, penalties, summary) so StepMonitor is unchanged.

v2 (step 5): path_following / station_keeping have no env termination charge; every failure row gets -25.
v3 (steps 7-9): docking, harbor_mission and path_hazard are accepted. Their journal rewards charge
-reward_contact_entry_penalty on a contact entry like hazard_nav, seen through ENV_CHARGE:
  counter  the env adds 1 to base.<attr> on the charged rows (hazard_nav, path_hazard: _ep_contact_entries);
  latch    base.<attr> is the previous-contact latch the env's reward updates; a row is charged when the latch turns
           True during _get_rewards (docking_env.py:1407-1409 _jd_contact_prev, REBOUND every step, so the attribute
           is read by name each time; harbor_mission_env.py:998-1001 _contact_prev, rows of a finished mission keep
           their latch and are never charged).
hazard_nav / path_following / station_keeping behave exactly as in v2. The docking and path_following journal envs
bind _get_rewards as an instance attribute themselves, so "installed twice" is detected by a marker on the wrapper.

v4 (G77 D26): path_following / station_keeping at task reward version 2 (env_cfg.journal_reward_version == 2,
tasks/_shared/journal_failure_charge.py) charge their own failure rows (codes 2, 4-8, -25); the charge is seen through
the env counter _jfail_charges (TASK_CHARGE), so those rows get no top-up (code 9 still does: the task does not charge
it). At version 1 both stay generic exactly as in v2.
"""
from __future__ import annotations

G77C_VERSION = "g77c-flat-failure-penalty-v4"
GENERIC_TARGET = -25.0      # v2 (step 5): carriers without an env contact-entry charge get the hazard_nav size
RULE = ("G77 step 2: every failure-terminated row costs exactly one contact-entry penalty in total (TARGET = "
        "-reward_contact_entry_penalty = -25): the env's own contact-entry charge counts, the wrapper tops up rows "
        "the env did not charge (out of bounds, oracle-only collisions, codes 5-9) with TARGET; out of bounds = "
        "collision; carriers without an env charge (path_following, station_keeping) get TARGET on every failure row")
ENV_CHARGE = {"hazard_nav": ("counter", "_ep_contact_entries"),      # v3: how the env's own charge is seen
              "path_hazard": ("counter", "_ep_contact_entries"),
              "docking": ("latch", "_jd_contact_prev"),
              "harbor_mission": ("latch", "_contact_prev")}
GENERIC_CARRIERS = ("path_following", "station_keeping")
# G77 D26 (v4): path_following / station_keeping charging their own failure rows (task reward version 2)
TASK_CHARGE = ("counter", "_jfail_charges")


def task_charge_active(env_cfg, carrier):
    """G77 D26: True when a generic carrier runs task reward version 2 (its env charges failure rows itself)."""
    if carrier not in GENERIC_CARRIERS:
        return False
    version = getattr(env_cfg, "journal_reward_version", 1)
    if isinstance(version, bool) or version not in (1, 2):
        raise G77CError("env cfg journal_reward_version must be 1 or 2 on %s (got %r)" % (carrier, version))
    return version == 2
WRAPPER_MARK = "g77c_wrapper"


class G77CError(RuntimeError):
    pass


def block(carrier):
    if carrier not in ENV_CHARGE and carrier not in GENERIC_CARRIERS:
        raise G77CError("the flat failure penalty is defined for %s (got %r)"
                        % (", ".join(sorted(tuple(ENV_CHARGE) + GENERIC_CARRIERS)), carrier))
    return {"version": G77C_VERSION, "rule": RULE, "carrier": carrier,
            "v2": "hazard_nav: env contact-entry charge counts, wrapper tops up to -reward_contact_entry_penalty; "
                  "path_following / station_keeping (no env termination charge): every failure row gets -25 (raw "
                  "reward units, before the yaml rewards_shaper_scale)",
            "v3": "docking / harbor_mission / path_hazard as hazard_nav; env charge seen through %s"
                  % (ENV_CHARGE.get(carrier),),
            "v4": "path_following / station_keeping at task reward version 2 charge their own failure "
                  "rows (env counter %s, no top-up; code 9 still topped up); version 1 generic as v2"
                  % (TASK_CHARGE[1],)}


class FlatPenalty:
    def __init__(self, base, env_cfg, carrier, num_envs, failure_codes):
        block(carrier)
        self.base, self.num_envs = base, int(num_envs)
        self.codes = tuple(int(c) for c in failure_codes)
        self.carrier = carrier
        self.env_charge = ENV_CHARGE.get(carrier)
        self.task_charge = task_charge_active(env_cfg, carrier)      # G77 D26 (v4)
        if self.task_charge:
            self.env_charge = TASK_CHARGE
        self.values = [GENERIC_TARGET] * self.num_envs
        self.rows = 0
        self.per_code = {}
        self.per_code_env_charged = {}
        self.topups = 0
        self.min_applied = self.max_applied = None
        if self.env_charge is None:
            if hasattr(env_cfg, "reward_contact_entry_penalty"):
                raise G77CError("carrier %s unexpectedly has reward_contact_entry_penalty" % carrier)
            self.target = GENERIC_TARGET
            self.charged = [False] * self.num_envs
            self.generic = True
            return
        self.generic = False
        kind, attr = self.env_charge
        if self.task_charge:                                         # G77 D26 (v4): the task's own -25
            if hasattr(env_cfg, "reward_contact_entry_penalty"):
                raise G77CError("carrier %s unexpectedly has reward_contact_entry_penalty" % carrier)
            if getattr(base, "_jfail_version", None) != 2 or getattr(base, "_jfail_charge_value", None) != -GENERIC_TARGET:
                raise G77CError("the env does not charge its failure rows (task reward version 2, %.1f): version %r, "
                                "charge %r" % (-GENERIC_TARGET, getattr(base, "_jfail_version", None),
                                               getattr(base, "_jfail_charge_value", None)))
            self.target = GENERIC_TARGET
        else:
            pen = getattr(env_cfg, "reward_contact_entry_penalty", None)
            if isinstance(pen, bool) or not isinstance(pen, (int, float)) or not pen > 0:
                raise G77CError("env cfg reward_contact_entry_penalty must be positive (got %r)" % (pen,))
            self.target = -float(pen)
        if not hasattr(base, attr) or not callable(getattr(base, "_get_rewards", None)):
            raise G77CError("the env has no %s / _get_rewards (not a %s journal env)" % (attr, carrier))
        if getattr(base._get_rewards, WRAPPER_MARK, False):
            raise G77CError("_get_rewards is already wrapped by the flat penalty (installed twice?)")
        original = base._get_rewards
        me = self
        self.charged = None

        def get_rewards(*args, **kwargs):
            before = getattr(base, attr).clone()
            out = original(*args, **kwargs)
            after = getattr(base, attr)                    # by name: the docking latch is rebound every step
            if kind == "counter":
                charged = after > before
            else:
                charged = after.bool() & ~before.bool()
            me.charged = charged.detach().reshape(-1).to("cpu").tolist()
            return out

        setattr(get_rewards, WRAPPER_MARK, True)
        base._get_rewards = get_rewards
        self.values = [self.target] * self.num_envs        # non-None: StepMonitor's refresh guard

    def refresh(self, rows_to_update=None):
        return None

    def penalties(self, dones, codes):
        if codes is None:
            raise G77CError("the env publishes no termination codes")
        if self.generic:
            self.charged = [False] * self.num_envs
        if self.charged is None or len(self.charged) != self.num_envs:
            raise G77CError("no per-row contact-entry flag from _get_rewards this step")
        out = {}
        for i, done in enumerate(dones):
            if done and int(codes[i]) in self.codes:
                key = str(int(codes[i]))
                charged = bool(self.charged[i])
                value = 0.0 if charged else self.target
                self.rows += 1
                self.per_code[key] = self.per_code.get(key, 0) + 1
                if charged:
                    self.per_code_env_charged[key] = self.per_code_env_charged.get(key, 0) + 1
                else:
                    self.topups += 1
                if value != 0.0:
                    out[i] = value
                self.min_applied = value if self.min_applied is None else min(self.min_applied, value)
                self.max_applied = value if self.max_applied is None else max(self.max_applied, value)
        self.charged = None
        return out

    def summary(self):
        return {"rule": RULE, "version": G77C_VERSION, "carrier": self.carrier, "generic": self.generic, "failure_codes": list(self.codes), "target_total": self.target,
                "env_charge": None if self.env_charge is None else {"kind": self.env_charge[0], "attr": self.env_charge[1]},
                "task_charge": bool(getattr(self, "task_charge", False)),
                "rows_penalised": self.rows, "per_code": dict(sorted(self.per_code.items())),
                "per_code_env_already_charged": dict(sorted(self.per_code_env_charged.items())),
                "wrapper_topups": self.topups, "penalty_min": self.min_applied, "penalty_max": self.max_applied}


def install(g44, base, env_cfg, carrier, num_envs, failure_codes):
    """Replace the v2.6.4 discounted penalty object in the install_g44 result (StepMonitor uses g44['failure'])."""
    fp = FlatPenalty(base, env_cfg, carrier, num_envs, failure_codes)
    g44["failure_replaced"] = g44.get("failure")
    g44["failure"] = fp
    return fp
