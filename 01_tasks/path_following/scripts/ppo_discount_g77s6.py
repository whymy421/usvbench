"""G77 step 6 (NC 76 section 6, step 6: the discount follows the episode length): ONE single-purpose switch that
overrides the PPO discount factor of the registration yaml. DEV CANDIDATE on top of recipe C5; training only. The
registration yaml (tasks/<family>/agents/*.yaml) is NOT edited: the override is applied by scripts/ only.

Switch: train_journal_ppo.py --g77s6-discount-factor GAMMA (CLI only; no environment variable). It changes exactly
one agent hyperparameter, agent.discount_factor; --agent-set stays refused and every other yaml value (GAE lambda
included) is unchanged. Without the switch NOTHING here runs and the trainer behaves as C5 (no preflight block, no
ppo_fix.json entry, same agent config digests).
Accepted values: a finite number with 0 <= GAMMA < 1 (ppo_final_g46.discount_horizon's domain); >= 1, < 0, NaN, inf,
booleans and non-numbers are refused at preflight (exit 2).

Where the value goes (every reader of the discount uses the SAME number):
* preflight: the planned agent config (planned_config_sha256) carries discount_factor = GAMMA; the 'g46' block's
  gamma is read from that config (ppo_final_g46.block), so plan['g46']['gamma'] == GAMMA; the 'g77s6' block stamps
  the yaml value, GAMMA and the unchanged lambda. base_config_sha256 / yaml_sha256 stay the registration yaml's.
* run: the agent config loaded from the registry gets the same override after the stamped runtime overrides and
  before the planned-digest check and skrl's Runner (so skrl PPO's GAE and the step-3 time-limit bootstrap,
  reward += gamma x V(s) on truncated rows, both use agent._discount_factor = GAMMA); install_g44 / G46.install
  derives the v2.6.4 discounted penalty terms (H = min(ceil(1/(1-gamma)), N)) from plan['g46']['gamma'] = GAMMA
  (in C5 that object is superseded by the flat step-2 penalty, which does not depend on gamma); the record's
  agent_config.config is the overridden config; ppo_fix.json 'g46' carries GAMMA and 'g77s6_discount' the checks.
* guard (fail closed): after the runner is built, the skrl agent's _discount_factor must equal GAMMA, its _lambda
  the yaml lambda, plan['g46']['gamma'] and the superseded penalty terms' gamma must equal GAMMA; re-checked at the
  end (completion check effective()).
Pure Python (no torch import).
"""
from __future__ import annotations

import math

G77S6_VERSION = "g77s6-discount-override-v1"
CLI_FLAG = "--g77s6-discount-factor"
FIELD = "discount_factor"
RULE = ("G77 step 6: the PPO discount factor is overridden by the single-purpose switch %s (agent.discount_factor "
        "only; registration yaml unchanged; lambda unchanged); the planned agent config, the g46 block, the skrl "
        "agent (GAE and time-limit bootstrap), the discounted penalty terms and the record all carry the same value"
        % CLI_FLAG)


class G77S6Error(ValueError):
    """The discount override is not acceptable (refused at preflight)."""


def parse(value):
    """The validated discount factor (float, 0 <= gamma < 1) from the switch text; raises G77S6Error."""
    if isinstance(value, bool) or value is None:
        raise G77S6Error("%s needs a number (got %r)" % (CLI_FLAG, value))
    if isinstance(value, str):
        text = value.strip()
        if not text:
            raise G77S6Error("%s is empty" % CLI_FLAG)
    else:
        text = value
    try:
        gamma = float(text)
    except (TypeError, ValueError):
        raise G77S6Error("%s must be a number (got %r)" % (CLI_FLAG, value)) from None
    if not math.isfinite(gamma):
        raise G77S6Error("%s must be finite (got %r)" % (CLI_FLAG, value))
    if not (0.0 <= gamma < 1.0):
        raise G77S6Error("%s must satisfy 0 <= gamma < 1 (got %r)" % (CLI_FLAG, value))
    return gamma


def gamma_for(yaml_gamma, override=None):
    """The discount a run uses: the yaml value without the switch, else the validated override."""
    return float(yaml_gamma) if override is None else parse(override)


def block(override, agent_cfg):
    """The preflight 'g77s6' block, or None when the switch is not set (C5 behaviour)."""
    if override is None:
        return None
    gamma = parse(override)
    agent = agent_cfg.get("agent") if isinstance(agent_cfg, dict) else None
    if not isinstance(agent, dict) or FIELD not in agent or "lambda" not in agent:
        raise G77S6Error("the registration yaml has no agent.discount_factor / agent.lambda")
    return {"version": G77S6_VERSION, "rule": RULE, "switch": CLI_FLAG, "switch_text": str(override),
            "field": "agent." + FIELD, "yaml_gamma": float(agent[FIELD]), "gamma": gamma,
            "lambda": float(agent["lambda"]), "lambda_changed": False}


def apply(agent_cfg, blk):
    """Set agent.discount_factor = blk['gamma'] in place (no-op for blk None); the yaml value must still be the one
    the preflight stamped."""
    if blk is None:
        return agent_cfg
    agent = agent_cfg["agent"]
    if float(agent[FIELD]) != blk["yaml_gamma"] or float(agent["lambda"]) != blk["lambda"]:
        raise G77S6Error("the agent config's discount / lambda (%r / %r) differ from the preflight yaml (%r / %r)"
                         % (agent[FIELD], agent["lambda"], blk["yaml_gamma"], blk["lambda"]))
    agent[FIELD] = blk["gamma"]
    return agent_cfg


def _agent_value(agent, attribute, key):
    """skrl PPO keeps cfg['discount_factor'] / cfg['lambda'] as _discount_factor / _lambda (ppo.py __init__)."""
    if not hasattr(agent, attribute):
        raise G77S6Error("the skrl agent has no %s (cannot verify the discount it uses)" % attribute)
    value = float(getattr(agent, attribute))
    cfg = getattr(agent, "cfg", None)
    if isinstance(cfg, dict) and key in cfg and float(cfg[key]) != value:
        raise G77S6Error("agent.cfg[%r] = %r differs from agent.%s = %r" % (key, cfg[key], attribute, value))
    return value


class Guard:
    """Fail-closed consistency check of every place that uses the discount in a running trainer."""

    def __init__(self, blk, plan, g44):
        self.blk, self.plan, self.g44 = blk, plan, g44
        self.agent = None
        self.at_install = None

    def _terms(self):
        """The v2.6.4 discounted penalty terms the trainer derived (superseded in C5 by the step-2 flat penalty)."""
        fp = self.g44.get("failure_replaced", self.g44.get("failure"))
        terms = getattr(fp, "terms", None)
        return terms if isinstance(terms, dict) else None

    def snapshot(self):
        terms = self._terms()
        return {"agent_discount_factor": _agent_value(self.agent, "_discount_factor", FIELD),
                "agent_lambda": _agent_value(self.agent, "_lambda", "lambda"),
                "g46_gamma": float(self.plan["g46"]["gamma"]),
                "penalty_terms_gamma": None if terms is None else float(terms["gamma"]),
                "penalty_terms_H": None if terms is None else int(terms["H"]),
                "penalty_terms_H_uncapped": None if terms is None else int(terms["H_uncapped"]),
                "penalty_terms_N": None if terms is None else int(terms["N"]),
                "time_limit_bootstrap": bool(getattr(self.agent, "_time_limit_bootstrap", False))}

    def problems(self, snap):
        g, out = self.blk["gamma"], []
        for key in ("agent_discount_factor", "g46_gamma", "penalty_terms_gamma"):
            if snap[key] != g:
                out.append("%s %r != %r" % (key, snap[key], g))
        run = self.blk.get("lambda_run", self.blk["lambda"])     # lambda_run: only with A11 vessel_scale on (WAM-V)
        if snap["agent_lambda"] != run:
            out.append("agent_lambda %r != %s lambda %r"
                       % (snap["agent_lambda"], "vessel_scale" if "lambda_run" in self.blk else "yaml", run))
        return out

    def attach(self, agent):
        self.agent = agent
        snap = self.snapshot()
        bad = self.problems(snap)
        if bad:
            raise G77S6Error("discount override not consistent at install: %s" % "; ".join(bad))
        self.at_install = snap
        return self

    def summary(self):
        try:
            end = self.snapshot()
            bad = self.problems(end)
        except Exception as exc:  # noqa: BLE001 - recorded; effective() then fails the completion check
            end, bad = None, ["%s: %s" % (type(exc).__name__, exc)]
        return dict(self.blk, at_install=self.at_install, at_end=end, problems=bad, consistent=not bad,
                    penalty_in_force=("C5 step-2 flat penalty (ppo_penalty_g77c), independent of gamma; the "
                                      "discounted terms above are derived with the overridden gamma but superseded"))


def install(agent, plan, g44):
    """None without the switch; else the attached Guard (raises on any inconsistency)."""
    blk = plan.get("g77s6")
    if blk is None:
        return None
    return Guard(blk, plan, g44).attach(agent)


def effective(fix):
    """Completion check: ppo_fix.json carries a consistent g77s6_discount entry."""
    entry = fix.get("g77s6_discount") or {}
    return entry.get("consistent") is True and not entry.get("problems")
