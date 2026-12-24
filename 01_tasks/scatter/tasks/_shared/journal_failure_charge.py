"""G77 D26 task reward version 2 of path_following / station_keeping / path_hazard: the TASK-SIDE FAILURE CHARGE
(work/reward_audit_20261112/PROPOSAL_remaining_reward_fixes_20261113.md item 1.1; owner rule 2026-11-12: a reward fix
is a task-version bump that applies to every method). Pure Python + torch, no simulator import; pure ASCII.

The version is the journal cfg field ``journal_reward_version`` of these three tasks (1 = the released reward,
unchanged; legacy cfgs never carry the field and always run version 1). The family env calls ``bind(env, mode)`` once,
at the end of its journal init (after its own hook binding); version 1 binds nothing and the env runs its released
reward code path bit for bit. Version 2 wraps the env's CURRENT ``_get_rewards`` binding (instance attribute):

  mode "plain"    (path_following, station_keeping: their rewards carry no failure term)
                  reward = where(failure, reward_v1 - CHARGE, reward_v1)
  mode "contact"  (path_hazard: its reward charges the CURRENT-pose contact entry / dwell; like hazard_nav v2 H1)
                  reward = reward_v1 + P x entry + D x dwell - P x failure, P = cfg.reward_contact_entry_penalty,
                  D = cfg.reward_contact_dwell_penalty (the current-pose entry / dwell terms are taken back out, ONE
                  charge P on the failure step); _ep_contact_entries counts the CHARGED endings (charge - entry)

``failure`` = the rows whose contract code published THIS step (env.termination_reason; DirectRLEnv order: dones ->
rewards -> reset) is in CHARGED_CODES = (2 collision, 4 out of bounds, 5 failure, 6 capsize, 7 sinking, 8 airborne).
Code 9 (non_finite_state) is NOT charged by the task: its reward is non-finite whatever the task adds; the training
wrapper's code-9 rule replaces it (train_journal_ppo.py CODE9_RULE) and prices it, exactly as under version 1. Timeout
(3) and success (1) are never charged. CHARGE = 25.0 (= the hazard_nav / path_hazard reward_contact_entry_penalty and
the G77 step-2 flat target, scripts/ppo_penalty_g77c.py GENERIC_TARGET).

Records on the env (read by scripts/ppo_task_versions_g77s26.py and scripts/ppo_penalty_g77c.py, never the name of
_get_rewards, which the G77C wrapper replaces): _jfail_version, _jfail_mode, _jfail_charge_value, _jfail_charges
(per-row cumulative count of charged rows, long; the G77C v4 counter for path_following / station_keeping),
_jfail_rows (tensor scalar, all charged rows), _jfail_calls (python int, runs of the version-2 reward),
_journal_reward_binding ('legacy' / 'failure-charge-v2').

Effect under PPO recipe C5 (G77C flat penalty): path_following / station_keeping rows are bit-identical to version 1
(the wrapper gave exactly -25 to every failure row, the task now does and the wrapper tops up 0); path_hazard failure
rows the version-1 env had already charged go from -26 (entry -25, dwell -1) to -25; current-pose contact rows that do
not end the episode lose their entry / dwell charge. Every other row is unchanged.
"""
from __future__ import annotations

import math

CFG_FIELD = "journal_reward_version"
TASKS = ("path_following", "station_keeping", "path_hazard")
MODES = {"path_following": "plain", "station_keeping": "plain", "path_hazard": "contact"}
VERSIONS = {
    1: "the released journal reward (no task-side failure term; path_hazard: current-pose contact entry / dwell)",
    2: "G77 D26: task-side failure charge, -25 once on the step the contract ends the episode with code 2, 4, 5, 6, "
       "7 or 8 (path_hazard: replaces the current-pose contact entry / dwell terms); timeout / success / code 9 not "
       "charged",
}
CHARGED_CODES = (2, 4, 5, 6, 7, 8)
CHARGE = 25.0
BINDING_LEGACY = "legacy"
BINDING_V2 = "failure-charge-v2"


def check_version(cfg, task=None):
    """The validated version (int) of ``cfg`` (1 when the field is absent); ValueError otherwise (fail closed).
    Version 2 is defined for journal cfgs (journal_contract_version 2) of TASKS only."""
    value = getattr(cfg, CFG_FIELD, 1)
    if isinstance(value, bool) or not isinstance(value, int) or value not in VERSIONS:
        raise ValueError("%s must be one of %s (got %r)" % (CFG_FIELD, sorted(VERSIONS), value))
    task = getattr(cfg, "journal_task", None) if task is None else task
    if value != 1:
        if getattr(cfg, "journal_contract_version", None) != 2:
            raise ValueError("%s=%d is defined for journal cfgs only" % (CFG_FIELD, value))
        if task not in TASKS:
            raise ValueError("%s=%d (failure charge) is defined for %s, not %r"
                             % (CFG_FIELD, value, " / ".join(TASKS), task))
    return int(value)


def _failure_mask(env, codes_t):
    codes = getattr(env, "termination_reason", None)
    if codes is None:
        raise RuntimeError("the env published no termination codes before _get_rewards (DirectRLEnv order)")
    import torch
    codes = torch.as_tensor(codes).to(codes_t.device).reshape(-1)
    if codes.numel() != int(env.num_envs):
        raise RuntimeError("termination_reason has %d rows, the env %d" % (codes.numel(), int(env.num_envs)))
    return (codes.unsqueeze(-1) == codes_t).any(-1)


def bind(env, mode):
    """Called once by the family env at the end of its journal init. Version 1: records only. Version 2: wraps the
    env's current _get_rewards binding (see the module docstring)."""
    import torch

    if mode not in ("plain", "contact"):
        raise ValueError("unknown failure-charge mode %r" % (mode,))
    cfg = env.cfg
    task = getattr(cfg, "journal_task", None)
    version = check_version(cfg, task)
    if task not in TASKS or MODES[task] != mode:
        raise ValueError("failure-charge mode %r is not the mode of task %r" % (mode, task))
    n, device = int(env.num_envs), env.device
    env._jfail_version = version
    env._jfail_mode = mode
    env._jfail_charges = torch.zeros(n, dtype=torch.long, device=device)
    env._jfail_rows = torch.zeros((), dtype=torch.long, device=device)
    env._jfail_calls = 0
    env._journal_reward_binding = BINDING_LEGACY
    if mode == "plain":
        charge = CHARGE
    else:
        charge = float(cfg.reward_contact_entry_penalty)
        dwell_pen = float(cfg.reward_contact_dwell_penalty)
        if not (math.isfinite(charge) and charge == CHARGE):
            raise ValueError("path_hazard reward_contact_entry_penalty must be %.1f for the failure charge (got %r)"
                             % (CHARGE, charge))
        if not math.isfinite(dwell_pen):
            raise ValueError("reward_contact_dwell_penalty must be finite")
    env._jfail_charge_value = charge
    if version == 1:
        return env
    inner = env._get_rewards
    if not callable(inner):
        raise RuntimeError("the env has no callable _get_rewards to wrap")
    codes_t = torch.tensor(CHARGED_CODES, dtype=torch.long, device=device)

    if mode == "plain":
        def get_rewards_v2():
            reward = inner()
            failure = _failure_mask(env, codes_t).to(reward.device)
            env._jfail_charges += failure.to(env._jfail_charges.dtype)
            env._jfail_rows += failure.sum()
            env._jfail_calls += 1
            return torch.where(failure.reshape(reward.shape), reward - charge, reward)
    else:
        def get_rewards_v2():
            before = env._contact_prev.clone()
            reward = inner()
            now = env._contact_prev
            entry = (now & ~before).to(reward.dtype)
            dwell = now.to(reward.dtype)
            failure = _failure_mask(env, codes_t).to(reward.device)
            fail = failure.to(reward.dtype)
            env._ep_contact_entries += (fail - entry).to(env._ep_contact_entries.dtype)
            env._jfail_charges += failure.to(env._jfail_charges.dtype)
            env._jfail_rows += failure.sum()
            env._jfail_calls += 1
            return reward + charge * entry + dwell_pen * dwell - charge * fail

    get_rewards_v2.g77s26_failure_charge = True
    env._get_rewards = get_rewards_v2
    env._journal_reward_binding = BINDING_V2
    return env
