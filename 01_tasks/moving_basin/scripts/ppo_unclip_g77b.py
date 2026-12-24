"""G77 step 1b (controller 2026-11-06, after the G77 KL diagnostic): step 1 (KLAdaptiveLR once per update,
scripts/ppo_lr_once_g77.py) PLUS the standard PPO action handling (rl_games / RSL-RL): the policy samples from the
UNCLIPPED Gaussian, the memory stores the unclipped action and its log-probability, and only the environment clamps
to the action bounds. DEV CANDIDATE on top of v2.6.6; training only.

Why: skrl 1.4.3 GaussianMixin.act (skrl/models/torch/gaussian.py lines 142-149) clamps the sampled action when the
yaml says clip_actions: True and evaluates the UNCLIPPED Normal's density at the clamped value; with 37 % of the
policy means outside +-1 (G77 diagnostic, PF-BB-1001 at 26 %) those boundary log-probabilities sit deep in the tail,
97 % of the per-update KL came from clipped samples and the KL did not fall with the learning rate.

What changes: agent.policy._g_clip_actions is set False on the instance after the runner built the agent (the yaml
and the registration are unchanged; the evaluator still builds its policy from the yaml with clip_actions True).
Every journal env clamps the command itself before anything else reads it (tasks/_shared/journal_env_mixin.py
journal_pre_physics line 429: self._conditions.action_in(actions.clamp(-1.0, 1.0)); a NEW tensor, the stored action is
not modified), so no out-of-range command reaches the condition layer or the physics.
Logged per update (<out>/g77b_action_stats.csv): the share of policy-mean elements outside +-1, per dimension, the
share of sampled elements outside +-1 (clamped by the env), mean |mu| and the policy log-std, over the rollout that
the update learns from. Pure Python except torch reductions on the act() outputs (one host sync per rollout).
"""
from __future__ import annotations

import hashlib
from pathlib import Path

G77B_VERSION = "g77b-unclipped-policy-actions-v1"
CSV_NAME = "g77b_action_stats.csv"
CSV_HEADER = ("update,timestep,n,frac_mean_outside,frac_mean_outside_d0,frac_mean_outside_d1,frac_sample_outside,"
              "mean_abs_mu,log_std_d0,log_std_d1")
END_WINDOW = 30            # "at the end" = the mean over the last 30 updates (1 % of 3000)
END_LINE = 0.10            # pre-registered: share of policy means outside +-1 at the end < 10 %
RULE = ("G77 step 1b: GaussianMixin samples and scores UNCLIPPED actions (policy._g_clip_actions False); the memory "
        "stores the unclipped action and its log-probability; the env clamps to [-1, 1] (journal_env_mixin."
        "journal_pre_physics); plus step 1 (KLAdaptiveLR once per update)")


class G77BError(RuntimeError):
    pass


def block():
    return {"version": G77B_VERSION, "rule": RULE, "csv": CSV_NAME, "end_window_updates": END_WINDOW,
            "end_line_frac_mean_outside": END_LINE,
            "env_clamp": "tasks/_shared/journal_env_mixin.py:429 actions.clamp(-1.0, 1.0) before action_in"}


class Unclip:
    def __init__(self, out, timestep_getter):
        self.out = Path(out)
        self.timestep_getter = timestep_getter
        self.agent = None
        self.acc = None
        self.updates = 0
        self.rows = []
        self.csv = None

    def attach(self, agent):
        pol = getattr(agent, "policy", None)
        if pol is None or not hasattr(pol, "_g_clip_actions"):
            raise G77BError("the policy is not a skrl GaussianMixin (no _g_clip_actions)")
        self.already_unclipped = pol._g_clip_actions is False     # step 5: station_keeping yaml has clip_actions False
        if pol._g_clip_actions not in (True, False):
            raise G77BError("unexpected policy _g_clip_actions %r" % (pol._g_clip_actions,))
        act, update = getattr(agent, "act", None), getattr(agent, "_update", None)
        if not callable(act) or not callable(update):
            raise G77BError("the agent has no act / _update")
        pol._g_clip_actions = False
        self.agent = agent
        me = self

        def logged_act(*args, **kwargs):
            out = act(*args, **kwargs)
            me.observe(out)
            return out

        def logged_update(*args, **kwargs):
            me.flush()
            return update(*args, **kwargs)

        agent.act = logged_act
        agent._update = logged_update
        self.csv = open(self.out / CSV_NAME, "w", encoding="ascii", newline="\n")
        self.csv.write(CSV_HEADER + "\n")
        self.csv.flush()
        return self

    def observe(self, out):
        import torch
        actions, _, outputs = out
        mu = outputs.get("mean_actions") if isinstance(outputs, dict) else None
        if mu is None:
            raise G77BError("policy act() returned no mean_actions")
        with torch.no_grad():
            mo = (mu.abs() > 1.0).float()
            part = torch.stack([mo.mean() * mo.shape[0], mo[:, 0].sum(), mo[:, -1].sum(),
                                (actions.abs() > 1.0).float().mean() * mo.shape[0], mu.abs().mean() * mo.shape[0],
                                torch.tensor(float(mo.shape[0]), device=mu.device)])
            self.acc = part if self.acc is None else self.acc + part

    def flush(self):
        if self.acc is None:
            return
        v = [float(x) for x in self.acc.detach().to("cpu").tolist()]
        self.acc = None
        n = v[5]
        self.updates += 1
        ls = getattr(self.agent.policy, "_g_log_std", None)
        ls = [float(x) for x in ls.detach().reshape(-1)[:2].to("cpu").tolist()] if ls is not None else [float("nan")] * 2
        row = (self.updates, int(self.timestep_getter()), int(n), v[0] / n, v[1] / n, v[2] / n, v[3] / n, v[4] / n,
               ls[0], ls[-1])
        self.rows.append(row[3])
        self.csv.write("%d,%d,%d,%.6g,%.6g,%.6g,%.6g,%.6g,%.6g,%.6g\n" % row)
        self.csv.flush()

    def summary(self):
        if self.csv is not None and not self.csv.closed:
            self.csv.close()
        path = self.out / CSV_NAME
        end = self.rows[-END_WINDOW:]
        return {"version": G77B_VERSION, "rule": RULE, "updates_logged": self.updates,
                "frac_mean_outside_end": (sum(end) / len(end)) if end else None, "end_window_updates": END_WINDOW,
                "end_line": END_LINE, "frac_mean_outside_first": self.rows[0] if self.rows else None,
                "frac_mean_outside_max": max(self.rows) if self.rows else None,
                "policy_clip_actions_after_install": bool(self.agent.policy._g_clip_actions) if self.agent else None,
                "registration_policy_already_unclipped": getattr(self, "already_unclipped", None),
                "csv": CSV_NAME, "csv_sha256": hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else None}


def install(agent, out, timestep_getter):
    return Unclip(out, timestep_getter).attach(agent)
