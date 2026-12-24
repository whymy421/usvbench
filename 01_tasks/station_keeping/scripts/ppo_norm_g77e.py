"""G77 step 4 (NC 76 section 6 step 4; controller go 2026-11-08): the state normaliser is NOT frozen (it keeps updating
for the whole budget, as skrl does by default), on top of step 2 (1b + flat failure penalty, no bootstrap). DEV
CANDIDATE; training only.

Mechanics: skrl RunningStandardScaler (resources/preprocessors/torch/running_standard_scaler.py) keeps running mean /
variance buffers (:53-55), returns clamp((x - mean) / (sqrt(var) + 1e-8), -5, 5) (:109-112), and is updated only when
called with train=True, which PPO._update does on epoch 0 of every update (agents/torch/ppo/ppo.py:453). The G44
NormaliserFreeze (scripts/ppo_training_fixes.py:266-306) wraps the scaler's forward and turns train=True into False
once the trainer passes 5 % of the budget. Here its warm-up is moved beyond the budget, so it never freezes; the
v2.6.4 completion check (ppo_final_g46.effective: 'unchanged_after_freeze') is replaced by G77E.effective (the
normaliser must have been updated after 5 % and never frozen).
Logged per update (<out>/g77e_norm_stats.csv): share of normalised observation elements at the +-5 clip, over all 42
dims, the 6 navigation dims, the 36 ray dims and each navigation dim, for the rollout the update learns from (an extra
train=False forward of the scaler on the act() states; no statistics change).
"""
from __future__ import annotations

import hashlib
from pathlib import Path

G77E_VERSION = "g77e-normaliser-not-frozen-v1"
CSV_NAME = "g77e_norm_stats.csv"
NAV_DIMS = 6
CLIP = 5.0
END_WINDOW = 30
RULE = ("G77 step 4: the RunningStandardScaler is never frozen (G44 NormaliserFreeze warm-up moved beyond the budget); "
        "share of normalised elements at +-5 logged per update")


class G77EError(RuntimeError):
    pass


def block(budget):
    return {"version": G77E_VERSION, "rule": RULE, "csv": CSV_NAME, "freeze_warmup_timesteps": int(budget) * 10 + 1,
            "clip": CLIP, "nav_dims": NAV_DIMS, "end_window_updates": END_WINDOW}


class NormStats:
    def __init__(self, out, timestep_getter):
        self.out = Path(out)
        self.timestep_getter = timestep_getter
        self.agent = None
        self.acc = None
        self.rows = []
        self.updates = 0
        self.csv = None
        self.count_at_5pct = None
        self.count_end = None

    def attach(self, agent, freeze, budget):
        sc = getattr(agent, "_state_preprocessor", None)
        if sc is None or not hasattr(sc, "running_mean") or not hasattr(sc, "clip_threshold"):
            raise G77EError("the agent has no RunningStandardScaler")
        if float(sc.clip_threshold) != CLIP:
            raise G77EError("clip threshold %r != 5" % (sc.clip_threshold,))
        if freeze is None or not hasattr(freeze, "warmup"):
            raise G77EError("no G44 NormaliserFreeze to disable")
        freeze.warmup = int(budget) * 10 + 1          # never reached: the scaler keeps updating
        self.freeze, self.budget, self.scaler, self.agent = freeze, int(budget), sc, agent
        act, update = agent.act, agent._update
        me = self

        def logged_act(states, *args, **kwargs):
            me.observe(states)
            return act(states, *args, **kwargs)

        def logged_update(*args, **kwargs):
            me.flush()
            return update(*args, **kwargs)

        agent.act = logged_act
        agent._update = logged_update
        self.csv = open(self.out / CSV_NAME, "w", encoding="ascii", newline="\n")
        self.csv.write("update,timestep,count,frac_clip_all,frac_clip_nav,frac_clip_rays,"
                       + ",".join("frac_clip_nav%d" % i for i in range(NAV_DIMS)) + "\n")
        self.csv.flush()
        return self

    def observe(self, states):
        import torch
        with torch.no_grad():
            z = self.scaler(states, train=False)
            c = (z.abs() >= CLIP - 1.0e-6).float()
            part = torch.cat([c[:, :NAV_DIMS].sum(0), c[:, NAV_DIMS:].sum().reshape(1),
                              torch.tensor([float(c.shape[0])], device=c.device)])
            self.acc = part if self.acc is None else self.acc + part

    def flush(self):
        if self.acc is None:
            return
        v = [float(x) for x in self.acc.detach().to("cpu").tolist()]
        self.acc = None
        n = v[-1]
        nav = v[:NAV_DIMS]
        rays = v[NAV_DIMS]
        dims = int(self.scaler.running_mean.numel())
        nr = dims - NAV_DIMS
        self.updates += 1
        t = int(self.timestep_getter())
        cnt = float(self.scaler.current_count)
        if self.count_at_5pct is None and t >= 0.05 * self.budget:
            self.count_at_5pct = cnt
        self.count_end = cnt
        row = [self.updates, t, cnt, (sum(nav) + rays) / (n * dims), sum(nav) / (n * NAV_DIMS), rays / (n * nr)] + \
            [x / n for x in nav]
        self.rows.append(row[3])
        self.csv.write("%d,%d,%.0f," % tuple(row[:3]) + ",".join("%.6g" % x for x in row[3:]) + "\n")
        self.csv.flush()

    def summary(self):
        if self.csv is not None and not self.csv.closed:
            self.csv.close()
        path = self.out / CSV_NAME
        end = self.rows[-END_WINDOW:]
        return {"version": G77E_VERSION, "rule": RULE, "updates_logged": self.updates,
                "frac_clip_all_end30": (sum(end) / len(end)) if end else None,
                "frac_clip_all_max": max(self.rows) if self.rows else None,
                "scaler_count_at_5pct": self.count_at_5pct, "scaler_count_end": self.count_end,
                "frozen": bool(getattr(self.freeze, "frozen", None)),
                "csv": CSV_NAME, "csv_sha256": hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else None}


def install(agent, out, timestep_getter, freeze, budget):
    return NormStats(out, timestep_getter).attach(agent, freeze, budget)


def effective(fix):
    """Completion check replacing ppo_final_g46.effective: LR log attached, the normaliser NEVER frozen and still
    updated after 5 % of the budget."""
    e = fix.get("g77e_norm") or {}
    return (fix["learning_rate_log"]["scheduler"] is not None and e.get("frozen") is False
            and fix["normaliser_freeze"]["frozen"] is False and e.get("scaler_count_end") is not None
            and e.get("scaler_count_at_5pct") is not None and e["scaler_count_end"] > e["scaler_count_at_5pct"])
