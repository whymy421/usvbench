"""G77 step 1 (plan NC 76 section 6, owner-approved order 2026-11-06): the KL-adaptive learning-rate scheduler
steps AT MOST ONCE per PPO update. DEV CANDIDATE on top of v2.6.6 (2c04042a7a99-64e5932b737f); training only.

Why: skrl 1.4.3 PPO._update (skrl/agents/torch/ppo/ppo.py, the epoch loop at line 438) calls
self.scheduler.step(kl) at the END OF EVERY LEARNING EPOCH (line 528), so with learning_epochs = 8 the yaml
KLAdaptiveLR (lr_factor 1.5) can divide the learning rate by up to 1.5^8 = 25.6 in one update; the 10-13 G46 runs
reached ~2e-6 by 10 % of the budget.

What changes (nothing else): the instance attribute ``agent.scheduler.step`` is replaced by a deferring step that
only RECORDS the KL value skrl passes after each epoch; when the last epoch of the update has reported
(agent._learning_epochs calls), the ORIGINAL KLAdaptiveLR.step is called ONCE with the MEAN of the update's
per-epoch KL values (= skrl's own per-epoch mean-over-minibatches KL, averaged over the epochs of this update).
The scheduler object stays a KLAdaptiveLR (ppo.py line 522 isinstance check), with the yaml's kl_threshold, factors,
min_lr 1e-6 and max_lr 1e-2 unchanged: no floor, no fixed learning rate. An outer wrapper of agent._update checks
that every update reported exactly learning_epochs KL values and stepped exactly once (else G77Error: the run
stops as an infrastructure failure, never silently), and appends one row per update to <out>/g77_lr_per_update.csv:
update, timestep, lr_before, lr_after, decision (down / up / same), kl_mean (the value stepped on), kl_first,
kl_last, kl_max, n_kl. Pure Python except float() of the KL tensors skrl passes.
"""
from __future__ import annotations

import hashlib
import math
from pathlib import Path

G77_VERSION = "g77-lr-once-per-update-v1"
CSV_NAME = "g77_lr_per_update.csv"
CSV_HEADER = "update,timestep,lr_before,lr_after,decision,kl_mean,kl_first,kl_last,kl_max,n_kl"
LR_WATCH = 1.0e-5          # the pre-registered pass line (predictions): the learning rate never drops below this
RULE = ("G77 step 1: skrl PPO calls the KLAdaptiveLR step after every learning epoch; here the per-epoch KL values "
        "of an update are recorded and the yaml KLAdaptiveLR steps ONCE per update, on their mean, after the last "
        "epoch (kl_threshold, factors, min_lr, max_lr as in the registration yaml; no floor, no fixed rate)")


class G77Error(RuntimeError):
    """The once-per-update scheduler cannot be installed or an update broke its contract."""


def block():
    """The preflight 'g77' block (stamped next to the v2.6.4 'g46' block)."""
    return {"version": G77_VERSION, "rule": RULE, "csv": CSV_NAME, "lr_watch": LR_WATCH,
            "base_release": "2c04042a7a99-64e5932b737f (v2.6.6)",
            "skrl_call_site": "skrl 1.4.3 agents/torch/ppo/ppo.py: epoch loop line 438, scheduler.step(kl) line 528"}


class OncePerUpdateKL:
    def __init__(self, out, timestep_getter):
        self.out = Path(out)
        self.timestep_getter = timestep_getter
        self.agent = None
        self.scheduler = None
        self.real_step = None
        self.epochs = None
        self.inside = False
        self.kls = []
        self.steps_this_update = 0
        self.updates = 0
        self.real_steps = 0
        self.decisions = {"down": 0, "up": 0, "same": 0}
        self.lr_first = self.lr_min = self.lr_max = self.lr_last = None
        self.below_watch_updates = 0
        self.first_below_watch = None
        self.csv = None

    # -- install
    def attach(self, agent):
        sched = getattr(agent, "scheduler", None)
        if sched is None or type(sched).__name__ != "KLAdaptiveLR" or not hasattr(sched, "min_lr"):
            raise G77Error("the agent has no KLAdaptiveLR scheduler (got %r)" % (type(sched).__name__,))
        epochs = getattr(agent, "_learning_epochs", None)
        if isinstance(epochs, bool) or not isinstance(epochs, int) or epochs < 1:
            raise G77Error("agent._learning_epochs must be a positive integer (got %r)" % (epochs,))
        update = getattr(agent, "_update", None)
        if not callable(update):
            raise G77Error("the agent has no _update")
        if "step" in vars(sched):
            raise G77Error("the scheduler step is already replaced (installed twice?)")
        self.agent, self.scheduler, self.epochs = agent, sched, int(epochs)
        self.real_step = sched.step                      # bound KLAdaptiveLR.step
        sched.step = self.deferred_step                  # instance attribute; isinstance(sched, KLAdaptiveLR) kept
        me = self

        def once_update(*args, **kwargs):
            me.begin()
            result = update(*args, **kwargs)
            me.end()
            return result

        agent._update = once_update
        self.csv = open(self.out / CSV_NAME, "w", encoding="ascii", newline="\n")
        self.csv.write(CSV_HEADER + "\n")
        self.csv.flush()
        return self

    def lr(self):
        return float(self.agent.optimizer.param_groups[0]["lr"])

    # -- per update
    def begin(self):
        if self.inside:
            raise G77Error("nested PPO update")
        self.inside = True
        self.kls = []
        self.steps_this_update = 0
        self.lr_before = self.lr()

    def deferred_step(self, kl=None, epoch=None):
        if not self.inside:
            raise G77Error("scheduler.step called outside a PPO update")
        if epoch is not None:
            raise G77Error("scheduler.step called with an epoch argument")
        value = float(kl) if kl is not None else float("nan")
        self.kls.append(value)
        if len(self.kls) == self.epochs:
            finite = [k for k in self.kls if math.isfinite(k)]
            if len(finite) != len(self.kls):
                raise G77Error("non-finite KL in update %d: %r" % (self.updates + 1, self.kls))
            self.real_step(sum(finite) / len(finite))
            self.real_steps += 1
            self.steps_this_update += 1
        elif len(self.kls) > self.epochs:
            raise G77Error("more scheduler.step calls (%d) than learning epochs (%d) in one update"
                           % (len(self.kls), self.epochs))

    def end(self):
        self.inside = False
        if len(self.kls) != self.epochs or self.steps_this_update != 1:
            raise G77Error("update %d: %d KL values for %d epochs, %d scheduler steps (want exactly 1)"
                           % (self.updates + 1, len(self.kls), self.epochs, self.steps_this_update))
        self.updates += 1
        after = self.lr()
        decision = "down" if after < self.lr_before else ("up" if after > self.lr_before else "same")
        self.decisions[decision] += 1
        self.lr_first = self.lr_before if self.lr_first is None else self.lr_first
        self.lr_min = after if self.lr_min is None else min(self.lr_min, after)
        self.lr_max = after if self.lr_max is None else max(self.lr_max, after)
        self.lr_last = after
        if after < LR_WATCH:
            self.below_watch_updates += 1
            if self.first_below_watch is None:
                self.first_below_watch = {"update": self.updates, "timestep": int(self.timestep_getter())}
        mean = sum(self.kls) / len(self.kls)
        self.csv.write("%d,%d,%.9g,%.9g,%s,%.9g,%.9g,%.9g,%.9g,%d\n" % (
            self.updates, int(self.timestep_getter()), self.lr_before, after, decision, mean, self.kls[0],
            self.kls[-1], max(self.kls), len(self.kls)))
        self.csv.flush()

    def close(self):
        if self.csv is not None and not self.csv.closed:
            self.csv.close()

    def summary(self):
        self.close()
        path = self.out / CSV_NAME
        sha = hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else None
        return {"version": G77_VERSION, "rule": RULE, "learning_epochs": self.epochs, "updates": self.updates,
                "scheduler_steps": self.real_steps, "decisions": dict(self.decisions),
                "lr_first_before_update": self.lr_first, "lr_min_after_update": self.lr_min,
                "lr_max_after_update": self.lr_max, "lr_last": self.lr_last, "lr_watch": LR_WATCH,
                "updates_below_watch": self.below_watch_updates, "first_below_watch": self.first_below_watch,
                "csv": CSV_NAME, "csv_sha256": sha,
                "scheduler_min_lr": float(self.scheduler.min_lr) if self.scheduler is not None else None,
                "scheduler_max_lr": float(self.scheduler.max_lr) if self.scheduler is not None else None,
                "scheduler_kl_threshold": float(self.scheduler.kl_threshold) if self.scheduler is not None else None}


def install(agent, out, timestep_getter):
    return OncePerUpdateKL(out, timestep_getter).attach(agent)
