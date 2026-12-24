"""G77 step 3 (NC 76 section 6 step 3; controller go 2026-11-08): time-limit bootstrapping ON (a timeout is not
treated as death), on top of step 2 (1b + flat failure penalty). DEV CANDIDATE; training only.

skrl 1.4.3 implementation (verified on the 5070 install): PPO.__init__ reads cfg["time_limit_bootstrap"] into
self._time_limit_bootstrap (agents/torch/ppo/ppo.py:160); record_transition adds discount_factor x V(s_t) x truncated to
the (shaped) reward of every truncated row (ppo.py:298-299; V from the value net on the current state, inverse value
preprocessor, ppo.py:294-295) and GAE still cuts the trace at terminated | truncated (ppo.py:419). So bootstrapping
only acts on rows flagged TRUNCATED.
Our signal path: journal TIMEOUT (code 3) -> truncated, every other stop cause -> terminated
(tasks/_shared/termination_reason.py:140-150 from journal_contracts_v2.py:93 ends_as "truncated"); hazard_nav returns
(terminated, truncated) from journal_dones (hazard_nav_env.py _journal_get_dones); Isaac Lab DirectRLEnv.step returns
reset_terminated / reset_time_outs (isaaclab/envs/direct_rl_env.py:391, 418); skrl's Isaac Lab wrapper passes both
through (skrl/envs/wrappers/torch/isaaclab_envs.py:62-64).
What changes: agent._time_limit_bootstrap is set True on the instance (the registration yaml says False and stays
unchanged). A wiring guard wraps agent.record_transition and checks EVERY done row against the published journal
code: code 3 must arrive truncated and not terminated, every other done row terminated and not truncated; any
mismatch raises G77DError (the run stops; never trains on a mis-wired bootstrap). Counts go to ppo_fix.json.
"""
from __future__ import annotations

G77D_VERSION = "g77d-time-limit-bootstrap-v1"
TIMEOUT_CODE = 3
RULE = ("G77 step 3: skrl time_limit_bootstrap ON (agent._time_limit_bootstrap True): truncated rows (journal TIMEOUT, "
        "code 3) get reward += gamma x V(s_t) (skrl ppo.py:298-299); every done row is checked against its journal "
        "code (code 3 <-> truncated only)")


class G77DError(RuntimeError):
    pass


def block():
    return {"version": G77D_VERSION, "rule": RULE,
            "skrl": "agents/torch/ppo/ppo.py:160 (flag), :298-299 (reward += gamma V truncated), :419 (GAE dones)",
            "env": "termination_reason.py:140-150 (TIMEOUT -> truncated), direct_rl_env.py:391/418, "
                   "skrl isaaclab_envs.py:62-64"}


def _flat(x):
    try:
        return [float(v) for v in x.detach().reshape(-1).to("cpu").tolist()]
    except AttributeError:
        return [float(v) for v in x]


class Bootstrap:
    def __init__(self, base):
        self.base = base
        self.agent = None
        self.rows_done = self.rows_truncated = self.rows_timeout = 0
        self.mismatches = 0
        self.calls = 0

    def attach(self, agent):
        if not hasattr(agent, "_time_limit_bootstrap"):
            raise G77DError("the agent has no _time_limit_bootstrap (not skrl PPO 1.4.x)")
        if agent._time_limit_bootstrap is not False:
            raise G77DError("the registration yaml is expected to have time_limit_bootstrap False (got %r)"
                            % (agent._time_limit_bootstrap,))
        rt = getattr(agent, "record_transition", None)
        if not callable(rt):
            raise G77DError("the agent has no record_transition")
        agent._time_limit_bootstrap = True
        self.agent = agent
        me = self

        def checked(*args, **kwargs):
            me.check(kwargs.get("terminated"), kwargs.get("truncated"))
            return rt(*args, **kwargs)

        agent.record_transition = checked
        return self

    def codes(self):
        macro = getattr(self.base, "a11_macro_termination_codes", None)   # A11 decision hold: per-row latched codes
        if macro is not None:
            return [int(v) for v in macro]
        c = getattr(self.base, "termination_reason", None)
        if c is None:
            c = getattr(self.base, "episode_termination_reason", None)
        if c is None:
            raise G77DError("the env publishes no termination codes")
        return [int(v) for v in _flat(c)]

    def check(self, terminated, truncated):
        if terminated is None or truncated is None:
            raise G77DError("record_transition called without terminated / truncated keywords")
        self.calls += 1
        term, trunc = _flat(terminated), _flat(truncated)
        if not any(term) and not any(trunc):
            return
        codes = self.codes()
        for i, (a, b) in enumerate(zip(term, trunc)):
            if not (a or b):
                continue
            self.rows_done += 1
            self.rows_truncated += int(bool(b))
            is_to = codes[i] == TIMEOUT_CODE
            self.rows_timeout += int(is_to)
            ok = (bool(b) and not bool(a)) if is_to else (bool(a) and not bool(b))
            if not ok:
                self.mismatches += 1
                raise G77DError("bootstrap wiring mismatch: env row %d code %d terminated=%s truncated=%s"
                                % (i, codes[i], bool(a), bool(b)))

    def summary(self):
        return {"version": G77D_VERSION, "rule": RULE, "flag_after_install": bool(self.agent._time_limit_bootstrap)
                if self.agent else None, "record_calls": self.calls, "done_rows": self.rows_done,
                "truncated_rows": self.rows_truncated, "timeout_code_rows": self.rows_timeout,
                "mismatches": self.mismatches}


def install(agent, base):
    return Bootstrap(base).attach(agent)
