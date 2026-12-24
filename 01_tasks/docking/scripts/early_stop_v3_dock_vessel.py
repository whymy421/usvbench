"""Docking auto early-stop v3 on another vessel (WAM-V conversion 12-21): REPORT ONLY, never stops a run.
Pure standard library. The rule is the small boat's signed module (early_stop_v3_dock43.py, passed in as es3, unchanged);
its step counts (check A 12000, check B 16000, window 4000 = 375 / 500 / 125 updates of 32 steps) are converted by the
number of updates: every step of the run is read as step x 32 / rollouts before the rule sees it. Episode counts and the
shares need no conversion; the env books the route share by PROGRESS_BY_S x the run-time ratio (107 s on the WAM-V)."""
SMALL_ROLLOUTS = 32
SMALL_CHECKS = {"check_a": 12000, "check_b": 16000, "window": 4000, "budget": 24000}


def steps(rollouts):
    """The small boat's step counts at ``rollouts`` steps per update (whole updates, exact)."""
    return {k: v // SMALL_ROLLOUTS * int(rollouts) for k, v in SMALL_CHECKS.items()}


def decide(es3, es2, curves, step_now, hist, done, rollouts):
    """es3.decide on the converted steps. A STOP becomes 'REPORT' (the run goes on); its check is returned as done so it is
    reported once. The detail's step numbers are the small boat's; 'run_step' / 'run_checks' are this run's."""
    if (es3.CHECK_A, es3.CHECK_B, es3.WINDOW) != tuple(SMALL_CHECKS[k] for k in ("check_a", "check_b", "window")):
        raise ValueError("the rule module's checks are not the small boat's: %r" % ((es3.CHECK_A, es3.CHECK_B, es3.WINDOW),))
    f = SMALL_ROLLOUTS / float(rollouts)
    small = {tag: [(s * f, v) for s, v in pts] for tag, pts in curves.items()}
    verdict, detail, passed = es3.decide(es2, small, step_now * f, [(s * f, b) for s, b in hist], done)
    detail = dict(detail, run_step=step_now, run_checks=steps(rollouts), report_only=True)
    if verdict == "STOP":
        return "REPORT", dict(detail, small_boat_rule="STOP"), detail["check"]
    return verdict, detail, passed
