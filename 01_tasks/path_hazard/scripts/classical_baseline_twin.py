"""Calm-twin controller identity of scripts/classical_baseline.py (CPU-importable, no Isaac).

Owner decision 2026-11-28 (史进): the journal path following PID carries the intruder (dynamic) and the appearing
obstacle in the main table. Its evaluator, classical_baseline.py (run_cell.JOURNAL_CLASSICAL_BY_CARRIER
"path_following" -> JOURNAL_AVOID_BASELINE), now plans the calm twin like classical_planner_pid.py / eval_mppi.py /
eval_v6_frozen.py (g77dev_32 stage 1d, owner decision 15): the calm cell records <out minus .json>.calm_twin.json, a
live state-anchored hazard cell places on it (--calm-twin). Before this wiring a live hazard cell of this evaluator
got eval_protocol._calm_twin_default's plan "not planned" (class 4 twin_refused:twin_not_planned_by_evaluator: no
hazard placed) and its calm cell wrote no sidecar. The same evaluator serves station keeping and docking: their calm
cells now write a twin too (the main-table rule gives them no hazard cell). The controller itself is unchanged.

The identity block (eval_protocol.controller_identity) must be equal for the calm and the hazard cell of one
controller: it holds the certificate controller name (journal_avoidance.CONTROLLER_NAMES), the evaluator file, the
controller-defining options of the command line (mode, resolved journal hold mode, --slow-radius, --dist-scale) and
the wiring stamp TWIN_WIRING.
"""
from __future__ import annotations

TWIN_WIRING = "classical_baseline_calm_twin_v1"      # owner 2026-11-28; bump on any change of the identity below


def controller_identity_for(mode, args, evaluator):
    """controller_identity(...) of a classical_baseline.py cell. ``mode``: the journal task mode (path_follow /
    station_keep / docking, classical_baseline.JOURNAL_TASK_MODES) or None (legacy id: plan_calm_twin ignores the
    block). Raises ValueError for a hold mode the journal law refuses (classical_baseline turns it into parser.error,
    as its own later resolution does)."""
    from eval_protocol import controller_identity
    import journal_avoidance as ja

    if mode in ja.CONTROLLER_NAMES:
        name = ja.CONTROLLER_NAMES[mode]
        hold_mode = ja.journal_hold_mode(mode, getattr(args, "hold_mode", None))
    else:                                            # not a journal baseline task: plan_calm_twin returns None
        name = "los_pid"
        hold_mode = getattr(args, "hold_mode", None)
    return controller_identity(name, evaluator, {
        "mode": mode, "hold_mode": hold_mode, "slow_radius": getattr(args, "slow_radius", None),
        "dist_scale": getattr(args, "dist_scale", None), "twin_wiring": TWIN_WIRING})
