"""Journal harbour mission TASK REWARD versions (G77 step 17, task version bump; pure ASCII, no simulator import).

Owner rule 2026-11-12: a badly designed task reward is fixed in the TASK (it applies to every method) and the task
version is bumped. The reward version is an explicit field of the journal harbour cfg, ``harbour_reward_version``:
harbor_mission_env_cfg._journal_parent_post_init sets JOURNAL_DEFAULT_VERSION when the cfg carries none (an explicit
value - a class attribute, or the attribute set before the env is built - is kept), and HarborMissionEnv._journal_init
reads it (check_version; fail closed). Legacy (non-journal) cfgs never carry the field and always run version 1.

  1  the legacy reward, unchanged: HarborMissionEnv._get_rewards (harbor_mission_env.py, the F-base method) with the
     x-only clamped stage potential _phase_potential, the legacy three-condition dock test _dock_state, the contact
     entry charge on reward clearance < 0 and the contact dwell term.
  2  HarborMissionEnv._journal_get_rewards_v2 (audit work/reward_audit_20261112/AUDIT_harbour_mission.md, P1-P3):
     P1 (F1, F2) progress potential = minus the distance in metres from the vessel COM to the ACTIVE target (the
        active departure gate midpoint, the transit exit gate midpoint, the berth point: the target the observation
        aims at), no clamp, reward_progress_scale (20) per metre, both potentials of a step under the stage and gate
        index at step start (no reward is paid when the target switches);
     P2 (F3; controller correction 2026-11-12, the docking version-2 form) the dock pay is the PROGRESS of the
        contract's hold clock: B x (f_t - f_prev), f = clamp(contract dwell_s / hold_s, 0, 1) (the oracle's dwell,
        which runs only while the journal contract conjunction holds: entered through the opening, hull contained,
        distance, heading, speed, clean, valid), B = reward_dock_conjunction x required_hold_steps (3.0 x 300 = 900,
        the version-1 pay of a 5 s hold); f_prev = 0 at reset. A completed hold pays B in total (the last increment
        on the success step, beside the unchanged success bonuses); breaking the hold resets the clock and claws the
        pay back, so farming the condition is not paid; the legacy-only spot behind the slip pays 0. The 49-D
        observation's dwell channel is already the contract's f in journal mode (unchanged);
     P3 (F6) the task charges reward_contact_entry_penalty (25) ONCE on every row that terminates with a contract
        failure code (FAILURE_CODE_NAMES: collision incl. oracle-only collisions, out of bounds, failure, capsize,
        sinking, airborne, non-finite state); the deadline (timeout, truncated) and success are not charged; the
        contact entry / dwell terms of version 1 are not paid. The env sets its contact latch _contact_prev on the
        charged rows (the latch the trainer-side flat failure penalty ppo_penalty_g77c.ENV_CHARGE reads), so a
        failure costs exactly one charge in total under recipe C5 (no wrapper top-up).
     Everything else (barrier, ray field, milestones, stage bonus) is the version-1 formula. Observations, dones,
     contract results, pools and seeds do not depend on the version.
"""
from __future__ import annotations

CFG_FIELD = "harbour_reward_version"
LEGACY_VERSION = 1
JOURNAL_DEFAULT_VERSION = 2
VERSIONS = {
    1: "legacy harbour reward (x-only clamped stage potential, legacy dock test, contact entry/dwell on clearance)",
    2: "G77 step 17: P1 distance-to-active-target potential (20 per m), P2 dock pay = 900 x change of the contract "
       "hold-clock fraction (claw-back on a break), P3 one -25 charge per contract failure termination (timeout not "
       "charged)",
}
# journal_contracts_v2.TERMINATION_TABLE rows that end as 'terminated' and are not success (checked by the env)
FAILURE_CODE_NAMES = {2: "collision", 4: "out_of_bounds", 5: "failure", 6: "capsize", 7: "sinking", 8: "airborne",
                      9: "non_finite_state"}


def check_version(value):
    """The validated version (int); raises ValueError for a missing or unknown value (fail closed)."""
    if value is None:
        raise ValueError("journal harbour cfg carries no %s (built without the journal parent post-init?)"
                         % CFG_FIELD)
    if isinstance(value, bool) or not isinstance(value, int) or value not in VERSIONS:
        raise ValueError("%s must be one of %s (got %r)" % (CFG_FIELD, sorted(VERSIONS), value))
    return int(value)


def failure_codes(contracts):
    """The contract's failure termination codes (terminated, not success) from journal_contracts_v2; must equal
    FAILURE_CODE_NAMES (a drift of the contract table fails closed)."""
    table = {int(row.code): row for row in contracts.TERMINATION_TABLE}
    codes = sorted(code for code, row in table.items()
                   if row.ends_as == "terminated" and code != int(contracts.TerminationReason.SUCCESS))
    names = {code: table[code].name for code in codes}
    if names != FAILURE_CODE_NAMES:
        raise ValueError("journal_contracts_v2 failure codes %r differ from %r" % (names, FAILURE_CODE_NAMES))
    return tuple(codes)
