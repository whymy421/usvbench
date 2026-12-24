"""G77 D26 (DEV CANDIDATE: the merged main-table tree): the TASK VERSIONS of one training run - selection, record and
fail-closed checks, for every journal task (pure ASCII; no simulator import).

Owner rules: a reward (or wall / observation) fix is a TASK version bump that applies to every method; the main table
uses one generic learner recipe (C5); the versions are part of the task and are computed by tasks/, never by the
trainer. This module only (a) states which version of each task-version field the run uses, (b) sets the env cfg fields
BEFORE the training pools and make_env (the pools build scenarios at the wall version), exactly as any other method's
launcher would, and (c) checks after make_env AND after the G77C flat-penalty wrapper (lesson of the D23 smoke: that
wrapper replaces env._get_rewards) that the env runs those versions, through records the env keeps itself.

It replaces the five single-purpose switch modules of the source trees (merge record work/g77dev_26/MERGE_NOTES.md):
  D17 ppo_task_reward_g77s17 (harbour reward version, recording only)  -> field harbour_reward_version
  D18 ppo_dock_reward_g77s18 (--g77s18-dock-reward-version 2|3)       -> --g77s26-reward-version on docking
  D20 ppo_task_reward_g77s20 (--g77s20-task-reward-version 3)         -> --g77s26-reward-version 3 on ring / fortress
  D23 ppo_task_options_g77s23 (--g77s23-task-reward-version 4|5, --g77s23-obs-version 2)
                                                                     -> --g77s26-reward-version 4|5, --g77s26-obs-version 2
  D24 ppo_task_options_g77s24 (--g77s24-task-reward-version 4|5, --g77s24-wall-version 2)
                                                                     -> --g77s26-reward-version 4|5, --g77s26-wall-version 2
Switches (each optional; unset = the task's class default in tasks/_shared/journal_runtime_cfg_v2.py, harbour:
harbor_mission_env_cfg journal post-init):
  --g77s26-reward-version V   the task's reward version (table TASKS below; hazard_nav: also sets
                              reward_progress_geodesic = (V != 1): version 1 is the released straight-line progress)
  --g77s26-wall-version V     ring / fortress only: 1 journal pillar walls, 2 overlapping pillars (D24)
  --g77s26-obs-version V      ring / fortress only: 1 released rays, 2 sealed slits on the observation rays (D23)
The preflight ALWAYS carries the block 'g77s26' for a journal task (the version values that will run, the class
defaults, the D16 values, the evaluation route); the release block of preflight.json and of training_record.json
carries 'task_versions' (= the block's values; the record's field set is unchanged, so the v2.6.6 / v2.6.7 tools read
it); ppo_fix.json carries 'g77s26_task_versions' (the env's own records and counters) and the completion check
effective() fails a completed run whose env did not run the stated versions.
"""
from __future__ import annotations

G77S26_VERSION = "g77s26-task-versions-v1"
CLI_REWARD = "--g77s26-reward-version"
CLI_WALL = "--g77s26-wall-version"
CLI_OBS = "--g77s26-obs-version"
SWITCHES = {"reward": CLI_REWARD, "wall": CLI_WALL, "obs": CLI_OBS}
HAZ = "hazard_nav"
_HAZ_REWARD_RF = ("journal_reward_version", (1, 2, 3, 4, 5))
_HAZ_REWARD = ("journal_reward_version", (1, 2, 4))
_WALL = ("hazard_wall_version", (1, 2))
_OBS = ("hazard_obs_version", (1, 2))
# task -> (carrier, {key: (cfg field, allowed values, merged-tree class default, g77dev_16 value)})
# The class defaults are the controller's main-table proposal of 2026-11-14 (VERSION_TABLE.md); configure() refuses a
# run whose env cfg does not carry exactly these defaults before the switch (a stale table fails closed).
TASKS = {
    "reach": (HAZ, {"reward": _HAZ_REWARD + (1, 1)}),
    "scatter": (HAZ, {"reward": _HAZ_REWARD + (1, 1)}),
    "forced_crossing": (HAZ, {"reward": _HAZ_REWARD + (1, 1)}),
    "moving_basin": (HAZ, {"reward": _HAZ_REWARD + (1, 1)}),
    "iceberg": (HAZ, {"reward": _HAZ_REWARD + (4, 1)}),
    "ring": (HAZ, {"reward": _HAZ_REWARD_RF + (4, 1), "wall": _WALL + (1, 1), "obs": _OBS + (1, 1)}),
    "fortress": (HAZ, {"reward": _HAZ_REWARD_RF + (4, 1), "wall": _WALL + (1, 1), "obs": _OBS + (1, 1)}),
    "docking": ("docking", {"reward": ("docking_reward_version", (1, 2, 3), 3, 1)}),
    "harbour_mission": ("harbor_mission", {"reward": ("harbour_reward_version", (1, 2), 2, 1)}),
    "path_following": ("path_following", {"reward": ("journal_reward_version", (1, 2), 2, 1)}),
    "station_keeping": ("station_keeping", {"reward": ("journal_reward_version", (1, 2), 2, 1)}),
    "path_hazard": ("path_hazard", {"reward": ("journal_reward_version", (1, 2), 2, 1)}),
}
DESCRIPTION = {
    (HAZ, "reward", 1): "hazard_nav reward version 1 (released: straight-line progress, current-pose contact entry / "
                        "dwell charge)",
    (HAZ, "reward", 2): "hazard_nav reward version 2 (D19 / D20: H1 one -25 on collision / out-of-bounds endings, H2 "
                        "geodesic progress denominator)",
    (HAZ, "reward", 3): "hazard_nav reward version 3 (D20: version 2 + gate-pass milestone 25 per sealed ring)",
    (HAZ, "reward", 4): "hazard_nav reward version 4 (D23: version 2 with the geodesic progress potential held on "
                        "fallback cells)",
    (HAZ, "reward", 5): "hazard_nav reward version 5 (D23: version 3 with the progress hold)",
    (HAZ, "wall", 1): "ring / fortress wall version 1 (journal pillar walls)",
    (HAZ, "wall", 2): "ring / fortress wall version 2 (D24: overlapping pillars, the gate is the only opening; new "
                      "layouts, pools and geometry digest)",
    (HAZ, "obs", 1): "hazard_nav observation version 1 (released 36-ray block)",
    (HAZ, "obs", 2): "hazard_nav observation version 2 (D23: slits narrower than the beam sealed on the observation "
                     "rays)",
    ("docking", "reward", 1): "docking reward version 1 (released reward, 42-D observation)",
    ("docking", "reward", 2): "docking reward version 2 (D18: hold paid as hold-clock progress + success payment; "
                              "observation + [entered latch, hold fraction] = 44-D)",
    ("docking", "reward", 3): "docking reward version 3 (D18: version 2 + distance paid as progress; 44-D)",
    ("harbor_mission", "reward", 1): "harbour reward version 1 (released)",
    ("harbor_mission", "reward", 2): "harbour reward version 2 (D17: distance-to-active-target progress, hold-clock "
                                     "dock pay with claw-back, -25 once per contract failure)",
    ("path_following", "reward", 1): "path_following reward version 1 (released; no failure term)",
    ("path_following", "reward", 2): "path_following reward version 2 (D26: -25 once on failure codes 2, 4-8)",
    ("station_keeping", "reward", 1): "station_keeping reward version 1 (released; no failure term)",
    ("station_keeping", "reward", 2): "station_keeping reward version 2 (D26: -25 once on failure codes 2, 4-8)",
    ("path_hazard", "reward", 1): "path_hazard reward version 1 (released; current-pose contact entry / dwell)",
    ("path_hazard", "reward", 2): "path_hazard reward version 2 (D26: -25 once on failure codes 2, 4-8, replaces the "
                                  "current-pose contact entry / dwell terms)",
}
# failure codes the TASK charges itself at a version (the G77C flat penalty must find every such row env-charged)
CHARGED = {(HAZ, 2): (2, 4), (HAZ, 3): (2, 4), (HAZ, 4): (2, 4), (HAZ, 5): (2, 4),
           ("harbor_mission", 2): (2, 4, 5, 6, 7, 8, 9),
           ("path_following", 2): (2, 4, 5, 6, 7, 8), ("station_keeping", 2): (2, 4, 5, 6, 7, 8),
           ("path_hazard", 2): (2, 4, 5, 6, 7, 8)}
HAZARD_BINDING = {1: "legacy", 2: "v2", 3: "v3", 4: "hold-v2", 5: "hold-v3"}
DOCK_OBS = {1: 42, 2: 44, 3: 44}
RULE = ("G77 D26: the run's task versions are part of the task (computed in tasks/); the trainer sets the selected "
        "cfg fields before the training pools and make_env, states them in preflight.json ('g77s26' and "
        "release.task_versions), training_record.json (release.task_versions) and ppo_fix.json "
        "('g77s26_task_versions'), and checks after make_env and the G77C wrapper that the env runs them")


class G77S26Error(ValueError):
    """Task-version refusal (preflight) or a fail-closed runtime inconsistency."""


def _parse(flag, value, allowed):
    if isinstance(value, bool) or value is None:
        raise G77S26Error("%s needs a version number (got %r)" % (flag, value))
    text = str(value).strip()
    if not text.isdigit() or int(text) not in allowed:
        raise G77S26Error("%s must be one of %s for this task (got %r)" % (flag, allowed, value))
    return int(text)


def evaluation_route(carrier, values):
    """Where a checkpoint of these task versions is evaluated honestly (VERSION_TABLE.md): 'release' = the unmodified
    v2.6.6 evaluator / v2.6.7 gate (only the reward differs: the evaluators never read it); 'kit' = the merged tree
    built as a release with the official kit (evaluations, with the --set fields below stamped in the certificate's
    overrides) and its gate release (v2.6.7 + the task files, default = these versions), because the observation or
    the geometry differs from the released task."""
    sets = []
    if carrier == "docking" and values.get("docking_reward_version", 1) >= 2:
        sets.append("docking_reward_version=%d" % values["docking_reward_version"])
    if carrier == HAZ and values.get("hazard_wall_version", 1) == 2:
        sets.append("hazard_wall_version=2")
    if carrier == HAZ and values.get("hazard_obs_version", 1) == 2:
        sets.append("hazard_obs_version=2")
    if not sets:
        return {"route": "release", "eval_set": [], "why": "reward-only versions: observation, dynamics, geometry, "
                                                            "contract and pools are the released task's"}
    return {"route": "kit", "eval_set": sets,
            "why": "observation / geometry differs from the released task: kit-built release of this tree "
                   "(evaluation, --set %s stamped in the certificate overrides) and its gate release (the same "
                   "versions as defaults)" % ", ".join(sets)}


def block(info, reward_value=None, wall_value=None, obs_value=None, *, g77s7=None, g77s8=None):
    """The preflight 'g77s26' block of a journal task (always present; refusals raise G77S26Error)."""
    task = info.get("journal_task") if isinstance(info, dict) else None
    carrier = info.get("carrier") if isinstance(info, dict) else None
    if task not in TASKS:
        raise G77S26Error("no task-version table entry for journal task %r" % (task,))
    want_carrier, fields = TASKS[task]
    if carrier != want_carrier:
        raise G77S26Error("task %r runs on carrier %r, the table says %r" % (task, carrier, want_carrier))
    given = {"reward": reward_value, "wall": wall_value, "obs": obs_value}
    requested, values, defaults, d16 = {}, {}, {}, {}
    for key, raw in given.items():
        if raw is None:
            continue
        if key not in fields:
            raise G77S26Error("%s is not defined for task %r (only %s)"
                              % (SWITCHES[key], task, ", ".join(SWITCHES[k] for k in fields)))
    for key, (field, allowed, default, old) in fields.items():
        value = default if given[key] is None else _parse(SWITCHES[key], given[key], allowed)
        if given[key] is not None:
            requested[field] = value
        values[field] = value
        defaults[field] = default
        d16[field] = old
    if carrier == HAZ:
        rv = values["journal_reward_version"]
        if rv in (3, 5) and task not in ("ring", "fortress"):
            raise G77S26Error("hazard reward version %d is defined for ring / fortress only" % rv)
        if values.get("hazard_wall_version", 1) == 2 and values.get("hazard_obs_version", 1) == 2:
            raise G77S26Error("wall version 2 and observation version 2 are exclusive (never built or tested together)")
        if g77s8 is not None and g77s8.get("geodesic_progress") is not None and rv != 1:
            raise G77S26Error("the G77 step-8 geodesic side test needs hazard reward version 1 (got %d)" % rv)
    if carrier == "docking" and values["docking_reward_version"] >= 2 and g77s7 is not None:
        raise G77S26Error("docking reward version %d is not combinable with the step-7 docking curriculum / bonus"
                          % values["docking_reward_version"])
    tied = {"reward_progress_geodesic": values["journal_reward_version"] != 1} if carrier == HAZ else {}
    reward_field = fields["reward"][0]
    reward = values[reward_field]
    obs = None
    if carrier == "docking":
        obs = "%d-D (%s)" % (DOCK_OBS[reward], "released" if reward == 1 else "+ [entered latch, hold fraction]")
    elif carrier == HAZ:
        obs = "sealed slits (observation version 2)" if values.get("hazard_obs_version", 1) == 2 else "released rays"
    else:
        obs = "released"
    return {"version": G77S26_VERSION, "rule": RULE, "task": task, "carrier": carrier, "vessel": info.get("vessel"),
            "values": dict(values), "requested": dict(requested), "class_defaults": dict(defaults),
            "g77dev_16_values": dict(d16), "tied_fields": dict(tied),
            "same_as_g77dev_16": all(values[f] == d16[f] for f in values),
            "descriptions": {f: DESCRIPTION[(carrier, k, values[f])] for k, (f, _, _, _) in fields.items()},
            "observation": obs, "charged_failure_codes": list(CHARGED.get((carrier, reward), ())),
            "evaluation_route": evaluation_route(carrier, values),
            "switches": [x for k in ("reward", "wall", "obs") if given[k] is not None
                         for x in (SWITCHES[k], str(given[k]))]}


def task_versions(blk):
    """The 'task_versions' entry of the release block (preflight.json and training_record.json)."""
    return {"version": G77S26_VERSION, "task": blk["task"], "carrier": blk["carrier"], "values": dict(blk["values"]),
            "tied_fields": dict(blk["tied_fields"]), "observation": blk["observation"],
            "evaluation_route": blk["evaluation_route"]["route"],
            "evaluation_set": list(blk["evaluation_route"]["eval_set"])}


def configure(env_cfg, blk):
    """BEFORE the training pools and make_env: the env cfg must carry the table's class defaults (else the table is
    stale: refuse), then the block's values (+ tied fields) are set and the cfg's own validation runs."""
    if blk is None:
        raise G77S26Error("every journal run carries a g77s26 block")
    if getattr(env_cfg, "journal_task", None) != blk["task"]:
        raise G77S26Error("env cfg journal_task %r differs from the block's %r"
                          % (getattr(env_cfg, "journal_task", None), blk["task"]))
    built = getattr(env_cfg, "journal_d7_pool", None)
    if built is not None and not isinstance(built, str):
        raise G77S26Error("configure must run BEFORE the training pools are built (cfg.journal_d7_pool holds %s)"
                          % type(built).__name__)
    seen = {}
    for field, default in blk["class_defaults"].items():
        have = getattr(env_cfg, field, None)
        seen[field] = have
        if have != default:
            raise G77S26Error("the env cfg carries %s = %r before the switch, the g77s26 table says the class default "
                              "is %r (stale table or another tree)" % (field, have, default))
    if blk["carrier"] == HAZ:
        want_geo = blk["class_defaults"]["journal_reward_version"] != 1
        if getattr(env_cfg, "reward_progress_geodesic", None) is not want_geo:
            raise G77S26Error("the env cfg carries reward_progress_geodesic = %r with the class default reward version "
                              "%d" % (getattr(env_cfg, "reward_progress_geodesic", None),
                                      blk["class_defaults"]["journal_reward_version"]))
    for field, value in blk["tied_fields"].items():
        setattr(env_cfg, field, value)
    for field, value in blk["values"].items():
        setattr(env_cfg, field, int(value))
    validate = getattr(env_cfg, "validate_after_overrides", None)
    if blk["carrier"] == HAZ:
        if not callable(validate):
            raise G77S26Error("the hazard_nav env cfg has no validate_after_overrides()")
        validate()
    return {"cfg_before": seen}


def _obs_dim(base):
    space = getattr(base, "single_observation_space", None)
    try:
        policy = space["policy"] if space is not None else None
        shape = getattr(policy, "shape", None)
        if shape:
            return int(shape[-1])
    except (KeyError, TypeError, IndexError):
        pass
    value = getattr(getattr(base, "cfg", None), "observation_space", None)
    shape = getattr(value, "shape", None)
    return int(shape[0]) if shape else (int(value) if value is not None else None)


class Installed:
    """After make_env and the G77C wrapper: the env must run the block's versions (its own records); summary() adds
    the env's counters and the G77C books under the task's own failure charge."""

    def __init__(self, base, blk, a11_obs_extra=0):
        self.base, self.blk = base, blk
        # D02 fix (2026-11-29): the numbers the A11 observation switches append to the task's own observation (clock 2,
        # station-keeping timer 1, frames 72; a11_obs_extra below) are part of the env's policy width once the A11
        # install has patched the space, so the docking width check is the task's width + these numbers
        self.a11_obs_extra = int(a11_obs_extra)
        problems = self._problems(after_run=False, g77c=None)
        if problems:
            raise G77S26Error("the env does not run the stated task versions: %s" % "; ".join(problems))

    def _problems(self, after_run, g77c):
        base, blk, out = self.base, self.blk, []
        cfg = getattr(base, "cfg", None)
        carrier, values = blk["carrier"], blk["values"]
        for field, value in values.items():
            if getattr(cfg, field, None) != value:
                out.append("env cfg %s = %r, not %r" % (field, getattr(cfg, field, None), value))
        for field, value in blk["tied_fields"].items():
            if getattr(cfg, field, None) is not value:
                out.append("env cfg %s = %r, not %r" % (field, getattr(cfg, field, None), value))
        if carrier == HAZ:
            rv = values["journal_reward_version"]
            binding = getattr(base, "_journal_reward_binding", None)
            if binding != HAZARD_BINDING[rv]:
                out.append("env _journal_reward_binding %r, not %r" % (binding, HAZARD_BINDING[rv]))
            if bool(getattr(base, "_journal_reward_v2", False)) != (rv != 1):
                out.append("env flag _journal_reward_v2 is %r" % (getattr(base, "_journal_reward_v2", None),))
            if bool(getattr(base, "_progress_d0_split", False)) != (rv != 1):
                out.append("env flag _progress_d0_split is %r" % (getattr(base, "_progress_d0_split", None),))
            if after_run and rv in (4, 5) and int(getattr(base, "_progress_hold_calls", 0)) <= 0:
                out.append("the hold reward never ran (_progress_hold_calls = 0)")
            wall = values.get("hazard_wall_version", 1)
            if getattr(base, "_journal_wall_version", None) != wall:
                out.append("env _journal_wall_version %r, not %d" % (getattr(base, "_journal_wall_version", None), wall))
            pool = getattr(cfg, "journal_d7_pool", None)
            if getattr(pool, "TRAINING_ADAPTER", False) and getattr(pool, "wall_version", 1) != wall:
                out.append("the training D7 pool builds wall version %r" % (getattr(pool, "wall_version", None),))
            built = [s for s in (getattr(base, "_journal_scenarios", None) or []) if s is not None]
            if any(int(getattr(s, "wall_version", 1)) != wall for s in built):
                out.append("a built scenario is not wall version %d" % wall)
            if after_run and int(getattr(base, "_journal_wall_scenarios", 0)) <= 0:
                out.append("no scenario was built (_journal_wall_scenarios = 0)")
            obs = values.get("hazard_obs_version", 1)
            if bool(getattr(base, "_journal_obs_sealed", False)) != (obs == 2):
                out.append("env flag _journal_obs_sealed is %r for observation version %d"
                           % (getattr(base, "_journal_obs_sealed", None), obs))
            if after_run and obs == 2 and float(getattr(base, "_seal_rays_total", 0) or 0) <= 0:
                out.append("the sealed observation rays never ran")
        elif carrier == "docking":
            rv = values["docking_reward_version"]
            if getattr(base, "_jd_reward_version", None) != rv:
                out.append("env _jd_reward_version %r, not %d" % (getattr(base, "_jd_reward_version", None), rv))
            dim = _obs_dim(base)
            want = DOCK_OBS[rv] + self.a11_obs_extra
            if dim != want:
                out.append("env observation width %r, not %d (docking reward version %d: %d + A11 observation numbers "
                           "%d)" % (dim, want, rv, DOCK_OBS[rv], self.a11_obs_extra))
        elif carrier == "harbor_mission":
            rv = values["harbour_reward_version"]
            if getattr(base, "_jreward_version", None) != rv:
                out.append("env _jreward_version %r, not %d" % (getattr(base, "_jreward_version", None), rv))
        else:
            rv = values["journal_reward_version"]
            if getattr(base, "_jfail_version", None) != rv:
                out.append("env _jfail_version %r, not %d" % (getattr(base, "_jfail_version", None), rv))
            want = "failure-charge-v2" if rv == 2 else "legacy"
            if getattr(base, "_journal_reward_binding", None) != want:
                out.append("env _journal_reward_binding %r, not %r" % (getattr(base, "_journal_reward_binding", None),
                                                                         want))
            if after_run and rv == 2 and int(getattr(base, "_jfail_calls", 0)) <= 0:
                out.append("the failure-charge reward never ran (_jfail_calls = 0)")
        if g77c is not None:
            per_code = g77c.get("per_code") or {}
            charged = g77c.get("per_code_env_already_charged") or {}
            for code in blk["charged_failure_codes"]:
                if int(per_code.get(str(code), 0)) != int(charged.get(str(code), 0)):
                    out.append("failure code %d: %r rows, %r charged by the task (the task charges every such row)"
                               % (code, per_code.get(str(code), 0), charged.get(str(code), 0)))
        return out

    def summary(self, g77c_summary=None):
        base = self.base
        problems = self._problems(after_run=True, g77c=g77c_summary)

        def num(name):
            value = getattr(base, name, None)
            try:
                return None if value is None else float(value)
            except (TypeError, ValueError):
                return None

        env = {"reward_binding": getattr(base, "_journal_reward_binding", None)}
        carrier = self.blk["carrier"]
        if carrier == HAZ:
            env.update({"progress_d0_split": bool(getattr(base, "_progress_d0_split", False)),
                        "progress_hold_calls": int(getattr(base, "_progress_hold_calls", 0) or 0),
                        "progress_hold_steps": num("_progress_hold_steps"),
                        "wall_version": getattr(base, "_journal_wall_version", None),
                        "wall_scenarios_built": int(getattr(base, "_journal_wall_scenarios", 0) or 0),
                        "wall_obstacle_count_range": list(getattr(base, "_journal_wall_obstacle_range",
                                                                  [None, None])),
                        "obs_sealed": bool(getattr(base, "_journal_obs_sealed", False)),
                        "sealed_rays_total": num("_seal_rays_total"),
                        "sealed_rays_shortened": num("_seal_rays_shortened")})
        elif carrier == "docking":
            env.update({"docking_reward_version": getattr(base, "_jd_reward_version", None),
                        "observation_dim": _obs_dim(base), "a11_obs_extra": self.a11_obs_extra})
        elif carrier == "harbor_mission":
            env.update({"harbour_reward_version": getattr(base, "_jreward_version", None)})
        else:
            rows = getattr(base, "_jfail_rows", None)
            env.update({"failure_charge_version": getattr(base, "_jfail_version", None),
                        "failure_charge_calls": int(getattr(base, "_jfail_calls", 0) or 0),
                        "failure_rows_charged": None if rows is None else int(rows)})
        flat = None
        if g77c_summary is not None:
            flat = {k: g77c_summary.get(k) for k in ("rows_penalised", "per_code", "per_code_env_already_charged",
                                                     "wrapper_topups", "env_charge")}
        return {"version": G77S26_VERSION, "rule": RULE, "task": self.blk["task"], "carrier": carrier,
                "values": dict(self.blk["values"]), "tied_fields": dict(self.blk["tied_fields"]),
                "requested": dict(self.blk["requested"]), "charged_failure_codes": list(self.blk["charged_failure_codes"]),
                "evaluation_route": self.blk["evaluation_route"], "env": env, "flat_penalty": flat,
                "consistent": not problems, "problems": problems}


A11_CLOCK_DIM = 2               # = tasks/_shared/ppo_vnext_a11.CLOCK_DIM (the fallback of a block without obs_extra)
A11_DOCK_MOTION_DIM = 3         # = tasks/_shared/ppo_vnext_a11.DOCK_MOTION_DIM (B2 obs_dock_motion; fallback only)


def a11_obs_extra(plan):
    """The observation numbers the run's A11 switches append (0 without an A11 block): the block's obs_extra, computed
    by the trainer from the switches (scripts/ppo_vnext_a11.block: clock 2 + station-keeping timer 1 + frames 72 +
    B2 docking motion 3); a block without the field falls back as scripts/ppo_vnext_a11.Installed does (clock on -> 2,
    else 0; + 3 with obs_dock_motion on). The docking width check is DOCK_OBS[reward version] + this number (B2: 44 +
    clock 2 + motion 3 = 49)."""
    blk = plan.get("a11") if isinstance(plan, dict) else None
    if not isinstance(blk, dict):
        return 0
    if blk.get("obs_extra") is not None:
        return int(blk["obs_extra"])
    switches = blk.get("switches") or {}
    return ((A11_CLOCK_DIM if switches.get("obs_clock") == "on" else 0)
            + (A11_DOCK_MOTION_DIM if switches.get("obs_dock_motion") == "on" else 0))


def install(base, plan):
    """After make_env AND G77C.install: the checked Installed (raises G77S26Error on any mismatch)."""
    blk = plan.get("g77s26")
    if blk is None:
        raise G77S26Error("the plan carries no g77s26 block")
    if plan.get("task") != blk["task"] or plan.get("carrier") != blk["carrier"]:
        raise G77S26Error("the plan's task / carrier differ from the g77s26 block")
    return Installed(base, blk, a11_obs_extra(plan))


def effective(fix):
    """Completion check: ppo_fix.json carries a consistent g77s26_task_versions entry."""
    entry = fix.get("g77s26_task_versions") or {}
    return entry.get("consistent") is True and not entry.get("problems")
