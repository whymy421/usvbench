"""Journal environment mixin: the shared round-F glue (CONTEXT_R4, task F0).

A family env composes ``JournalEnvMixin`` and calls it ONLY inside its
journal branches (``if self.cfg.journal_contract_version == 2:``; legacy
paths stay byte-identical, D15). No Isaac Lab import happens here; the
mixin touches the env only through ``self.cfg``, ``self.num_envs``,
``self.device``, ``self.extras``, ``self.robot.data`` and
``self.scene.env_origins`` (standard DirectRLEnv members).

EXACT CALL ORDER (every family follows it verbatim)
---------------------------------------------------
__init__, after ``super().__init__`` (the scene exists):
    self.journal_setup()                      # vessel, runtime, conditions, D7 bridge, latches

_pre_physics_step(actions)                    # once per control step
    self.actions = self.journal_pre_physics(actions)          # clamp to [-1, 1] ONCE (D13)

_apply_action()                               # once per PHYSICS substep (decimation = 2)
    forces, torques = self.journal_substep(self.robot.data, self.scene.env_origins,
                                           water_surface_z)   # scalar or [N], env-local
    apply_body_wrench(self.robot, forces, torques)   # tasks/_shared/body_wrench.py (G6)
  inside journal_substep, in this order (DESIGN_E3 section 3 + D8 + D7 B06/B07):
    1. self._journal_observe_physics(robot_data, env_origins, water_level_local)
       [family hook: contract observe_physics on the state of the PREVIOUS
       substep; water_level_local = water_surface_z + the elevation of the
       previous RuntimeStep (the buoyancy elevation, D8); the constant
       surface on the first substep of an episode and in calm water]
    2. D7 bridge.step at the row tick (COM pose, env-local) + publication
       (self._journal_d7_samples; optional family hook _journal_publish_d7)
    3. inputs = conditions.physics_inputs(root_com_vel_w, root_link_quat)
    4. step = runtime.step_from_root_link(actions, root_link_pose_w,
       root_com_vel_w, env_origins, mean_water_level_local=water_surface_z,
       **inputs) ; stored as self.journal_last_step ; _d7_tick += 1
    5. returns (force_actor[:, None, :], torque_actor[:, None, :])
    (G10: with waves in the condition stack, conditions/green_water.py observes the
    deck-edge points right after step 4 with the SAME pose, clock and waves; read-only;
    G18: its read-only diagnostics are latched beside the rule/1 record)

_get_dones()                                  # once per control step
    view = self.journal_pre_dones(self.robot.data, self.scene.env_origins, water_surface_z)
        # D7 final bridge step (B06) + publication; view.water_level_local (D8),
        # view.d7_contact (swept-contact latch, merge into the collision ledger)
    codes = <family tensor oracle>(..., collision |= view.d7_contact, ...)   # 0 running, 1-9 E5
    terminated, truncated = self.journal_dones(codes)
        # D9 publisher (replaces publish_termination_reason) + completed-episode
        # latch BEFORE any reset: episode_conditions[i], episode_dynamic_hazards[i]
        # (bridge.finish), episode_scenario_hashes[i] (D11)
    return terminated, truncated

_reset_idx(env_ids)                           # after task layout, spawn and ROOT WRITE
    self.journal_reset(env_ids, reference_axis_rad, task_episode_ids, outage_start_s=None,
                       reference_route_length_m=<nominal route length per row>)
        # runtime.reset -> conditions.reset_runtime (episode ids mandatory, D7)
        # G28: outage start = critical phase (station keeping: outage_start_s) or f x route length / top speed
        # -> conditions.configure_runtime -> bridge.reset_rows -> tick-0 bridge step

_get_observations()                           # once per control step
    est = self.journal_estimates(true_com_xy_local, body_rates, rays)
        # D5: est.position / est.velocity / est.rays; EVERY position-derived
        # observation (goal vector, cross-track, lookahead, berth pose, phase
        # targets) is computed from est.position; MPPI / classical controllers
        # read self.journal_estimate (the same object). Exactly one call per
        # control step (enforced by the condition layer, checked at the stamp).

Family hooks (implemented by the family env):
    _journal_observe_physics(robot_data, env_origins, water_level_local) -> None
    _journal_family_scenario_hashes(env_id) -> {primitive: sha256 hex}
        (at least pairing.FAMILY_PRIMITIVES[family], e.g. layout, spawn_pose)
    _journal_publish_d7(samples) -> None          (optional; B07 storage write)

Rewards, termination, metrics and certificates use TRUTH; only the
observation/controller path reads the estimates. Waves, current and wind
are never observed.

HAZARD CHANNELS (G3, 2026-10-01)
--------------------------------
A journal env carries the D7 channel (moving intruder: suite config, pool,
bridge, ``dynamic_hazard_header``, per-episode stamp) ALWAYS, and the
appearing channel (``conditions/appearing``: a static cylinder that appears
when the own ship first comes within the dose gap) ONLY when the resolved
condition stack names the ``appearing`` suite (``appearing=D0..D4``). With the
appearing suite absent nothing below changes (no attribute read, no call, no
header block, no primitive): the D7 behaviour is byte-identical. With it
present, each D7 call site is followed by the appearing one:
    journal_setup      appearing suite, pool (``appearing_pool`` or
                       ``cfg.journal_appearing_pool`` or the family's pinned
                       file), AppearingBridge, ``appearing_hazard_header``,
                       pairing inventory + ``appearing_assignment``
    journal_substep    after the D7 bridge step: appearing step (swept contact)
    journal_pre_dones  after the D7 final step: appearing step WITH the
                       control-rate trigger check (physical + visible at once)
    journal_dones      after bridge.finish: appearing finish (stamp) and the
                       appearing primitive in episode_scenario_hashes[i]
    journal_reset      after the D7 rows and tick-0 step: appearing rows + tick 0
Additional family hooks (required only with the appearing suite present):
    _journal_publish_appearing(samples) -> None   (slot write, physical/visible)
    _journal_appearing_geometry(env_id) -> geometry id of the env's E5 layout
and the class attribute ``journal_appearing_tasks`` (tasks the family wired).
``journal_appearing_contact()`` returns the appearing swept-contact latch
([N] bool) for families whose collision ledger has no static-obstacle path.

STATE-ANCHORED HAZARDS (G77 g77dev_32, conditions/sa_hazard; owner decisions 2026-11-18)
--------------------------------------------------------------------------------------
With a dynamic dose >= 1 on a route task, an appearing dose >= 1, or ``sa.sham=true``, an SAHazardBridge runs
beside the D7 bridge (setup / substep / pre_dones / dones / reset, right after the D7 and appearing call sites):
the trigger, steady-course gate, placement and terrain validity read the TRUE COM poses; a live release publishes
through the existing hooks (_journal_publish_d7 for the intruder in the D7 slot, _journal_publish_appearing for the
cylinder in the appearing slot) and its swept-contact latch joins d7_contact / journal_appearing_contact(). The D7
rows then run the pool's D0 object; the route-anchored AppearingBridge is not built (an _SAAppearingView stands in
for the families' "is not None" checks). Training reads the mixture's dose per row (same code path). The sham arm
publishes nothing and latches no contact: calm stacks stay bit-identical. Records gain ``sa_hazard`` and the header
``sa_hazard_header``; calm and always-on stacks are unchanged (no attribute, no call, no block).

Stage 1d (owner decision 15, calm-twin placement in EVALUATION): the evaluation entry point (scripts/eval_protocol.py
resolve_protocol / plan_calm_twin) writes cfg.journal_sa_twin. Role "record" (a cell without the SA rule): a
TwinRecorder rides on journal_reset (reset pose, tick 0), journal_pre_dones (after the SA call site: every 6th control
step, the same ticks and poses the SA bridge reads) and journal_dones (finished episode -> twin row);
journal_calm_twin_document() gives the sidecar text the evaluator publishes next to its certificate; header block
``sa_calm_twin``. Role "hazard" (live SA cell): the bridge is built with placement "twin" and given the loaded sidecar
(meta checked: task, vessel, eval seed, controller, release, clock, grid, twin stack) or its stamped refusal (class 4,
never a fallback to the predictor); sa_hazard_header.calm_twin. Without a plan (training, tests, any other caller) the
placement stays the online predictor and nothing above runs.
"""
from __future__ import annotations

from collections import namedtuple
from dataclasses import asdict
import json
import math

import torch

from . import journal_cfg_v2
from .conditions import build_conditions
from .conditions import green_water
from .conditions import wave_spawn
from .conditions import rollpitch_override
from .conditions import pairing
from .conditions.journal_config import JournalConditions, check_journal_cfg
from .hydro_v2_runtime import HydroV2Runtime
from .journal_vehicle import envelope_spec, resolve_journal_vehicle
from .termination_reason import (publish_termination_codes, termination_code_name,
                                 termination_masks_from_codes)

MIXIN_VERSION = "usvbench.journal_env_mixin/1"
JournalEstimates = namedtuple("JournalEstimates", ("position", "velocity", "rays"))
JournalPreDones = namedtuple("JournalPreDones", ("water_level_local", "d7_contact"))


def _dynamic():
    from .conditions import dynamic
    return dynamic


def _referee_vnext():
    from . import journal_referee_vnext
    return journal_referee_vnext


def _d7_group(task):
    """E4 hazard group of a journal task: "d7_" + the ADAPTER task name (harbour_mission -> harbour).

    E4 build_candidate requires hazard_group == "d7_" + TaskContext.task, and the harbour
    adapter task is "harbour" (adapters.TASK_ALIASES), so admitted harbour keys are "d7_harbour".
    """
    from .conditions.dynamic import adapters
    return "d7_" + adapters.TASK_ALIASES.get(task, task)


def sa_d7_pool_dose(cfg, suite):
    """g77dev_32 commit 11: the dose of the D7 pool FILE a journal env loads when its pool is stored per dose
    (path_hazard: one pinned file per dose). With the state-anchored intruder live (dynamic=D<k>, k >= 1, not the
    sham arm, on a state-anchored dynamic task) the D7 rows run the pool's D0 object (_journal_sa_setup sets
    _sa_d7_dose = 0 for an evaluation pool; journal_reset looks the assignment up at that dose), so the D0 file is
    the one to load. Otherwise the suite dose (unchanged). Same rule as _journal_sa_setup's _sa_live_dynamic."""
    resolved = getattr(cfg, "journal_conditions", None)
    sa = resolved.sa_settings() if resolved is not None and hasattr(resolved, "sa_settings") else None
    if sa is None or sa["sham"] or int(sa["dynamic_dose"]) <= 0:
        return int(suite.dose)
    from .conditions.sa_hazard import core as sa_core
    if cfg.journal_task not in sa_core.DYNAMIC_TASKS:
        return int(suite.dose)
    return 0


def _appearing():
    from .conditions.appearing import config, pool, runtime
    return config, pool, runtime


def _sa_delivery_entry(book, channel):
    key = "%s@D%d" % (channel["family"], int(channel["dose"]))
    if key not in book:
        book[key] = {"assigned": 0, "unavailable": 0, "unavailable_reasons": {}, "available": 0, "released": 0,
                     "not_released": 0, "aborted": 0}
    return book[key]


def _sa_delivery_assign(book, row):
    """train_mix_d2 (GPT r1 item 2): count the reset row's SA channels (the mixture's hazard dose of the episode):
    assigned, and unavailable (NA at the reset, by reason) or available."""
    for ch in row["channels"]:
        entry = _sa_delivery_entry(book, ch)
        entry["assigned"] += 1
        if ch["na"] is not None:
            entry["unavailable"] += 1
            entry["unavailable_reasons"][ch["na"]] = entry["unavailable_reasons"].get(ch["na"], 0) + 1
        else:
            entry["available"] += 1


def _sa_delivery_finish(book, row, how):
    """train_mix_d2: count the outcome of an ended row's available channels once. GPT r2 item 2: a channel that
    released is counted as released however its episode ended (done or aborted by a reset); the others are
    not_released (episode done) or aborted (reset before a done)."""
    if row.get("delivery_counted"):
        return
    row["delivery_counted"] = True
    for ch in row["channels"]:
        if ch["na"] is not None:
            continue
        entry = _sa_delivery_entry(book, ch)
        if ch["released"]:
            entry["released"] += 1
        elif how == "aborted":
            entry["aborted"] += 1
        else:
            entry["not_released"] += 1


def _sa_delivery_live(rows):
    """{"<suite>@D<dose>": n} of the released channels of rows still running (not yet counted by an end)."""
    out = {}
    for row in rows.values():
        if row.get("delivery_counted"):
            continue
        for ch in row["channels"]:
            if ch["na"] is None and ch["released"]:
                key = "%s@D%d" % (ch["family"], int(ch["dose"]))
                out[key] = out.get(key, 0) + 1
    return out


TWIN_ROLES = ("record", "hazard")     # g77dev_32 stage 1d: calm-twin plan roles (cfg.journal_sa_twin)


def _twin_plan(plan):
    """The evaluation entry point's calm-twin plan (eval_protocol.plan_calm_twin) or None."""
    if plan is None:
        return None
    if not isinstance(plan, dict) or plan.get("role") not in TWIN_ROLES:
        raise ValueError("cfg.journal_sa_twin must be a calm-twin plan {role: record | hazard, ...} written by "
                         "scripts/eval_protocol.py (stage 1d)")
    return dict(plan)


def _yaw_from_quat(quat):
    w, x, y, z = quat.unbind(-1)
    return torch.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def host_copies(tensors):
    """G11 (direct helper of JournalEnvMixin._journal_host_state): ``[t.detach().to("cpu") for t in
    tensors]`` with ONE device-to-host copy per device.

    The bytes travel verbatim: the tensors of one device are made contiguous there (as a per-tensor
    copy does), viewed as uint8 and concatenated (one kernel) in descending element size so every
    host view is aligned; the returned host tensors have exactly the dtype, shape and bits of the
    per-tensor copies (no conversion happens anywhere). CPU tensors are copied the same way.
    """
    tensors = [t.detach() for t in tensors]
    out = [None] * len(tensors)
    for device in {t.device for t in tensors}:
        group = [i for i, t in enumerate(tensors) if t.device == device]
        _blob_copy(tensors, group, "cpu", out)
    return out


def device_copies(tensors, device):
    """G11: ``[t.to(device) for t in tensors]`` with ONE host-to-device copy.

    Each tensor must already carry the dtype of the per-tensor copy (a blocking ``.to(device, dtype)``
    converts on the host, so callers convert on the host first). Tensors already on ``device``
    (other than the CPU) pass through as ``.to(device)`` returns them; all others travel as verbatim
    bytes (descending element size, aligned views): the results have exactly the dtype, shape and
    bits of the per-tensor copies.
    """
    tensors = [t.detach() for t in tensors]
    device = torch.device(device)
    out = [None] * len(tensors)
    moved = []
    for i, t in enumerate(tensors):
        if t.device == device and device.type != "cpu":
            out[i] = t
        else:
            moved.append(i)
    for source in {tensors[i].device for i in moved}:
        _blob_copy(tensors, [i for i in moved if tensors[i].device == source], device, out)
    return out


def _bytes(t):
    """The tensor's elements as contiguous uint8 bytes on its device (a 1-element tensor may be
    'contiguous' with a 0 stride; it is then copied so the byte view is legal)."""
    flat = t.reshape(-1)
    if flat.numel() and flat.stride(0) != 1:
        flat = flat.clone(memory_format=torch.contiguous_format)
    return flat.view(torch.uint8)


def _blob_copy(tensors, group, device, out):
    group = sorted(group, key=lambda i: -tensors[i].element_size())
    if not group:
        return
    blob = torch.cat([_bytes(tensors[i]) for i in group]).to(device)
    pos = 0
    for i in group:
        t = tensors[i]
        size = t.numel() * t.element_size()
        out[i] = blob[pos:pos + size].view(t.dtype).reshape(t.shape)
        pos += size


class JournalEnvMixin:
    """Shared journal glue; see the module docstring for the call order."""

    journal_trace = None          # set to a list to record the call sequence (tests)

    # ------------------------------------------------------------------ helpers --
    def _jtrace(self, event):
        if self.journal_trace is not None:
            self.journal_trace.append(event)

    def _journal_hook(self, name):
        hook = getattr(self, name, None)
        if hook is None:
            raise NotImplementedError(f"journal family env must implement {name} (see journal_env_mixin)")
        return hook

    # -------------------------------------------------------------------- setup --
    def journal_setup(self, *, d7_pool=None, appearing_pool=None):
        """Build vessel, HydroV2Runtime, condition layer, D7 bridge and latches.

        Requirements (fail closed): a journal cfg (contract 2, hydro_v2,
        physics 2, dt 1/120 s, decimation 2), an integer ``cfg.seed`` (D7),
        ``cfg.sim.gravity`` and the asset's
        ``cfg.robot_cfg.spawn.rigid_props.disable_gravity`` (both checked by the
        runtime, D13), and the admitted D7 assignment pool (``d7_pool`` or
        ``cfg.journal_d7_pool``; any object with ``assignment(key, dose)`` and
        ``pool_digest``, e.g. E4 ``AdmissionPool``; D7 B02/B05).
        """
        cfg = self.cfg
        family = check_journal_cfg(cfg)
        declared = getattr(self, "journal_family", None)
        if declared is not None and declared != family:
            raise ValueError(f"env family {declared!r} cannot carry journal task {cfg.journal_task!r} "
                             f"(carrier {family!r})")
        seed = getattr(cfg, "seed", None)
        if seed is None or isinstance(seed, bool) or not isinstance(seed, int):
            raise ValueError("journal cfgs must carry an integer evaluation seed (cfg.seed); a missing seed "
                             "is an error, never silently 0 (CONTEXT_R4 D7)")
        n, device = int(self.num_envs), self.device
        # T25 (owner decision T1.35b): a diagnostic run's hydro.rollpitch_zeta override (cfg.journal_rollpitch_zeta,
        # set only then) selects the profile option rollpitch_damping = "zeta:<x>"; without it the options are
        # exactly dict(cfg.journal_vehicle_options or {})
        options = rollpitch_override.vehicle_options(cfg)
        vehicle = resolve_journal_vehicle(cfg.vehicle, **options)
        gravity = getattr(cfg.sim, "gravity", None)
        if gravity is None:
            raise ValueError("journal_setup needs cfg.sim.gravity (checked against the vessel profile, D13)")
        try:
            disable_gravity = cfg.robot_cfg.spawn.rigid_props.disable_gravity
        except AttributeError:
            raise ValueError("journal_setup needs cfg.robot_cfg.spawn.rigid_props.disable_gravity (D13)") from None
        if not isinstance(disable_gravity, bool):
            raise ValueError("robot_cfg.spawn.rigid_props.disable_gravity must be a bool")
        runtime = HydroV2Runtime(vehicle.hydro_profile, n, device, float(cfg.sim.dt),
                                 engine_gravity=tuple(float(g) for g in gravity),
                                 rigid_body_disable_gravity=disable_gravity, com_source="root_link")
        conditions = build_conditions(cfg, n, device, family=family)
        if not getattr(conditions.contract, "journal", False):
            raise ValueError(f"journal envs use a journal observation contract, got "
                             f"{conditions.contract.family}/{conditions.contract.contract}")
        conditions.bind_runtime(runtime)
        # ---- D7 (E4 bridge; D7 B02-B06)
        dynamic = _dynamic()
        resolved = getattr(cfg, "journal_conditions", None)
        if resolved is not None and not isinstance(resolved, JournalConditions):
            raise ValueError("cfg.journal_conditions must come from resolve_journal_conditions")
        if resolved is not None and resolved.conditions != conditions.cfg:
            raise ValueError("cfg.journal_conditions and cfg.conditions disagree (use apply_journal_conditions)")
        suite = (resolved.dynamic_config(cfg.vehicle) if resolved is not None
                 else dynamic.DynamicSuiteConfig(vessel_id=cfg.vehicle))
        pool = d7_pool if d7_pool is not None else getattr(cfg, "journal_d7_pool", None)
        if pool is None or not callable(getattr(pool, "assignment", None)) or not hasattr(pool, "pool_digest"):
            raise ValueError("journal envs need the admitted D7 assignment pool (d7_pool or cfg.journal_d7_pool "
                             "with assignment(key, dose) and pool_digest; D7 B02/B05): every episode, D0 "
                             "included, runs an admitted assignment")
        record = journal_cfg_v2.vessel_record(cfg.vehicle)
        # G4-A5: the registry record with this vehicle's own sway/yaw damping (journal_vehicle.envelope_spec);
        # the envelope fields do not depend on it, its steady-spin check does.
        envelope, _ = dynamic.envelope_from_spec_v2(envelope_spec(vehicle),
                                                    reference_speed_mps=record.cruise_speed_m_s,
                                                    turning_radius_m=record.turning_radius_design_m)
        runtime_cfg = dynamic.DynamicRuntimeConfig(enabled=bool(suite.enabled or suite.dose > 0),
                                                   verify_witness_on_reset=suite.verify_witness_on_reset)
        bridge = dynamic.HazardBridge(dynamic.make_adapter(cfg.journal_task), runtime_cfg, float(cfg.sim.dt),
                                      envelope.top_speed_mps)
        # deadline uncap (owner decision 2026-11-26): under the v-next referee an episode runs to its v-next runtime
        # cap (journal_runtime_deadline_s); the D7 adapter then lets the clock pass the frozen encounter deadline for
        # an episode WITHOUT a live intruder only (TaskAdapter.update keeps the raise for a live one). v1: nothing set.
        self._journal_referee = _referee_vnext().selected_referee(cfg)
        self._journal_referee_table = None
        if self._journal_referee == "vnext":
            self._journal_referee_table = _referee_vnext().load_table()
            bridge.adapter.allow_runtime_past_frozen_deadline = True
        # ---- state
        self.journal_vehicle = vehicle
        self._hydro_v2 = runtime
        self._conditions = conditions
        self._journal_family = family
        self._journal_decimation = int(cfg.decimation)
        self._d7_suite = suite
        self._d7_pool = pool
        self._d7_bridge = bridge
        self._d7_tick = torch.zeros(n, dtype=torch.long, device=device)
        self._journal_d7_samples = {}
        self._journal_actions = None
        self._journal_substeps = None
        self._journal_elevation = torch.zeros(n, dtype=runtime.dtype, device=device)
        self.journal_last_step = None
        self.journal_estimate = None
        self.episode_conditions = [{} for _ in range(n)]
        self.episode_dynamic_hazards = [None for _ in range(n)]
        self.episode_scenario_hashes = [None for _ in range(n)]
        self.journal_aborted_dynamic_hazards = []
        self.dynamic_hazard_header = {
            "pool_digest": getattr(pool, "pool_digest", None),
            "per_dose_counts": [list(x) for x in getattr(pool, "per_dose_counts", ())],
            "keys_offered": getattr(pool, "keys_offered", None),
            "keys_admitted": getattr(pool, "keys_admitted", None),
            "joint": getattr(pool, "joint", None),
            "suite": asdict(suite), "hazard_group": _d7_group(cfg.journal_task),
            "envelope_top_speed_mps": envelope.top_speed_mps,
            # G7 item B: the E4 unforced-window rule that admitted the pool, with its declared error bound
            "unforced_window": {"rule": dynamic.model.UNFORCED_WINDOW_RULE,
                                "yaw_rate_tol_rps": dynamic.model.UNFORCED_YAW_RATE_TOL_RPS,
                                "accel_tol_mps2": dynamic.model.UNFORCED_ACCEL_TOL_MPS2,
                                "bound": dynamic.model.UNFORCED_WINDOW_BOUND},
            # G23c (REV-G23b F7): the runtime rule that times the D7 object (release.py), constants included
            "runtime_rule": dict(dynamic.release.rule_block_for(runtime_cfg.motion_rule),
                                 motion_rule=runtime_cfg.motion_rule),
        }
        inventory = (list(pairing.CONDITION_PRIMITIVES) + [pairing.D7_PRIMITIVE]
                     + list(pairing.FAMILY_PRIMITIVES.get(family, ())))
        self.journal_pairing_inventory = tuple(sorted(set(inventory)))
        # ---- G10: read-only green-water detection (only when the stack includes waves; else None)
        self._green_water = green_water.monitor_for(conditions, runtime)
        self.episode_green_water = [None for _ in range(n)]
        self.episode_green_water_diagnostics = [None for _ in range(n)]
        # T25 (owner decision T1.35d): report-only point sets beside the declared set (WAM-V deck edge; {} else)
        self._green_water_report = green_water.report_monitors_for(self._green_water)
        self.episode_green_water_report = [None for _ in range(n)]
        # G18 option, ON by default since T25 (owner decision T1.35a, wave_spawn.JOURNAL_SPAWN_ON_WAVES_DEFAULT):
        # place the hull on the footprint-filtered wave surface at every reset (conditions/wave_spawn.py)
        self._journal_spawn_on_waves = wave_spawn.enabled(cfg)
        # ---- appearing channel (G3): only when the stack names the appearing suite
        self._appearing_bridge = None
        # g77dev_32: the state-anchored rule replaces the route-anchored appearing cylinder at doses >= 1 and the
        # D7 intruder on the 11 route tasks (moving basin keeps its native axis); absent on calm / always-on stacks
        sa = resolved.sa_settings() if resolved is not None and hasattr(resolved, "sa_settings") else None
        self._sa_bridge = None
        sa_appearing = sa is not None and not sa["sham"] and sa["appearing_dose"] > 0
        if resolved is not None and getattr(resolved, "appearing_enabled", False) and not sa_appearing:
            self._journal_appearing_setup(resolved, appearing_pool, envelope, family)
        # g77dev_32 stage 1d (owner decision 15): the EVALUATION entry point's calm-twin plan (cfg.journal_sa_twin,
        # written only by scripts/eval_protocol.py); absent (training, tests, other callers) -> nothing changes
        self._sa_twin_plan = _twin_plan(getattr(cfg, "journal_sa_twin", None))
        self._twin_recorder = None
        self.sa_calm_twin_header = None
        if sa is not None:
            self._journal_sa_setup(resolved, sa, envelope, family)
        if self._sa_twin_plan is not None:
            self._journal_twin_setup(sa)
        self._jtrace("setup")

    # ------------------------------------------------------------------ g77dev_32: state-anchored hazards --
    def _journal_sa_setup(self, resolved, sa, envelope, family):
        """SA bridge, slots, header (conditions/sa_hazard). Live: the cell's family and dose (training: the
        mixture's dose per row); sham: every applicable family x dose, observe-only."""
        from .conditions import sa_hazard
        from .conditions.sa_hazard import core as sa_core
        from . import scenario_rng
        cfg = self.cfg
        task = cfg.journal_task
        if task not in sa_core.TASK_WINDOWS:
            raise ValueError(f"no state-anchored window for journal task {task!r}")
        dyn_ok = task in sa_core.DYNAMIC_TASKS
        mixture = getattr(self._conditions, "training_mixture", None)
        if sa["sham"]:
            channels = [(f, k) for f in sa_core.FAMILIES if f == "appearing" or dyn_ok for k in sa_core.DOSES]
            mode = "sham"
        else:
            channels = []
            if sa["dynamic_dose"] > 0 and dyn_ok:
                if tuple(getattr(resolved, "dynamic_overrides", ())):
                    raise ValueError("dynamic.<field> overrides are D7 route-anchored suite fields; the "
                                     "state-anchored rule on %r takes sa.speed_multiple only" % task)
                channels.append(("dynamic", sa["dynamic_dose"]))
            if sa["appearing_dose"] > 0:
                if task not in tuple(getattr(self, "journal_appearing_tasks", ())):
                    raise ValueError(f"the appearing suite is not wired on journal task {task!r}")
                channels.append(("appearing", sa["appearing_dose"]))
            mode = "live"
        if not channels:                      # moving-basin dynamic only: the native D7 axis, nothing to replace
            return
        # stage 1d (owner decision 15): EVALUATION places on the controller's own calm twin (plan role "hazard",
        # set by the evaluation entry point); without a plan the placement is the stage-1b online predictor
        # ("predict": TRAINING and every other caller, unchanged)
        plan = getattr(self, "_sa_twin_plan", None)
        placement = "predict"
        if plan is not None:
            if plan["role"] != "hazard":
                raise ValueError("a calm-twin RECORD plan on a stack with the state-anchored rule (the twin is "
                                 "recorded by the cell without hazard tokens)")
            if mode != "live":
                raise ValueError("the sham arm takes no calm-twin plan (observe-only, placement predict)")
            if mixture is not None:
                raise ValueError("a training mixture cannot carry a calm-twin plan (training keeps the online "
                                 "2 s predictor, owner decision 15)")
            placement = "twin"
        from . import journal_cfg_v2 as plans
        base_max, reserve = int(plans.STATIC_CAPACITY[task]), int(plans.D7_RESERVED_SLOTS[task])
        slots = {"dynamic": base_max, "appearing": base_max + reserve}
        vessel = sa_hazard.vessel_for(envelope)
        bridge = sa_hazard.SAHazardBridge(task, vessel, float(cfg.sim.dt), int(cfg.decimation), mode=mode,
                                          speed_multiple=sa["speed_multiple"], slots=slots,
                                          own_speed_bound_mps=envelope.top_speed_mps,
                                          numpy_generator=scenario_rng.numpy_generator,
                                          protocol_version=scenario_rng.SCENARIO_PROTOCOL_VERSION,
                                          placement=placement)
        twin_block = None
        if placement == "twin":               # attach the sidecar (or its stamped refusal) before the first reset
            from .conditions.sa_hazard import twin as sa_twin
            expect = self._journal_twin_meta(plan)
            twin_block = {"role": "hazard", "rule": sa_twin.PLACEMENT_RULE, "schema": sa_twin.SCHEMA,
                          "sidecar": None if plan.get("sidecar") is None else str(plan["sidecar"]),
                          "planned": bool(plan.get("planned", True)), "sidecar_sha256": None, "refusal": None,
                          "expect": expect}
            if not twin_block["planned"]:     # the evaluator did not plan a twin: class 4, never predict
                twin_block["refusal"] = "twin_not_planned_by_evaluator"
                bridge.set_twin(refusal=twin_block["refusal"])
            else:
                try:
                    book = sa_twin.load_sidecar(plan.get("sidecar"), expect)
                except sa_twin.TwinRefused as exc:
                    twin_block["refusal"] = exc.reason
                    bridge.set_twin(refusal=exc.reason)
                else:
                    twin_block["sidecar_sha256"] = book.sha256
                    bridge.set_twin(book=book)
        self._sa_bridge = bridge
        self._sa_channels = tuple(channels)
        self._sa_mixture = mixture
        self._sa_mode = mode
        self._sa_live_dynamic = mode == "live" and any(f == "dynamic" for f, _ in channels)
        self._sa_live_appearing = mode == "live" and any(f == "appearing" for f, _ in channels)
        n = int(self.num_envs)
        self.episode_sa_hazards = [None for _ in range(n)]
        self.episode_sa_trajectories = [None for _ in range(n)]
        self.journal_aborted_sa_hazards = []
        if self._sa_live_dynamic:
            gate = getattr(self._d7_pool, "gate", None)
            if gate is not None and hasattr(gate, "sa_replaced"):      # training D7 pool: D24 D0 object for every key
                gate.sa_replaced = True
                self._sa_d7_dose = int(self._d7_suite.dose)
            else:                                                       # evaluation pool: its D0 assignments
                self._sa_d7_dose = 0
                # the D7 channel really runs D0: its header says so (D7 checks stay consistent); the SA dose is in
                # the conditions stamp (sa_hazard block) and in sa_hazard_header
                self.dynamic_hazard_header["suite"] = asdict(self._d7_suite.at_dose(0))
                self.dynamic_hazard_header["state_anchored"] = {"dose": int(sa["dynamic_dose"]),
                                                                "rule": sa_core.RULE_VERSION,
                                                                "see": "sa_hazard_header"}
        if self._sa_live_appearing:
            for hook in ("_journal_publish_appearing", "_journal_appearing_geometry"):
                self._journal_hook(hook)
            self._appearing_slot = slots["appearing"]
            self._appearing_bridge = _SAAppearingView(self)       # families test "is not None" (slot, contact)
            self.episode_appearing_hazards = [None for _ in range(n)]
            self.journal_aborted_appearing_hazards = []
            # families annotate this block (e.g. hazard_nav collision_model); the SA content is sa_hazard_header
            self.appearing_hazard_header = {"schema": "usvbench.appearing_header/1", "rule": sa_core.RULE_VERSION,
                                            "suite_version": sa_core.APPEARING_SUITE_VERSION,
                                            "dose": int(sa["appearing_dose"]), "slot": slots["appearing"],
                                            "see": "sa_hazard_header"}
        if sa["sham"] and mixture is not None:
            raise ValueError("sa.sham=true is an evaluation arm; a training mixture cannot carry it")
        self.sa_hazard_header = sa_hazard.header(vessel, task, mode, sa["speed_multiple"], channels, slots,
                                                 placement=placement)
        self.sa_hazard_header["training_mixture"] = mixture is not None
        self.sa_hazard_header["na_table"] = sa_hazard.na_table(vessel)
        if twin_block is not None:            # stage 1d: absent under the predictor (header otherwise unchanged)
            self.sa_hazard_header["calm_twin"] = twin_block

    # ------------------------------------------------------------------ g77dev_32 stage 1d: calm twin --
    def _journal_twin_meta(self, plan):
        """Sidecar meta of this cell (recording) / the expected meta of its twin (hazard cell). Task, vessel, seed,
        clock and grid come from the env; controller, release and the twin stack from the evaluator's plan."""
        from .conditions.sa_hazard import twin as sa_twin
        cfg = self.cfg
        meta = {"task": str(cfg.journal_task), "vessel_id": str(cfg.vehicle), "eval_seed": int(cfg.seed),
                "controller": plan.get("controller"), "release": plan.get("release"),
                "physics_dt_s": float(cfg.sim.dt), "decimation": int(cfg.decimation),
                "every_control_steps": int(sa_twin.EVERY_CONTROL_STEPS), "num_envs": int(self.num_envs),
                "stack": [str(t) for t in (plan.get("stack") or [])]}
        return json.loads(json.dumps(meta, sort_keys=True, allow_nan=False))      # JSON-native (== file meta)

    def _journal_twin_setup(self, sa):
        """Calm-twin plan: role "record" (a cell without the SA rule records its 10 Hz trajectory); role "hazard"
        on a stack that built no SA bridge (moving-basin dynamic = the native D7 axis) is stamped, nothing else."""
        plan = self._sa_twin_plan
        from .conditions.sa_hazard import twin as sa_twin
        if plan["role"] == "hazard":
            if getattr(self, "_sa_bridge", None) is None:
                self.sa_calm_twin_header = {"role": "hazard", "applied": False,
                                            "reason": "no_state_anchored_channel",
                                            "sidecar": None if plan.get("sidecar") is None else str(plan["sidecar"])}
            return
        if sa is not None or getattr(self, "_sa_bridge", None) is not None:
            raise ValueError("calm-twin recording needs a stack without the state-anchored rule")
        if getattr(self._conditions, "training_mixture", None) is not None:
            raise ValueError("a training mixture cannot record a calm twin")
        if not plan.get("sidecar"):
            raise ValueError("a calm-twin record plan names its sidecar file")
        meta = self._journal_twin_meta(plan)
        self._twin_recorder = sa_twin.TwinRecorder(meta)
        self._twin_aborted_rows = 0
        self.sa_calm_twin_header = {"role": "record", "rule": sa_twin.PLACEMENT_RULE, "schema": sa_twin.SCHEMA,
                                    "sidecar": str(plan["sidecar"]), "meta": meta, "sidecar_sha256": None,
                                    "rows": None, "unfinished_rows": None, "aborted_rows": None}

    def _journal_twin_reset(self, ids, episodes, poses):
        rec = self._twin_recorder
        if getattr(self._conditions, "training_mixture", None) is not None:      # attached late: refuse here too
            raise ValueError("a training mixture cannot record a calm twin")
        seed = int(self.cfg.seed)
        for i, episode in zip(ids, episodes):
            i = int(i)
            if i in rec.live:                 # reset without a finished episode (manual reset): never a twin row
                rec.live.pop(i)
                self._twin_aborted_rows += 1
            if i in poses:
                rec.reset_row(i, (seed, i, int(episode)), poses[i])

    def _journal_twin_control(self, robot_data, env_origins):
        """Same ticks and poses as the SA bridge's control call (_journal_sa_step)."""
        rec = self._twin_recorder
        if not rec.live:
            return
        ticks = [int(t) for t in self._d7_tick.detach().to("cpu").tolist()]
        poses = self._journal_poses(robot_data, env_origins)
        for i in sorted(rec.live):
            if i in poses:
                rec.control(i, ticks[i], poses[i])

    def journal_calm_twin_document(self):
        """(canonical sidecar text, block) of the rows recorded so far (finished episodes only); the block also
        updates sa_calm_twin_header. The evaluator publishes the text next to its certificate."""
        rec = getattr(self, "_twin_recorder", None)
        if rec is None:
            raise RuntimeError("this env records no calm twin (no record plan)")
        from .conditions.sa_hazard import twin as sa_twin
        doc, text = sa_twin.sidecar_document(rec.meta, rec.rows)
        block = {"sidecar_sha256": doc["sha256"], "rows": len(rec.rows), "unfinished_rows": len(rec.live),
                 "aborted_rows": int(self._twin_aborted_rows)}
        self.sa_calm_twin_header.update(block)
        return text, dict(block)

    def _journal_sa_inputs(self, env_id, episode):
        """(TaskContext, regions) of the row's REAL journal layout (the family's appearing admission inputs)."""
        from .conditions.appearing import families
        from .training_hazards import call_admission_inputs
        cfg = self.cfg
        module = families.family_module(cfg.journal_task)
        extras = {}
        if hasattr(cfg, "hazard_wall_version"):
            extras["wall_version"] = int(cfg.hazard_wall_version)
        if hasattr(cfg, "berth_walls"):
            extras["berth_walls"] = bool(cfg.berth_walls)
        item = tuple(call_admission_inputs(module.appearing_admission_inputs, cfg.journal_task, cfg.vehicle,
                                           int(getattr(cfg, "journal_geometry_tier", 2)), int(cfg.seed),
                                           int(env_id), int(episode), extras=extras))
        return item[0], (item[3] if len(item) > 3 else None)

    def _journal_sa_reset(self, ids, episodes, poses, route_lengths):
        from .conditions.sa_hazard import core as sa_core
        from .conditions.sa_hazard import RowSpec, l_ref_fallback
        bridge = self._sa_bridge
        mixture = getattr(self._conditions, "training_mixture", None)     # read at every reset (attached late)
        book = self._journal_sa_delivery_book(mixture, sa_core)           # train_mix_d2 (None otherwise)
        for i in ids:
            row = bridge.rows.get(int(i))
            if row is not None and not row["finished"]:
                self.journal_aborted_sa_hazards.append(bridge.finish(int(i), "aborted"))
                if book is not None:
                    _sa_delivery_finish(book, row, "aborted")
        specs = {}
        task = self.cfg.journal_task
        if mixture is not None and self._sa_mode == "sham":
            raise ValueError("sa.sham=true is an evaluation arm; a training mixture cannot carry it")
        for k, (i, episode) in enumerate(zip(ids, episodes)):
            i, episode = int(i), int(episode)
            if mixture is not None:                         # training: the mixture's component of this episode
                chans = []
                for fam, _ in self._sa_channels:
                    dose = int(mixture.hazard_dose(fam, i, episode))
                    if dose > 0:
                        chans.append((fam, dose))
            else:
                chans = list(self._sa_channels)
            context, regions = self._journal_sa_inputs(i, episode)
            terrain = sa_core.terrain_of(context, regions)
            l_ref, source = None, "family"
            if route_lengths is not None:
                l_ref = float(route_lengths[k])
            if l_ref is None or not l_ref > 0.0:
                l_ref, source = l_ref_fallback(context), "context_polyline"
            key = _dynamic().EpisodeKey(int(self.cfg.seed), i, episode, sa_core.stream_group(task))
            specs[i] = RowSpec(key, terrain, l_ref, poses[i], chans, l_ref_source=source)
        retract = bridge.reset_rows(specs)
        if book is not None:                                # train_mix_d2: assigned / unavailable at the reset
            for i in ids:
                _sa_delivery_assign(book, bridge.rows[int(i)])
        self._journal_sa_publish(retract)
        bridge.substep({int(i): 0 for i in ids}, {int(i): poses[int(i)] for i in ids})

    def _journal_sa_delivery_book(self, mixture, sa_core):
        """train_mix_d2 (GPT r1 item 2): the per "<suite>@D<dose>" delivery book of a mode-d1_d2 training mixture
        (None otherwise: mode d1 and evaluation keep no book, nothing else changes). Fails closed when the
        mixture names another SA rule than the one this process runs."""
        if mixture is None or getattr(mixture, "mode", "d1") == "d1":
            return None
        if mixture.hazard_rule != sa_core.RULE_VERSION:
            raise ValueError("the training mixture names SA rule %r, this process runs %r"
                             % (mixture.hazard_rule, sa_core.RULE_VERSION))
        book = getattr(self, "_sa_delivery", None)
        if book is None:
            book = self._sa_delivery = {}
        return book

    def journal_sa_delivery(self):
        """train_mix_d2 (GPT r1 item 2): {"<suite>@D<dose>": {assigned, unavailable, unavailable_reasons, available,
        released, not_released, aborted, open}} of the SA hazard channels the mixture assigned so far (None without a
        mode-d1_d2 book). assigned = unavailable + available; available = released + not_released + aborted + open.
        GPT r2 item 2: released = every channel that released, once (episode done, aborted, or still running at this
        call); not_released = done without a release; aborted = reset before a done without a release; open = still
        running without a release."""
        book = getattr(self, "_sa_delivery", None)
        if book is None:
            return None
        live = _sa_delivery_live(self._sa_bridge.rows)
        out = {}
        for key, entry in sorted(book.items()):
            released = entry["released"] + live.get(key, 0)
            done = released + entry["not_released"] + entry["aborted"]
            out[key] = dict(entry, unavailable_reasons=dict(sorted(entry["unavailable_reasons"].items())),
                            released=released, open=entry["available"] - done)
        return out

    def _journal_sa_publish(self, samples):
        if self._sa_mode != "live":
            return
        if samples["dynamic"]:
            publish = getattr(self, "_journal_publish_d7", None)
            if publish is not None:
                publish(samples["dynamic"])
        if samples["appearing"]:
            self._journal_hook("_journal_publish_appearing")(samples["appearing"])

    def _journal_sa_step(self, robot_data, env_origins, control):
        ticks = [int(t) for t in self._d7_tick.detach().to("cpu").tolist()]
        poses = self._journal_poses(robot_data, env_origins)
        call = self._sa_bridge.control if control else self._sa_bridge.substep
        samples = call({i: t for i, t in enumerate(ticks) if i in poses}, poses)
        self._journal_sa_publish(samples)
        if getattr(self, "_mix_d2_evidence", None) is not None:    # train_mix_d2 smoke evidence (absent otherwise)
            self._mix_d2_evidence.sa_samples(samples)

    def journal_sa_contact(self, family):
        """[N] bool swept-contact latch of the live SA hazard of ``family`` (all False otherwise)."""
        n = int(self.num_envs)
        bridge = getattr(self, "_sa_bridge", None)
        values = [False] * n if bridge is None else [bool(bridge.contact(i, family)) for i in range(n)]
        return torch.tensor(values, dtype=torch.bool, device=self._d7_tick.device)

    def _journal_appearing_setup(self, resolved, appearing_pool, envelope, family):
        """Appearing suite config, pool, bridge, header block and pairing primitive (G3 rule 8)."""
        cfg = self.cfg
        aconfig, apool, aruntime = _appearing()
        task = cfg.journal_task
        if task not in tuple(getattr(self, "journal_appearing_tasks", ())):
            raise ValueError(f"the appearing suite is not wired on journal task {task!r} of family {family!r} "
                             f"(phase-1 prototype: {', '.join(aconfig.WIRED_TASKS)})")
        for hook in ("_journal_publish_appearing", "_journal_appearing_geometry"):
            self._journal_hook(hook)
        suite = resolved.appearing_config(cfg.vehicle)
        pool = appearing_pool if appearing_pool is not None else getattr(cfg, "journal_appearing_pool", None)
        record = None
        if pool is None:
            # G3c: the pool FILE comes from the runtime pool directory (the bundle) when one is set,
            # else from the in-repo folder; the in-repo manifest pin is checked either way
            runtime_dir, runtime_source = apool.runtime_pool_dir(cfg)
            pool, record = apool.load_pinned_pool(family, task, cfg.vehicle, int(cfg.seed),
                                                  int(getattr(cfg, "journal_geometry_tier", 2)),
                                                  suite_identity=suite.identity(), runtime_dir=runtime_dir,
                                                  runtime_source=runtime_source)
        if not callable(getattr(pool, "assignment", None)) or not hasattr(pool, "pool_digest"):
            raise ValueError("the appearing suite needs its admitted pool (assignment(key, dose), pool_digest)")
        identity = getattr(pool, "suite_identity", None)
        if identity is not None and dict(identity) != suite.identity():
            raise ValueError("the appearing pool was admitted with a different suite configuration")
        if getattr(pool, "task", task) != task or getattr(pool, "vessel_id", cfg.vehicle) != cfg.vehicle \
                or getattr(pool, "seed", int(cfg.seed)) != int(cfg.seed):
            raise ValueError("the appearing pool belongs to another task, vessel or seed")
        from . import journal_cfg_v2 as plans
        base_max, reserve = int(plans.STATIC_CAPACITY[task]), int(plans.D7_RESERVED_SLOTS[task])
        slot = aconfig.appearing_slot(base_max, reserve)
        bridge = aruntime.AppearingBridge(task, slot, float(cfg.sim.dt), envelope.top_speed_mps,
                                          envelope.footprint, envelope.t_avoid_s,
                                          gap_override_m=suite.gap_override_m)     # G20b diagnostic token
        n = int(self.num_envs)
        self._appearing_suite = suite
        self._appearing_pool = pool
        self._appearing_bridge = bridge
        self._appearing_slot = slot
        self._journal_appearing_samples = {}
        self.episode_appearing_hazards = [None for _ in range(n)]
        self.journal_aborted_appearing_hazards = []
        header = {"schema": "usvbench.appearing_header/1", "suite": asdict(suite), "dose": suite.dose,
                  "suite_version": suite.version, "hazard_group": aconfig.hazard_group(task), "slot": slot,
                  "reference_speed_mps": aconfig.REFERENCE_SPEED_MPS, "t_avoid_s": envelope.t_avoid_s,
                  **aconfig.ladder_header(envelope),          # G20b: gaps in metres + equivalent k per dose
                  "footprint": [envelope.footprint.x_min_m, envelope.footprint.x_max_m,
                                envelope.footprint.y_min_m, envelope.footprint.y_max_m],
                  "trigger_rule": ("once per control step after the physics substeps; first gap (D7 footprint to "
                                   "cylinder surface) <= d_k -> physical and visible at once"),
                  "exposure_rule": apool.D16_RULE, "beyond_grid_rule": apool.D24_RULE,
                  "pool_pinned": record is not None}
        if suite.gap_override_m is not None:            # G20b: diagnostic only (refused in official runs)
            header["gap_override_m"] = suite.gap_override_m
        block = getattr(pool, "header_block", None)
        if callable(block):
            header.update(block())
        else:
            header["pool_digest"] = pool.pool_digest
        if record is not None:
            header.update(pool_file=record["file"], pool_sha256=record["sha256"],
                          pool_manifest=record["manifest"], pool_manifest_sha256=record["manifest_sha256"],
                          pool_source=record["source"], pool_source_detail=record["source_detail"])
        self.appearing_hazard_header = header
        self.journal_pairing_inventory = tuple(sorted(set(self.journal_pairing_inventory)
                                                      | {pairing.APPEARING_PRIMITIVE}))

    # ------------------------------------------------------------- pre-physics --
    def journal_pre_physics(self, actions):
        """Clamp to [-1, 1] once (D13); start a control step; return the actions."""
        if self._journal_substeps not in (None, self._journal_decimation):
            raise RuntimeError(f"previous control step ran {self._journal_substeps} journal substeps, "
                               f"expected decimation {self._journal_decimation}")
        acts = self._conditions.action_in(actions.clamp(-1.0, 1.0))
        self._journal_actions = acts
        self._journal_substeps = 0
        self._jtrace("pre_physics")
        return acts

    # ----------------------------------------------------------------- substep --
    def _journal_host_state(self, robot_data, env_origins, ticks=None):
        """G11: the host copies the per-quantity transfers made, in ONE device-to-host copy.

        Returns host tensors (xy, quat, v[, ticks]) with the bits of
        (pose[:, :2] - env_origins[:, :2]).detach().to("cpu"), pose[:, 3:7].detach().to("cpu"),
        vel[:, :2].detach().to("cpu") (and ticks.detach().to("cpu")); the float64 widening
        then runs on the host, where the blocking .to("cpu", torch.float64) copies ran it."""
        pose = robot_data.root_link_pose_w
        vel = robot_data.root_com_vel_w
        parts = [(pose[:, :2] - env_origins[:, :2]).detach(), pose[:, 3:7].detach(), vel[:, :2].detach()]
        if ticks is not None:
            parts.append(ticks.detach())
        return host_copies(parts)

    def _journal_poses(self, robot_data, env_origins, host=None):
        if host is None:
            host = self._journal_host_state(robot_data, env_origins)
        xy = host[0].to("cpu", torch.float64)
        yaw = _yaw_from_quat(host[1].to("cpu", torch.float64))
        v = host[2].to("cpu", torch.float64)
        surge = v[:, 0] * torch.cos(yaw) + v[:, 1] * torch.sin(yaw)
        Pose = _dynamic().Pose
        rows = torch.stack((xy[:, 0], xy[:, 1], yaw, surge), -1).tolist()
        # A non-finite row (engine blow-up) must reach the family contract as code 9
        # (non_finite_state): it is left out of the D7 step instead of raising in E4 Pose.
        return {i: Pose(float(r[0]), float(r[1]), float(r[2]), float(r[3])) for i, r in enumerate(rows)
                if all(math.isfinite(v) for v in r)}

    def _journal_d7_step(self, robot_data, env_origins):
        host = self._journal_host_state(robot_data, env_origins, ticks=self._d7_tick)   # G11: one transfer
        ticks = [int(t) for t in host[3].tolist()]
        poses = self._journal_poses(robot_data, env_origins, host=host)
        samples = self._d7_bridge.step({i: t for i, t in enumerate(ticks) if i in poses}, poses)
        self._journal_d7_samples = samples
        publish = getattr(self, "_journal_publish_d7", None)
        if publish is not None:
            publish(samples)
        return samples

    def _journal_appearing_step(self, robot_data, env_origins, check_trigger):
        """Appearing bridge at the row tick (G3); the trigger check only at the control rate."""
        ticks = [int(t) for t in self._d7_tick.detach().to("cpu").tolist()]
        poses = self._journal_poses(robot_data, env_origins)
        samples = self._appearing_bridge.step({i: t for i, t in enumerate(ticks) if i in poses}, poses,
                                              check_trigger=check_trigger)
        self._journal_appearing_samples = samples
        self._journal_hook("_journal_publish_appearing")(samples)
        return samples

    def journal_appearing_contact(self):
        """[N] bool swept-contact latch of the appearing cylinder (all False without the suite)."""
        n = int(self.num_envs)
        bridge = getattr(self, "_appearing_bridge", None)
        values = [False] * n if bridge is None else [bridge.contact(i) for i in range(n)]
        return torch.tensor(values, dtype=torch.bool, device=self._d7_tick.device)

    def journal_substep(self, robot_data, env_origins, water_surface_z):
        """One physics substep (DESIGN_E3 section 3); returns [N,1,3] force and torque."""
        if self._journal_actions is None:
            raise RuntimeError("journal_pre_physics must run before journal_substep")
        if self._journal_substeps >= self._journal_decimation:
            raise RuntimeError("more journal substeps than the decimation in one control step")
        water_level = water_surface_z + self._journal_elevation
        self._journal_hook("_journal_observe_physics")(robot_data, env_origins, water_level)
        self._journal_d7_step(robot_data, env_origins)
        if getattr(self, "_appearing_bridge", None) is not None and not getattr(self, "_sa_live_appearing", False):
            self._journal_appearing_step(robot_data, env_origins, check_trigger=False)
        if getattr(self, "_sa_bridge", None) is not None:          # g77dev_32: swept contact + intruder sample
            self._journal_sa_step(robot_data, env_origins, control=False)
        pose = robot_data.root_link_pose_w
        vel = robot_data.root_com_vel_w
        inputs = self._conditions.physics_inputs(vel, pose[:, 3:7])
        step = self._hydro_v2.step_from_root_link(self._journal_actions, pose, vel, env_origins,
                                                  mean_water_level_local=water_surface_z,
                                                  **inputs.as_kwargs())
        self.journal_last_step = step
        if getattr(self, "_green_water", None) is not None:      # G10: same pose, clock and waves (read-only)
            self._green_water.observe(pose, env_origins, water_surface_z, step.time_s, inputs.waves)
            for monitor in getattr(self, "_green_water_report", {}).values():     # T25 (T1.35d), read-only
                monitor.observe(pose, env_origins, water_surface_z, step.time_s, inputs.waves)
        self._journal_elevation = step.waves.elevation.detach().clone()
        self._d7_tick += 1
        self._journal_substeps += 1
        self._jtrace("substep")
        return step.force_actor.unsqueeze(1), step.torque_actor.unsqueeze(1)

    # ------------------------------------------------------------------- dones --
    def journal_pre_dones(self, robot_data, env_origins, water_surface_z):
        """D7 final bridge step (B06) + D8 water level for the contract step()."""
        if self._journal_substeps != self._journal_decimation:
            raise RuntimeError(f"journal_pre_dones after {self._journal_substeps} substeps "
                               f"(decimation {self._journal_decimation})")
        self._journal_d7_step(robot_data, env_origins)
        if getattr(self, "_appearing_bridge", None) is not None and not getattr(self, "_sa_live_appearing", False):
            self._journal_appearing_step(robot_data, env_origins, check_trigger=True)
        if getattr(self, "_sa_bridge", None) is not None:          # g77dev_32: control-rate trigger / release
            self._journal_sa_step(robot_data, env_origins, control=True)
        if getattr(self, "_twin_recorder", None) is not None:      # stage 1d: calm cell records its 10 Hz twin
            self._journal_twin_control(robot_data, env_origins)
        if getattr(self, "_mix_d2_evidence", None) is not None:    # train_mix_d2 smoke evidence (absent otherwise)
            self._mix_d2_evidence.control(robot_data, water_surface_z)
        contact =torch.tensor([bool(self._d7_bridge.contact(i)) for i in range(int(self.num_envs))],
                               dtype=torch.bool, device=self._d7_tick.device)
        if getattr(self, "_sa_live_dynamic", False):                # the SA intruder joins the D7 contact latch
            contact = contact | self.journal_sa_contact("dynamic")
        self._jtrace("pre_dones")
        return JournalPreDones(water_surface_z + self._journal_elevation, contact)

    def journal_dones(self, contract_codes):
        """D9 publisher + completed-episode latch (BEFORE reset); returns (terminated, truncated)."""
        terminated, truncated = termination_masks_from_codes(contract_codes)
        publish_termination_codes(self, contract_codes, terminated=terminated, truncated=truncated)
        codes = [int(c) for c in contract_codes.detach().to("cpu").tolist()]
        family_hashes = self._journal_hook("_journal_family_scenario_hashes")
        recorder = getattr(self, "_twin_recorder", None)
        twin_ticks = None
        for i, code in enumerate(codes):
            if code == 0:
                continue
            if recorder is not None and i in recorder.live:       # stage 1d: the finished episode's twin row
                if twin_ticks is None:
                    twin_ticks = [int(t) for t in self._d7_tick.detach().to("cpu").tolist()]
                recorder.finish_row(i, termination_code_name(code), twin_ticks[i])
            if getattr(self, "_mix_d2_evidence", None) is not None:    # train_mix_d2 smoke evidence (absent otherwise)
                self._mix_d2_evidence.done(i, termination_code_name(code))
            stamp = self._conditions.episode_stamp(i)
            envelope = self._d7_bridge.finish(i, termination_code_name(code))
            hashes = pairing.episode_scenario_hashes(stamp, envelope, family_hashes(i),
                                                     family=self._journal_family)
            if getattr(self, "_appearing_bridge", None) is not None and not getattr(self, "_sa_live_appearing", False):
                appearing = self._appearing_bridge.finish(i, termination_code_name(code))
                hashes[pairing.APPEARING_PRIMITIVE] = pairing.appearing_primitive_hash(appearing)
                hashes = dict(sorted(hashes.items()))
                self.episode_appearing_hazards[i] = appearing
            if getattr(self, "_sa_bridge", None) is not None:      # g77dev_32: SA stamp + trajectory latch
                sa_stamp = self._sa_bridge.finish(i, termination_code_name(code))
                if getattr(self, "_sa_delivery", None) is not None:      # train_mix_d2 delivery book
                    _sa_delivery_finish(self._sa_delivery, self._sa_bridge.rows[i], "finished")
                self.episode_sa_hazards[i] = sa_stamp
                self.episode_sa_trajectories[i] = list(self._sa_bridge.trajectory(i))
            self.episode_conditions[i] = stamp
            self.episode_dynamic_hazards[i] = envelope
            self.episode_scenario_hashes[i] = hashes
            if getattr(self, "_green_water", None) is not None:   # G10 latch (before the reset)
                self.episode_green_water[i] = self._green_water.episode_record(i, stamp["runtime"]["runtime_ticks"])
                self.episode_green_water_diagnostics[i] = self._green_water.episode_diagnostics(i)   # G18
                if getattr(self, "_green_water_report", None):                             # T25 (T1.35d)
                    self.episode_green_water_report[i] = green_water.report_episode(
                        self._green_water_report, i, stamp["runtime"]["runtime_ticks"])
        self._jtrace("dones")
        return terminated, truncated

    # ------------------------------------------------------- v-next runtime cap --
    def journal_runtime_deadline_s(self, env_id, task_episode, frozen_deadline_s):
        """The contract twin's deadline of a new episode (deadline uncap, owner decision 2026-11-26).

        Referee v1 (default): the frozen admitted deadline, unchanged (the same float). Referee v-next:
        max(frozen deadline, first control tick at or after the v-next extreme time) with k_extreme over the
        episode's condition components (the training mixture's component, else the resolved stack's levels and
        combinations: the inputs cert_v3.referee_vnext_fields reads), journal_referee_vnext.runtime_deadline_s.
        The record of the last call per row is kept in ``journal_runtime_caps``."""
        if getattr(self, "_journal_referee", "v1") != "vnext":
            return frozen_deadline_s
        referee = _referee_vnext()
        cfg = self.cfg
        resolved = getattr(cfg, "journal_conditions", None)
        mixture = getattr(getattr(self, "_conditions", None), "training_mixture", None)
        levels = dict(getattr(resolved, "levels", ()) or ()) if resolved is not None else {}
        combos = ([name for name in getattr(resolved, "presets", ()) if str(name).startswith("journal.combo.")]
                  if resolved is not None else [])
        components, combinations = referee.episode_components(levels, combos, mixture=mixture, env_id=env_id,
                                                              episode=task_episode)
        cap, record = referee.runtime_deadline_s(task=cfg.journal_task, vessel=cfg.vehicle,
                                                 frozen_deadline_s=float(frozen_deadline_s), components=components,
                                                 combinations=combinations, table=self._journal_referee_table,
                                                 control_dt_s=journal_cfg_v2.CONTROL_DT_S)
        if cap > float(cfg.episode_length_s) + 1.0e-9:
            raise ValueError("v-next runtime cap %.6f s exceeds the env cfg's episode cap %.6f s"
                             % (cap, float(cfg.episode_length_s)))
        caps = getattr(self, "journal_runtime_caps", None)
        if caps is None:
            caps = self.journal_runtime_caps = [None] * int(self.num_envs)
        caps[int(env_id)] = dict(record, components=["%s_D%d" % c for c in components])
        return cap

    # ------------------------------------------------------------------- reset --
    def journal_reset(self, env_ids, reference_axis_rad, task_episode_ids, outage_start_s=None,
                      reference_route_length_m=None):
        """runtime.reset -> conditions.reset_runtime -> configure_runtime -> bridge rows + tick 0.

        G28: ``reference_route_length_m`` = the reset rows' nominal (witness) route lengths; divided by the
        vessel's modelled TOP speed (VesselRecord.top_speed_m_s = registry speeds.top_model_m_s, the value the
        certificates stamp as speed_reference) it is the T_ref of the perception outage start rule
        (perception_v3.OUTAGE_ROUTE_RULE). Dropout fix (owner 2026-11-02): v2.6.6 divided by the 1.0 m/s
        cruise reference, which every controller outruns 2-3x, so most outages began after the episode had
        ended; at top speed a vessel has covered at most the fraction f of the reference route when the
        outage begins. With the outage axis active a reset must name a start rule
        (``outage_start_s`` = the task critical phase, or the route length); there is no silent fallback.
        """
        ids = torch.as_tensor(env_ids, dtype=torch.long).detach().to("cpu").flatten()
        if ids.numel() == 0:
            return None
        reference_duration_s = None
        if reference_route_length_m is not None:
            top = float(journal_cfg_v2.vessel_record(self.cfg.vehicle).top_speed_m_s)   # dropout fix 2026-11-02
            reference_duration_s = (torch.as_tensor(reference_route_length_m, dtype=torch.float64)
                                    .detach().to("cpu").flatten() / top)
        perception = getattr(self._conditions, "perception", None)
        if outage_start_s is None and reference_duration_s is None and perception is not None \
                and bool(getattr(perception, "axes", {}).get("outage", False)):
            raise ValueError("perception outage cell: journal_reset needs outage_start_s (task critical phase) or "
                             "reference_route_length_m (G28 reference-route rule); no fallback window")
        if task_episode_ids is None:
            raise ValueError("task_episode_ids is mandatory at every journal reset (CONTEXT_R4 D7)")
        episodes = [int(e) for e in torch.as_tensor(task_episode_ids).detach().to("cpu").flatten().tolist()]
        if len(episodes) != ids.numel():
            raise ValueError("one task episode index per reset env is required")
        rows = self._d7_bridge.rows
        for i in ids.tolist():
            if i in rows and not rows[i]["finished"]:
                # reset without a completed latch (e.g. a manual env.reset): stamp as aborted,
                # never as a certificate record
                self.journal_aborted_dynamic_hazards.append(self._d7_bridge.finish(i, "aborted"))
        device_ids = ids.to(self._d7_tick.device)
        self._hydro_v2.reset(device_ids)
        if getattr(self, "_green_water", None) is not None:      # G10: reset rows only
            self._green_water.reset(device_ids)
            for monitor in getattr(self, "_green_water_report", {}).values():     # T25 (T1.35d)
                monitor.reset(device_ids)
        extra = {} if reference_duration_s is None else {"reference_duration_s": reference_duration_s}   # G28
        self._conditions.reset_runtime(ids, reference_axis_rad=reference_axis_rad,
                                       task_episode_ids=torch.as_tensor(episodes, dtype=torch.long),
                                       outage_start_s=outage_start_s, **extra)
        self._conditions.configure_runtime(self._hydro_v2, ids)
        if getattr(self, "_journal_spawn_on_waves", False):     # G18 option (on by default since T1.35a)
            self._journal_wave_spawn(device_ids)
        dynamic = _dynamic()
        seed, task = int(self.cfg.seed), self.cfg.journal_task
        assignments = {}
        # g77dev_32: with the SA intruder live, the D7 rows run the pool's D0 object (evaluation pool: dose 0;
        # training pool: its D24 object at the training dose, gate.sa_replaced)
        d7_dose = int(self._sa_d7_dose) if getattr(self, "_sa_live_dynamic", False) else int(self._d7_suite.dose)
        for i, episode in zip(ids.tolist(), episodes):
            key = dynamic.EpisodeKey(seed, int(i), int(episode), _d7_group(task))
            try:
                assignments[int(i)] = self._d7_pool.assignment(key, d7_dose)
            except KeyError:
                raise ValueError(f"no admitted D7 assignment for {key} at dose D{d7_dose} "
                                 "(preflight error, never an in-episode redraw; D7 B02)") from None
        self._d7_bridge.reset_rows(tuple(int(i) for i in ids.tolist()), assignments)
        self._d7_tick[device_ids] = 0
        self._journal_elevation[device_ids] = 0.0
        poses = self._journal_poses(self.robot.data, self.scene.env_origins)
        samples = self._d7_bridge.step({int(i): 0 for i in ids.tolist()},
                                       {int(i): poses[int(i)] for i in ids.tolist()})
        self._journal_d7_samples.update(samples)
        publish = getattr(self, "_journal_publish_d7", None)
        if publish is not None:
            publish(samples)
        if getattr(self, "_appearing_bridge", None) is not None and not getattr(self, "_sa_live_appearing", False):
            self._journal_appearing_reset(ids, episodes, poses)
        if getattr(self, "_sa_bridge", None) is not None:          # g77dev_32: SA rows (+ retraction samples)
            lengths = None
            if reference_route_length_m is not None:
                lengths = [float(v) for v in torch.as_tensor(reference_route_length_m, dtype=torch.float64)
                           .detach().to("cpu").flatten().tolist()]
            self._journal_sa_reset(ids.tolist(), episodes, poses, lengths)
        if getattr(self, "_twin_recorder", None) is not None:      # stage 1d: twin rows start at the reset pose
            self._journal_twin_reset(ids.tolist(), episodes, poses)
        if getattr(self, "_mix_d2_evidence", None) is not None:    # train_mix_d2 smoke evidence (absent otherwise)
            self._mix_d2_evidence.reset(ids.tolist(), episodes)
        self._jtrace("reset")
        return None

    def _journal_wave_spawn(self, device_ids):
        """G18 option: rewrite the reset rows' root state onto the filtered wave surface (wave_spawn.py)."""
        # T25 (T1.35a, on by default): only the just-configured reset rows must be ready (a first partial reset of a
        # fresh env is legal); same realisation object as wave_source() once every env has been reset
        waves = self._conditions.wave_source_for_reset(device_ids)
        if waves is None:
            return
        rows = getattr(self._conditions, "training_wave_rows", None)   # G19b: a training mixture's rows with
        if rows is not None:                                            # the waves gate off keep the calm spawn
            device_ids = rows(device_ids)                               # (same object without a mixture)
            if device_ids.numel() == 0:
                return
        data = self.robot.data
        state = wave_spawn.wave_following_root_state(
            waves, self._hydro_v2.profile, data.root_link_pose_w, data.root_com_vel_w, self.scene.env_origins,
            device_ids)
        evidence = getattr(self, "_mix_d2_evidence", None)       # train_mix_d2 smoke evidence (absent otherwise)
        pose_calm = None if evidence is None else data.root_link_pose_w[device_ids].detach().clone()
        self.robot.write_root_state_to_sim(state, device_ids)
        if evidence is not None:
            evidence.spawn(device_ids, pose_calm, state, waves, self._hydro_v2.profile)

    def _journal_appearing_reset(self, ids, episodes, poses):
        """Appearing rows (D16 not-admitted / D24 beyond-grid keys run D0) + the tick-0 step (G3)."""
        aconfig, _, _ = _appearing()
        bridge = self._appearing_bridge
        rows = bridge.rows
        for i in ids.tolist():
            if i in rows and not rows[i]["finished"]:
                self.journal_aborted_appearing_hazards.append(bridge.finish(i, "aborted"))
        seed, task = int(self.cfg.seed), self.cfg.journal_task
        dose = int(self._appearing_suite.dose)
        geometry = self._journal_hook("_journal_appearing_geometry")
        assignments = {}
        for i, episode in zip(ids.tolist(), episodes):
            key = _dynamic().EpisodeKey(seed, int(i), int(episode), aconfig.hazard_group(task))
            try:
                assignment = self._appearing_pool.assignment(key, dose)
            except KeyError:
                raise ValueError(f"no appearing assignment for {key} at dose D{dose} (preflight error: the key "
                                 "lies outside the appearing pool's grid, seed or group)") from None
            if not assignment.beyond_offered_grid and assignment.geometry_id != geometry(int(i)):
                raise ValueError(f"appearing assignment {key} was admitted on layout {assignment.geometry_id}, "
                                 f"the env built {geometry(int(i))} (D16 never redraws)")
            assignments[int(i)] = assignment
        bridge.reset_rows(tuple(int(i) for i in ids.tolist()), assignments)
        samples = bridge.step({int(i): 0 for i in ids.tolist()}, {int(i): poses[int(i)] for i in ids.tolist()})
        self._journal_appearing_samples.update(samples)
        self._journal_hook("_journal_publish_appearing")(samples)

    # --------------------------------------------------------------- estimates --
    def journal_estimates(self, true_com_xy_local, body_rates, rays):
        """D5 own-state estimates (each group once per control step, counted)."""
        if rays is None:
            raise ValueError("journal contracts carry the 36-ray block: pass the physical ranges (D14)")
        est = JournalEstimates(self._conditions.estimate_position(true_com_xy_local),
                               self._conditions.estimate_velocity(body_rates),
                               self._conditions.estimate_rays(rays))
        self.journal_estimate = est
        self._jtrace("estimates")
        return est

    # ----------------------------------------------------------- certificates --
    def journal_episode_record(self, env_id):
        """Latched finished-episode record {conditions, dynamic_hazards, scenario_hashes[, appearing_hazards]
        [, green_water (G10, waves in the stack)]}."""
        i = int(env_id)
        if not self.episode_conditions[i]:
            raise RuntimeError(f"env {i} has no completed journal episode latched")
        record = {"conditions": self.episode_conditions[i],
                  "dynamic_hazards": self.episode_dynamic_hazards[i],
                  "scenario_hashes": dict(self.episode_scenario_hashes[i])}
        if getattr(self, "_appearing_bridge", None) is not None and not getattr(self, "_sa_live_appearing", False):
            record["appearing_hazards"] = self.episode_appearing_hazards[i]
        if getattr(self, "_sa_bridge", None) is not None:          # g77dev_32 (absent on calm / always-on stacks)
            record["sa_hazard"] = self.episode_sa_hazards[i]
        if getattr(self, "_green_water", None) is not None:      # G10 (waves in the stack only)
            record["green_water"] = self.episode_green_water[i]
            record["green_water_diagnostics"] = self.episode_green_water_diagnostics[i]   # G18 (read-only)
            if getattr(self, "_green_water_report", None):                          # T25 (T1.35d, report-only)
                record["green_water_report"] = self.episode_green_water_report[i]
        return record

    def journal_rollpitch_damping_stamp(self):
        """T25 (T1.35b) header block ``rollpitch_damping``: journal-default vs used roll/pitch damping.

        Read by cert_v3 (the header blocks of journal_certificate_header stay unchanged). ``pinned`` is the
        profile of cfg.journal_vehicle_options without the diagnostic override, ``used`` the profile the
        HydroV2Runtime runs (cross-checked)."""
        cfg = self.cfg
        if self._hydro_v2.profile is not self.journal_vehicle.hydro_profile:
            raise RuntimeError("the runtime profile is not the journal vehicle's profile")
        pinned = resolve_journal_vehicle(cfg.vehicle, **dict(getattr(cfg, "journal_vehicle_options", None) or {}))
        return rollpitch_override.stamp(cfg.vehicle, rollpitch_override.profile_values(pinned.hydro_profile),
                                        rollpitch_override.profile_values(self._hydro_v2.profile),
                                        rollpitch_override.cfg_override(cfg))

    def journal_certificate_header(self, treatment=None):
        """Header blocks: schema-3 stamp, D7 header, D11 pairing declaration[, appearing header]
        [, green_water_header (G10, waves in the stack)]."""
        header = {"conditions": self._conditions.certificate_stamp(),
                  "dynamic_hazards_header": dict(self.dynamic_hazard_header),
                  "pairing": pairing.pairing_declaration(self.journal_pairing_inventory, treatment),
                  "journal_mixin": MIXIN_VERSION}
        if getattr(self, "_appearing_bridge", None) is not None:
            header["appearing_hazards_header"] = dict(self.appearing_hazard_header)
        if getattr(self, "_sa_bridge", None) is not None:          # g77dev_32 (absent on calm / always-on stacks)
            header["sa_hazard_header"] = dict(self.sa_hazard_header)
        if getattr(self, "sa_calm_twin_header", None) is not None:  # stage 1d: calm-twin record plan (absent else)
            header["sa_calm_twin"] = dict(self.sa_calm_twin_header)
        if getattr(self, "_green_water", None) is not None:      # G10 (waves in the stack only)
            header["green_water_header"] = self._green_water.header()
            if getattr(self, "_green_water_report", None):                          # T25 (T1.35d, report-only)
                header["green_water_header"]["report_points"] = green_water.report_header(self._green_water_report)
            if getattr(self, "_journal_spawn_on_waves", False):   # G18 option: stamped when on (default, T1.35a)
                header["green_water_header"]["spawn"] = wave_spawn.stamp()
        return header


class _SAAppearingView:
    """g77dev_32: stands where the route-anchored AppearingBridge stood when the state-anchored cylinder is live, so
    the family code that keys its appearing slot storage, ray block and contact merge on ``_appearing_bridge is
    not None`` keeps working; contact = the SA appearing swept-contact latch. Never stepped or finished (the mixin
    routes those calls to the SA bridge)."""

    def __init__(self, env):
        self._env = env

    def contact(self, env_id):
        return bool(self._env._sa_bridge.contact(int(env_id), "appearing"))

    @property
    def rows(self):
        return self._env._sa_bridge.rows


__all__ = ["JournalEnvMixin", "JournalEstimates", "JournalPreDones", "MIXIN_VERSION"]
