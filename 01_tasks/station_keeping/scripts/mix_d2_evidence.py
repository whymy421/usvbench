"""train_mix_d2 smoke evidence (GPT r2 / r3 item 4): per-episode evidence of a mode-d1_d2 training smoke, persisted in
the run directory so the rental preflight can check it (scripts/check_mix_d2_smoke.py).

Switched on ONLY by ``train_journal_ppo.py --mix-d2-evidence`` (refused unless --purpose training_smoke and
--mixture-mode d1_d2). The trainer attaches a ``Recorder`` to the env as ``env._mix_d2_evidence``; the journal mixin
calls it at five points (all guarded by ``getattr(self, "_mix_d2_evidence", None)``, so without the switch nothing
is read, computed or written). The recorder only READS env state: it never changes actions, physics, conditions,
hazards or rewards. One JSON object per line in ``<out>/mix_d2_evidence.jsonl``; every line carries the run's
random ``run`` id (written once, in the header), so lines of different files cannot be mixed unnoticed:

* ``header``   run id, the trainer's code-tree digest (GPT r4 item 2), task, vessel, mixture digest / mode / hazard
               rule, SA rule, referee, control / physics periods, the D1 and D2 preset Hs, the SA channels and the
               core TTC / headway ratios, and the env's A11 state (``a11``: tiers5, uncapped, the switch values; None
               without an env-side A11 switch; RUN20261210-02);
* ``spawn``    a reset row with the waves gate on: calm-spawn root-link height, written (wave-following) height and
               vertical speed, and, sampled by THIS module from the row's wave field at the hull position and t = 0
               (GPT r3 item 4, independent of the written height): the point surface elevation, the
               footprint-filtered elevation, and the realised sea state (Hs = 4 sqrt(sum a^2 / 2) of the row's
               components). GPT r5: the line is written at the row's FIRST control step after the spawn, with the
               root-link (actor frame, not COM) height read from PhysX itself, after the physics steps of that control
               step, and the physics ticks since the reset. RUN20261210-01: the boat is an Isaac Lab RigidObject, whose
               ``robot.root_physx_view`` is a physx RigidBodyView, read with ``get_transforms()``; an Articulation's
               is an ArticulationView, read with ``get_root_transforms()`` (same [x, y, z, qx, qy, qz, qw] world-frame
               root-link pose; ``physx_source`` names the call). The asset's data buffer is NOT used: Isaac Lab
               copies the requested pose into it at the write, before PhysX applies it (isaaclab
               assets/rigid_object/rigid_object.py and assets/articulation/articulation.py
               write_root_link_pose_to_sim). Without a PhysX view the PhysX fields are null (the checker fails the
               spawn); a view with neither call raises;
* ``health``   the first ``health_steps`` control steps of such a row: all finite, max |heave deviation| from the
               wave-following equilibrium (root-link height above the filtered water level minus its calm-spawn value),
               max tilt, max |vertical speed|, and the termination of ANY of those steps (the window is closed only
               after the last step's dones are known, GPT r3 item 4);
* ``release``  an SA channel's release: episode, family, dose, encounter class, the placement's nominal TTC /
               headway, the same value recomputed from core (ratio x basis), the ratio, the placement residual, the
               release tick, and whether a visible obstacle sample was handed to the family publisher at that step;
* ``episode``  a finished episode: component, dose, termination, elapsed time, the v-next runtime-cap record
               (journal_runtime_caps), line_short (RUN20261210-02: the path line rule's TIMEOUT-coded failure
               before the cap; None without a line rule), ``deadline`` (RUN20261210-02 finding A: the referee
               twin's own deadline of the episode, the rule that set it, ``a11_tiers5`` or ``runtime_cap``, and the
               episode's A11 lines: extreme time, k, its source, the applied deadline; schema /7: the clock offset
               of an A11 route start and whether route_starts is on), ``validation`` (RUN20261211-01: true when the
               episode ended inside a curriculum validation pause, the A11 state's 'validating'), and per SA channel: NA
               reason, released, publisher
               hand-overs (all / after the release tick), the published mover's travel between its first and last
               hand-over, the intervals the bridge tracked after the release (``swept_intervals``, GPT r4 item 1),
               minimum gap. Publication
               counts are keyed by (env, episode, family) (GPT r3 item 3);
* ``end``      the delivery ledger and assigned level counts at close.

``probe`` drives an env (no training) for a fixed number of control steps: ``park`` (zero action: rows in calm
water stay put and run into their deadline -> deterministic timeouts, incl. D2 rows; the deadline is the twin's: the
applied extreme time under A11 tiers5, else the v-next runtime cap) or ``seek`` (steer at the
SA row's route points / goal: the hull travels the route, so state-anchored hazards arm and release).
"""
from __future__ import annotations

import importlib
import json
import math
from pathlib import Path
import sys
import uuid

SCHEMA = "usvbench.mix_d2_evidence/8"     # /5 (RUN20261210-02): header a11, episode line_short + deadline;
#                                           /6 (GPT r8): header referee_inputs, A11 lines route_length_m;
#                                           /7 (iceberg mix_d2): deadline clock_offset_s + route_starts
#                                           /8 (RUN20261211-04): deadline twin_deadline_s may be the string
#                                              TWIN_DEADLINE_MISSING (was null) and is read from deadline_s too;
#                                              a probe file's end line carries 'probe' (seek target, skipped steps)
PHYSX_SOURCE = "root_physx_view.get_root_transforms"   # an Articulation (physx ArticulationView)
PHYSX_SOURCE_RIGID = "root_physx_view.get_transforms"    # a RigidObject (physx RigidBodyView): the boat, RUN20261210-01
PHYSX_SOURCES = (PHYSX_SOURCE, PHYSX_SOURCE_RIGID)
FILE_NAME = "mix_d2_evidence.jsonl"
HEALTH_STEPS = 20
PROBE_DRIVERS = ("park", "seek")
TWIN_ATTRS = ("_journal_twin", "_jph_oracle", "_journal_oracle", "_jtwin", "_jd_oracle", "_oracle")
# RUN20261211-04 (4090 docking smoke run_1): the twin's deadline row is read as `deadline`, else `deadline_s` (the
# docking twin's name); with neither (or no twin) the episode line says so explicitly instead of null; the checker's
# E3 needs a finite number, so this marker fails it
TWIN_DEADLINE_MISSING = "missing"


def _num(value):
    value = float(value)
    return value if math.isfinite(value) else repr(value)


def _tilt_deg(q):
    w, x, y, z = (float(v) for v in q)
    # angle between the body z axis and the world z axis
    cos_tilt = 1.0 - 2.0 * (x * x + y * y)
    return math.degrees(math.acos(max(-1.0, min(1.0, cos_tilt))))


def _yaw(q):
    w, x, y, z = (float(v) for v in q)
    return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


class Recorder:
    def __init__(self, env, path, *, health_steps=HEALTH_STEPS, meta=None, code_tree_sha256=None):
        self.env = env
        layer = env._conditions
        mixture = layer.training_mixture
        if mixture is None or getattr(mixture, "mode", "d1") == "d1":
            raise ValueError("mix_d2 evidence needs a mode-d1_d2 training mixture")
        self.layer, self.mixture = layer, mixture
        self.health_steps = int(health_steps)
        self.path = Path(path)
        self.run_id = uuid.uuid4().hex
        self._file = open(self.path, "x", encoding="ascii", newline="\n")      # never overwrite evidence
        cfg = env.cfg
        self.sim_dt = float(cfg.sim.dt)
        self.control_dt = self.sim_dt * int(cfg.decimation)
        bridge = getattr(env, "_sa_bridge", None)
        self.core = None if bridge is None else importlib.import_module(type(bridge).__module__).core
        self.rows = {}
        self.spawns = {}
        self.published = {}
        cfg2 = getattr(layer, "_cfg2", None)
        self.write({"kind": "header", "schema": SCHEMA, "task": cfg.journal_task, "vessel": cfg.vehicle,
                    "code_tree_sha256": code_tree_sha256,             # GPT r4 item 2: the trainer's tree digest
                    "mixture_sha256": mixture.digest(), "mode": mixture.mode, "hazard_rule": mixture.hazard_rule,
                    "sa_rule": None if self.core is None else self.core.RULE_VERSION,
                    "sa_mode": getattr(env, "_sa_mode", None),
                    "sa_channels": [list(c) for c in getattr(env, "_sa_channels", ())],
                    "appearing_wired": bool(mixture.appearing_wired),
                    "referee": getattr(env, "_journal_referee", "v1"),
                    "control_dt_s": self.control_dt, "physics_dt_s": self.sim_dt, "health_steps": self.health_steps,
                    "hs_m": {"1": float(layer.cfg.waves.hs_m), "2": None if cfg2 is None else float(cfg2.waves.hs_m)},
                    "ttc_ratios": None if self.core is None else [None if r is None else float(r)
                                                                  for r in self.core.TTC_RATIOS],
                    "headway_ratios": None if self.core is None else [None if r is None else float(r)
                                                                      for r in self.core.HEADWAY_RATIOS],
                    "a11": self._a11_header(),                       # RUN20261210-02 finding A
                    "referee_inputs": self._referee_inputs(),        # GPT r8 item 1
                    "meta": meta or {}})

    def _referee_inputs(self):
        """GPT r8 item 1: what the env's referee (journal_env_mixin._referee_vnext) and A11 loaded: the k table sha256s
        (load_table stamps '_sha256'), U_top of the vessel, the task's dwell, the runtime margin. The checker compares
        them with its own pins and derives every extreme time itself."""
        ref = None
        for cls in type(self.env).__mro__:
            mod = sys.modules.get(cls.__module__)
            if mod is not None and callable(getattr(mod, "_referee_vnext", None)):
                ref = mod._referee_vnext()
                break
        table = getattr(self.env, "_journal_referee_table", None)
        a11_table = getattr(getattr(self.env, "_a11", None), "table", None)
        cfg = self.env.cfg
        out = {"kext_table_sha256": table.get("_sha256") if isinstance(table, dict) else None,
               "a11_kext_table_sha256": a11_table.get("_sha256") if isinstance(a11_table, dict) else None,
               "u_top_mps": None, "dwell_s": None, "runtime_margin": None}
        if ref is not None:
            try:
                out.update(u_top_mps=float(ref.U_TOP_MPS[ref.vessel_key(cfg.vehicle)]),
                           dwell_s=float(ref.DWELL_S.get(ref.task_key(cfg.journal_task), 0.0)),
                           runtime_margin=float(ref.RUNTIME_MARGIN))
            except (KeyError, ValueError):
                pass
        return out

    def _a11_header(self):
        """RUN20261210-02 finding A: the env's A11 state (None without an env-side A11 switch). Under rw_terminal
        tiers5 the episode's twin deadline is the applied extreme time (tasks/_shared/a11_family.py reset_rows), not
        the v-next runtime cap; the real D02 path_following trainings (42L2 .. 44L2 and 42M2 .. 44M2) run tiers5."""
        a11 = getattr(self.env, "_a11", None)
        if a11 is None:
            return None
        switches = getattr(a11, "switches", None) or {}
        return {"tiers5": bool(a11.tiers5), "uncapped": bool(a11.uncapped), "has_lines": bool(a11.has_lines),
                "control_dt_s": float(a11.control_dt),
                "switches": {str(k): (v if isinstance(v, (str, int, float, bool)) or v is None else repr(v))
                             for k, v in sorted(switches.items())}}

    def _deadline(self, i):
        """RUN20261210-02 finding A: the deadline that ends episode ``i`` by time, read before the reset: the referee
        twin's own deadline (the oracle's ``deadline`` row, when the oracle has one) and, with A11, the A11 lines of
        the episode (extreme time, k, its source, the deadline A11 applied)."""
        twin = None
        # the first twin (in TWIN_ATTRS order) that has deadline or deadline_s is used
        for name in TWIN_ATTRS:                      # the family's referee twin (as scripts/usvb_trace.TWIN_ATTRS)
            oracle = getattr(self.env, name, None)
            twin = getattr(oracle, "deadline", None)
            if twin is None:                         # RUN20261211-04: the docking twin (journal_contract_torch.py
                twin = getattr(oracle, "deadline_s", None)   # DockingEpisodeBatch) names its deadline row deadline_s
            if twin is not None:
                break
        a11 = getattr(self.env, "_a11", None)
        lines = None
        if a11 is not None and getattr(a11, "lines", None) is not None and a11.lines[i] is not None:
            src = a11.lines[i]
            lines = {k: (_num(src[k]) if isinstance(src.get(k), (int, float)) and not isinstance(src.get(k), bool)
                         else src.get(k))
                     for k in ("extreme_time_s", "k_extreme", "k_source", "episode_deadline_s", "frozen_deadline_s",
                               "extreme_uncapped", "route_length_m")}
            lines["a11_deadline_s"] = _num(a11.deadline[i])
        # schema /7 (iceberg mix_d2): A11 route_starts (tasks/hazard_nav/a11_hazard_nav.py route_reset) starts an
        # episode part-way along the formal route with the clock set forward by clock_offset[i] seconds, and hands the
        # twin deadline - offset; a11.deadline / the lines stay unshifted. 0.0 for a formal start and whenever A11 has
        # no route starts; None without A11
        offset = getattr(a11, "clock_offset", None) if a11 is not None else None
        return {"twin_deadline_s": TWIN_DEADLINE_MISSING if twin is None else _num(twin[i]),
                "rule": "a11_tiers5" if a11 is not None and a11.tiers5 else "runtime_cap",
                "a11_lines": lines,
                "clock_offset_s": None if a11 is None else (0.0 if offset is None else _num(offset[i])),
                "route_starts": None if a11 is None else bool(getattr(a11, "route_starts_on", False))}

    def write(self, obj):
        self._file.write(json.dumps(dict(obj, run=self.run_id), sort_keys=True, allow_nan=False) + "\n")
        self._file.flush()

    def _label(self, i):
        return self.layer.training_component(i), int(self.layer.training_component_level(i))

    def _gates2(self, i):
        g2 = getattr(self.layer, "_gates2", None)
        return [] if g2 is None else [g for g in g2 if bool(g2[g][i])]

    # -------------------------------------------------------------------------------- mixin hooks --
    def spawn(self, device_ids, pose_calm, state, waves, profile):
        """The written rows; the surface is sampled HERE from ``waves`` (point and footprint-filtered elevation at
        the hull position, t = 0) and the realised Hs from the row's component amplitudes."""
        hv2 = importlib.import_module(type(waves).__module__)
        spec = profile.hydro
        origins = self.env.scene.env_origins.detach().to("cpu")
        ids = [int(v) for v in device_ids.detach().to("cpu").tolist()]
        pose_calm, state = pose_calm.detach().to("cpu"), state.detach().to("cpu")

        def row(name, i):
            value = getattr(waves, name)
            return (value[i] if value.ndim == 2 else value).detach().to("cpu", dtype=value.dtype)

        for k, i in enumerate(ids):
            a, k_wave, direction, phase = (row(name, i) for name in ("amplitude", "k", "direction", "phase"))
            kx, ky = k_wave * direction.cos(), k_wave * direction.sin()
            x = float(state[k, 0]) - float(origins[i, 0])
            y = float(state[k, 1]) - float(origins[i, 1])
            theta = kx * x + ky * y + phase                                   # t = 0
            yaw = _yaw(pose_calm[k, 3:7])
            transfer = hv2.footprint_transfer(kx.unsqueeze(0), ky.unsqueeze(0),
                                              a.new_tensor([yaw]), spec.length_m, spec.beam_m)[0]
            self.spawns[i] = {"z_calm_m": _num(pose_calm[k, 2]), "z_written_m": _num(state[k, 2]),
                              "vz_written_mps": _num(state[k, 9]),
                              "eta_point_m": _num((a * theta.cos()).sum()),
                              "eta_filtered_m": _num((transfer * a * theta.cos()).sum()),
                              "hs_realised_m": _num(4.0 * math.sqrt(float((a * a).sum()) / 2.0)),
                              "n_components": int(a.numel())}

    def reset(self, ids, episodes):
        for i, episode in zip(ids, episodes):
            i = int(i)
            old = self.rows.get(i)
            if old is not None and old.get("spawn_line") is not None:   # reset again before any physics step
                self._spawn_line(i, old, None, None, stepped=False)
            if old is not None and old["open"]:                 # reset before a done (manual / aborted)
                self._health(i, old, "reset_before_done")
            name, level = self._label(i)
            waves_on = bool(self.layer._gates["waves"][i])
            spawn = self.spawns.pop(i, None)
            waves_level = (2 if "waves" in self._gates2(i) else 1) if waves_on else 0
            row = {"episode": int(episode), "component": name, "level": level, "waves_level": waves_level,
                   "spawn": spawn, "steps": 0, "open": waves_on and spawn is not None, "pending": False,
                   "finite": True, "max_heave_dev_m": 0.0, "max_tilt_deg": 0.0, "max_abs_vz_mps": 0.0, "ref_m": None}
            row["sk"] = self._sk_start(i)                       # station_keeping only (E6sk_report), else None
            self.rows[i] = row
            if waves_on and spawn is not None:                  # written at the first control step (GPT r5)
                preset = self.layer._cfg2.waves.hs_m if waves_level == 2 else self.layer.cfg.waves.hs_m
                row["spawn_line"] = dict({"kind": "spawn", "env": i, "episode": int(episode), "component": name,
                                          "level": level, "waves_level": waves_level, "hs_preset_m": float(preset)},
                                         **spawn)
            else:
                row["spawn_line"] = None

    def _physx_z(self):
        """The root-link (actor frame, not COM) height of every env as PhysX holds it now, and the PhysX call that
        gave it ((None, None) without a PhysX view). RUN20261210-01: the boat is an Isaac Lab RigidObject, whose
        ``root_physx_view`` is a physx RigidBodyView (``get_transforms``); an Articulation's is an ArticulationView
        (``get_root_transforms``). Both return [x, y, z, qx, qy, qz, qw] per env in the world frame (Isaac Lab sets
        the subspace root to "/") and are what Isaac Lab reads root_link_pose_w from (rigid_object_data.py /
        articulation_data.py). A view with neither call is an error, not a silent null."""
        view = getattr(self.env.robot, "root_physx_view", None)
        if view is None:
            return None, None
        if hasattr(view, "get_root_transforms"):
            return view.get_root_transforms()[:, 2].detach().to("cpu"), PHYSX_SOURCE
        if hasattr(view, "get_transforms"):
            return view.get_transforms()[:, 2].detach().to("cpu"), PHYSX_SOURCE_RIGID
        raise AttributeError(f"root_physx_view {type(view).__name__} has neither get_root_transforms nor "
                             "get_transforms")

    def _spawn_line(self, i, row, z_physx, ticks, stepped=True, source=None):
        """``stepped`` False: the row was reset again / the run closed before any physics step after the spawn;
        recorded as ``spawn_unstepped`` (no PhysX evidence either way, not counted by the checker)."""
        line = dict(row["spawn_line"], z_physx_m=None if z_physx is None else _num(z_physx),
                    physx_source=None if z_physx is None else source, physx_ticks=ticks)
        if not stepped:
            line["kind"] = "spawn_unstepped"
        row["spawn_line"] = None
        self.write(line)

    def control(self, robot_data, water_surface_z):
        pose = robot_data.root_link_pose_w.detach().to("cpu")
        vel = robot_data.root_com_vel_w.detach().to("cpu")
        elevation = self.env._journal_elevation.detach().to("cpu")
        if hasattr(water_surface_z, "detach"):
            water = water_surface_z.detach().to("cpu").flatten()
            water = [float(water[i if water.numel() > 1 else 0]) for i in range(pose.shape[0])]
        else:
            water = [float(water_surface_z)] * pose.shape[0]
        if any(row.get("spawn_line") is not None for row in self.rows.values()):   # GPT r5: PhysX read-back
            physx, source = self._physx_z()
            for i, row in self.rows.items():
                if row.get("spawn_line") is not None:
                    self._spawn_line(i, row, None if physx is None else physx[i], int(self.env._d7_tick[i]),
                                     source=source)
        sk_batch = None                         # E6sk_report: one device copy per step for every row (review ①)
        if any(row.get("sk") is not None for row in self.rows.values()):
            sk_batch = self._sk_batch()
        for i, row in self.rows.items():
            if row.get("sk") is not None:       # E6sk_report: the twin as of the previous control step
                self._sk_update(i, row["sk"], sk_batch)
            if not row["open"]:
                continue
            if row["pending"]:                  # the window's last step ended without a termination
                self._health(i, row, None)
                continue
            row["steps"] += 1
            values = [float(v) for v in pose[i]] + [float(v) for v in vel[i]] + [water[i], float(elevation[i])]
            if not all(math.isfinite(v) for v in values):
                row["finite"] = False
            else:
                if row["ref_m"] is None:            # calm spawn height above the mean water level
                    calm = row["spawn"]["z_calm_m"]
                    row["ref_m"] = (calm - water[i]) if isinstance(calm, float) else math.nan
                dev = abs(values[2] - (water[i] + values[14]) - row["ref_m"])
                if not math.isfinite(dev):          # max() would silently drop a NaN
                    row["finite"] = False
                else:
                    row["max_heave_dev_m"] = max(row["max_heave_dev_m"], dev)
                row["max_tilt_deg"] = max(row["max_tilt_deg"], _tilt_deg(values[3:7]))
                row["max_abs_vz_mps"] = max(row["max_abs_vz_mps"], abs(values[9]))
            if row["steps"] >= self.health_steps:
                row["pending"] = True           # closed after this step's dones (done() or the next control())

    def _health(self, i, row, termination):
        row["open"] = False
        self.write({"kind": "health", "env": i, "episode": row["episode"], "component": row["component"],
                    "level": row["level"], "waves_level": row["waves_level"], "steps": row["steps"],
                    "window_steps": self.health_steps, "finite": row["finite"],
                    "termination_in_window": termination, "max_heave_dev_m": _num(row["max_heave_dev_m"]),
                    "max_tilt_deg": _num(row["max_tilt_deg"]), "max_abs_vz_mps": _num(row["max_abs_vz_mps"])})

    def sa_samples(self, samples):
        bridge = self.env._sa_bridge
        for env, srow in bridge.rows.items():
            env = int(env)
            mine = self.rows.get(env)
            if mine is None:
                continue
            for ch in srow["channels"]:
                if not ch["released"]:
                    continue
                key = (env, mine["episode"], ch["family"])
                handed = [s for s in samples.get(ch["family"], {}).get(env, ()) if s.physical and s.visible]
                tick = int(self.env._d7_tick[env])
                entry = self.published.get(key)
                if entry is None:
                    release_tick = (ch["release"] or {}).get("tick")
                    entry = self.published[key] = {"ticks": 0, "after": 0, "release_tick": release_tick,
                                                   "first": None, "last": None}
                    self._release(env, mine["episode"], srow, ch, bool(handed), release_tick)
                if handed:
                    entry["ticks"] += 1
                    if entry["release_tick"] is not None and tick > entry["release_tick"]:
                        entry["after"] += 1
                    xy = (float(handed[0].x), float(handed[0].y))
                    entry["first"] = entry["first"] or xy
                    entry["last"] = xy

    def _release(self, env, episode, srow, ch, handed, release_tick):
        core, p = self.core, self.env._sa_bridge.p
        rec = ch["release"] or {}
        placed = rec.get("placement") or {}
        dose = int(ch["dose"])
        if ch["family"] == "dynamic":
            nominal, expected = placed.get("ttc_nominal_s"), core.ttc_tier_s(p, dose, srow["class"])
            ratio, residual = core.TTC_RATIOS[dose], placed.get("residual_s")
        else:
            nominal, expected = placed.get("headway_nominal_s"), core.headway_tier_s(p, dose)
            ratio, residual = core.HEADWAY_RATIOS[dose], placed.get("residual_m")
        publisher = (getattr(self.env, "_journal_publish_d7", None) if ch["family"] == "dynamic"
                     else getattr(self.env, "_journal_publish_appearing", None))
        name, level = self._label(env)
        self.write({"kind": "release", "env": env, "episode": episode,
                    "component": name, "level": level, "family": ch["family"], "dose": dose,
                    "class": srow.get("class"), "nominal_s": None if nominal is None else _num(nominal),
                    "expected_nominal_s": _num(expected), "horizon_s": _num(ch["horizon_s"]), "ratio": float(ratio),
                    "residual": None if residual is None else _num(residual), "release_mode": rec.get("release_mode"),
                    "release_tick": release_tick, "time_s": _num(rec.get("time_s", math.nan)),
                    "sa_mode": self.env._sa_mode, "publisher": publisher is not None,
                    "published_at_release": bool(handed)})

    def done(self, i, termination):
        row = self.rows.get(i)
        if row is not None and row["open"]:     # the window (or its last step) ended with this termination
            self._health(i, row, termination)
        name, level = self._label(i)
        caps = getattr(self.env, "journal_runtime_caps", None)
        cap = None if caps is None or caps[i] is None else dict(caps[i])
        channels = []
        bridge = getattr(self.env, "_sa_bridge", None)
        episode = None if row is None else row["episode"]
        if bridge is not None and i in bridge.rows:
            for ch in bridge.rows[i]["channels"]:
                entry = self.published.get((i, episode, ch["family"])) or {}
                first, last = entry.get("first"), entry.get("last")
                channels.append({"family": ch["family"], "dose": int(ch["dose"]), "na": ch["na"],
                                 "released": bool(ch["released"]), "published_ticks": entry.get("ticks", 0),
                                 "published_after_release_ticks": entry.get("after", 0),
                                 # GPT r4 item 1: intervals the bridge tracked after the release (read only)
                                 "swept_intervals": int(ch.get("swept_intervals", 0)),
                                 "travel_m": None if first is None else _num(math.hypot(last[0] - first[0],
                                                                                        last[1] - first[1])),
                                 "min_gap_m": None if ch.get("min_gap_m") is None else _num(ch["min_gap_m"])})
        ticks = int(self.env._d7_tick[i])
        # RUN20261210-02: the path line rule (USVBENCH_PATH_LINE_RULE=line90_2m) ends an episode that passed every gate
        # with < 90 % of the way on the line as a TIMEOUT-coded failure at that tick, before the cap
        # (tasks/path_following/journal_path_following.py _finish, oracle.line_short; still set here, before the
        # reset). None when the referee has no line rule (other tasks, or the rule off).
        oracle = getattr(self.env, "_journal_oracle", None)
        short = getattr(oracle, "line_short", None) if getattr(oracle, "line", None) is not None else None
        # RUN20261211-01: an episode that ends inside a curriculum validation pause (the A11 state's 'validating',
        # begin_validation .. end_validation; ppo_vnext_a11.ValidationGate steps the env outside StepHold) is flagged,
        # so the smoke checker keeps it out of the PPO-side TIMEOUT counts
        validating = bool(getattr(getattr(self.env, "_a11", None), "validating", False))
        line = {"kind": "episode", "env": i, "episode": episode,
                "component": name, "level": level, "termination": termination,
                "elapsed_s": _num(ticks * self.sim_dt), "runtime_cap": cap, "sa_channels": channels,
                "line_short": None if short is None else bool(short[i]), "deadline": self._deadline(i),
                "validation": validating}
        if row is not None and row.get("sk") is not None:
            line["sk_dwell"] = self._sk_line(i, row["sk"])
        self.write(line)

    # ------------------------------------------------------------------------- E6sk_report (report only) --
    # 总管 12-11: station_keeping's dwell, measured the twin's own way (tasks/station_keeping/journal_station.py
    # StationKeepingTwin): a control interval counts as inside when the twin's inside flag (error <= radius, running,
    # clean) holds at both its ends (as the twin's final-window 'inside' / 'run'); the twin's own longest_hold is
    # reported beside it. The checker only REPORTS these numbers (no pass / fail, no threshold).
    def _sk_twin(self):
        twin = getattr(self.env, "_jtwin", None)
        return twin if type(twin).__name__ == "StationKeepingTwin" else None

    def _sk_start(self, i):
        """At the recorder reset (after the twin's reset): whether the episode starts inside the circle."""
        twin = self._sk_twin()
        if twin is None:
            return None
        return {"start_inside": bool(twin.previous_inside[i]), "last_t": 0.0,
                "last_inside": bool(twin.previous_inside[i]), "inside_s": 0.0, "run_s": 0.0, "longest_run_s": 0.0}

    def _sk_batch(self):
        """Review of 02377f2 (recommended ①): the twin's per-row clock and inside flag, copied from the device ONCE
        for all rows (control() calls it once per step), as two Python lists."""
        twin = self._sk_twin()

        def flat(v):
            return v.detach().to("cpu").tolist() if hasattr(v, "detach") else list(v)
        return flat(twin.prev_time), flat(twin.previous_inside)

    def _sk_update(self, i, sk, batch=None):
        times, flags = self._sk_batch() if batch is None else batch
        t, inside = float(times[i]), bool(flags[i])
        if not t > sk["last_t"]:                # the twin has not stepped this row since the last look
            return
        if inside and sk["last_inside"]:
            sk["inside_s"] += t - sk["last_t"]
            sk["run_s"] += t - sk["last_t"]
            sk["longest_run_s"] = max(sk["longest_run_s"], sk["run_s"])
        else:
            sk["run_s"] = 0.0
        sk["last_t"], sk["last_inside"] = t, inside

    def _sk_line(self, i, sk):
        self._sk_update(i, sk)                  # the episode's last step (done() runs after the twin's step)
        twin = self._sk_twin()
        return {"start_inside": sk["start_inside"], "observed_s": _num(sk["last_t"]),
                "inside_s": _num(sk["inside_s"]), "longest_run_s": _num(sk["longest_run_s"]),
                "twin_longest_hold_s": _num(twin.longest_hold[i]), "radius_m": _num(twin.radius[i])}

    def close(self):
        if self._file.closed:
            return
        for i, row in self.rows.items():        # windows still open at the end of the run
            if row.get("spawn_line") is not None:
                self._spawn_line(i, row, None, None, stepped=False)
            if row["open"]:
                self._health(i, row, None)
        delivery = self.env.journal_sa_delivery() if hasattr(self.env, "journal_sa_delivery") else None
        end = {"kind": "end", "delivery": delivery,
               "assigned_episode_starts_by_level": self.layer.training_mixture_level_counts()}
        if getattr(self, "probe_summary", None) is not None:      # RUN20261211-04: probe() sets it (schema /8)
            end["probe"] = self.probe_summary
        self.write(end)
        self._file.close()


def attach(env, path, **kwargs):
    recorder = Recorder(env, path, **kwargs)
    env._mix_d2_evidence = recorder
    return recorder


# ------------------------------------------------------------------------------------------------ probe --
def _detour(x, y, tx, ty, statics, margin):
    """The nearest static circle blocking the straight leg (x, y) -> (tx, ty): aim beside it instead."""
    dx, dy = tx - x, ty - y
    length = math.hypot(dx, dy)
    if length < 1e-9:
        return tx, ty
    ux, uy = dx / length, dy / length
    best = None
    for cx, cy, r in statics:
        along = (cx - x) * ux + (cy - y) * uy
        side = (cx - x) * uy - (cy - y) * ux            # > 0: centre right of the leg
        if 0.0 < along < length + r and abs(side) < r + margin and (best is None or along < best[0]):
            best = (along, cx, cy, r, side)
    if best is None:
        return tx, ty
    _, cx, cy, r, side = best
    sign = -1.0 if side >= 0 else 1.0                   # pass on the side the leg already leans to
    off = r + margin + 1.0
    return cx + sign * off * uy, cy - sign * off * ux


BERTH_APPROACH_M = 3.0          # seek on docking: first a point this far outside the berth mouth, on the berth axis
BERTH_SLOW_M = 5.0              # then the berth centre, the surge scaled down linearly inside this distance
BERTH_LATERAL_MARGIN_M = 1.0    # "past the approach point" counts only within the berth half-width + this of the axis
#                                 (about one hull length: a boat beside the berth wall is not lined up with the mouth)
NO_SEEK_TARGET = "本题没有 seek 目标"   # "this task has no seek target" (reviewer wording)


def berth_targets(env, torch):
    """RUN20261211-04 (4090 docking smoke run_1: with no SA bridge every seek row got zero thrust, so seek = park):
    the docking target of every row, in the env-local frame, from the env's contract oracle _jd_oracle
    (tasks/docking/journal_contract_torch.py DockingEpisodeBatch: cx, cy, heading, opening, back, set at each reset by
    tasks/docking/docking_env.py from the scenario's berth). Rows of floats (cx, cy, heading, opening, back,
    half_width); RAISES
    RuntimeError when the target cannot be read (no oracle, a missing attribute, an unconfigured or non-finite row)."""
    oracle = getattr(env, "_jd_oracle", None)
    names = ("cx", "cy", "heading", "opening", "back", "half_width")
    try:
        cols = [getattr(oracle, k).detach().to("cpu", torch.float64) for k in names]
        configured = getattr(oracle, "configured").detach().to("cpu")
    except AttributeError as exc:
        raise RuntimeError("seek: %s: the env has no SA bridge and no readable docking target (_jd_oracle %s: %s)"
                           % (NO_SEEK_TARGET, type(oracle).__name__, exc)) from None
    n = int(cols[0].shape[0])
    rows = []
    for i in range(n):
        row = tuple(float(c[i]) for c in cols)
        if not bool(configured[i]) or not all(math.isfinite(v) for v in row):
            raise RuntimeError("seek: %s: docking target of row %d unreadable (configured %s, %s)"
                               % (NO_SEEK_TARGET, i, bool(configured[i]), dict(zip(names, row))))
        rows.append(row)
    return rows


STATION_SLOW_M = 5.0            # seek on station_keeping: the surge scaled down linearly inside this distance of the station


def station_targets(env, torch):
    """RUN20261211-13 (station_keeping had docking's failure: no SA bridge, seek = park, 341/341 lines in the faa6fb3
    local smoke): the station point of every row, in the env-local frame, from the env's referee twin _jtwin
    (tasks/station_keeping/journal_station.py StationKeepingTwin: station (n, 2), radius (n,), set at each reset by
    tasks/station_keeping/station_keeping_env.py from the scenario's station_xy). Rows of floats (sx, sy, radius);
    RAISES RuntimeError when the target cannot be read (no twin, another twin class, a missing attribute, a wrong
    shape, a row the twin never reset, a non-finite row or a radius <= 0)."""
    twin = getattr(env, "_jtwin", None)
    if type(twin).__name__ != "StationKeepingTwin":
        raise RuntimeError("seek: %s: the env has no SA bridge and no readable station target (_jtwin %s)"
                           % (NO_SEEK_TARGET, type(twin).__name__))
    try:
        station = twin.station.detach().to("cpu", torch.float64)
        radius = twin.radius.detach().to("cpu", torch.float64)
    except AttributeError as exc:
        raise RuntimeError("seek: %s: the env has no SA bridge and no readable station target (_jtwin %s: %s)"
                           % (NO_SEEK_TARGET, type(twin).__name__, exc)) from None
    if station.dim() != 2 or int(station.shape[1]) != 2 or tuple(radius.shape) != (int(station.shape[0]),):
        raise RuntimeError("seek: %s: station target shapes %s / %s unreadable"
                           % (NO_SEEK_TARGET, tuple(station.shape), tuple(radius.shape)))
    params = getattr(twin, "_row_params", None)       # set only by StationKeepingTwin.reset (None = never reset)
    if not isinstance(params, list) or len(params) != int(station.shape[0]):
        raise RuntimeError("seek: %s: station twin reset record unreadable (_row_params %s)"
                           % (NO_SEEK_TARGET, type(params).__name__))
    rows = []
    for i in range(int(station.shape[0])):
        row = (float(station[i, 0]), float(station[i, 1]), float(radius[i]))
        if params[i] is None:                           # the twin's (0, 0) / radius 1 defaults, not a scenario station
            raise RuntimeError("seek: %s: station target of row %d unreadable (the twin never reset this row)"
                               % (NO_SEEK_TARGET, i))
        if not all(math.isfinite(v) for v in row) or row[2] <= 0.0:
            raise RuntimeError("seek: %s: station target of row %d unreadable (%s)"
                               % (NO_SEEK_TARGET, i, dict(zip(("sx", "sy", "radius"), row))))
        rows.append(row)
    return rows


def reach_targets(env, torch):
    """RUN20261211-12 follow-up (fortress, HazardNav with no SA bridge: seek = park, 119/119 lines in the faa6fb3 local
    smoke): the goal of every row, in the env-local frame, from the env's referee twin _journal_twin
    (tasks/hazard_nav/journal_hazard_nav.py ReachEpisodeTensor: goal (n, 2), goal_radius (n,), set at each reset by
    tasks/hazard_nav/hazard_nav_env.py from the scenario's goal_xy; target_pos = env origin + goal). Rows of floats
    (gx, gy, goal_radius); RAISES RuntimeError when the target cannot be read (no twin, another twin class, a missing
    attribute, a wrong shape, a row the env never reset (its _journal_scenarios entry is None), a non-finite row or a
    radius <= 0)."""
    twin = getattr(env, "_journal_twin", None)
    if type(twin).__name__ != "ReachEpisodeTensor":
        raise RuntimeError("seek: %s: the env has no SA bridge and no readable goal (_journal_twin %s)"
                           % (NO_SEEK_TARGET, type(twin).__name__))
    try:
        goal = twin.goal.detach().to("cpu", torch.float64)
        radius = twin.goal_radius.detach().to("cpu", torch.float64)
    except AttributeError as exc:
        raise RuntimeError("seek: %s: the env has no SA bridge and no readable goal (_journal_twin %s: %s)"
                           % (NO_SEEK_TARGET, type(twin).__name__, exc)) from None
    if goal.dim() != 2 or int(goal.shape[1]) != 2 or tuple(radius.shape) != (int(goal.shape[0]),):
        raise RuntimeError("seek: %s: goal shapes %s / %s unreadable"
                           % (NO_SEEK_TARGET, tuple(goal.shape), tuple(radius.shape)))
    scenarios = getattr(env, "_journal_scenarios", None)  # the env's per-row scenario, set only at a journal reset
    if not isinstance(scenarios, list) or len(scenarios) != int(goal.shape[0]):
        raise RuntimeError("seek: %s: the env's reset record is unreadable (_journal_scenarios %s)"
                           % (NO_SEEK_TARGET, type(scenarios).__name__))
    rows = []
    for i in range(int(goal.shape[0])):
        row = (float(goal[i, 0]), float(goal[i, 1]), float(radius[i]))
        if scenarios[i] is None:                        # the twin's (0, 0) / radius 1 defaults, not a scenario goal
            raise RuntimeError("seek: %s: goal of row %d unreadable (the env never reset this row)" % (NO_SEEK_TARGET, i))
        if not all(math.isfinite(v) for v in row) or row[2] <= 0.0:
            raise RuntimeError("seek: %s: goal of row %d unreadable (%s)"
                               % (NO_SEEK_TARGET, i, dict(zip(("gx", "gy", "radius"), row))))
        rows.append(row)
    return rows


def harbour_targets(env, torch):
    """总管 12-11 (smoke-tool port, item 3): harbour_mission has no SA bridge and no _jd_oracle, so seek would have
    raised. The route of every row, env-local, from the env's contract oracle _oracle (tasks/harbor_mission/
    harbor_journal.py HarborMissionTensorOracle, reset by harbor_mission_env.py _journal_reset_idx): the midpoints of the
    gates still open, in order (departure 1, departure 2, transit exit; applicable only to spawn phase 0 rows, as
    harbor_journal.phase_targets; passed = the oracle's latched gate_passed()), then the berth. Rows of
    (cx, cy, heading, opening, back, half_width, gates) with gates a tuple of (x, y); the first six are the berth as
    berth_targets gives docking's (review of 02377f2: half_width = the oracle's berth column 7, so docking's
    "past the approach point" rule gets a number, not the gates tuple), so the berth leg is docking's (approach point,
    centre, slow-down). RAISES RuntimeError when the
    route cannot be read (no oracle, another class, a missing attribute, a wrong shape, a row the env never reset (its
    _jlayouts entry is None), a non-finite value)."""
    oracle = getattr(env, "_oracle", None)
    if type(oracle).__name__ != "HarborMissionTensorOracle":
        raise RuntimeError("seek: %s: the env has no SA bridge and no readable harbour route (_oracle %s)"
                           % (NO_SEEK_TARGET, type(oracle).__name__))
    try:
        mid = oracle.gate_mid.detach().to("cpu", torch.float64)
        berth = oracle.berth.detach().to("cpu", torch.float64)
        phase = oracle.spawn_phase.detach().to("cpu")
        passed = oracle.gate_passed().detach().to("cpu")
    except AttributeError as exc:
        raise RuntimeError("seek: %s: the env has no SA bridge and no readable harbour route (_oracle %s: %s)"
                           % (NO_SEEK_TARGET, type(oracle).__name__, exc)) from None
    n = int(berth.shape[0]) if berth.dim() == 2 else -1
    if (n < 0 or tuple(berth.shape) != (n, 8) or tuple(mid.shape) != (n, 3, 2) or tuple(phase.shape) != (n,)
            or passed.dim() != 2 or int(passed.shape[0]) != n or int(passed.shape[1]) < 3):
        raise RuntimeError("seek: %s: harbour route shapes %s / %s / %s / %s unreadable"
                           % (NO_SEEK_TARGET, tuple(mid.shape), tuple(berth.shape), tuple(phase.shape),
                              tuple(passed.shape)))
    layouts = getattr(env, "_jlayouts", None)           # the env's per-row layout, set only at a journal reset
    if not isinstance(layouts, list) or len(layouts) != n:
        raise RuntimeError("seek: %s: the env's reset record is unreadable (_jlayouts %s)"
                           % (NO_SEEK_TARGET, type(layouts).__name__))
    rows = []
    for i in range(n):
        if layouts[i] is None:                          # the oracle's zero defaults, not a harbour layout
            raise RuntimeError("seek: %s: harbour route of row %d unreadable (the env never reset this row)"
                               % (NO_SEEK_TARGET, i))
        gates = tuple((float(mid[i, g, 0]), float(mid[i, g, 1])) for g in range(3)
                      if int(phase[i]) == 0 and not bool(passed[i, g]))
        # berth columns: centre x, y, heading, cos, sin, opening, back, half width (HarborMissionTensorOracle)
        b = (float(berth[i, 0]), float(berth[i, 1]), float(berth[i, 2]), float(berth[i, 5]), float(berth[i, 6]),
             float(berth[i, 7]))
        if (not all(math.isfinite(v) for v in b + tuple(c for g in gates for c in g)) or not b[3] < b[4]
                or not b[5] > 0.0):
            raise RuntimeError("seek: %s: harbour route of row %d unreadable (berth %s, gates %s)"
                               % (NO_SEEK_TARGET, i, b, gates))
        rows.append(b + (gates,))
    return rows


def seek_target_kind(env):
    """What seek steers at: 'sa_route' (an SA bridge); with no bridge and no docking oracle _jd_oracle:
    'station_point' (a StationKeepingTwin _jtwin: station_keeping), 'reach_goal' (a ReachEpisodeTensor
    _journal_twin: HazardNav without SA, e.g. fortress) or 'harbour_route' (a HarborMissionTensorOracle _oracle:
    harbour_mission, the open gates then the berth); else 'docking_berth' (the docking oracle, whose reader raises
    when there is none, never zero thrust)."""
    if env._sa_bridge is not None:
        return "sa_route"
    if getattr(env, "_jd_oracle", None) is None:
        if type(getattr(env, "_jtwin", None)).__name__ == "StationKeepingTwin":
            return "station_point"
        if type(getattr(env, "_journal_twin", None)).__name__ == "ReachEpisodeTensor":
            return "reach_goal"
        if type(getattr(env, "_oracle", None)).__name__ == "HarborMissionTensorOracle":
            return "harbour_route"
    return "docking_berth"


def _seek_rows(env, torch, kind):
    """The per-row no-bridge targets of ``kind`` (station / reach / harbour / berth readers), None on an SA route."""
    if kind == "station_point":
        return station_targets(env, torch)
    if kind == "reach_goal":
        return reach_targets(env, torch)
    if kind == "harbour_route":
        return harbour_targets(env, torch)
    return berth_targets(env, torch) if kind == "docking_berth" else None


def _berth_local_x(x, y, cx, cy, heading):
    """Berth-local x of an env-local point (DockingEpisodeBatch._local: from the mouth, x = opening, inward)."""
    return math.cos(heading) * (x - cx) + math.sin(heading) * (y - cy)


def _berth_lateral(x, y, cx, cy, heading):
    """Berth-local y (sideways offset from the berth axis) of an env-local point."""
    return -math.sin(heading) * (x - cx) + math.cos(heading) * (y - cy)


def _past_approach(x, y, cx, cy, heading, opening, back, half_width):
    """Review of 01acaa8 item C: at or beyond the approach point's berth-local x AND within half_width +
    BERTH_LATERAL_MARGIN_M of the berth axis (lined up with the mouth)."""
    return (_berth_local_x(x, y, cx, cy, heading) >= opening - BERTH_APPROACH_M
            and abs(_berth_lateral(x, y, cx, cy, heading)) <= half_width + BERTH_LATERAL_MARGIN_M)


def _berth_points(cx, cy, heading, opening, back, half_width=0.0, x=None, y=None):
    """The approach point (BERTH_APPROACH_M outside the mouth on the berth axis) and the berth centre, env-local
    (berth-local x runs from the mouth, x = opening, inward to x = back; DockingEpisodeBatch._local). A boat already
    past the approach point and lined up with the mouth (x, y given; _past_approach) goes straight to the centre
    (review 564acb0 item 6, 01acaa8 item C)."""
    c, s = math.cos(heading), math.sin(heading)
    approach_x = opening - BERTH_APPROACH_M
    xs = (approach_x, 0.5 * (opening + back))
    if x is not None and _past_approach(x, y, cx, cy, heading, opening, back, half_width):
        xs = xs[1:]
    return [(cx + c * lx, cy + s * lx) for lx in xs]


def _episode_lengths(env, torch):
    """The env's per-row episode step counters (Isaac Lab DirectRLEnv episode_length_buf) as ints, or None."""
    buf = getattr(env, "episode_length_buf", None)
    return None if buf is None else [int(v) for v in buf.detach().to("cpu").tolist()]


def _new_plan(env, i, bridge, berths, x, y, kind="docking_berth"):
    """(key, points, statics, berth) of row i's seek plan for the episode starting now, or None (no SA row). berth is
    the surge slow-down distance at the last point (BERTH_SLOW_M docking, STATION_SLOW_M station), False on an SA route
    and on a reach goal (no hold). Station and goal plans are one point with no progress state."""
    if berths is not None and kind == "station_point":  # RUN20261211-13: one point, the station
        return berths[i], [(berths[i][0], berths[i][1])], [], STATION_SLOW_M
    if berths is not None and kind == "reach_goal":     # fortress: one point, the goal (no slow-down, no detour)
        return berths[i], [(berths[i][0], berths[i][1])], [], False
    if berths is not None and kind == "harbour_route":  # the open gates' midpoints, then docking's berth leg
        gates = list(berths[i][6])
        leg = _berth_points(*berths[i][:6], x=None if gates else x, y=None if gates else y)
        # the harbour referee's dock position is the berth centre (cx, cy) itself (HarborMissionTensorOracle
        # _conjunction: |com - centre| <= position tolerance), not the interior midpoint between opening and back
        leg[-1] = (berths[i][0], berths[i][1])
        return berths[i], gates + leg, [], BERTH_SLOW_M
    if berths is not None:
        return berths[i], _berth_points(*berths[i], x=x, y=y), [], BERTH_SLOW_M
    row = bridge.rows.get(i)
    if row is None:
        return None
    terrain = row["spec"].terrain
    points = [(float(c.x), float(c.y)) for c in terrain.gates]
    end = terrain.goal if terrain.goal is not None else terrain.hold
    if end is not None:
        points.append((float(end.x), float(end.y)))
    return row, points, [(float(c.x), float(c.y), float(c.radius)) for c in terrain.statics], False


def seek_actions(env, torch, surge=1.0, gain=1.5, reach_m=2.0, margin_m=4.0, action_dim=2):
    """(surge, yaw) commands steering every row at its SA row's next route point (mandatory gates, then the goal /
    hold), detouring beside a static obstacle that blocks the straight leg. With NO SA bridge (docking:
    RUN20261211-04) every row steers at its docking target (berth_targets: the approach point, then the berth centre,
    slowing inside BERTH_SLOW_M), or (RUN20261211-13 / fortress follow-up) at the station point (station_targets, slowing
    inside STATION_SLOW_M) or the goal (reach_targets, HazardNav without SA), or (harbour_mission, 总管 12-11) through
    the open gates to the berth (harbour_targets, then docking's berth leg); a target that cannot be read raises, never
    zero thrust. Rows given zero thrust (with
    an SA bridge: no SA row, or a route with no point) are counted in env._mix_d2_seek_skipped (boat-steps). A row's
    progress restarts with each new episode (episode_length_buf went down, or a new SA row / berth)."""
    bridge = env._sa_bridge
    data = env.robot.data
    pose = data.root_link_pose_w.detach().to("cpu", torch.float64)
    origins = env.scene.env_origins.detach().to("cpu", torch.float64)
    n = pose.shape[0]
    out = torch.zeros((n, action_dim), dtype=torch.float32)
    plans = env.__dict__.setdefault("_mix_d2_seek", {})
    kind = seek_target_kind(env)
    berths = _seek_rows(env, torch, kind)
    if berths is not None and len(berths) != n:
        raise RuntimeError("seek: %d %s targets for %d rows" % (len(berths), kind, n))
    lengths = _episode_lengths(env, torch)

    def skip():
        env.__dict__["_mix_d2_seek_skipped"] = env.__dict__.get("_mix_d2_seek_skipped", 0) + 1

    for i in range(n):
        x, y = float(pose[i, 0] - origins[i, 0]), float(pose[i, 1] - origins[i, 1])
        plan = plans.get(i)
        key = berths[i] if berths is not None else bridge.rows.get(i)
        new_episode = lengths is not None and plan is not None and lengths[i] < plan["length"]
        same_key = plan is not None and (plan["key"] == key if berths is not None else plan["key"] is key)
        if plan is None or new_episode or not same_key:
            made = _new_plan(env, i, bridge, berths, x, y, kind)
            if made is None:
                plans.pop(i, None)
                skip()
                continue
            # harbour: the berth leg's "past the approach point" rule only once no gate is open (key[6] empty)
            berth_leg = kind == "docking_berth" or (kind == "harbour_route" and not made[0][6])
            plan = plans[i] = {"key": made[0], "points": made[1], "statics": made[2], "berth": berth_leg,
                               "slow_m": made[3], "k": 0}
        if lengths is not None:
            plan["length"] = lengths[i]
        else:
            plan.setdefault("length", 0)
        if not plan["points"]:
            skip()                                      # review 564acb0 item 3: an empty route is a skipped boat
            continue
        while plan["k"] < len(plan["points"]) - 1:
            px, py = plan["points"][plan["k"]]
            beyond = (plan["berth"] and len(plan["points"]) == 2 and plan["k"] == 0
                      and _past_approach(x, y, *plan["key"][:6]))   # the berth's six numbers (harbour: not gates)
            if math.hypot(px - x, py - y) < reach_m or beyond:  # review item 8: past the outer point = reached
                plan["k"] += 1
            else:
                break
        tx, ty = _detour(x, y, *plan["points"][plan["k"]], plan["statics"], margin_m)
        w, qx, qy, qz = (float(v) for v in pose[i, 3:7])
        yaw = math.atan2(2.0 * (w * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz))
        err = math.atan2(math.sin(math.atan2(ty - y, tx - x) - yaw), math.cos(math.atan2(ty - y, tx - x) - yaw))
        out[i, -2] = surge * max(0.2, math.cos(err))
        if plan["slow_m"] and plan["k"] == len(plan["points"]) - 1:   # berth centre / station: slow down to hold
            out[i, -2] *= min(1.0, math.hypot(tx - x, ty - y) / plan["slow_m"])
        out[i, -1] = max(-1.0, min(1.0, gain * err))
    return out


def _probe_targets(env, torch, xy):
    """Per row: (first seek point, berth centre or None) for the episode starting at env-local ``xy``, or (None, None)
    (no target: an SA bridge without this row's SA row, or no readable docking / station / goal target; the same plan
    seek makes). The berth centre only on docking; a station's or a goal's target is the first seek point itself."""
    bridge = getattr(env, "_sa_bridge", None)
    kind = seek_target_kind(env)
    try:
        berths = _seek_rows(env, torch, kind)
    except RuntimeError:
        berths = None
        if bridge is None:
            return [(None, None)] * len(xy)
    out = []
    for i, (x, y) in enumerate(xy):
        made = _new_plan(env, i, bridge, berths, x, y, kind)
        if made is None or not made[1]:
            out.append((None, None))
        else:                       # the berth centre only for docking; a station's target is its first seek point
            out.append((made[1][0], made[1][-1] if kind == "docking_berth" else None))
    return out


def _segment(xy, target, berth, component, level):
    d = None if target is None else math.hypot(target[0] - xy[0], target[1] - xy[1])
    b = None if berth is None else math.hypot(berth[0] - xy[0], berth[1] - xy[1])
    return {"start": xy, "last": xy, "steps": 0, "displacement_max_m": 0.0, "target": target, "berth": berth,
            "d_target_start_m": d, "d_target_min_m": d, "d_target_end_m": d, "d_berth_start_m": b,
            "d_berth_end_m": b, "component": component, "level": level}


def _advance(seg, xy):
    seg["steps"] += 1
    seg["last"] = xy
    seg["displacement_max_m"] = max(seg["displacement_max_m"],
                                    math.hypot(xy[0] - seg["start"][0], xy[1] - seg["start"][1]))
    if seg["target"] is not None:
        d = math.hypot(seg["target"][0] - xy[0], seg["target"][1] - xy[1])
        seg["d_target_min_m"], seg["d_target_end_m"] = min(seg["d_target_min_m"], d), d
    if seg["berth"] is not None:
        seg["d_berth_end_m"] = math.hypot(seg["berth"][0] - xy[0], seg["berth"][1] - xy[1])


def _boat_summary(segments):
    """Per boat (review 564acb0 item 2): the number of episode segments, how many ended within one step, and the
    LONGEST segment (most steps; the first of equals): its steps, suite (component, level), largest displacement from
    its start, and the distance to its seek target (first seek point) at the start, closest and at the end, and to
    the berth centre at the start and at the end (docking). Distances in the env-local frame, metres."""
    best = max(segments, key=lambda s: s["steps"])
    r6 = lambda v: None if v is None else round(float(v), 6)          # noqa: E731
    return {"segments": len(segments), "segments_ended_at_first_step": sum(s["steps"] <= 1 for s in segments),
            "longest": {"steps": best["steps"], "component": best["component"], "level": best["level"],
                        "displacement_max_m": r6(best["displacement_max_m"]),
                        "d_target_start_m": r6(best["d_target_start_m"]), "d_target_min_m": r6(best["d_target_min_m"]),
                        "d_target_end_m": r6(best["d_target_end_m"]), "d_berth_start_m": r6(best["d_berth_start_m"]),
                        "d_berth_end_m": r6(best["d_berth_end_m"])}}


def probe(env, base, recorder, driver, steps, torch, action_dim=2):
    """Step ``env`` (the gym env; ``base`` its unwrapped journal env) ``steps`` control steps with the ``driver``
    actions (no learning). Returns a summary dict, also written in the evidence end line (RUN20261211-04, schema /8):
    the seek target kind, the skipped boat-steps, and per boat the episode-segment movement (_boat_summary) that the
    checker's E7 judges. A segment ends when the row's episode_length_buf goes down (the env reset it inside the step;
    the segment's last position is the one before that step)."""
    if driver not in PROBE_DRIVERS:
        raise ValueError("probe driver must be one of %s" % (PROBE_DRIVERS,))
    device = getattr(base, "device", "cpu")
    space = getattr(base, "single_action_space", None)
    if getattr(space, "shape", None):
        action_dim = int(space.shape[0])
    env.reset()
    n = int(base.num_envs)
    base.__dict__["_mix_d2_seek_skipped"] = 0
    base.__dict__["_mix_d2_seek"] = {}
    layer = getattr(recorder, "layer", None)

    def suite(i):
        if layer is None:
            return None, None
        return layer.training_component(i), layer.training_component_level(i)

    def positions():
        pose = base.robot.data.root_link_pose_w.detach().to("cpu", torch.float64)
        origins = base.scene.env_origins.detach().to("cpu", torch.float64)
        return [(float(pose[i, 0] - origins[i, 0]), float(pose[i, 1] - origins[i, 1])) for i in range(n)]

    xy = positions()
    targets = _probe_targets(base, torch, xy)
    open_seg = [_segment(xy[i], *targets[i], *suite(i)) for i in range(n)]
    done_seg = [[] for _ in range(n)]
    lengths = _episode_lengths(base, torch)
    if lengths is None:                         # review of 01acaa8 item D: no per-episode segments without it
        raise RuntimeError("probe: the env has no readable episode_length_buf (needed for the per-boat summary)")
    for _ in range(int(steps)):
        if driver == "park":
            actions = torch.zeros((n, action_dim), dtype=torch.float32)
        else:
            actions = seek_actions(base, torch, action_dim=action_dim)
        env.step(actions.to(device))
        now = _episode_lengths(base, torch)
        xy = positions()
        reset = [i for i in range(n) if lengths is not None and now is not None and now[i] <= lengths[i]]
        if reset:
            new_targets = _probe_targets(base, torch, xy)
        for i in range(n):
            if i in reset:
                done_seg[i].append(open_seg[i])
                open_seg[i] = _segment(xy[i], *new_targets[i], *suite(i))
            else:
                _advance(open_seg[i], xy[i])
        lengths = now
    for i in range(n):
        done_seg[i].append(open_seg[i])
    bridge = base._sa_bridge
    summary = {"driver": driver, "steps": int(steps), "num_envs": n,
               "seek_target": None if driver == "park" else seek_target_kind(base),   # RUN20261211-13: + station_point
               "seek_skipped_boat_steps": int(base.__dict__["_mix_d2_seek_skipped"]),
               "boats": [_boat_summary(done_seg[i]) for i in range(n)]}
    recorder.probe_summary = dict(summary)
    recorder.close()
    return summary


__all__ = ["SCHEMA", "FILE_NAME", "HEALTH_STEPS", "PROBE_DRIVERS", "Recorder", "attach", "seek_actions", "berth_targets", "station_targets",
           "reach_targets", "harbour_targets", "seek_target_kind", "probe"]
