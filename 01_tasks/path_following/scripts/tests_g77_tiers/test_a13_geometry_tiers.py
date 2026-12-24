"""g77dev_32 A13 tiers: geometry tiers 0 / 1 / 3 selectable in evaluation (总待办 1.5, B07 prerequisite).

* journal_geometry_tier.requested_tier / construction_tier rules (unset = class field; 0/1/3; "2" and junk refused;
  two different selections refused, the same one accepted);
* eval_protocol finds USVBENCH_GEOMETRY_TIER by its literal scan of tasks/ (refused without --allow-env, stamped
  with it);
* the 24 REAL journal cfg templates (glue_fixtures.build_templates, CPU isaaclab stubs): unset -> tier 2 exactly as
  before; USVBENCH_GEOMETRY_TIER=k -> field, plan, episode cap and journal_validate at tier k;
* planned gap g = beam + (4, 3, 2, 1.2)[k] m x s (rule 1.5; PLAN_tiers_and_pairs_20261125 table) in the plan
  parameters and in the built layouts of scatter / forced_crossing / ring, both vessels;
* tier D7 pool path (journal_tier_pools): a fixture pool resolves through journal_hazard_nav.resolve_d7_pool at
  tier 0, every refusal fires, tier 2 never enters the tier module; the admitted pools (if deployed next to the
  in-repo MANIFEST_tier<k>.json) load and pass the env's per-key geometry check;
* the PID / MPPI / PPO evaluators build their cfg only through parse_env_cfg (no tier literal of their own).
Run: python -I -B -m pytest -p no:cacheprovider scripts/tests_g77_tiers/test_a13_geometry_tiers.py -q
"""
from __future__ import annotations

import importlib
import itertools
import json
import math
import os
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace

import pytest

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
SCRIPTS = HERE.parent
REPO = SCRIPTS.parent
for entry in (str(SCRIPTS / "tests_journal_glue"), str(SCRIPTS), str(REPO)):
    if entry not in sys.path:
        sys.path.insert(0, entry)
VAR = "USVBENCH_GEOMETRY_TIER"
C_REF = (4.0, 3.0, 2.0, 1.2)
# PLAN_tiers_and_pairs_20261125.md section 1 (gap per tier, 2 decimals): BlueBoat / WAM-V
PLAN_GAPS = {"blueboat_v2": (4.93, 3.93, 2.93, 2.13), "wamv_vrx_v2_opt1": (20.45, 15.97, 11.49, 7.91)}
GAP_TASKS = ("scatter", "forced_crossing", "ring")
POOL_TASKS = ("scatter", "forced_crossing", "ring")
VESSELS = ("blueboat_v2", "wamv_vrx_v2_opt1")
POOLS_DEPLOYED = Path(os.environ.get("A13_TIER_POOL_DIR") or
                      REPO.parents[1] / "reward_audit_20261112" / "pools_geometry_tiers_20261126")

_NS = "_a13_test_tasks"


def _tasks(name):
    if _NS not in sys.modules:
        package = ModuleType(_NS)
        package.__path__ = [str(REPO / "tasks")]
        sys.modules[_NS] = package
        for folder in (REPO / "tasks").iterdir():
            if folder.is_dir() and folder.name != "__pycache__":
                sub = ModuleType(_NS + "." + folder.name)
                sub.__path__ = [str(folder)]
                sys.modules[_NS + "." + folder.name] = sub
    return importlib.import_module(_NS + "." + name)


@pytest.fixture
def no_var(monkeypatch):
    monkeypatch.delenv(VAR, raising=False)


def expected_gap(vessel, tier):
    plans = _tasks("_shared.journal_cfg_v2")
    geometry = plans.vessel_record(vessel).geometry
    return geometry.beam_m + C_REF[tier] * geometry.length_scale


# ------------------------------------------------------------------ selection rules
def test_requested_tier_rules():
    T = _tasks("_shared.journal_geometry_tier")
    assert T.requested_tier({}) is None
    for k in (0, 1, 3):
        assert T.requested_tier({VAR: str(k)}) == k
        assert T.requested_tier({VAR: " %d " % k}) == k
    with pytest.raises(ValueError, match="main-table tier 2 runs with"):
        T.requested_tier({VAR: "2"})
    for bad in ("", "4", "-1", "1.0", "one", "0x1"):
        with pytest.raises(ValueError, match="must be 0, 1 or 3"):
            T.requested_tier({VAR: bad})


def test_construction_tier_sets_the_field_before_the_plan():
    T = _tasks("_shared.journal_geometry_tier")
    cfg = SimpleNamespace(journal_geometry_tier=2)
    assert T.construction_tier(cfg, {}) == 2 and cfg.journal_geometry_tier == 2
    for k in (0, 1, 3):
        cfg = SimpleNamespace(journal_geometry_tier=2)
        assert T.construction_tier(cfg, {VAR: str(k)}) == k and cfg.journal_geometry_tier == k
        assert T.construction_tier(cfg, {VAR: str(k)}) == k            # idempotent (dataclasses.replace)
    with pytest.raises(ValueError, match="both select a tier"):
        T.construction_tier(SimpleNamespace(journal_geometry_tier=1), {VAR: "3"})
    cfg = SimpleNamespace(journal_geometry_tier=3)
    assert T.construction_tier(cfg, {}) == 3                           # an explicit field without the variable
    with pytest.raises(ValueError, match="integer"):
        T.construction_tier(SimpleNamespace(journal_geometry_tier=True), {})


def test_eval_protocol_scan_registers_the_variable():
    import eval_protocol as P
    from cfg_override import OverrideError
    assert VAR in P.KNOWN_SCIENTIFIC_ENV                              # frozen list (deployed layouts)
    source = (REPO / "tasks" / "_shared" / "journal_geometry_tier.py").read_text(encoding="utf-8")
    assert VAR in {m.group(1) or m.group(2) for m in P._READ.finditer(source)}   # and the literal scan of tasks/
    assert VAR in P.scientific_environment_names()
    assert P.ambient_environment([VAR], environ={VAR: "0"}) == {VAR: "0"}
    with pytest.raises(OverrideError, match="require explicit --allow-env"):
        P.ambient_environment([], environ={VAR: "3"})
    assert P.ambient_environment([VAR], environ={}) == {}            # allowed but unset: nothing stamped


# ------------------------------------------------------------------ the 24 real cfg templates
def _templates():
    import glue_fixtures
    return glue_fixtures.build_templates()


def test_templates_unset_stay_at_tier_2(no_var):
    templates = _templates()
    assert len(templates) == 24
    for name, cfg in templates.items():
        assert cfg.journal_geometry_tier == 2 and cfg.journal_plan.geometry_tier == 2, name


@pytest.mark.parametrize("tier", (0, 1, 3))
def test_templates_built_at_the_requested_tier(monkeypatch, tier):
    monkeypatch.setenv(VAR, str(tier))
    templates = _templates()                  # each __post_init__ ends with journal_validate (fail closed)
    assert len(templates) == 24
    for name, cfg in templates.items():
        plan = cfg.journal_plan
        assert cfg.journal_geometry_tier == tier and plan.geometry_tier == tier, name
        assert abs(cfg.episode_length_s - plan.max_deadline_s) <= 1e-9, name
        params = plan.params
        assert params["tier"] == tier
        assert math.isclose(params["physical_surface_gap_m"], expected_gap(cfg.vehicle, tier), rel_tol=0,
                            abs_tol=1e-12), name


def test_template_refuses_tier_2_by_variable(monkeypatch):
    monkeypatch.setenv(VAR, "2")
    with pytest.raises(ValueError, match="main-table tier 2 runs with"):
        _templates()


# ------------------------------------------------------------------ planned gap widths
@pytest.mark.parametrize("vessel", VESSELS)
def test_planned_gap_table(vessel):
    plans = _tasks("_shared.journal_cfg_v2")
    for tier in range(4):
        g = expected_gap(vessel, tier)
        assert round(g, 2) == PLAN_GAPS[vessel][tier], (vessel, tier, g)
        for task in GAP_TASKS:
            p = plans.plan_class(task, vessel)(tier).params
            assert math.isclose(p["physical_surface_gap_m"], g, rel_tol=0, abs_tol=1e-12)
            if task == "scatter":
                assert math.isclose(p["min_pair_surface_gap_m"], g, rel_tol=0, abs_tol=1e-12)
                assert p["requested_count"] == (4, 8, 12, 14)[tier]


@pytest.mark.parametrize("task,vessel", list(itertools.product(GAP_TASKS, VESSELS)))
def test_layout_gaps_follow_the_tier(task, vessel):
    J = _tasks("hazard_nav.journal_hazard_nav")
    for tier in range(4):
        g = expected_gap(vessel, tier)
        for env in range(3):
            s = J.build_scenario(task, vessel, tier, 41041, env, 0)
            lay = s.layout
            assert lay.tier == tier
            if task == "scatter":
                idx = list(lay.field_indices)
                assert len(idx) == (4, 8, 12, 14)[tier]
                gaps = [math.dist(lay.centers[a], lay.centers[b]) - lay.radii[a] - lay.radii[b]
                        for a, b in itertools.combinations(idx, 2)]
                assert min(gaps) >= g - 1e-9, (tier, env, min(gaps), g)
            else:
                compulsory = [gate for gate in lay.gates if gate.kind == "compulsory"]
                assert compulsory, (task, tier)
                for gate in compulsory:
                    assert abs(gate.physical_gap_m - g) <= 1e-6, (task, vessel, tier, env, gate.physical_gap_m, g)


# ------------------------------------------------------------------ tier D7 pools
def _pool_cfg(tier, pool_dir, task="scatter", vessel="blueboat_v2", seed=41041, wall=1):
    return SimpleNamespace(journal_task=task, vehicle=vessel, seed=seed, journal_geometry_tier=tier,
                           journal_d7_pool=None, journal_d7_pool_dir=str(pool_dir), hazard_wall_version=wall,
                           journal_conditions=None)


@pytest.fixture
def fixture_pool(tmp_path, monkeypatch):
    """A tier-0 scatter BlueBoat pool of 2 envs x 1 episode, pinned in a fixture MANIFEST_tier0.json."""
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        monkeypatch.setenv(name, "1")
    J = _tasks("hazard_nav.journal_hazard_nav")
    TP = _tasks("hazard_nav.journal_tier_pools")
    dyn = _tasks("_shared.conditions.dynamic")
    import admit_d7_tier_pools as tool
    built, suite, pool, _, _ = tool.admit_one(J, dyn, "scatter", "blueboat_v2", 0, 41041, 2, 1)
    grid = {"num_envs": 2, "episodes": [0], "seed": 41041, "tier": 0}
    doc = J.pool_document(pool, task="scatter", vessel="blueboat_v2", tier=0, seed=41041, suite=suite,
                          offered=[k for _, k, _ in built], grid=grid, provenance={"fixture": "a13"},
                          geometry_ids={k: r["geometry_id"] for _, k, r in built})
    files = tmp_path / "files"
    name = TP.pool_file_name_tier("scatter", "blueboat_v2", 41041, 0)
    digest = J.write_pool_file(doc, files / name)
    pins = tmp_path / "pins"
    pins.mkdir()
    manifest = TP.manifest_document(0, {"41041": {"grid": grid, "pools": {name: {"sha256": digest}}}})
    (pins / (TP.TIER_POOL_MANIFEST % 0)).write_text(json.dumps(manifest), encoding="ascii")
    monkeypatch.setattr(J, "POOL_DIR", pins)
    return SimpleNamespace(J=J, TP=TP, files=files, pins=pins, name=name, manifest=manifest, built=built)


def test_tier_pool_names_never_collide_with_tier_2():
    J = _tasks("hazard_nav.journal_hazard_nav")
    TP = _tasks("hazard_nav.journal_tier_pools")
    pinned = J.load_pool_manifest(J.POOL_DIR)
    names = set(pinned["pools"]) | {n for t in pinned["seeds"].values() for n in t["pools"]}
    for task, vessel, tier in itertools.product(POOL_TASKS, VESSELS, (0, 1, 3)):
        name = TP.pool_file_name_tier(task, vessel, 41041, tier)
        assert name.endswith("__tier%d.json.gz" % tier) and name not in names
    with pytest.raises(ValueError):
        TP.pool_file_name_tier("scatter", "blueboat_v2", 41041, 2)


def test_fixture_tier_pool_resolves_and_passes_the_geometry_check(fixture_pool):
    f = fixture_pool
    pool, meta = f.J.resolve_d7_pool(_pool_cfg(0, f.files))
    assert meta["tier"] == 0 and meta["pool_manifest_path"].endswith("MANIFEST_tier0.json")
    family = f.J.family_pool(pool)
    for env in range(2):
        scenario = f.J.build_scenario("scatter", "blueboat_v2", 0, 41041, env, 0)
        for dose in range(5):
            f.J.check_assignment_geometry(family, scenario, dose)
        # a tier-2 scenario of the same key is refused by the tier-0 pool (geometry id differs)
        other = f.J.build_scenario("scatter", "blueboat_v2", 2, 41041, env, 0)
        with pytest.raises(ValueError, match="geometry"):
            f.J.check_assignment_geometry(family, other, 0)


def test_tier_pool_refusals(fixture_pool, monkeypatch):
    f = fixture_pool
    with pytest.raises(ValueError, match="wall version"):
        f.J.resolve_d7_pool(_pool_cfg(0, f.files, task="ring", wall=2))
    with pytest.raises(ValueError, match="not pinned"):
        f.J.resolve_d7_pool(_pool_cfg(0, f.files, seed=41047))
    with pytest.raises(FileNotFoundError, match="pins for geometry tier 1 are missing"):
        f.J.resolve_d7_pool(_pool_cfg(1, f.files))
    with pytest.raises(FileNotFoundError, match="is missing: deploy the tier-0"):
        f.J.resolve_d7_pool(_pool_cfg(0, f.files.parent / "empty"))
    bad = dict(f.manifest, geometry_version_digest="0" * 64)
    (f.pins / "MANIFEST_tier0.json").write_text(json.dumps(bad), encoding="ascii")
    with pytest.raises(ValueError, match="not the tier-0 pin file of this geometry version"):
        f.J.resolve_d7_pool(_pool_cfg(0, f.files))
    # a T29 suite at a non-main tier is refused
    monkeypatch.setattr(f.J._dynamic(), "pool_tag_of_cfg", lambda cfg: "__t29_top_speed_v1_ft1")
    (f.pins / "MANIFEST_tier0.json").write_text(json.dumps(f.manifest), encoding="ascii")
    with pytest.raises(ValueError, match="T29"):
        f.J.resolve_d7_pool(_pool_cfg(0, f.files))


def test_tier_2_never_enters_the_tier_module(monkeypatch, tmp_path):
    J = _tasks("hazard_nav.journal_hazard_nav")
    TP = _tasks("hazard_nav.journal_tier_pools")

    def boom(*a, **k):
        raise AssertionError("tier-2 cfg reached journal_tier_pools")
    monkeypatch.setattr(TP, "resolve_d7_pool_tier", boom)
    with pytest.raises(FileNotFoundError, match="pinned in .*MANIFEST.json"):
        J.resolve_d7_pool(_pool_cfg(2, tmp_path))


def _deployed_manifest(tier):
    TP = _tasks("hazard_nav.journal_tier_pools")
    path = TP._J().POOL_DIR / (TP.TIER_POOL_MANIFEST % tier)
    return path if path.is_file() else None


@pytest.mark.parametrize("tier", (0, 1, 3))
def test_admitted_tier_pools_load_and_match_the_env_scenarios(tier):
    if _deployed_manifest(tier) is None or not POOLS_DEPLOYED.is_dir():
        pytest.skip("tier-%d pins or pool files not present" % tier)
    J = _tasks("hazard_nav.journal_hazard_nav")
    TP = _tasks("hazard_nav.journal_tier_pools")
    manifest = TP.load_tier_pool_manifest(tier)
    table = manifest["seeds"]["41041"]
    assert table["grid"] == {"num_envs": 64, "episodes": [0, 1], "seed": 41041, "tier": tier}
    for task, vessel in itertools.product(POOL_TASKS, VESSELS):
        name = TP.pool_file_name_tier(task, vessel, 41041, tier)
        assert name in table["pools"], name
        pool, meta = J.resolve_d7_pool(_pool_cfg(tier, POOLS_DEPLOYED, task=task, vessel=vessel))
        assert meta["tier"] == tier and meta["task"] == task and meta["vessel"] == vessel
        family = J.family_pool(pool)
        assert family.keys_offered == 128
        for env in (0, 7, 15):                                          # B07 runs envs 0..15, episode 0
            scenario = J.build_scenario(task, vessel, tier, 41041, env, 0)
            J.check_assignment_geometry(family, scenario, 0)


# ------------------------------------------------------------------ evaluators
@pytest.mark.parametrize("script", ("classical_planner_pid.py", "eval_mppi.py", "eval_v6_frozen.py"))
def test_evaluators_build_the_cfg_through_the_class(script):
    text = (SCRIPTS / script).read_text(encoding="utf-8")
    assert "parse_env_cfg(" in text and "resolve_protocol(" in text
    assert text.index("parse_env_cfg(") < text.index("resolve_protocol(env_cfg")
    assert "journal_geometry_tier" not in text and VAR not in text
