"""Golden snapshot of the DEFAULT training mixture (train_mix_d2 "unchanged" evidence). CPU only, pure Python.

``snapshot(tm)`` computes, with the training_mixture module ``tm`` it is given, every per-episode read of the
default mixture (component, gates, hazard doses, training level of the component's suite) and every stamp field
(digest, spec, weights, required tokens) for several task / vessel / option / seed combinations. It uses only the
API that already existed at commit 463a64f, so the SAME function runs on the old and on the new tree.

The golden file fixtures/training_mixture_golden_463a64f.json was written by running this module as a script on the
UNMODIFIED tree at commit 463a64f (before any train_mix_d2 change):

    python -B tasks/_shared/conditions/tests/mixture_golden.py --write

test_training_mixture_d1_d2.py recomputes the snapshot with the current tree and requires equality. Floats never
enter the snapshot (only strings, ints, bools and SHA-256 of canonical JSON), so the golden is machine independent.
"""
from __future__ import annotations

import hashlib
import importlib
import json
from pathlib import Path
import sys

sys.dont_write_bytecode = True

GOLDEN = Path(__file__).resolve().parent / "fixtures" / "training_mixture_golden_463a64f.json"
SOURCE_COMMIT = "463a64f"

# (label, constructor kwargs) of the default mixtures checked; the exception tasks of TRAINING_LEVEL_EXCEPTIONS and
# the A11 exceptions_calm option are included
CONFIGS = (
    ("scatter_bb_app", dict(task="scatter", vessel="blueboat_v2", appearing_wired=True)),
    ("scatter_bb_noapp", dict(task="scatter", vessel="blueboat_v2", appearing_wired=False)),
    ("pf_bb", dict(task="path_following", vessel="blueboat_v2", appearing_wired=True)),
    ("iceberg_wamv_calm2", dict(task="iceberg", vessel="wamv_vrx_v2_opt1", appearing_wired=True, calm_slots=2)),
    ("fc_bb_calm0", dict(task="forced_crossing", vessel="blueboat_v2", appearing_wired=False, calm_slots=0)),
    ("sk_bb", dict(task="station_keeping", vessel="blueboat_v2", appearing_wired=True)),
    ("sk_bb_exc_calm", dict(task="station_keeping", vessel="blueboat_v2", appearing_wired=True,
                            exceptions_calm=True)),
    ("dock_bb", dict(task="docking", vessel="blueboat_v2", appearing_wired=True)),
    ("dock_wamv_smoke", dict(task="docking", vessel="wamv_vrx_v2_opt1", appearing_wired=True,
                             purpose="training_smoke")),
)
SEEDS = (1001, 90001, 31337)
ENVS = 10
EPISODES = 84          # 4 blocks of 21 at most: covers one full sub-axis cycle of every default block length here


def _sha(value):
    text = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(text.encode("ascii")).hexdigest()


def snapshot(tm):
    out = {"source_commit": SOURCE_COMMIT, "seeds": list(SEEDS), "envs": ENVS, "episodes": EPISODES, "configs": {}}
    for label, kwargs in CONFIGS:
        entry = {"kwargs": dict(kwargs), "per_seed": {}}
        for seed in SEEDS:
            m = tm.TrainingMixture(seed=seed, **kwargs)
            components, doses, levels, gate_rows = [], [], [], []
            for env in range(ENVS):
                names = m.components([env] * EPISODES, list(range(EPISODES)))
                single = [m.component(env, k) for k in range(EPISODES)]
                if names != single:
                    raise AssertionError("components() differs from component() at %s seed %d env %d"
                                         % (label, seed, env))
                components.append(names)
                doses.append([[m.hazard_dose("dynamic", env, k), m.hazard_dose("appearing", env, k)]
                              for k in range(EPISODES)])
                levels.append([0 if n == "calm" else m.level(n.split(".")[0]) for n in names])
                gates = m.gates([env] * EPISODES, list(range(EPISODES)))
                gate_rows.append({g: [bool(v) for v in gates[g]] for g in sorted(gates)})
            spec = m.spec()
            entry["per_seed"][str(seed)] = {
                "components_sha256": _sha(components), "hazard_doses_sha256": _sha(doses),
                "component_levels_sha256": _sha(levels), "gates_sha256": _sha(gate_rows),
                "env0_first_block": components[0][:m.block_length],
                "digest": m.digest(), "spec_sha256": _sha(spec),
                "stamp_sha256": _sha(m.stamp(counts={"calm": 2, "waves": 1})),
            }
        entry["block_length"] = m.block_length
        entry["weights"] = {k: str(v) for k, v in m.weights().items()}
        entry["required_tokens"] = list(m.required_tokens())
        entry["required_levels"] = dict(m.required_levels())
        entry["training_levels"] = dict(m.training_levels())
        entry["preset_names"] = list(m.preset_names())
        entry["spec_keys"] = sorted(spec)
        out["configs"][label] = entry
    return out


def load_tm():
    import e3_fixtures as F
    return importlib.import_module(F.PACKAGE + ".conditions.training_mixture")


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    data = snapshot(load_tm())
    text = json.dumps(data, sort_keys=True, indent=1, allow_nan=False) + "\n"
    if "--write" in sys.argv:
        GOLDEN.parent.mkdir(parents=True, exist_ok=True)
        GOLDEN.write_text(text, encoding="ascii", newline="\n")
        print("wrote", GOLDEN)
    else:
        print(text)
