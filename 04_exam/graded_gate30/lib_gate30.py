"""The five controllers and the six gate widths, on top of run_variants.py of the 120-cell pack: its commands and its checks of a finished cell are
used unchanged, but for one word: with a narrower gate the fingerprint of the layout may differ from the 2.93 m cell, nothing else.
As a program: lib_gate30.py check <unit> <cell> <exam|smoke> <certificate> <certificate of the 2.93 m cell or -> <out.json>   writes {"bad": [...]}
Its own process for every cell, because the two code trees have modules of the same name."""
import hashlib
import json
import sys
import types
from pathlib import Path

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parent
INC = ROOT / "incoming"
PREPARED = ROOT / "logs" / "prepared.ok.json"
LIB_SHA = "9407f23f4f13"
WIDTHS = {"base": 2.93, "gate_273": 2.73, "gate_253": 2.53, "gate_233": 2.33, "gate_213": 2.13, "gate_183": 1.83}   # cell -> clear width, m
UNITS = {"PID_fc": "PID", "MPPI_fc": "MPPI", "FCB42M2": "PPO 42", "FCB43M2": "PPO 43", "FCB44M2": "PPO 44"}
SMOKE_CELL, TASK = "gate_183", "forced_crossing"
OLD_LINE = 'free = {"layout", "spawn_pose"} if v == "var_mirror" else set()'
NEW_LINE = 'free = {"layout"} if v.startswith("gate_") else set()'


def variants():
    """run_variants.py as a module, with this pack's trees, pools and scene list."""
    raw = (INC / "run_variants.py").read_bytes()
    text = raw.decode("utf-8")
    if not hashlib.sha256(raw).hexdigest().startswith(LIB_SHA) or text.count(OLD_LINE) != 1:
        raise SystemExit("REFUSE run_variants.py is not the pinned file")
    V = types.ModuleType("run_variants")
    V.__file__ = str(INC / "run_variants.py")
    exec(compile(text.replace(OLD_LINE, NEW_LINE), V.__file__, "exec"), V.__dict__)
    prep = json.loads(PREPARED.read_text(encoding="utf-8"))
    V.TREE_IDS, V.POOLS, V.EXPECTED, V.TAG = prep["tree_ids"], prep["pools"], ROOT / prep["expected"], "gate30"
    V.other_controllers = lambda u, v, got: []      # every controller is held against the same scene list to 5 mm instead
    V.Unit.cert = lambda self, v: self.where.get(v, ROOT / "no_such_certificate.json")
    return V


def unit(V, name, smoke):
    u = V.Unit(name, smoke=smoke)
    u.n, u.where = 64, {}                           # also the smoke runs with the exam's 64 boats
    u.cfg.update(num_envs=64, episodes=64)
    u.cells = [SMOKE_CELL] if smoke else list(WIDTHS)
    return u


def problems(name, cell, smoke, cert, base):
    V = variants()
    u = unit(V, name, smoke)
    u.where[cell] = Path(cert)
    if base != "-":
        u.where["base"] = Path(base)
    elif not smoke and cell != "base":
        return ["the 2.93 m cell of this controller is missing"]
    bad = V.check(u, cell)
    want = json.loads(V.EXPECTED.read_text(encoding="ascii"))[str(u.seed["seed"])][TASK][V.kind(cell)]
    doc = json.loads(Path(cert).read_text(encoding="utf-8"))
    if {(r["env"], r["ep"]) for r in doc["records"]} != {(e, 0) for e in range(64)}:
        return bad + ["not the first episode of each of the 64 boats"]
    late = [r["env"] for r in doc["records"] if abs(r["referee_vnext"]["frozen_deadline_s"] - want[r["env"]]["deadline_s"]) > 1e-4]
    return bad + (["time limit is not the original one, boats %s" % late[:5]] if late else [])


if __name__ == "__main__":
    _, what, name, cell, which, cert, base, out = sys.argv
    if what != "check":
        raise SystemExit(__doc__)
    try:
        bad = problems(name, cell, which == "smoke", cert, base)
    except Exception as exc:  # noqa: BLE001
        bad = ["check raised %s: %s" % (type(exc).__name__, str(exc)[:300])]
    with open(out, "x", encoding="utf-8") as f:
        json.dump({"bad": bad}, f)
