"""Outside the code tree: its own splice program (scripts/a11_relay_splice.py), with whole_points.py in the place of its observation module.
python -B whole_run.py TREE A|B run|smoke [the splice program's arguments, --mode splice ... -- ...]     (current directory = the tree)
A  reach 43, reach 43, the 12-11 fortress policy;   B  reach 43 three times
smoke  the same start; it ends on purpose 5 decisions after the first boat has gone over into segment 3 and writes smoke.json beside the log: what was wrong
       with the inputs, never how many arrived or crashed.
Environment, referee, its one clock, limits, certificate, decision hold and the swap of the policies are the tree's, unchanged."""
import importlib
import json
import os
from pathlib import Path
import sys

sys.dont_write_bytecode = True
REACH = "761066a9559ca1f75cdcbdb4ad89d17ffefb7a21eb219265f2130c918559f145"
F42 = "a5e48e4e6d02174e8e3fcc2c393ca7dde0bb55ac50d481354501967f2a8bc4da"
LEGS = {"A": [(REACH, "vessel_top"), (REACH, "vessel_top"), (F42, "fixed2")], "B": [(REACH, "vessel_top")] * 3}
SMOKE_AFTER, SMOKE_MOST = 30, 3600                                          # control ticks (60 per second)


def problem(program, argv, kind):
    """The splice program's own refusals come after this one."""
    args, rest = program.parse(argv)
    if args.mode != "splice" or args.handover_by != "estimate":
        return "only --mode splice --handover-by estimate"
    norm = rest[rest.index("--a11-obs-speed-norm") + 1] if "--a11-obs-speed-norm" in rest else "fixed2"
    got = [(str(args.gate_sha256).lower(), args.gate_norm), (str(args.lane_sha256).lower(), args.lane_norm), (str(args.centre_sha256).lower(), norm)]
    return None if got == LEGS[kind] else "not the three policies of kind %s" % kind


def smoke_faults(splice, actions, torch):
    """What the policies were given on this tick, looked at from outside; [] = as the sheet says."""
    bad, x = [], splice.seen
    leg = splice.leg.to(x[0].device)
    for k in splice.masked:
        rays = x[k][leg == k][:, 6:42]
        if len(rays) and float(rays.min()) != 1.0:
            bad.append("segment %d: masked, but a ray saw something in calm" % (k + 1))
    if any(tuple(v.shape) != (splice.n, 44) for v in x) or not all(bool(torch.isfinite(v).all()) for v in x):
        bad.append("inputs are not 44 finite numbers")
    if tuple(actions.shape) != (splice.n, 2) or not bool(torch.isfinite(actions).all()):
        bad.append("actions")
    return bad


def install(program, kind, smoke):
    class Driver(program.Driver):
        def __init__(self, legs, log, *args, **kw):
            super().__init__(legs, log, *args, **kw)
            self.smoke_file, self.faults, self.saw_pillar = Path(log).with_name("smoke.json"), set(), False

        def start(self, agent):
            import whole_points                                             # numpy and torch only after the simulator has started, as before
            tree = importlib.import_module(type(self.env.unwrapped).__module__.rsplit(".", 1)[0] + ".a11_relay_splice")
            self.module = whole_points.build(tree, kind)
            super().start(agent)
            print("WHOLE-RELAY kind %s, lead %.1f m, %s" % (kind, whole_points.LEAD_M, "SMOKE" if smoke else "run"), flush=True)

        def act(self, agent, original, obs, args, kwargs):
            out = super().act(agent, original, obs, args, kwargs)
            if smoke:
                import torch
                s = self.splice
                self.faults.update(smoke_faults(s, out[0], torch))
                self.saw_pillar |= bool(obs[:, 6:42].min() < 0.9)           # the environment's own rays must still see the walls
                if kind == "A" and s.seen[2] is not obs:
                    self.faults.add("segment 3 of kind A is not given the environment's own numbers")
                over = s.first_third is not None and s.ticks - s.first_third >= SMOKE_AFTER
                if over or s.ticks >= SMOKE_MOST:
                    self.faults.update([] if over else ["no boat came into segment 3 within %d control ticks" % SMOKE_MOST])
                    self.faults.update([] if self.saw_pillar else ["the environment's own rays saw no pillar"])
                    with open(self.smoke_file, "x", encoding="utf-8", newline="\n") as f:
                        f.write(json.dumps({"kind": kind, "control_ticks": s.ticks, "faults": sorted(self.faults), "note": "smoke only, no result"}) + "\n")
                        f.flush()
                        os.fsync(f.fileno())
                    print("WHOLE-RELAY smoke ended on purpose", flush=True)
                    os._exit(0)
            return out
    program.Driver = Driver


def main():
    tree, kind, mode, argv = Path(sys.argv[1]).resolve(), sys.argv[2], sys.argv[3], sys.argv[4:]
    if kind not in LEGS or mode not in ("run", "smoke"):
        raise SystemExit("whole_run: REFUSED: A or B, run or smoke")
    sys.path.insert(0, str(tree / "scripts"))
    import a11_relay_splice as program
    if Path(program.__file__).resolve() != tree / "scripts" / "a11_relay_splice.py":
        raise SystemExit("whole_run: REFUSED: another splice program was found")
    why = problem(program, argv, kind)
    if why:
        print("whole_run: REFUSED: %s" % why, file=sys.stderr)
        return 2
    install(program, kind, mode == "smoke")
    sys.path.insert(1, str(Path(__file__).resolve().parent))
    return program.main(argv)


if __name__ == "__main__":
    raise SystemExit(main())
