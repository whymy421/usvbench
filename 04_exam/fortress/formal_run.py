"""One evaluation of the formal fortress exam (sheet RUN20261224-21), outside the code tree: whole_run.py's kind B, unchanged, and round it
python -B formal_run.py TREE cell|gate|smoke [the splice program's arguments, --mode splice ... -- ...]     (current directory = the tree)
  cell   question set 41041, purpose final_test, 64 episodes on 64 boats: exactly what whole_run.py runs; more than one episode per boat is refused
         by the splice program itself (scripts/a11_relay_splice.py:90-91)
  gate   question set 11001, 128 episodes on 64 boats. The splice program's own check sees 64 (every other refusal of it holds), then 128 are run.
         This is the only thing that is lifted, and only here.
  smoke  question set 11002, 64 episodes; besides, the inputs are looked at on every tick (smoke_inputs.json); its outcomes count for nothing
What is given to the policy comes from whole_points.py. Only the episode log is written here instead of by the splice program:
  - its "3p9" is the tree's own table "now": 3.9 x the direct run, but 5.4 x in cur_D4. It is NOT the paper's line. Here it is called TREE_NOW.
  - the printed last line holds no result."""
import importlib
import json
import os
from pathlib import Path
import sys

sys.dont_write_bytecode = True
ENVS = 64
MODES = {"cell": ("41041", "final_test", 1), "gate": ("11001", "selection", 2), "smoke": ("11002", "selection", 1)}      # seed, purpose, episodes per boat
TREE_NOW = "tree_now"
NOTE = "tree_now = the table of the code tree (3.9 x the direct run, but 5.4 x in cur_D4); not the paper's line. The paper's count comes from the judge step only"


def renamed(doc):
    """Every key with 3p9 in it, at any depth, gets the name tree_now; the note goes along."""
    def deep(v):
        return {str(k).replace("3p9", TREE_NOW): deep(x) for k, x in v.items()} if isinstance(v, dict) else v
    return dict(deep(doc), about_tree_now=NOTE)


def fsync_new(path, text):
    with open(path, "x", encoding="utf-8", newline="\n") as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())


def install(program, whole_run, mode):
    """program.Driver becomes whole_run's (kind B), with the log written under the right names; gate: the summary after both rounds."""
    whole_run.install(program, "B", False)
    rounds = MODES[mode][2]

    class Driver(program.Driver):
        def __init__(self, legs, log, *args, **kw):
            super().__init__(legs, log, *args, **kw)
            self.inputs_file, self.bad_inputs, self.walls_seen, self.ticks_seen = Path(log).with_name("smoke_inputs.json"), set(), False, 0

        def act(self, agent, original, obs, args, kwargs):
            out = super().act(agent, original, obs, args, kwargs)
            if mode == "smoke":
                import torch
                self.bad_inputs.update(whole_run.smoke_faults(self.splice, out[0], torch))
                self.walls_seen |= bool(obs[:, 6:42].min() < 0.9)               # the environment's own rays must still see the walls
                self.ticks_seen += 1
            return out

        def finished(self, env, result):
            row = self.splice.finish(int(env), result)
            self.rows.append(row)
            self.log.write(json.dumps(renamed(row), default=str) + "\n")
            self.log.flush()
            if len(self.rows) != self.splice.n * rounds:
                return
            doc = renamed(self.module.summary(self.rows))
            doc.update(published=None, mode="splice", run=mode,
                       policies=[{"leg": n, "checkpoint": str(p), "sha256": program.sha(p), "speed_norm": m} for n, p, m in self.legs])
            fsync_new(self.summary, json.dumps(doc, indent=1, default=str) + "\n")
            if mode == "smoke":
                faults = sorted(self.bad_inputs) + ([] if self.walls_seen else ["the environment's own rays saw no pillar"])
                fsync_new(self.inputs_file, json.dumps({"control_ticks": self.ticks_seen, "faults": faults, "note": "smoke only, no result"}) + "\n")
            print("FORMAL-RUN %s: %d episodes written" % (mode, len(self.rows)), flush=True)
    program.Driver = Driver


def problem(launch, rest, mode):
    seed, purpose, rounds = MODES[mode]
    value = lambda flag: launch.option_value(rest, flag)  # noqa: E731
    want = {"--eval-seed": seed, "--run-purpose": purpose, "--num_envs": str(ENVS), "--episodes": str(ENVS * rounds)}
    bad = ["%s %s, not %s" % (k, value(k), v) for k, v in want.items() if value(k) != v]
    if mode == "gate" and "--suite" in rest:
        bad.append("the gate is in calm water")
    return "%s: %s" % (mode, "; ".join(bad)) if bad else None


def one_round(argv):
    """The gate's arguments with 64 episodes in place of 128: what the splice program checks."""
    out = list(argv)
    i = len(out) - 1 - out[::-1].index("--episodes")
    out[i + 1] = str(ENVS)
    return out


def gate(program, launch, argv):
    """a11_relay_splice.main() line for line, with the two rounds put back after its checks."""
    try:
        args, rest, legs = program.prepare(one_round(argv))
    except program.Refused as exc:
        print("a11_relay_splice: REFUSED: %s" % exc, file=sys.stderr)
        return 2
    rest = list(rest)
    rest[rest.index("--episodes") + 1] = str(ENVS * MODES["gate"][2])
    if args.check:
        try:
            launch.prepare(rest)
        except launch.LaunchError as exc:
            print("a11_relay_splice: REFUSED by the launcher: %s" % exc, file=sys.stderr)
            return 2
        print("SPLICE-CHECK-OK %s, handover by %s, two rounds" % (args.mode, args.handover_by))
        return 0
    driver = program.Driver(legs, args.log, handover_by=args.handover_by)
    import gymnasium
    program.install(driver, gymnasium, lambda: importlib.import_module("skrl.agents.torch.ppo.ppo").PPO,
                    lambda: importlib.import_module("cert_v3").CertificateRun)
    return launch.main(rest)


def main():
    tree, mode, argv = Path(sys.argv[1]).resolve(), sys.argv[2], sys.argv[3:]
    if mode not in MODES:
        raise SystemExit("formal_run: REFUSED: cell, gate or smoke")
    here = str(Path(__file__).resolve().parent)
    sys.path[:] = [p for p in sys.path if p not in (here, "")]
    sys.path[:0] = [str(tree / "scripts"), here]                               # = whole_run.py: the tree first, then this folder
    import a11_eval_launch as launch
    import a11_relay_splice as program
    import whole_run
    if Path(program.__file__).resolve() != tree / "scripts" / "a11_relay_splice.py":
        raise SystemExit("formal_run: REFUSED: another splice program was found")
    why = whole_run.problem(program, argv, "B") or problem(launch, program.parse(argv)[1], mode)
    if why:
        print("formal_run: REFUSED: %s" % why, file=sys.stderr)
        return 2
    install(program, whole_run, mode)
    return gate(program, launch, argv) if mode == "gate" else program.main(argv)


if __name__ == "__main__":
    raise SystemExit(main())
