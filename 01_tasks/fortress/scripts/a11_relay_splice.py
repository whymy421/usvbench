"""Whole-course fortress exam driven by the three relay policies (2026-12-22): the ORIGINAL launcher and evaluator
(a11_eval_launch.py -> eval_v6_frozen.py: env, referee, clock, limits, grid, certificate), with only the agent's action replaced.

usage: python -B scripts/a11_relay_splice.py --mode splice --gate PT --gate-sha256 HEX --gate-norm fixed2|vessel_top
         --lane PT --lane-sha256 HEX --lane-norm ... --centre-sha256 HEX --log NEW.jsonl [--signed FILE] [--check]
         [--handover-by true|estimate]   (which place of the boat the handover is judged by; default true, as in training)
         -- <a11_eval_launch.py's own arguments; --checkpoint = the centre policy, --a11-obs-speed-norm = the centre policy's>
       --mode single: --centre-sha256, --log and the launcher's arguments only: the evaluator's agent acts by itself, unchanged.

Decided here, before anything starts (refusals exit 2):
  - the task is journal:fortress for the blueboat, clock on, 10 Hz, one episode per env, every checkpoint's sha256 and 44 inputs;
  - the scenario seed: 11002 (diagnosis) is free; 11001 and 41041 need --signed FILE with the exact line this program names
    (one line per seed, handover switch and set of three checkpoints); every other seed is refused, 21030 (the segments' pass exams) included.
The certificate the evaluator writes names the centre checkpoint only: its name must contain NOT_a_policy_certificate in splice mode.
Output: --log, one JSON line per episode, and <log>.summary.json after the last one (3.9 = the published count, 5.4 beside it).
Nothing of this runs unless this program is started; the evaluator, the env and the trainer do not import it."""
from __future__ import annotations

import argparse
import copy
import hashlib
import importlib
import json
from pathlib import Path
import sys

sys.dont_write_bytecode = True
SCRIPTS = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS))
FREE_SEEDS = (11002,)
SIGNED_SEEDS = (11001, 41041)
NORMS = ("fixed2", "vessel_top")
NOT_CERT = "NOT_a_policy_certificate"


class Refused(ValueError):
    pass


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def sign_line(seed, mode, shas, handover_by="true"):
    """The exact end of the line a signed sheet must hold (after 'RUNyyyymmdd-nn ')."""
    return "SPLICE-EXAM SIGNED %s seed %d handover-by %s %s" % (mode, seed, handover_by, " ".join(shas))


def seed_problem(seed, mode, shas, signed, handover_by="true"):
    if seed in FREE_SEEDS:
        return None
    if seed not in SIGNED_SEEDS:
        return "scenario seed %s is not for this program (free: %s; signed: %s)" % (seed, FREE_SEEDS, SIGNED_SEEDS)
    want = sign_line(seed, mode, shas, handover_by)
    lines = Path(signed).read_text(encoding="utf-8-sig").splitlines() if signed and Path(signed).is_file() else []
    ok = any(len(x.split(" ", 1)) == 2 and x.split(" ", 1)[0].startswith("RUN20") and x.split(" ", 1)[1].strip() == want for x in lines)
    return None if ok else "seed %d is a formal question set and is not signed (needed: RUNyyyymmdd-nn %s)" % (seed, want)


def parse(argv):
    if "--" not in argv:
        raise Refused("the launcher's arguments must follow --")
    cut = argv.index("--")
    ap = argparse.ArgumentParser(prog="a11_relay_splice")
    ap.add_argument("--mode", required=True, choices=("splice", "single"))
    for leg in ("gate", "lane"):
        ap.add_argument("--" + leg, type=Path)
        ap.add_argument("--%s-sha256" % leg)
        ap.add_argument("--%s-norm" % leg, choices=NORMS)
    ap.add_argument("--centre-sha256", required=True)
    ap.add_argument("--log", required=True, type=Path)
    ap.add_argument("--signed")
    ap.add_argument("--handover-by", choices=("true", "estimate"), default="true")
    ap.add_argument("--check", action="store_true", help="every refusal, no simulator")
    return ap.parse_args(argv[:cut]), argv[cut + 1:]


def prepare(argv, launch=None, widths=None):
    """(args, the launcher's arguments, [(name, path, norm)] of the three legs or None); refuses."""
    args, rest = parse(argv)
    if launch is None:
        import a11_eval_launch as launch
    if widths is None:
        widths = launch.load_module().checkpoint_input_widths
    value = lambda flag: launch.option_value(rest, flag)  # noqa: E731
    want = {"--task": "journal:fortress", "--vessel": "blueboat", "--a11-obs-clock": "on", "--a11-decision-hz": "10"}
    bad = ["%s %s" % (k, value(k)) for k, v in want.items() if value(k) != v]
    if value("--a11-obs-yawrate-norm") not in (None, "fixed"):
        bad.append("--a11-obs-yawrate-norm %s" % value("--a11-obs-yawrate-norm"))
    if not value("--episodes") or value("--episodes") != value("--num_envs"):
        bad.append("--episodes %s with --num_envs %s (one episode per env)" % (value("--episodes"), value("--num_envs")))
    if bad:
        raise Refused("not the whole-course fortress exam: %s" % "; ".join(bad))
    centre, norm = value("--checkpoint"), value("--a11-obs-speed-norm") or "fixed2"
    legs = [("centre", Path(centre or "missing"), args.centre_sha256, norm)]
    if args.mode == "splice":
        for name in ("lane", "gate"):
            got = [getattr(args, name), getattr(args, name + "_sha256"), getattr(args, name + "_norm")]
            if None in got:
                raise Refused("--mode splice needs --%s, --%s-sha256 and --%s-norm" % (name, name, name))
            legs.insert(0, (name, *got))
        if NOT_CERT not in Path(value("--out") or "").name:
            raise Refused("the evaluator's --out must contain %s: three policies drive, it names one" % NOT_CERT)
    elif args.handover_by != "true":
        raise Refused("--handover-by estimate needs --mode splice")
    elif args.gate or args.lane:
        raise Refused("--mode single takes the centre policy only")
    for name, path, digest, _ in legs:
        if not path.is_file() or sha(path) != str(digest).lower():
            raise Refused("%s checkpoint %s is not %s" % (name, path, digest))
        if set(widths(path).values()) != {44}:
            raise Refused("%s checkpoint takes %s numbers, not 44" % (name, widths(path)))
    seed = value("--eval-seed")
    problem = seed_problem(int(seed) if str(seed).isdigit() else seed, args.mode, [str(x[2]).lower() for x in legs], args.signed, args.handover_by)
    if problem:
        raise Refused(problem)
    for p in (args.log, Path(str(args.log) + ".summary.json")):
        if p.exists():
            raise Refused("%s exists" % p)
    return args, rest, [(n, p, m) for n, p, _, m in legs] if args.mode == "splice" else None


class Policy:
    """One checkpoint's own network and normaliser, run through the agent's own act()."""

    def __init__(self, agent, path, torch):
        data = torch.load(str(path), map_location=agent.device, weights_only=False)
        self.net, self.norm = copy.deepcopy(agent.policy), copy.deepcopy(agent._state_preprocessor)
        self.net.load_state_dict(data["policy"])
        self.norm.load_state_dict(data["state_preprocessor"])
        self.net.eval()
        self.norm.eval()

    def act(self, agent, original, obs, args, kwargs):
        saved = agent.policy, agent._state_preprocessor
        agent.policy, agent._state_preprocessor = self.net, self.norm
        try:
            out = original(agent, obs, *args, **kwargs)
        finally:
            agent.policy, agent._state_preprocessor = saved
        return out[-1].get("mean_actions", out[0])                             # = eval_v6_frozen.py's choice


class Driver:
    def __init__(self, legs, log, splice_module=None, handover_by="true"):
        self.legs, self.module, self.handover_by = legs, splice_module, handover_by
        self.log = open(log, "x", encoding="utf-8", newline="\n")
        self.summary = Path(str(log) + ".summary.json")
        self.env = self.splice = self.policies = None
        self.rows = []

    def start(self, agent):
        import torch
        base = self.env.unwrapped
        if self.module is None:
            self.module = importlib.import_module(type(base).__module__.rsplit(".", 1)[0] + ".a11_relay_splice")
        hold = getattr(base.step, "__self__", None)                            # the launcher's DecisionHold
        if getattr(hold, "hold", None) != 6 or hold.ticks != 0:
            raise RuntimeError("splice: the launcher's 10 Hz hold is not in place at the first action")
        self.hold = hold
        self.splice = self.module.Splice(base, None if self.legs is None else [x[2] for x in self.legs], hold.hold,
                                         self.handover_by)
        if self.legs is not None:
            self.policies = [Policy(agent, path, torch) for _, path, _ in self.legs]
        print("SPLICE-START %s" % (["single"] if self.legs is None else [[n, p.name, m] for n, p, m in self.legs]), flush=True)
        print("SPLICE-HANDOVER-BY %s" % self.handover_by, flush=True)

    def act(self, agent, original, obs, args, kwargs):
        if self.splice is None:
            self.start(agent)
        if self.splice.ticks != self.hold.ticks:
            raise RuntimeError("splice: control tick %d here, %d in the hold" % (self.splice.ticks, self.hold.ticks))
        self.splice.look()
        if self.policies is None:
            return original(agent, obs, *args, **kwargs)                       # single: the evaluator's own call, nothing changed
        inputs = self.splice.features(obs)
        actions = self.splice.choose([p.act(agent, original, x, args, kwargs) for p, x in zip(self.policies, inputs)])
        return actions, None, {"mean_actions": actions}

    def finished(self, env, result):
        row = self.splice.finish(int(env), result)
        self.rows.append(row)
        self.log.write(json.dumps(row, default=str) + "\n")
        self.log.flush()
        if len(self.rows) == self.splice.n:
            doc = dict(self.module.summary(self.rows), mode="single" if self.legs is None else "splice",
                       policies=None if self.legs is None else [{"leg": n, "checkpoint": str(p), "sha256": sha(p), "speed_norm": m}
                                                              for n, p, m in self.legs])
            with open(self.summary, "x", encoding="utf-8", newline="\n") as f:
                f.write(json.dumps(doc, indent=1, default=str) + "\n")
            print("SPLICE-DONE %s" % json.dumps({k: doc[k] for k in ("episodes", "published", "3p9", "5p4", "handovers")}), flush=True)


def install(driver, gym, ppo, cert):
    """gymnasium.make: remember the env. The agent's act() and the certificate's finish_episode(): the two hooks."""
    make = gym.make

    def remembering(*a, **k):
        env = make(*a, **k)
        driver.env = env
        agent_class = ppo() if callable(ppo) and not isinstance(ppo, type) else ppo
        cert_class = cert() if callable(cert) and not isinstance(cert, type) else cert
        act, finish = agent_class.act, cert_class.finish_episode
        agent_class.act = lambda self, states, *x, **y: driver.act(self, act, states, x, y)

        def finish_and_log(self, row, record):
            result = finish(self, row, record)                                 # the original referee's verdict
            driver.finished(row, result)
            return result
        cert_class.finish_episode = finish_and_log
        return env
    gym.make = remembering


def main(argv=None):
    try:
        args, rest, legs = prepare(list(sys.argv[1:] if argv is None else argv))
    except Refused as exc:
        print("a11_relay_splice: REFUSED: %s" % exc, file=sys.stderr)
        return 2
    import a11_eval_launch as launch
    if args.check:
        try:
            launch.prepare(rest)
        except launch.LaunchError as exc:
            print("a11_relay_splice: REFUSED by the launcher: %s" % exc, file=sys.stderr)
            return 2
        print("SPLICE-CHECK-OK %s, handover by %s" % (args.mode, args.handover_by))
        return 0
    driver = Driver(legs, args.log, handover_by=args.handover_by)
    import gymnasium
    install(driver, gymnasium, lambda: importlib.import_module("skrl.agents.torch.ppo.ppo").PPO,
            lambda: importlib.import_module("cert_v3").CertificateRun)
    return launch.main(rest)


if __name__ == "__main__":
    raise SystemExit(main())
