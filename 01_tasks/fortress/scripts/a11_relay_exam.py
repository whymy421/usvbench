"""Short exam of one policy on ONE fortress relay segment (2026-12-22; calm, deterministic; NOT a certificate).

Builds the fortress training env through train_journal_ppo.py's own run path (arm calm, the relay switches of
tasks/hazard_nav/a11_relay.py), loads the checkpoint, and per phase resets all 64 rows on scenes of --scene-seed and records how
each row's FIRST episode ends. Nothing is trained and no checkpoint is written.

  phase handover   64 rows from the segment's formal start (lane / centre: just handed over, speed 0 .. top, bow within 45 deg)
  phase wide32     rows 0 .. 31 counted (all 64 run): the bow 45 .. 90 deg off the gate axis (lane / centre only)

--smoke: the whole path on scenes of seed 90001 for 30 decisions; its numbers mean nothing and are not judged.

usage: python -B scripts/a11_relay_exam.py --checkpoint PT --checkpoint-sha256 HEX --segment centre --phases handover,wide32
         --scene-seed 21031 --obs-speed-norm fixed2 --label NAME --out NEW_DIR --release-record JSON --host-class HC
Writes OUT/relay_exam.json after every phase. Ends with 0 (every row finished), 3 (a phase incomplete: no result), 2 (refused)."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time

SEGMENTS = ("gate", "lane", "centre")
PHASES = {"handover": ("handover", 64), "wide32": ("wide", 32)}
ROWS = 64
# training, gate, selection, the harbour splice exam's, final tests and their supplements
FORBIDDEN_SEEDS = {7, 42, 43, 44, 123, 11001, 11002, 11004, 90001, 90002}
FORBIDDEN_FROM = 31001                           # calibration, final_test and later blocks
PASSED = ("on_time", "late")
SMOKE_SEED, SMOKE_DECISIONS = 90001, 30
MAX_DECISIONS = 1600                             # 160 s at 10 Hz: longer than any whole-course limit of the fortress


def seed_problem(seed):
    if seed in FORBIDDEN_SEEDS or seed >= FORBIDDEN_FROM:
        return "scene seed %d is used elsewhere (training, selection, final test ...)" % seed
    return None


def switches(segment, speed_norm, smoke=False):
    run = ["--training-seed", str(SMOKE_SEED), "--purpose", "training_smoke"] if smoke else ["--training-seed", "42", "--purpose", "training"]
    return ["--task", "journal:fortress", "--vessel", "blueboat", *run,
            "--arm", "calm", "--budget-timesteps", "32000", "--num-envs", str(ROWS), "--concurrency", "1",
            "--a11-rw-terminal", "tiers5", "--a11-obs-clock", "on", "--a11-gamma-rule", "vnext",
            "--a11-decision-hz", "10", "--a11-rw-scale", "vnext", "--a11-rw-progress-amp", "vnext",
            "--a11-rw-progress-clawback", "off", "--a11-rw-route", "max", "--a11-rw-time-cost", "vnext",
            "--a11-rw-obstacle", "vnext", "--a11-rw-astern-event", "vnext", "--a11-route-starts", "on",
            "--a11-obs-speed-norm", speed_norm, "--a11-relay-seg", segment, "--a11-relay-starts", "handover"]


def policy(agent, torch):
    """The deterministic policy: normalised observation -> mean action in [-1, 1]."""
    def act(obs):
        with torch.no_grad():
            _, _, outputs = agent.policy.act({"states": agent._state_preprocessor(obs)}, role="policy")
        return outputs["mean_actions"].clamp(-1.0, 1.0)
    return act


def arrivals(passed):
    """When the passed rows arrived (the clock the referee judges by): within the standard line, after it but within the
    current table's limit (fortress calm k 3.9, the arrival value's own line), after that but within the training limit (5.4).
    The median time is the segment's own (without the seconds already on the clock at the start)."""
    out = {"arrived_within_standard": 0, "arrived_after_standard_within_3p9": 0, "arrived_after_3p9_within_5p4": 0}
    for r in passed:
        t = r["clock_time_s"]
        out["arrived_within_standard" if t <= r["standard_s"] + 1e-6 else "arrived_after_standard_within_3p9"
            if t <= r["limit_3p9_s"] + 1e-6 else "arrived_after_3p9_within_5p4"] += 1
    own = sorted(r["clock_time_s"] - r["clock_offset_s"] for r in passed)
    n = len(own)
    out["median_arrival_s"] = round((own[(n - 1) // 2] + own[n // 2]) / 2.0, 2) if n else None
    return out


def counted(rows, need):
    """The phase's numbers over its first ``need`` rows."""
    use = [rows[i] for i in range(need)]
    ends = {}
    for r in use:
        ends[r["tier"]] = ends.get(r["tier"], 0) + 1
    passed = [r for r in use if r["tier"] in PASSED]
    mean = lambda key: round(sum(abs(r[key]) for r in passed) / len(passed), 3) if passed and key in passed[0] else None  # noqa: E731
    return {"episodes": need, "unfinished": ends.get("UNFINISHED", 0), "passed": len(passed),
            "crashed": ends.get("dangerous", 0), "crash_within_3s": sum(bool(r.get("relay_early_crash")) for r in use),
            "ends": ends, "mean_gate_speed_mps": mean("relay_gate_speed_mps"), "mean_gate_bow_deg": mean("relay_gate_bow_deg"),
            **arrivals(passed)}


def evaluate(act, wrapped, base, torch, phases, scene_seed, wall_s, write, most=None):
    """Every phase on fresh scenes of scene_seed; returns {phase: {counts, rows}} (write() after each)."""
    env_module = sys.modules[type(base).__module__]
    a11, n, most = base._a11, int(base.num_envs), MAX_DECISIONS if most is None else most
    base.cfg.seed = int(scene_seed)
    base._d7_pool = env_module._ValidationD0Pool(base._d7_pool)            # the layouts at D0: no intruder, no pool lookup
    out = {}
    for name in phases:
        a11.relay.starts, need = PHASES[name]
        genv = getattr(wrapped, "_env", None) or base                      # the gym env (its wrapper must see the reset)
        obs = genv.reset()
        obs = obs[0] if isinstance(obs, tuple) else obs
        obs = obs["policy"] if isinstance(obs, dict) else obs
        if hasattr(wrapped, "_observations"):
            wrapped._observations = obs
        ordinals = [int(base._journal_episode_ordinal[i]) for i in range(n)]
        starts = []
        for i in range(n):
            sc, ov = base._journal_scenarios[i], a11.start_override.get(i)
            at = (*sc.start_xy, sc.start_yaw, 0.0) if ov is None else ov[:4]
            text = json.dumps([[round(float(v), 6) for v in c] for c in sc.centers] + [round(float(v), 6) for v in sc.start_xy])
            starts.append({"row": i, "zone": a11.relay.rows[i]["zone"], "start": [round(float(v), 4) for v in at],
                           "scene_seed": int(base.cfg.seed), "ordinal": ordinals[i],
                           "scene_sha": hashlib.sha256(text.encode()).hexdigest()[:16],
                           "limit_s": round(float(a11.lines[i]["extreme_time_s"]), 3)})
        rows, steps, t0 = {}, 0, time.monotonic()
        while len(rows) < n and steps < most and time.monotonic() - t0 < wall_s:
            obs = wrapped.step(act(obs))[0]
            obs = obs["policy"] if isinstance(obs, dict) else obs
            steps += 1
            for i in range(n):
                record = None if i in rows else base.journal_completed_records[i]
                if record is not None and int(record["episode_ordinal"]) == ordinals[i]:
                    last = a11.last_outcome[i]
                    rows[i] = dict(starts[i], tier=last["tier"], end=record["termination_name"], decisions=steps,
                                   value=last["value"], clock_time_s=last["time_to_success_s"] if last["success"] else None,
                                   clock_offset_s=last["clock_offset_s"], standard_s=last["standard_time_s"],
                                   limit_3p9_s=last["v2_line_s"], **{k: v for k, v in last.items() if k.startswith("relay_")})
        for i in range(n):
            rows.setdefault(i, dict(starts[i], tier="UNFINISHED", decisions=steps))
        out[name] = dict(counted(rows, need), decisions=steps, wall_s=round(time.monotonic() - t0, 1),
                         rows=[rows[i] for i in range(n)])
        write(out)
        print("RELAY-EXAM %s %s" % (name, json.dumps({k: v for k, v in out[name].items() if k != "rows"}, sort_keys=True)),
              flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True, type=Path)
    ap.add_argument("--checkpoint-sha256", required=True)
    ap.add_argument("--segment", required=True, choices=SEGMENTS)
    ap.add_argument("--phases", default="handover")
    ap.add_argument("--scene-seed", required=True, type=int)
    ap.add_argument("--obs-speed-norm", required=True, choices=("fixed2", "vessel_top"))
    ap.add_argument("--label", required=True)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--phase-wall-s", type=float, default=2400.0)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--dry-run", action="store_true", help="the trainer's preflight and every refusal; no simulator")
    args, rest = ap.parse_known_args()
    phases = args.phases.split(",")
    sha = hashlib.sha256(args.checkpoint.read_bytes()).hexdigest() if args.checkpoint.is_file() else None
    seed = None if args.smoke and args.scene_seed == SMOKE_SEED else seed_problem(args.scene_seed)
    if args.smoke and args.scene_seed != SMOKE_SEED:
        seed = "--smoke runs on scene seed %d only" % SMOKE_SEED
    problem = (seed
               or ("unknown phase in %s" % args.phases if any(p not in PHASES for p in phases) else None)
               or ("wide32 has no meaning for the gate segment" if args.segment == "gate" and "wide32" in phases else None)
               or ("checkpoint %s has sha256 %s" % (args.checkpoint, sha) if sha != args.checkpoint_sha256.lower() else None)
               or ("output %s exists" % args.out if args.out.exists() else None))
    if problem:
        print("a11_relay_exam: REFUSED: %s" % problem, file=sys.stderr)
        return 2
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import a11_eval_policy_io as EIO
    import train_journal_ppo as TJ
    argv = switches(args.segment, args.obs_speed_norm, args.smoke) + ["--out", str(args.out)] + rest
    widths = set(EIO.checkpoint_input_widths(args.checkpoint).values())
    if widths != {44}:
        print("a11_relay_exam: REFUSED: the checkpoint takes %s observation numbers, not 44" % widths, file=sys.stderr)
        return 2
    if args.dry_run:
        return TJ.main(argv + ["--dry-run"])
    backend = TJ.isaac_backend(["--headless"], args.device)
    make_runner = backend.make_runner

    def write(result):
        head = {"tool": "a11_relay_exam/1", "certificate": False, "smoke": args.smoke, "label": args.label, "segment": args.segment,
                "checkpoint": str(args.checkpoint), "checkpoint_sha256": sha, "scene_seed": args.scene_seed,
                "obs_speed_norm": args.obs_speed_norm, "action": "policy mean, clamped to [-1, 1]", "phases": result}
        tmp = args.out / "relay_exam.json.tmp"
        tmp.write_text(json.dumps(head, indent=1, default=float), encoding="utf-8")
        os.replace(tmp, args.out / "relay_exam.json")

    def runner_factory(wrapped, cfg):
        runner = make_runner(wrapped, cfg)
        base = getattr(wrapped, "unwrapped", None) or getattr(getattr(wrapped, "_env", None), "unwrapped", None)

        def run(mode="train"):
            runner.agent.load(str(args.checkpoint))
            got = evaluate(policy(runner.agent, backend.torch), wrapped, base, backend.torch, phases, args.scene_seed,
                           args.phase_wall_s, write, SMOKE_DECISIONS if args.smoke else None)
            bad = any(p["unfinished"] for p in got.values()) and not args.smoke
            print("RELAY-EXAM-DONE %s" % ("INCOMPLETE" if bad else "smoke ok, no result" if args.smoke else "ok"), flush=True)
            sys.stderr.flush()
            os._exit(3 if bad else 0)
        runner.run = run
        return runner
    backend.make_runner = runner_factory
    return TJ.main(argv, backend=backend)


if __name__ == "__main__":
    sys.exit(main())
