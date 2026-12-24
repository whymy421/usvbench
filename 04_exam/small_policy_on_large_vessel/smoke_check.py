"""RUN20261222-01-4090: was the smoke a complete diagnostic run on seed 42, and does its memory leave room? Prints no outcome.

  python -B smoke_check.py --tree TREE --cert smoke_waves_D4/smoke.json --watch smoke_waves_D4/eval.out.txt.watch.txt"""
import argparse
import json
import re
import sys
from pathlib import Path

sys.dont_write_bytecode = True
MAX_COMMIT_MB, ROOM_MB = 8192, 300


def need(ok, message):
    if not ok:
        print("SMOKE-CHECK FAIL " + message)
        raise SystemExit(1)


ap = argparse.ArgumentParser()
for flag in ("--tree", "--cert", "--watch"):
    ap.add_argument(flag, required=True)
args = ap.parse_args()
sys.path.insert(0, str(Path(args.tree).resolve() / "scripts"))
import usvb_trace  # noqa: E402
from a11_eval_policy_io import KEXT_TABLE_SHA256_EVAL, STAMP_FIELD, TRIAL_NOTE  # noqa: E402

peaks = re.findall(r"peak GPU (\d+) MB, commit (\d+) MB", Path(args.watch).read_text(encoding="utf-8"))
need(len(peaks) == 1, "no single memory peak in the watcher's log")
gpu, commit = map(int, peaks[0])
need(gpu > 0 and commit > 0, "memory was not measured (GPU %d MB, commit %d MB)" % (gpu, commit))
need(MAX_COMMIT_MB - commit >= ROOM_MB, "peak commit %d MB leaves under %d MB below %d: stop and report" % (commit, ROOM_MB, MAX_COMMIT_MB))
cert_path = Path(args.cert)
cert = json.loads(cert_path.read_text(encoding="utf-8"))
side = json.loads(Path(str(cert_path) + ".a11_eval.json").read_text(encoding="utf-8"))
argv, stamp = cert["header"]["command"]["argv"], cert["header"]["resolved_config"][STAMP_FIELD]
need(side["status"] == "closed" and not side["problems"], "sidecar %r %r" % (side["status"], side["problems"]))
need(stamp.get("trial_note") == TRIAL_NOTE and stamp.get("trial_yaw_obs") == "blueboat", "not the trial C stamp")
need(cert["header"]["referee"]["kext_table_sha256"] == KEXT_TABLE_SHA256_EVAL["wamv"], "not judged on table v2")
need(cert["seed"] == 42 and not {"--seed-namespace", "--seed-block", "--run-purpose"} & set(argv), "not a diagnostic run on seed 42")
need("--suite" in argv and argv[argv.index("--suite") + 1] == "waves=D4", "not waves=D4")
need(cert["complete"] and len(cert["records"]) == 64, "complete=%r records=%d" % (cert["complete"], len(cert["records"])))
traces = cert_path.with_suffix("").with_name(cert_path.stem + ".traces")
for rec in cert["records"]:
    path = traces / ("e%03d_j%03d.trace.json.gz" % (rec["env"], rec["ep"]))
    need(path.is_file(), "missing trace %s" % path.name)
    need(usvb_trace.decode_trace(usvb_trace.read_trace(path))["consistency"]["ok"], "bad trace %s" % path.name)
print("SMOKE-CHECK PASS peak GPU %d MB, commit %d MB, 64 episodes complete (seed 42, diagnostic, not a result)" % (gpu, commit))
