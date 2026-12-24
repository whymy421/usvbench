"""Self-test of the narrow-gate pack on the 4080, CPU only, after the step prepare:  test_gate30.py --pack
Scene part: the real environment of both trees on the tree's own stand-in for the simulator (env_probe.py of the 120-cell pack, seed 11002, 6 boats).
Table part: made-up verdicts. Runner part: the exam step on made-up runs in a temporary folder."""
import itertools
import json
import os
import subprocess
import sys
import tempfile
import unittest
import xml.dom.minidom
from pathlib import Path

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import judge_gate30 as Q  # noqa: E402
import lib_gate30 as G  # noqa: E402
import run_gate30 as R  # noqa: E402

VAR = "USVBENCH_HAZARD_START_VARIANT"
GATES = [c for c in G.WIDTHS if c != "base"]
TMP = Path(tempfile.mkdtemp(prefix="gate30_"))
CACHE = {}


def probe(top, tree, kind, task=G.TASK):
    import torch
    key = (top, tree, kind, task)
    if key not in CACHE:
        out = TMP / ("%d.pt" % len(CACHE))
        env = {k: x for k, x in os.environ.items() if not k.upper().startswith("USVB")}
        env.update({k: "1" for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS")})
        if kind is not None:
            env[VAR] = kind
        r = subprocess.run([sys.executable, "-B", str(ROOT / "env_probe.py"), str(ROOT / top / tree), task, str(out)], capture_output=True, text=True, env=env,
                           timeout=900, stdin=subprocess.DEVNULL, creationflags=0x08000000)
        CACHE[key] = torch.load(out, weights_only=False) if r.returncode == 0 else r.stderr[-1500:]
    if isinstance(CACHE[key], str):
        raise AssertionError(CACHE[key])
    return CACHE[key]


def differences(a, b, path=""):
    import torch
    if isinstance(a, torch.Tensor) and isinstance(b, torch.Tensor):
        same = a.dtype == b.dtype and a.shape == b.shape and torch.equal(torch.nan_to_num(a.double(), nan=1e300), torch.nan_to_num(b.double(), nan=1e300))
        return [] if same else [path]
    if isinstance(a, dict) and isinstance(b, dict):
        return [p for k in sorted(set(a) | set(b)) for p in (differences(a[k], b[k], path + "/" + k) if k in a and k in b else [path + "/" + k])]
    if isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
        return [p for i, (x, y) in enumerate(zip(a, b)) for p in differences(x, y, "%s[%d]" % (path, i))]
    return [] if a == b else [path]


class Scene(unittest.TestCase):
    def test_original_width_is_bit_identical_to_the_old_tree(self):
        for tree in ("fc", "cl"):
            for kind in (None, "", "full"):
                self.assertEqual(differences(probe("trees0", tree, None), probe("trees", tree, kind)), [], (tree, kind))

    def test_only_the_posts_change(self):
        """start, heading, goal, basin, time limit, route length, question number: the original's; the posts: the scene list's."""
        same = ("robot.root_link_pose_w", "target_pos", "d0_per_env", "_journal_bounds", "_route_geodesic_length", "twin.deadline")
        free = ("layout_geometry_hash", "geometry_id", "obstacle_count", "static_slots")
        for tree in ("fc", "cl"):
            out = TMP / ("expected_%s.json" % tree)
            subprocess.run([sys.executable, "-I", "-B", str(ROOT / "scene_gate30.py"), "expected", str(ROOT / "trees" / tree), str(out), "11002:6"], check=True,
                           timeout=1800, stdin=subprocess.DEVNULL, creationflags=0x08000000)
            want = json.loads(out.read_text(encoding="ascii"))["11002"][G.TASK]
            base = probe("trees", tree, "full")
            for kind in GATES:
                got = probe("trees", tree, kind)
                for name in same:
                    self.assertEqual(differences(base["state0"][name], got["state0"][name]), [], (tree, kind, name))
                for a, b, x, y in zip(base["state0"]["scenarios"], got["state0"]["scenarios"], base["state0"]["hashes"], got["state0"]["hashes"]):
                    a, b = json.loads(a), json.loads(b)
                    self.assertEqual([k for k in a if a[k] != b[k] and k not in free], [], (tree, kind))
                    self.assertEqual([k for k in x if x[k] != y[k]], ["layout"], (tree, kind))
                self.assertTrue(differences(base["state0"]["obstacle_centers"], got["state0"]["obstacle_centers"]))
                for e in range(6):
                    ori = got["state0"]["target_pos"][e].double()[:2]
                    k, goal = want[kind][e]["quarter_turns"], want[kind][e]["goal"]
                    on = got["state0"]["obstacle_active"][e]
                    seen = got["state0"]["obstacle_centers"][e][on].double()[:, :2] - ori
                    self.assertEqual(len(seen), len(want[kind][e]["disks"]))
                    for p, d in zip(seen.tolist(), want[kind][e]["disks"]):
                        x, y = p
                        for _ in range(k):
                            x, y = y, -x
                        self.assertLess(abs(x + goal[0] - d[0]) + abs(y + goal[1] - d[1]), 1e-3, (tree, kind, e))
                self.assertGreaterEqual(sum(r != "null" for r in got["records"]), 6)     # and the next questions build too

    def test_both_trees_ask_the_same(self):
        for kind in ["full"] + GATES:
            a, b = (probe("trees", t, kind)["state0"] for t in ("fc", "cl"))
            for name in ("robot.root_link_pose_w", "obstacle_centers", "obstacle_radii", "obstacle_active", "target_pos", "twin.deadline", "scenarios", "hashes"):
                self.assertEqual(differences(a[name], b[name]), [], (kind, name))

    def test_wrong_words_are_refused(self):
        for kind, task in (("gate_200", G.TASK), ("gate_183", "iceberg")):
            with self.assertRaises(AssertionError) as e:
                probe("trees", "cl", kind, task)
            self.assertIn(VAR + "=", str(e.exception))


ONE_REFUSED = """
import dataclasses, sys
sys.path.insert(0, sys.argv[1])
import scene_gate30 as S
real = S.modules
def patched(tree):
    J, V = real(tree)
    geo, rebuilt = J.layouts.geo, V.rebuilt
    admit = geo.admit_final_layout
    def judge(**k):
        a = admit(**k)
        return dataclasses.replace(a, admitted=False, reasons=("made_up_no",), witness=None) if abs(k["tier"].physical_surface_gap_m - float(sys.argv[4])) < 1e-9 else a
    def lay(s, gap):
        if abs(gap - float(sys.argv[5])) < 1e-9:
            raise ValueError("made-up wall")
        return rebuilt(s, gap)
    geo.admit_final_layout, V.rebuilt = judge, lay
    return J, V
S.modules = patched
sys.exit(S.admit(S.Path(sys.argv[2]).resolve(), sys.argv[3], 11002, 2))
"""


class Admission(unittest.TestCase):
    def table(self, no, wall):
        import csv
        out = TMP / ("admission_%s_%s.csv" % (no, wall))
        r = subprocess.run([sys.executable, "-I", "-B", "-c", ONE_REFUSED, str(ROOT), str(ROOT / "trees" / "fc"), str(out), no, wall], capture_output=True, text=True,
                           timeout=1800, stdin=subprocess.DEVNULL, creationflags=0x08000000)
        with open(out, encoding="ascii", newline="") as f:
            return r.returncode, list(csv.DictReader(f))

    def test_all_six_widths_are_looked_at_before_the_stop(self):
        code, rows = self.table("1.83", "0")
        self.assertEqual((code, len(rows)), (3, 12))
        self.assertEqual(R.by_width(rows), ("ADMITTED: 2.93 m (2 of 2), 2.73 m (2 of 2), 2.53 m (2 of 2), 2.33 m (2 of 2), 2.13 m (2 of 2). "
                                            "NOT ADMITTED: 1.83 m (0 of 2; 2 x made_up_no)", False))
        code, rows = self.table("0", "2.53")                              # a wall that cannot be laid is a no as well, and the narrower ones follow
        self.assertEqual((code, len(rows), [r["width_m"] for r in rows if r["admitted"] == "0"]), (3, 12, ["2.53", "2.53"]))
        code, rows = self.table("0", "0")
        self.assertEqual((code, R.by_width(rows)[1]), (0, True))

    def test_the_stop_names_every_width_of_both_seeds(self):
        import csv
        old = {k: getattr(R, k) for k in ("PREP", "LOGS", "program")}
        top, seeds = Path(tempfile.mkdtemp(prefix="admit_", dir=TMP)), []

        def program(args, log, guard, codes=(0,)):
            self.assertEqual((args[1], codes), ("admit", (0, 3)))         # nothing else is started after a no
            seeds.append(args[4])
            with open(args[3], "x", encoding="ascii", newline="") as f:
                w = csv.DictWriter(f, ["env", "width_m", "admitted", "reasons"])
                w.writeheader()
                for e in range(64):
                    for x in G.WIDTHS.values():
                        no = x == 1.83 and e < 5 and args[4] == R.EXAM
                        w.writerow(dict(env=e, width_m="%.2f" % x, admitted=int(not no), reasons="narrow" if no else ""))
            return ""
        try:
            R.PREP, R.LOGS, R.program = top, top, program
            with self.assertRaises(SystemExit) as e:
                R.scenes()
        finally:
            for k, v in old.items():
                setattr(R, k, v)
        self.assertEqual(seeds, [R.EXAM, R.SMOKE])
        self.assertIn("2.13 m (64 of 64). NOT ADMITTED: 1.83 m (59 of 64; 5 x narrow) | seed 21001 ADMITTED: 2.93 m", str(e.exception))


class Beside(unittest.TestCase):
    """Only prepare may start beside another program of ours."""
    def setUp(self):
        self.old = [(R, k, getattr(R, k)) for k in ("ROOT", "HOME", "LOGS", "RESULTS", "STEPS", "stamp", "verify_pack", "quiet", "this_pack_runs")]
        self.old += [(R.L, k, getattr(R.L, k)) for k in ("busy", "lower", "short_of_memory")] + [(sys, "argv", sys.argv)]
        self.out = (sys.stdout, sys.stderr)
        top = Path(tempfile.mkdtemp(prefix="beside_", dir=TMP))
        R.ROOT, R.HOME, R.LOGS, R.RESULTS = top, str(top), top / "logs", top / "results"
        self.ran, self.pack, self.memory, clock = [], None, None, itertools.count()
        R.stamp = lambda: "%015dZ" % next(clock)
        R.STEPS = {k: (lambda say, k=k: self.ran.append(k)) for k in R.STEPS}
        R.verify_pack = lambda: None
        R.quiet, R.L.lower = lambda: self.ran.append("quiet"), lambda: self.ran.append("lower")
        R.this_pack_runs, R.L.short_of_memory = lambda: self.pack, lambda: self.memory
        R.L.busy = lambda: "another program of ours runs"

    def tearDown(self):
        for where, k, v in self.old:
            setattr(where, k, v)
        sys.stdout, sys.stderr = self.out

    def step(self, name):
        self.ran.clear()
        sys.argv = ["run_gate30.py", name]
        rc = R.main()
        sys.stdout, sys.stderr = self.out
        return rc, list(self.ran)

    def test_prepare_starts_and_the_others_do_not(self):
        self.assertEqual(self.step("prepare"), (0, ["quiet", "prepare"]))
        for name in ("test", "check", "smoke", "exam", "judge", "list"):
            self.assertEqual(self.step(name), (2, ["lower"]), name)

    def test_prepare_still_needs_memory_and_its_folder_for_itself(self):
        self.memory = "only 3 MB of memory free"
        self.assertEqual(self.step("prepare"), (2, ["quiet"]))
        self.memory, self.pack = None, "another step of this pack runs"
        self.assertEqual(self.step("prepare"), (2, ["quiet"]))

    def test_the_children_of_prepare_are_quiet_too(self):
        child = "import psutil; p = psutil.Process(); print(p.nice() == psutil.IDLE_PRIORITY_CLASS, sorted(p.cpu_affinity()))"
        code = ("import subprocess, sys; sys.path.insert(0, sys.argv[1]); import run_gate30 as R; R.quiet(); "
                "print(subprocess.run([sys.executable, '-I', '-B', '-c', sys.argv[2]], capture_output=True, text=True, creationflags=0x08000000).stdout)")
        r = subprocess.run([sys.executable, "-I", "-B", "-c", code, str(ROOT), child], capture_output=True, text=True, timeout=300, stdin=subprocess.DEVNULL, creationflags=0x08000000)
        self.assertEqual(r.stdout.strip(), "True [12, 13]", r.stderr[-500:])


def made_up(change=None):
    """30 cells of 64 on-time episodes; change = {(unit, cell): {env: (group, metres beyond the wall line)}}"""
    return [dict(unit=u, cell=c, env=e, group=x[0], furthest_beyond_wall_line_m=str(x[1])) for u in G.UNITS for c in G.WIDTHS for e in range(64)
            for x in [(change or {}).get((u, c), {}).get(e, ("on_time", 13.0))]]


class Table(unittest.TestCase):
    def test_sign_test_and_words(self):
        self.assertAlmostEqual(Q.sign_test(6, 0), 0.03125)
        self.assertAlmostEqual(Q.sign_test(7, 1), 0.0703125)
        self.assertEqual(Q.sign_test(0, 0), 1.0)
        self.assertEqual([Q.reading(*x) for x in ((5, 0), (6, 0), (7, 1), (0, 6), (0, 3), (0, 0))], ["没看出掉", "掉了", "说不准", "反而多了", "没看出变化", "没看出掉"])

    def test_every_class_has_its_column(self):
        want = dict(on_time="on_time", late="late", timeout="not_finished", reached_after_limit="not_finished", collision="hit", out_of_bounds="other_danger",
                    airborne="other_danger", sinking="other_danger", capsize="other_danger", non_finite="other_danger")
        self.assertEqual(Q.GROUP, want)

    def test_stopped_and_hit_are_never_added(self):
        cell = ("MPPI_fc", "gate_213")
        counts, paired = Q.tables(made_up({cell: dict([(e, ("not_finished", -1.1)) for e in range(40)] + [(40, ("not_finished", 2.0))] + [(e, ("hit", 0.1)) for e in range(41, 50)])}))
        r = next(x for x in counts if (x["controller"], x["width_m"]) == ("MPPI", "2.13"))
        self.assertEqual((r["success"], r["not_finished"], r["not_finished_never_past_the_wall"], r["hit"], r["other_danger"]), (14, 41, 40, 9, 0))
        p = next(x for x in paired if (x["controller"], x["width_m"]) == ("MPPI", "2.13"))
        self.assertEqual((p["success_net_lost"], p["success_reading"]), (50, "掉了"))
        text, drawing = Q.markdown(counts, paired), Q.figure(counts)
        self.assertIn("| 2.13 米 | MPPI | 14 | 14 | 0 | 41 | 40 | 9 | 0 | 0 |", text)
        self.assertTrue("失败" not in text.replace("不合成一个失败数", "") and "没做完" in drawing and ">撞<" in drawing)
        xml.dom.minidom.parseString(drawing.encode("utf-8"))

    def test_a_width_counts_only_with_60(self):
        for best, words in ((60, "掉了"), (59, Q.ONLY_NUMBERS)):
            change = {(u, "gate_183"): {e: ("hit", 0.0) for e in range(64 if u != "PID_fc" else 64 - best)} for u in G.UNITS}
            counts, paired = Q.tables(made_up(change))
            self.assertEqual({r["width_passable"] for r in counts if r["width_m"] == "1.83"}, {int(best >= 60)})
            self.assertEqual(next(r for r in paired if (r["controller"], r["width_m"]) == ("PPO 42", "1.83"))["success_reading"], words)
            self.assertEqual({r["width_passable"] for r in counts if r["width_m"] != "1.83"}, {1})
            self.assertEqual("1.83 米：没人到 60" in Q.markdown(counts, paired), best < 60)

    def test_the_judge_loads(self):
        Q.load()


class Runner(unittest.TestCase):
    """The exam step with made-up runs."""
    def setUp(self):
        self.old = {k: getattr(R, k) for k in ("ROOT", "LOGS", "RESULTS", "manifest_sha", "prepared", "gpu_free", "drive", "program", "stamp")}
        top = Path(tempfile.mkdtemp(prefix="walk_", dir=TMP))
        R.ROOT, R.LOGS, R.RESULTS = top, top / "logs", top / "results"
        R.LOGS.mkdir()
        R.RESULTS.mkdir()
        (top / "overlay_hydra134" / "hydra").mkdir(parents=True)        # environment() asks for this folder in ROOT; the made-up runs never read it
        R.manifest_sha, R.prepared, R.gpu_free = lambda: "m" * 64, lambda: {}, lambda: None
        self.runs, self.bad, self.stop, self.said = [], [], None, []
        clock = itertools.count()
        R.stamp = lambda: "%015dZ" % next(clock)                       # the made-up runs take no time: every name its own number
        R.drive, R.program = self.drive, self.program
        for n in ("test.ok.json", "smoke.ok.json"):
            R.new_json(R.LOGS / n, {"manifest": R.manifest_sha()})

    def tearDown(self):
        for k, v in self.old.items():
            setattr(R, k, v)

    def drive(self, out, name, cmd, env, limit, say):
        out.mkdir(parents=True)
        self.runs.append((name, cmd, env))
        if self.stop is not None:
            (out / (name + ".traces")).mkdir()
            for i in range(self.stop):
                (out / (name + ".traces") / ("e%03d_j000.trace.json.gz" % i)).write_bytes(b"")
            raise R.Refuse("made-up stop")
        R.new_json(out / (name + ".json"), {"complete": True, "records": [0] * 64, "header": {"runtime": {"hostname": R.HOST}, "command": []}})

    def program(self, args, log, guard, codes=(0,)):
        R.new_json(args[-1], {"bad": self.bad})
        return ""

    def exam(self):
        return R.exam(lambda *a: self.said.append(a))

    def refused(self, words):
        with self.assertRaises(SystemExit) as e:
            self.exam()
        self.assertIn(words, str(e.exception))

    def sign(self):
        R.new_file(R.ROOT / "SIGNED.txt", R.sign_line() + "\n")

    def test_locked_without_the_line(self):
        self.refused("SIGNED.txt has no line")
        self.assertEqual(self.runs, [])

    def test_thirty_cells_in_order_and_never_twice(self):
        self.sign()
        self.assertEqual(self.exam(), 0)
        self.assertEqual([x[0] for x in self.runs], ["exam_%s_%s" % (u, c) for c in G.WIDTHS for u in G.UNITS])
        for name, cmd, env in self.runs:
            cell = name.split("fc_")[-1] if "_fc_" in name else name.split("M2_")[-1]
            self.assertEqual(env[VAR], "full" if cell == "base" else cell)
            self.assertEqual((cmd[cmd.index("--eval-seed-block") + 1], cmd[cmd.index("--num-envs") + 1], cmd[cmd.index("--episodes") + 1]), ("pilot-28", "64", "64"))
        self.exam()
        self.assertEqual(len(self.runs), 30)

    def test_pause_and_go_on(self):
        self.sign()
        R.new_file(R.ROOT / "PAUSE.txt", "")
        self.refused("PAUSED")
        self.assertEqual(self.runs, [])
        (R.ROOT / "PAUSE.txt").rename(R.ROOT / "PAUSE_over.txt")
        self.assertEqual(self.exam(), 0)

    def test_a_void_cell_stops_everything(self):
        self.sign()
        self.bad = ["env 3 obstacles differ"]
        self.refused("does not count")
        self.bad = []
        self.refused("is void")
        self.assertEqual(len(self.runs), 1)

    def test_a_started_cell_is_never_repeated(self):
        self.sign()
        self.stop = 3
        self.refused("made-up stop")
        self.stop = None
        self.refused("never repeated")

    def test_an_empty_stop_may_be_repeated_once(self):
        self.sign()
        self.stop = 0
        self.refused("made-up stop")
        self.refused("has to name the cause")
        R.new_file(R.ROOT / "RETRY_exam_PID_fc_base.txt", "CAUSE: the machine restarted for an update\n")
        self.refused("made-up stop")
        self.stop = None
        self.refused("already repeated once")


if __name__ == "__main__":
    unittest.main(argv=[sys.argv[0], "-v"])
