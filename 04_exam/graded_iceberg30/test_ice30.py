"""Self-test of the iceberg pack, CPU only, after the step prepare:  test_ice30.py --pack
Scene part: the real environment of both trees on the tree's own stand-in for the simulator (env_probe.py of the 120-cell pack, seed 11002, 6 boats:
a test of the code, no controller runs, no exam question is used), and the exam's own scene list and admission tables from prepare.
Table part: made-up verdicts. Limits part: a sleeping program of our own. Runner part: the exam step on made-up runs in a temporary folder."""
import csv
import itertools
import json
import math
import os
import subprocess
import sys
import tempfile
import time
import unittest
import xml.dom.minidom
import zipfile
from pathlib import Path

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import judge_ice30 as Q  # noqa: E402
import lib_ice30 as G  # noqa: E402
import limits as L  # noqa: E402
import run_ice30 as R  # noqa: E402

VAR = "USVBENCH_HAZARD_START_VARIANT"
MOVED = [c for c in G.GAPS if c != "base"]
TMP = Path(tempfile.mkdtemp(prefix="ice30_"))
CACHE = {}


def probe(top, tree, kind, task=G.TASK):
    import torch
    key = (top, tree, kind, task)
    if key not in CACHE:
        out = TMP / ("%d.pt" % len(CACHE))
        env = R.plain_environment()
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
    def test_the_overlay_adds_two_lines_only(self):
        for tree in ("ib", "cl"):
            with zipfile.ZipFile(ROOT / ("tree_%s.zip" % tree)) as z:
                old = z.read("tasks/hazard_nav/hazard_nav_env.py").decode("utf-8").splitlines()
            new = (ROOT / "overlay" / tree / "hazard_nav_env.py").read_text(encoding="utf-8").splitlines()
            added = [i for i, x in enumerate(new) if "_start_variants.GAPS" in x or "_start_variants.closed_in" in x]
            self.assertEqual(len(added), 2)
            self.assertEqual([x for i, x in enumerate(new) if i not in added], old, tree)

    def test_the_original_is_bit_identical_to_the_old_tree(self):
        for tree in ("ib", "cl"):
            for kind in (None, "", "full"):
                self.assertEqual(differences(probe("trees0", tree, None), probe("trees", tree, kind)), [], (tree, kind))

    def test_only_the_side_bergs_change_for_the_boat(self):
        """start, heading, goal, basin, time limit, route length, the observation's d0: the original's; the bergs: other places, same sizes."""
        same = ("robot.root_link_pose_w", "target_pos", "d0_per_env", "_journal_bounds", "_route_geodesic_length", "twin.deadline", "obstacle_radii", "obstacle_active", "obstacle_count")
        free = ("layout_geometry_hash", "geometry_id")
        for tree in ("ib", "cl"):
            base = probe("trees", tree, "full")
            for kind in MOVED:
                got = probe("trees", tree, kind)
                for name in same:
                    self.assertEqual(differences(base["state0"][name], got["state0"][name]), [], (tree, kind, name))
                for a, b, x, y in zip(base["state0"]["scenarios"], got["state0"]["scenarios"], base["state0"]["hashes"], got["state0"]["hashes"]):
                    a, b = json.loads(a), json.loads(b)
                    self.assertEqual([k for k in a if a[k] != b[k] and k not in free], [], (tree, kind))
                    self.assertEqual([k for k in x if x[k] != y[k]], ["layout"], (tree, kind))
                for e in range(6):
                    p, q = (s["state0"]["obstacle_centers"][e].double()[:3, :2] for s in (base, got))
                    r = got["state0"]["obstacle_radii"][e].double()
                    self.assertLess(float((p[0] - q[0]).abs().max()), 1e-6)
                    for i in (1, 2):
                        self.assertLess(abs(float((q[0] - q[i]).norm() - r[0] - r[i]) - G.GAPS[kind]), 2e-3, (tree, kind, e))     # float32 beside the env's origin
                self.assertGreaterEqual(sum(r != "null" for r in got["records"]), 6)     # and the next questions build too

    def test_both_trees_ask_the_same(self):
        for kind in ["full"] + MOVED:
            a, b = (probe("trees", t, kind)["state0"] for t in ("ib", "cl"))
            for name in ("robot.root_link_pose_w", "obstacle_centers", "obstacle_radii", "obstacle_active", "target_pos", "twin.deadline", "scenarios", "hashes"):
                self.assertEqual(differences(a[name], b[name]), [], (kind, name))

    def test_wrong_words_are_refused(self):
        for kind, task in (("ice_300", G.TASK), ("ice_233", "forced_crossing")):
            with self.assertRaises(AssertionError) as e:
                probe("trees", "cl", kind, task)
            self.assertIn(VAR + "=", str(e.exception))


class ExamList(unittest.TestCase):
    """The exam's own questions, as prepare wrote them, measured again from the numbers in the files (design table of 2026-12-24)."""
    DESIGN = {"ice_800": (8.0, 3.54), "ice_600": (6.0, 2.54), "ice_400": (4.0, 1.54), "ice_293": (2.93, 1.00), "ice_233": (2.33, 0.70)}   # narrowest m, room each side m

    @classmethod
    def setUpClass(cls):
        cls.prep = json.loads(G.PREPARED.read_text(encoding="utf-8"))
        cls.doc = json.loads((ROOT / cls.prep["expected"]).read_text(encoding="ascii"))

    def test_six_different_maps_with_the_gaps_of_the_design(self):
        for seed in (str(R.EXAM), str(R.SMOKE)):
            rows = self.doc[seed][G.TASK]
            self.assertEqual(sorted(rows), sorted(["full"] + MOVED))
            for e in range(64):
                self.assertEqual(len({json.dumps(rows[k][e]["disks"]) for k in rows}), 6, (seed, e))
                base = rows["full"][e]
                for kind, x in ((k, rows[k][e]) for k in rows):
                    d = x["disks"]
                    gaps = [math.hypot(d[0][0] - d[i][0], d[0][1] - d[i][1]) - d[0][2] - d[i][2] for i in (1, 2)]
                    if kind == "full":
                        self.assertTrue(all(8.0 - 1e-5 <= g <= 12.0 + 1e-5 for g in gaps))
                    else:
                        for g in gaps:
                            self.assertAlmostEqual(g, self.DESIGN[kind][0], delta=1e-5)
                        self.assertAlmostEqual((gaps[0] - 0.93) / 2, self.DESIGN[kind][1], delta=0.006)      # the design rounds to 0.01 m
                    self.assertEqual([(a[0], a[2]) for a in d], [(a[0], a[2]) for a in base["disks"]])
                    self.assertEqual({k: v for k, v in x.items() if k != "disks"}, {k: v for k, v in base.items() if k != "disks"})
                    clear = min(math.hypot(a - p[0], b - p[1]) - r for a, b, r in d for p in (x["start"], x["goal"]))
                    self.assertGreaterEqual(clear, 5.0 - 1e-5, (seed, kind, e))                              # start and goal never inside or near a berg

    def test_the_two_seeds_ask_different_questions(self):
        a, b = (self.doc[str(s)][G.TASK]["full"] for s in (R.EXAM, R.SMOKE))
        self.assertFalse({json.dumps(x["disks"]) for x in a} & {json.dumps(x["disks"]) for x in b})

    def test_every_question_has_a_way(self):
        for seed in (R.EXAM, R.SMOKE):
            with open(self.prep["admission"][str(seed)]["file"], encoding="ascii", newline="") as f:
                rows = list(csv.DictReader(f))
            self.assertEqual((len(rows), {r["admitted"] for r in rows}), (384, {"1"}))
            self.assertEqual({r["gap"] for r in rows if r["allowed_by_the_own_8_m_rule"] == "1"}, {"8-12", "8.00"})


class Way(unittest.TestCase):
    BERGS = [(17.0, 0.0, 9.0), (15.0, 20.0, 9.0), (20.0, -20.0, 9.0)]

    def test_every_way(self):
        go = lambda *mid: [(0.0, 0.0), *mid, (34.0, 0.0)]  # noqa: E731
        for points, want in ((go((16, 10.5)), "left_gap"), (go((18, -10.5)), "right_gap"), (go((5, 25), (15, 40), (25, 25)), "left_around"),
                             (go((5, -25), (20, -40), (30, -25)), "right_around"), ([(0.0, 0.0), (5.0, 0.0)], "not_past"),
                             ([(0.0, 0.0), (10.0, 12.0), (24.0, 10.0), (10.0, 12.0)], "not_past"),
                             ([(0.0, 0.0), (10.0, 12.0), (24.0, 10.0), (10.0, 12.0), (16.0, -10.5), (30.0, -8.0)], "right_gap")):
            self.assertEqual(G.way(points, self.BERGS), want, points)


class Together(unittest.TestCase):
    def scene(self):
        return {str(e): {"layout": "h%d" % e, "place": [0.0, 0.0, 34.0, 0.0, 17.0, 0.0, 9.0], "yaw": 3.1, "times": [28.4, 21.3, 28.4]} for e in range(64)}

    def test_another_scene_is_seen(self):
        a = self.scene()
        self.assertEqual(G.same_question(a, self.scene()), [])
        for key, value, words in (("layout", "x", "fingerprint"), ("place", [0.0, 0.0, 34.0, 0.0, 17.0, 0.006, 9.0], "bergs"), ("times", [28.4, 21.4, 28.4], "time lines"), ("yaw", 3.0, "start")):
            b = self.scene()
            b["7"][key] = value
            self.assertEqual(len(G.same_question(a, b)), 1)
            self.assertIn(words, G.same_question(a, b)[0])
        b = self.scene()
        del b["3"]
        self.assertTrue(G.same_question(a, b) and G.same_question({}, a))


ONE_REFUSED = """
import dataclasses, sys
sys.path.insert(0, sys.argv[1])
import scene_ice30 as S
real = S.modules
def patched(tree):
    J, V = real(tree)
    geo = J.layouts.geo
    admit = geo.admit_final_layout
    build, inside = J.build_scenario, []
    def scenario(*a, **k):
        inside.append(1)
        try:
            return build(*a, **k)
        finally:
            inside.pop()
    def judge(**k):
        a = admit(**k)
        no = not inside and abs(k["min_pair_surface_gap_m"] - float(sys.argv[4])) < 1e-9
        return dataclasses.replace(a, admitted=False, reasons=("made_up_no",), witness=None) if no else a
    J.build_scenario, geo.admit_final_layout = scenario, judge
    return J, V
S.modules = patched
sys.exit(S.admit(S.Path(sys.argv[2]).resolve(), sys.argv[3], 11002, 2))
"""


class Admission(unittest.TestCase):
    def table(self, no):
        out = TMP / ("admission_%s.csv" % no)
        r = subprocess.run([sys.executable, "-I", "-B", "-c", ONE_REFUSED, str(ROOT), str(ROOT / "trees" / "ib"), str(out), no], capture_output=True, text=True,
                           timeout=1800, stdin=subprocess.DEVNULL, creationflags=0x08000000)
        self.assertTrue(out.is_file(), r.stderr[-800:])
        with open(out, encoding="ascii", newline="") as f:
            return r.returncode, list(csv.DictReader(f))

    def test_all_six_gaps_are_looked_at_before_the_stop(self):
        code, rows = self.table("4.0")
        self.assertEqual((code, len(rows)), (3, 12))
        self.assertEqual(R.by_gap(rows), ("ADMITTED: 8-12 m (2 of 2), 8.00 m (2 of 2), 6.00 m (2 of 2), 2.93 m (2 of 2), 2.33 m (2 of 2). "
                                          "NOT ADMITTED: 4.00 m (0 of 2; 2 x made_up_no)", False))
        code, rows = self.table("0")
        self.assertEqual((code, R.by_gap(rows)[1]), (0, True))

    def test_the_stop_names_every_gap_of_both_seeds(self):
        old = {k: getattr(R, k) for k in ("PREP", "LOGS", "program")}
        top, seeds = Path(tempfile.mkdtemp(prefix="admit_", dir=TMP)), []

        def program(args, log, guard, codes=(0,)):
            self.assertEqual((args[1], codes), ("admit", (0, 3)))         # nothing else is started after a no
            seeds.append(args[4])
            with open(args[3], "x", encoding="ascii", newline="") as f:
                w = csv.DictWriter(f, ["env", "gap", "admitted", "reasons"])
                w.writeheader()
                for e in range(64):
                    for x in G.LABELS.values():
                        no = x == "2.33" and e < 5 and args[4] == R.EXAM
                        w.writerow(dict(env=e, gap=x, admitted=int(not no), reasons="narrow" if no else ""))
            return ""
        try:
            R.PREP, R.LOGS, R.program = top, top, program
            with self.assertRaises(SystemExit) as e:
                R.scenes()
        finally:
            for k, v in old.items():
                setattr(R, k, v)
        self.assertEqual(seeds, [R.EXAM, R.SMOKE])
        self.assertIn("2.93 m (64 of 64). NOT ADMITTED: 2.33 m (59 of 64; 5 x narrow) | seed 21001 ADMITTED: 8-12 m", str(e.exception))


class Limits(unittest.TestCase):
    """The free commit memory of the machine is made up; the program that is ended is a sleeping python of this test."""
    def setUp(self):
        self.old = {k: getattr(L, k) for k in ("free_memory", "largest", "COMMIT_SAMPLE_S", "gpu_mb")}
        self.said = []
        L.MEMORY.clear()
        L.SHORT.clear()
        L.COMMIT_SAMPLE_S = 0.2

    def tearDown(self):
        for k, v in self.old.items():
            setattr(L, k, v)
        L.MEMORY.clear()
        L.SHORT.clear()

    def test_the_numbers_of_the_order(self):
        self.assertEqual((self.old["COMMIT_SAMPLE_S"], L.STOP_FREE_COMMIT_MB, L.FREE_COMMIT_MB), (2, 6 * 1024, 19 * 1024))

    def test_short_memory_ends_only_our_program_and_names_six(self):
        beside = subprocess.Popen([sys.executable, "-I", "-c", "import time; time.sleep(60)"], creationflags=0x08000000)
        try:
            for start in (L.run_quiet, L.watch):
                left = iter([(9000, 30000), (9000, 6144)])
                L.free_memory = lambda left=left: next(left, (9000, 6143))
                L.gpu_mb = lambda pids: 1.0
                t0, log = time.time(), TMP / ("sleep_%s.log" % start.__name__)
                got = start("sleeper", [sys.executable, "-I", "-c", "import time; time.sleep(60)"], log, R.plain_environment(), TMP, 100, lambda *a: self.said.append(" ".join(map(str, a))))
                self.assertIsNone(got[0] if isinstance(got, tuple) else got)
                self.assertLess(time.time() - t0, 30)
                self.assertIsNone(beside.poll())                           # the program beside it goes on
                top = [x for x in self.said if x.startswith("LARGEST PROGRAMS")][-1]
                self.assertEqual(top.count(" pid "), 6)
            self.assertEqual((len(L.MEMORY), len(L.SHORT)), (2, 2))
        finally:
            beside.kill()
            beside.wait()

    def test_no_start_below_19_gb(self):
        L.free_memory = lambda: (60000, 19455)
        self.assertIn("19455 MB of commit free", L.short_of_memory())
        L.free_memory = lambda: (60000, 19456)
        self.assertNotIn("commit", L.short_of_memory() or "")


class Beside(unittest.TestCase):
    """Only the steps named in MACHINE.json may start beside another program of ours."""
    def setUp(self):
        self.old = [(R, k, getattr(R, k)) for k in ("ROOT", "HOME", "LOGS", "RESULTS", "STEPS", "stamp", "verify_pack", "this_pack_runs")]
        self.old += [(L, k, getattr(L, k)) for k in ("busy", "lower", "quiet", "short_of_memory")] + [(sys, "argv", sys.argv), (R.SAY, 0, R.SAY[0])]
        self.out = (sys.stdout, sys.stderr)
        top = Path(tempfile.mkdtemp(prefix="beside_", dir=TMP))
        R.ROOT, R.HOME, R.LOGS, R.RESULTS = top, str(top), top / "logs", top / "results"
        self.ran, self.pack, self.memory, clock = [], None, None, itertools.count()
        R.stamp = lambda: "%015dZ" % next(clock)
        R.STEPS = {k: (lambda say, k=k: self.ran.append(k)) for k in R.STEPS}
        R.verify_pack = lambda: None
        L.quiet, L.lower = lambda: self.ran.append("quiet"), lambda: self.ran.append("lower")
        R.this_pack_runs, L.short_of_memory = lambda: self.pack, lambda: self.memory
        L.busy = lambda: "another program of ours runs"

    def tearDown(self):
        for where, k, v in self.old:
            if isinstance(where, list):
                where[k] = v
            else:
                setattr(where, k, v)
        sys.stdout, sys.stderr = self.out

    def step(self, name):
        self.ran.clear()
        sys.argv = ["run_ice30.py", name]
        rc = R.main()
        sys.stdout, sys.stderr = self.out
        return rc, list(self.ran)

    def test_who_may_start_beside_others(self):
        beside = L.M["steps_beside_others"]
        self.assertFalse(set(beside) & {"check", "smoke", "exam"})
        for name in R.STEPS:
            self.assertEqual(self.step(name), (0, ["quiet", name]) if name in beside else (2, ["lower"]), name)

    def test_memory_and_the_own_folder_still_count(self):
        self.memory = "only 3 MB of memory free"
        self.assertEqual(self.step("prepare"), (2, ["quiet"]))
        self.memory, self.pack = None, "another step of this pack runs"
        self.assertEqual(self.step("prepare"), (2, ["quiet"]))

    def test_the_children_of_a_quiet_step_are_quiet_too(self):
        child = "import psutil; p = psutil.Process(); print(p.nice() == psutil.IDLE_PRIORITY_CLASS, sorted(p.cpu_affinity()))"
        code = ("import subprocess, sys; sys.path.insert(0, sys.argv[1]); import limits as L; L.quiet(); "
                "print(subprocess.run([sys.executable, '-I', '-B', '-c', sys.argv[2]], capture_output=True, text=True, creationflags=0x08000000).stdout)")
        r = subprocess.run([sys.executable, "-I", "-B", "-c", code, str(ROOT), child], capture_output=True, text=True, timeout=300, stdin=subprocess.DEVNULL, creationflags=0x08000000)
        self.assertEqual(r.stdout.strip(), "True %s" % L.QUIET_THREADS, r.stderr[-500:])


def made_up(change=None):
    """30 cells of 64 on-time episodes through the left gap; change = {(unit, cell): {env: dict of other values}}"""
    return [dict(dict(unit=u, cell=c, env=e, group="on_time", way="left_gap", lay_still=0, finish_s=20.0, standard_s=21.3, limit_s=28.4), **(change or {}).get((u, c), {}).get(e, {}))
            for u in G.UNITS for c in G.GAPS for e in range(64)]


class Table(unittest.TestCase):
    def test_sign_test_and_words(self):
        self.assertAlmostEqual(Q.sign_test(6, 0), 0.03125)
        self.assertAlmostEqual(Q.sign_test(7, 1), 0.0703125)
        self.assertEqual(Q.sign_test(0, 0), 1.0)
        self.assertEqual([Q.reading(*x) for x in ((5, 0), (6, 0), (7, 1), (0, 6), (0, 3), (0, 0))], ["没看出掉", "掉了", "说不准", "反而多了", "没看出变化", "没看出掉"])

    def test_every_class_has_its_column(self):
        want = dict(on_time="on_time", late="late", timeout="stopped", reached_after_limit="after_limit", collision="hit", out_of_bounds="other_danger",
                    airborne="other_danger", sinking="other_danger", capsize="other_danger", non_finite="other_danger")
        self.assertEqual(Q.GROUP, want)

    def test_on_time_late_stopped_and_hit_stay_apart(self):
        cell = ("IB42M2", "ice_233")
        change = {e: dict(group="late", finish_s=22.8) for e in range(30)}
        change.update({e: dict(group="stopped", way="not_past", lay_still=int(e < 36), finish_s=None) for e in range(30, 40)})
        change.update({40: dict(group="after_limit", way="right_around", finish_s=29.0), 41: dict(group="hit", finish_s=None), 42: dict(group="late", way="right_around", finish_s=27.0)})
        counts, paired = Q.tables(made_up({cell: change}))
        r = next(x for x in counts if (x["controller"], x["gap_m"]) == ("PPO 42", "2.33"))
        self.assertEqual([r[k] for k in ("success",) + Q.COLUMNS + ("stopped_lay_still", "success_through_a_gap", "right_around", "not_past")], [52, 21, 31, 10, 1, 1, 0, 0, 6, 51, 2, 10])
        self.assertEqual((r["median_finish_s"], r["median_room_to_on_time_line_s"]), ("22.80", "-1.50"))
        p = next(x for x in paired if (x["controller"], x["gap_m"]) == ("PPO 42", "2.33"))
        self.assertEqual((p["success_net_lost"], p["on_time_net_lost"], p["on_time_reading"]), (12, 43, "掉了"))
        text, drawing = Q.markdown(counts, paired), Q.figure(counts)
        self.assertIn("| 2.33 米 | PPO 42 | 52 | 21 | 31 | 10 | 6 | 1 | 1 | 0 | 0 |", text)
        self.assertNotIn("失败", text.replace("不合成一个失败数", ""))
        for word in ("准时", "晚到", "安全停下", "超时才到", "撞"):
            self.assertIn(">%s<" % word, drawing)
        xml.dom.minidom.parseString(drawing.encode("utf-8"))

    def test_mostly_around_is_named(self):
        for around, named in ((32, False), (33, True)):                    # of 64 successes; exactly half is not more than half
            counts, paired = Q.tables(made_up({("PID_ice", "ice_400"): {e: dict(way="left_around") for e in range(around)}}))
            text = Q.markdown(counts, paired)
            self.assertEqual("- 4.00 米，PID：成功 64 局，绕过去 %d 局" % around in text, named)
            self.assertEqual("- 没有这样的格" in text, not named)

    def test_a_gap_counts_only_with_60(self):
        for best, words in ((60, "掉了"), (59, Q.ONLY_NUMBERS)):
            change = {(u, "ice_233"): {e: dict(group="hit", finish_s=None) for e in range(64 if u != "PID_ice" else 64 - best)} for u in G.UNITS}
            counts, paired = Q.tables(made_up(change))
            self.assertEqual({r["gap_compared"] for r in counts if r["gap_m"] == "2.33"}, {int(best >= 60)})
            self.assertEqual(next(r for r in paired if (r["controller"], r["gap_m"]) == ("PPO 42", "2.33"))["success_reading"], words)
            self.assertEqual({r["gap_compared"] for r in counts if r["gap_m"] != "2.33"}, {1})
            self.assertEqual("2.33 米：没人到 60" in Q.markdown(counts, paired), best < 60)

    def test_a_missing_or_double_boat_is_refused(self):
        rows = made_up()
        for bad in (rows[1:], rows + rows[:1]):
            with self.assertRaises(SystemExit):
                Q.tables(bad)

    def test_lay_still(self):
        self.assertEqual(Q.lay_still([(0.0, 0.0, 0.0)] * 301), 1)
        self.assertEqual(Q.lay_still([(i * 0.01, 0.0, 0.0) for i in range(301)]), 0)
        self.assertEqual(Q.lay_still([(0.0, 0.0, 0.0)] * 300), 0)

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
        self.python_path, L.python_path = L.python_path, lambda root: "made-up"
        R.manifest_sha, R.prepared, R.gpu_free = lambda: "m" * 64, lambda: {}, lambda: None
        self.runs, self.bad, self.stop, self.memory, self.said, self.odd, self.guards = [], [], None, False, [], None, []
        clock = itertools.count()
        R.stamp = lambda: "%015dZ" % next(clock)                       # the made-up runs take no time: every name its own number
        R.drive, R.program = self.drive, self.program
        R.new_json(R.LOGS / "test.ok.json", {"manifest": R.manifest_sha()})
        R.new_json(R.LOGS / "smoke.ok.json", {"manifest": R.manifest_sha(), "seconds": dict({u: 100 for u in G.UNITS}, MPPI_ice=900)})

    def tearDown(self):
        L.python_path = self.python_path
        L.MEMORY.clear()
        L.SHORT.clear()
        for k, v in self.old.items():
            setattr(R, k, v)

    def drive(self, out, name, cmd, env, limit, say):
        out.mkdir(parents=True)
        self.runs.append((name, cmd, env))
        self.guards.append(limit)
        if self.stop is not None:
            (out / (name + ".traces")).mkdir()
            for i in range(self.stop):
                (out / (name + ".traces") / ("e%03d_j000.trace.json.gz" % i)).write_bytes(b"")
            if self.memory:
                L.MEMORY.append("made-up: only 3 MB left")
                L.SHORT.append("made-up: only 3 MB left")
            raise R.Refuse("made-up stop")
        R.new_json(out / (name + ".json"), {"complete": True, "records": [0] * 64, "header": {"runtime": {"hostname": R.HOST}, "command": []}})

    def program(self, args, log, guard, codes=(0,)):
        scene = Together().scene()
        if self.odd and self.odd in str(args[5]):
            scene["5"]["layout"] = "another"
        R.new_json(args[-1], {"bad": self.bad, "question": scene})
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
        self.assertEqual([x[0] for x in self.runs], ["exam_%s_%s" % (u, c) for c in G.GAPS for u in G.UNITS])
        for (name, cmd, env), (cell, unit) in zip(self.runs, itertools.product(G.GAPS, G.UNITS)):
            self.assertEqual(env[VAR], "full" if cell == "base" else cell)
            self.assertEqual((cmd[cmd.index("--eval-seed-block") + 1], cmd[cmd.index("--num-envs") + 1], cmd[cmd.index("--episodes") + 1]), ("pilot-26", "64", "64"))
        self.assertEqual(self.guards[:5], [4300, 4500, 1400, 1400, 1400])       # 5 x the smoke's seconds when that is more
        self.exam()
        self.assertEqual(len(self.runs), 30)
        last = R.settled("exam_IB44M2_ice_233")[0]
        self.assertEqual(R.rj(last / "CHECKED.json")["same_64_scenes_as"], ["IB42M2", "IB43M2", "MPPI_ice", "PID_ice"])

    def test_another_scene_than_the_other_controllers_is_void(self):
        self.sign()
        self.odd = "exam_MPPI_ice_base"
        self.refused("does not count")
        self.assertEqual(len(self.runs), 2)
        self.assertIn("not the scenes of PID_ice: boat 5 layout fingerprint", R.rj(next(R.RESULTS.glob("*/VOID.json")))["refused"][0])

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

    def test_one_finished_episode_and_it_is_never_repeated(self):
        for memory in (False, True):
            self.tearDown()
            self.setUp()
            self.sign()
            self.stop, self.memory = 1, memory
            self.refused("made-up stop")
            self.stop, self.memory = None, False
            R.new_file(R.ROOT / "RETRY_exam_PID_ice_base.txt", "CAUSE: the machine restarted for an update\nRELEASED TRY 2 %s\n" % R.manifest_sha())
            self.refused("never repeated")
            self.assertEqual(len(self.runs), 1)

    def test_an_empty_stop_may_be_repeated_once(self):
        self.sign()
        self.stop = 0
        self.refused("made-up stop")
        self.refused("has to name the cause")
        R.new_file(R.ROOT / "RETRY_exam_PID_ice_base.txt", "CAUSE: the machine restarted for an update\n")
        self.refused("made-up stop")
        self.stop = None
        self.refused("already repeated once")
        self.assertEqual(len(self.runs), 2)

    def test_every_memory_stop_needs_its_own_new_line(self):
        self.sign()
        self.stop, self.memory, note = 0, True, R.ROOT / "RETRY_exam_PID_ice_base.txt"
        self.refused("made-up stop")
        R.new_file(note, "CAUSE: the machine ran short of memory\n")
        self.refused("lacks the controller's new line")
        for number in (2, 3):
            self.assertEqual(len(self.runs), number - 1)
            with open(note, "a", encoding="utf-8") as f:
                f.write("RELEASED TRY %d %s\n" % (number, R.manifest_sha()))
            self.refused("made-up stop")
            self.refused("RELEASED TRY %d" % (number + 1))                # the line used before is not good again
        self.stop, self.memory = None, False
        with open(note, "a", encoding="utf-8") as f:
            f.write("RELEASED TRY 4 %s\n" % R.manifest_sha())
        self.assertEqual(self.exam(), 0)

    def test_a_stop_without_a_word_counts_as_memory(self):
        self.sign()
        self.stop = 0
        self.refused("made-up stop")
        next(R.RESULTS.glob("*/STOPPED.json")).rename(R.ROOT / "gone.json")
        self.refused("without a word")


if __name__ == "__main__":
    unittest.main(argv=[sys.argv[0], "-v"])
