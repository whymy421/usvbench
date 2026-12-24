"""Task card T20261201-25 (decision D20261201-08): is the line-avoid off-line distance e continuous where two detour
legs meet? Pure-function test of tasks/path_hazard/a11_path_hazard.detour_offline (the rw_offline e of A11 v11:
e = min(referee cross-track error to the current segment, distance to either detour side of that segment), 0 inside
either trapezoid), with the referee's own segment switch rule, called from the referee module (path_hazard_journal.segment_hits_disk:
the current segment advances when the boat centre's SWEPT step between two samples comes within the gate radius R of
the segment's end; GPT review 2026-12-02: the end points alone miss a step that crosses the circle); the cross-track
error is the CLAMPED segment distance, path_hazard_journal._cross_track_args.

Geometry: route A (0, 0) -> W (20, 0) -> B (W + 20 u(theta)), theta in {0, 30, 90, 150} degrees; one pillar on each
segment next to W (distance d along the segment, 0.3 m off the line, radius 1, clearance 0.8), d in {2, 3, 4.5}:
d = 2 and 3 make the two trapezoids meet exactly at W (segment 0's exit s4 = its end, segment 1's entry s1 = 0), d = 4.5
leaves a 0.6 m gap. Paths: every left / right combination of the two detour legs, the straight route and two
parallel offsets (+-1 m), walked in 10 mm steps.

Findings pinned here (reported, not changed; task card: '不连续就只报不改'):
  1. Within one current segment e is continuous: |de| <= ds (1-Lipschitz) on every path; inside a trapezoid e = 0
     and on its edge both distances are 0, so the corridor rule adds no jump.
  2. At the referee's segment switch e can JUMP, by up to R + the step (the swept step comes within R of W, so its end
     point is within R + step of W; both the old and the new e are <= that). It happens even without any pillar: on
     the straight route the switch fires R before W, where the clamped distance to the NEW segment is R (the point
     lies before its start). Measured on these paths (10 mm steps): up to 1.000 m; a 10 mm step crossing the circle
     with both end points outside, on the meeting layout (d = 2), gives e 0 -> 1.0000025 m, a jump beyond R
     (test_swept_switch_both_ends_outside). This is the switch rule, not
     the adjacent-detour geometry (expectedFailure below; test_switches_observed makes sure the switch is really
     sampled, so the expected failure cannot come from an empty list). After the LAST gate the reward keeps the last
     segment, so the jump happens at the inner gates only.
     Precision: 'continuous' means |de| <= |dx| x (1 + 1e-9) at 10 mm steps; the corridor test widens its edge by a
     float margin, so at ~1e-13 m scale e can step by ~1e-11 m (below anything the reward can see).
  3. Candidates (not applied): A = min(current, previous segment) after the switch (the progress's own rule, owner
     answer 2) does NOT fix it: e then DROPS at the switch, up to ~R (measured 1.000 m, 0.990 m beyond the step); B = min over every segment
     (the distance to the whole route and its corridors) has no switch dependence and is continuous on every path.
Tolerance: |de| <= |dx| x (1 + 1e-9), |dx| = the distance between consecutive samples (e is a distance: it cannot
change faster than the point moves).

Run: python -B tasks/path_hazard/tests_journal/test_offline_e_continuity_t25.py   (CPU)
"""
from __future__ import annotations

import importlib
import math
import os
from pathlib import Path
import sys
import unittest

sys.dont_write_bytecode = True
os.environ.setdefault("OMP_NUM_THREADS", "1")
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[2] / "scripts"))
import numpy as np  # noqa: E402
import torch  # noqa: E402

torch.set_num_threads(1)
import ph_fixtures as F  # noqa: E402

F.install_stubs()
PH = importlib.import_module("tasks.path_hazard.a11_path_hazard")
PJ = importlib.import_module("tasks.path_hazard.path_hazard_journal")
TM = importlib.import_module("tasks._shared.ppo_vnext_a11_terms")

R = 1.0                     # gate radius (m)
RADIUS, CLEARANCE, LATERAL = 1.0, 0.8, 0.3
STEP = 0.01
TOL = 1e-9
THETAS = (0, 30, 90, 150)
DISTANCES = (2.0, 3.0, 4.5)


def gate_swept(p0, p1, w):
    """The referee's swept gate test (path_hazard_journal.segment_hits_disk, the production function)."""
    f = lambda v: torch.tensor([float(v)], dtype=torch.float64)              # noqa: E731
    return bool(PJ.segment_hits_disk(f(p0[0]), f(p0[1]), f(p1[0]), f(p1[1]), f(w[0]), f(w[1]), R)[0])


def seg_dist(p, a, b):
    """The referee's clamped segment distance (path_hazard_journal._cross_track_args)."""
    e = b - a
    t = min(1.0, max(0.0, float(np.dot(p - a, e) / np.dot(e, e))))
    return float(np.linalg.norm(p - (a + t * e)))


def geometry(theta_deg, d):
    th = math.radians(theta_deg)
    a, w = np.array([0.0, 0.0]), np.array([20.0, 0.0])
    u1 = np.array([math.cos(th), math.sin(th)])
    n1 = np.array([-u1[1], u1[0]])
    b = w + 20.0 * u1
    route = np.array([a, w, b])
    c0 = w - np.array([d, 0.0]) + np.array([0.0, LATERAL])
    c1 = w + d * u1 + LATERAL * n1
    tab = {k: torch.as_tensor(v, dtype=torch.float64).unsqueeze(0) for k, v in PH.detour_tables(
        route, {0: (c0[0], c0[1], RADIUS), 1: (c1[0], c1[1], RADIUS)}, CLEARANCE).items()}
    det0 = TM.trapezoid_detour(a, w, c0, RADIUS, CLEARANCE)
    det1 = TM.trapezoid_detour(w, b, c1, RADIUS, CLEARANCE)
    return route, tab, det0, det1


def paths(route, det0, det1):
    a, w, b = (tuple(route[0]), tuple(route[1]), tuple(route[2]))
    out = {}
    for s0, n0 in ((1, "L"), (-1, "R")):
        for s1, n1 in ((1, "L"), (-1, "R")):
            out["%s-%s legs" % (n0, n1)] = [a] + det0[s0]["poly"] + det1[s1]["poly"] + [b]
    out["route line"] = [a, w, b]
    for o in (1.0, -1.0):
        out["offset %+g" % o] = [(0.0, o), (w[0], o), b]
    return out


def walk(points):
    pts = [np.asarray(p, dtype=np.float64) for p in points]
    for p0, p1 in zip(pts[:-1], pts[1:]):
        length = float(np.linalg.norm(p1 - p0))
        if length <= 0.0:                               # repeated polyline vertex: no step
            continue
        n = max(1, int(math.ceil(length / STEP)))
        for k in range(n):
            yield p0 + (k / n) * (p1 - p0), length / n


def e_on(x, tab, route, seg):
    a, b = route[seg - 1], route[seg]
    e, inside = PH.detour_offline(torch.as_tensor(np.asarray([x]), dtype=torch.float64), tab, torch.tensor([seg]),
                                  torch.tensor([seg_dist(x, a, b)], dtype=torch.float64))
    value = 0.0 if bool(inside) else float(e)
    if not math.isfinite(value):                       # GPT review round 3: every e (candidates A / B too) is finite
        raise AssertionError("non-finite e %r at %s on segment %d" % (value, x, seg))
    return value


def sweep(theta, d, rule="current"):
    """{path: (max |de| / |dx| off the switch, the switch step's |de|, the switch step's |dx|)} (|dx| None = no switch
    on that path); |dx| = the distance
    between consecutive samples. rule 'current' = A11 v11; 'current_or_previous' = min with the previous segment
    after the switch; 'all_segments' = min over every segment (the distance to the whole route and its corridors)."""
    route, tab, det0, det1 = geometry(theta, d)
    out = {}
    for name, pts in paths(route, det0, det1).items():
        seg, prev, prev_x, worst, jump, jump_dx = 1, None, None, 0.0, 0.0, None
        for x, _ in walk(pts):
            switched = False
            if seg == 1 and prev_x is not None and gate_swept(prev_x, x, route[1]):
                seg, switched = 2, True
            e = e_on(x, tab, route, seg)
            if not math.isfinite(e):                    # GPT review round 2: a non-finite e fails, never skipped
                raise AssertionError("non-finite e %r at %s (theta %s, d %s, %s)" % (e, x, theta, d, name))
            if rule == "current_or_previous" and seg == 2:
                e = min(e, e_on(x, tab, route, 1))
            elif rule == "all_segments":
                e = min(e_on(x, tab, route, 1), e_on(x, tab, route, 2))
            if prev is not None:
                de = abs(e - prev)
                dx = float(np.linalg.norm(x - prev_x))
                if switched:
                    jump, jump_dx = de, dx
                elif dx > 0.0:
                    worst = max(worst, de / dx)
            prev, prev_x = e, x
        out[name] = (worst, jump, jump_dx)
    return out


class OfflineContinuity(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.current = {(t, d): sweep(t, d) for t in THETAS for d in DISTANCES}

    def test_legs_meet_at_w(self):
        for t in THETAS:
            for d in (2.0, 3.0):
                route, tab, det0, det1 = geometry(t, d)
                self.assertAlmostEqual(det0["s4"], 20.0, places=9)        # segment 0's detour exits at W
                self.assertAlmostEqual(det1["s1"], 0.0, places=9)         # segment 1's detour enters at W

    def test_continuous_within_a_segment(self):
        worst = max(v[0] for res in self.current.values() for v in res.values())
        self.assertLessEqual(worst, 1.0 + TOL)
        print("\n  within the current segment: max |de| / ds = %.6f over %d paths (tolerance 1 + 1e-9)"
              % (worst, sum(len(r) for r in self.current.values())))

    def test_switches_observed(self):
        """Every path on a layout whose legs meet at W (d = 2, 3) passes the switch: the expected failure below then
        really measures switch jumps (not an empty list)."""
        switched = 0
        for (t, d), res in self.current.items():
            for name, (_, _, dx) in res.items():
                if d in (2.0, 3.0):
                    self.assertIsNotNone(dx, (t, d, name))
                switched += dx is not None
        self.assertGreaterEqual(switched, 56)
        print("\n  paths that pass the referee's switch: %d of %d" % (
            switched, sum(len(r) for r in self.current.values())))

    def test_swept_switch_both_ends_outside(self):
        """A 10 mm step that crosses the gate circle with BOTH end points outside it: the referee switches on it (the
        swept test), and on the meeting layout (d = 2: the legs meet at W, e = 0 before the step) e jumps by MORE
        than R (the end point is just outside R, before the new segment's start), within R + the step."""
        route, tab, _, _ = geometry(0, 2.0)
        p0, p1 = np.array([19.00001, -0.005]), np.array([19.00001, 0.005])
        self.assertGreater(float(np.linalg.norm(p0 - route[1])), R)
        self.assertGreater(float(np.linalg.norm(p1 - route[1])), R)
        self.assertTrue(gate_swept(p0, p1, route[1]))
        e0, e1 = e_on(p0, tab, route, 1), e_on(p1, tab, route, 2)
        self.assertGreater(e1 - e0, R)
        self.assertLessEqual(abs(e1 - e0), R + float(np.linalg.norm(p1 - p0)) + TOL)
        print("\n  swept switch with both ends outside the circle: e %.7f -> %.7f m" % (e0, e1))

    def test_switch_jump_bounded_by_the_gate_radius(self):
        """|de| at the switch <= R + the step (the swept step reaches within R of W)."""
        rows = []
        for (t, d), res in sorted(self.current.items()):
            for name, (_, jump, ds) in res.items():
                self.assertLessEqual(jump, R + (ds or 0.0) + TOL, (t, d, name))
                rows.append((t, d, name, round(jump, 4)))
        top = sorted(rows, key=lambda r: -r[3])[:8]
        print("\n  largest e jumps at the referee's segment switch (theta, d, path, |de| m; R = %.1f m):" % R)
        for r in top:
            print("   ", r)

    @unittest.expectedFailure
    def test_continuous_across_the_switch(self):
        """FINDING (reported, not fixed): e jumps at the referee's segment switch (up to R + the step)."""
        jumps = [v[1] - v[2] * (1.0 + TOL) for res in self.current.values() for v in res.values()
                 if v[2] is not None]
        print("\n  largest jump beyond the step at the switch (current rule): %.4f m" % max(jumps))
        self.assertLessEqual(max(jumps), 0.0)

    def test_candidate_current_or_previous_does_not_fix_it(self):
        """Candidate A (not applied): e = min(current, previous segment) after the switch (the progress's own rule)
        does NOT remove the jump: e now drops at the switch (the previous segment only joins AFTER it), up to ~R.
        Recorded only (bounded by R)."""
        worst = 0.0
        for t in THETAS:
            for d in DISTANCES:
                for name, (w, jump, dx) in sweep(t, d, rule="current_or_previous").items():
                    self.assertLessEqual(w, 1.0 + TOL, (t, d, name))
                    if dx is not None:
                        worst = max(worst, jump - dx)
        self.assertLessEqual(worst, R + STEP + TOL)
        print("\n  candidate A min(current, previous): largest jump beyond the step at the switch %.4f m (no fix)"
              % worst)

    def test_candidate_all_segments_is_continuous(self):
        """Candidate B (not applied): e = min over every segment (the distance to the whole route and its corridors)
        does not depend on the switch at all: continuous on every path (|de| <= |dx|)."""
        for t in THETAS:
            for d in DISTANCES:
                for name, (w, jump, dx) in sweep(t, d, rule="all_segments").items():
                    self.assertLessEqual(w, 1.0 + TOL, (t, d, name))
                    if dx is not None:
                        self.assertLessEqual(jump, dx * (1.0 + TOL) + 1e-12, (t, d, name, jump))
        print("\n  candidate B min over every segment: continuous on every path")


if __name__ == "__main__":
    unittest.main(verbosity=2)
