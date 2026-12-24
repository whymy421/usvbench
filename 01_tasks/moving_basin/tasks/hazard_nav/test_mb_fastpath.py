"""MB fast path (12-12): the three speed-ups of the moving basin v2 start are bit-identical to the serial path.

(a) moving_basin_v2.cand_moving_v2 snapshot memo  vs  SNAPSHOT_MEMO = False (the unmemoised loop): build_layout of
    the same keys gives equal layouts (every field, value bits, dtype, shape, write flag, type);
(b) journal_hazard_nav.build_scenario memo: a second call returns the first object; the memoised scenario equals a
    fresh uncached build;
(c) layout worker processes (prebuild_scenarios, USVB_MB_LAYOUT_WORKERS=3): every prebuilt scenario equals the
    serial build; a failed worker job falls back to the serial build;
(e) the training D7 pool over the stubbed env (dry-run setup, 4 envs, 10-step episodes): the admission log (by_dose
    served / admitted / not_admitted) and every served assignment are the same with the pool on and off.

Run: python -B tasks/hazard_nav/test_mb_fastpath.py   (CPU; MBFP_KEYS / MBFP_STEPS shrink or grow it)
"""
from __future__ import annotations

import dataclasses
import importlib
import os
import re
from pathlib import Path
import struct
import sys
import types
import unittest

sys.dont_write_bytecode = True
for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_k, "1")
os.environ["USVBENCH_MOVING_BASIN_VERSION"] = "2"
os.environ["USVBENCH_SA_RULE"] = "state_anchored_v4"
os.environ["USVB_MB_LAYOUT_WORKERS"] = "3"
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np  # noqa: E402
import torch  # noqa: E402

torch.set_num_threads(1)
import journal_test_support as S  # noqa: E402

RESTORE = S.install_isaaclab_stubs()
FAM = S.load_family()
J = FAM.journal
L = J.layouts
MB = L._moving_basin_v2()
VESSEL, TASK = "blueboat_v2", "moving_basin"
NKEYS = int(os.environ.get("MBFP_KEYS", "6"))
STEPS = int(os.environ.get("MBFP_STEPS", "40"))
KEYS = [(seed, e, ep) for seed in (42, 90001) for e in range(NKEYS // 2) for ep in (0, 1)][:NKEYS]


def imp(name):
    return importlib.import_module(S.ROOT + "." + name)


def same(a, b, path="x"):
    """Raise AssertionError at the first difference (types, float bits, array bytes / dtype / shape / flag)."""
    if type(a) is not type(b):
        raise AssertionError("%s: type %r != %r" % (path, type(a), type(b)))
    if isinstance(a, np.ndarray):
        if (a.dtype, a.shape, a.flags.writeable) != (b.dtype, b.shape, b.flags.writeable):
            raise AssertionError("%s: array meta %r != %r" % (path, (a.dtype, a.shape, a.flags.writeable),
                                                               (b.dtype, b.shape, b.flags.writeable)))
        if a.dtype == object:
            for i, (x, y) in enumerate(zip(a.ravel(), b.ravel())):
                same(x, y, "%s[%d]" % (path, i))
        elif a.tobytes() != b.tobytes():
            raise AssertionError("%s: array bytes differ" % path)
    elif isinstance(a, float):
        if struct.pack("<d", a) != struct.pack("<d", b):
            raise AssertionError("%s: float %r != %r" % (path, a, b))
    elif isinstance(a, np.generic):
        if a.tobytes() != b.tobytes() or a.dtype != b.dtype:
            raise AssertionError("%s: scalar %r != %r" % (path, a, b))
    elif isinstance(a, (dict, types.MappingProxyType)):
        if list(a.keys()) != list(b.keys()):
            raise AssertionError("%s: keys %r != %r" % (path, list(a.keys()), list(b.keys())))
        for k in a:
            same(a[k], b[k], "%s[%r]" % (path, k))
    elif isinstance(a, (list, tuple)):
        if len(a) != len(b):
            raise AssertionError("%s: len %d != %d" % (path, len(a), len(b)))
        for i, (x, y) in enumerate(zip(a, b)):
            same(x, y, "%s[%d]" % (path, i))
    elif dataclasses.is_dataclass(a) and not isinstance(a, type):
        for f in dataclasses.fields(a):
            same(getattr(a, f.name), getattr(b, f.name), "%s.%s" % (path, f.name))
    elif hasattr(a, "__dict__") and not isinstance(a, (type, types.ModuleType, types.FunctionType)):
        same(vars(a), vars(b), path + ".__dict__")
    elif a != b:
        raise AssertionError("%s: %r != %r" % (path, a, b))


def clear_memo():
    with J._SCENARIO_MEMO_LOCK:
        J._SCENARIO_MEMO.clear()
        J._SCENARIO_PENDING.clear()
        for k in J._SCENARIO_MEMO_STATS:                 # counters are per run (box run 1: test_c's pool_used
            J._SCENARIO_MEMO_STATS[k] = 0                 # leaked into test_e's workers-0 run)


def serial(seed, env, ep):
    wall = J.plans.check_wall_version(TASK, 1)
    return J._build_scenario(TASK, VESSEL, 2, seed, env, ep, J.LAYOUT_MAX_ATTEMPTS, wall)


class FastPath(unittest.TestCase):
    def test_a_snapshot_memo_is_bit_identical(self):
        for seed, env, ep in KEYS:
            got = {}
            for memo in (False, True):
                MB.SNAPSHOT_MEMO = memo
                try:
                    got[memo] = L.build_layout(TASK, 2, VESSEL, J.scenario_generator(seed, env, ep, J.LAYOUT_GROUP + TASK),
                                               max_attempts=J.LAYOUT_MAX_ATTEMPTS)
                finally:
                    MB.SNAPSHOT_MEMO = True
            same(got[False], got[True], "layout%r" % ((seed, env, ep),))
            print("FP-a %r attempts %d OK" % ((seed, env, ep), got[True].attempts), flush=True)

    def test_b_scenario_memo(self):
        clear_memo()
        seed, env, ep = KEYS[0]
        first = J.build_scenario(TASK, VESSEL, 2, seed, env, ep)
        self.assertIs(J.build_scenario(TASK, VESSEL, 2, seed, env, ep), first)
        same(first, serial(seed, env, ep), "scenario")
        os.environ["USVBENCH_MOVING_BASIN_VERSION"] = "1"     # the version is part of the key
        try:
            v1 = J.build_scenario(TASK, VESSEL, 2, seed, env, ep)
        finally:
            os.environ["USVBENCH_MOVING_BASIN_VERSION"] = "2"
        self.assertIsNot(v1, first)
        self.assertNotEqual(v1.geometry_id, first.geometry_id)

    def test_c_worker_pool_is_bit_identical(self):
        clear_memo()
        pairs = {}
        for seed, env, ep in KEYS:
            pairs.setdefault(seed, []).append((env, ep))
        for seed, pp in pairs.items():
            self.assertEqual(J.prebuild_scenarios(TASK, VESSEL, 2, seed, pp), len(pp))
            self.assertEqual(J.prebuild_scenarios(TASK, VESSEL, 2, seed, pp), 0)     # pending keys are skipped
        before = J.scenario_memo_stats()
        for seed, env, ep in KEYS:
            same(J.build_scenario(TASK, VESSEL, 2, seed, env, ep), serial(seed, env, ep), "pool%r" % ((seed, env, ep),))
        after = J.scenario_memo_stats()
        self.assertEqual(after["pool_used"] - before["pool_used"], len(KEYS))
        self.assertEqual(after["pool_fallback"], before["pool_fallback"])
        pool = J._mb_layout_pool().shared_pool(L)
        bad = pool.submit(("no_such_task", 2, VESSEL, np.random.default_rng(0), 1, 1, 2)).result()
        self.assertIsInstance(bad, J._mb_layout_pool().LayoutFailure)
        self.assertTrue(bad.worker_error and not bad.fatal, bad)
        self.assertEqual(len(pool.hello), pool.workers)                          # every worker passed the handshake
        print("FP-c pool stats %s, hello %s, memo %s" % (pool.stats, pool.hello[0], after), flush=True)

    def test_e_training_pool_same_with_and_without_workers(self):
        TP, TH = imp("hazard_nav.training_pool"), imp("_shared.training_hazards")
        TM, AC = imp("_shared.conditions.training_mixture"), imp("_shared.conditions.appearing.config")
        runs = {}
        for workers in ("0", "3"):
            os.environ["USVB_MB_LAYOUT_WORKERS"] = workers
            mbp = J._mb_layout_pool()
            mbp._close_shared()
            mbp._POOL[1] = False                                # allow a fresh pool for this run
            clear_memo()
            m = TM.TrainingMixture(seed=90001, task=TASK, vessel=VESSEL, appearing_wired=TASK in AC.WIRED_TASKS,
                                   purpose="training_smoke", mode="d1_d2", hazard_rule="state_anchored_v4")
            cfg = S.journal_cfg(FAM, TASK, VESSEL, tokens=m.required_tokens(), seed=90001, num_envs=4)
            cfg.seed = 90001
            pools = TP.training_pools(cfg, m, cache=TH.TrainingHazardCache(), purpose="training_smoke")
            log = []
            real = pools["d7"].assignment

            def spy(key, dose, real=real, log=log):
                out = real(key, dose)
                log.append((int(key.env), int(key.episode), int(dose), re.sub(r" at 0x[0-9a-fA-F]+", "", repr(out))))
                return out
            pools["d7"].assignment = spy
            cfg.journal_d7_pool, cfg.journal_appearing_pool = pools["d7"], pools["appearing"]
            cfg.journal_training_mixture = m
            # render-only USD authoring off: its guarded `import omni.usd` (hazard_nav_env.py:749 / :789) would trip
            # the box's Isaac import guard (exit 97); no task state depends on it (hazard_nav_env.py:673)
            cfg.visual.enable_water = cfg.visual.enable_goal_ring = cfg.visual.enable_obstacles = False
            env = S.make_env(FAM, cfg)
            env.robot.integrate = lambda dt: None
            env.reset()
            for _ in range(STEPS):
                env._journal_twin.deadline[:] = 10 * FAM.plans.CONTROL_DT_S
                env.step(S.zero_action(env))
            adm = pools["d7"].gate.cache.admission_log()["suites"]
            runs[workers] = (log, {k: {x: v.get(x) for x in ("keys_served_d1", "admitted", "not_admitted", "by_dose")}
                                   for k, v in adm.items()}, J.scenario_memo_stats())
            print("FP-e workers %s: %d assignments, admission %s, memo %s" % (workers, len(log), runs[workers][1],
                                                                             runs[workers][2]), flush=True)
        os.environ["USVB_MB_LAYOUT_WORKERS"] = "3"
        self.assertEqual(runs["0"][1], runs["3"][1])
        self.assertEqual(len(runs["0"][0]), len(runs["3"][0]))
        for a, b in zip(runs["0"][0], runs["3"][0]):
            self.assertEqual(a, b)
        self.assertGreater(runs["3"][2]["pool_used"], 0)
        self.assertEqual(runs["0"][2]["pool_used"], 0)

    def test_f_admission_many_keys_two_seeds_prefetch(self):
        """Fable 12-12 item 5(a) (folds in the 40-key test_e addendum): the training D7 admission of the first
        MBFP_ADM_KEYS dynamic keys (D1 or D2) of each training-smoke seed, through the real TrainingHazardD7Pool with
        the admission PREFETCH thread on, serial (workers 0) vs layout pool (all keys prebuilt in the workers):
        every served object bitwise equal, admission logs (counts, by_dose, reasons, per-key flags) equal."""
        TP, TH = imp("hazard_nav.training_pool"), imp("_shared.training_hazards")
        TM, AC = imp("_shared.conditions.training_mixture"), imp("_shared.conditions.appearing.config")
        per_seed, nenvs = int(os.environ.get("MBFP_ADM_KEYS", "10")), int(os.environ.get("MBFP_ADM_ENVS", "8"))
        addr = re.compile(r" at 0x[0-9a-fA-F]+")
        runs = {}
        for workers in ("0", "3"):
            os.environ["USVB_MB_LAYOUT_WORKERS"] = workers
            mbp = J._mb_layout_pool()
            mbp._close_shared()
            mbp._POOL[1] = False
            clear_memo()
            served, logs = [], {}
            for seed in (90001, 90002):
                m = TM.TrainingMixture(seed=seed, task=TASK, vessel=VESSEL, appearing_wired=TASK in AC.WIRED_TASKS,
                                       purpose="training_smoke", mode="d1_d2", hazard_rule="state_anchored_v4")
                cfg = S.journal_cfg(FAM, TASK, VESSEL, tokens=m.required_tokens(), seed=seed, num_envs=nenvs)
                cfg.seed = seed
                cache = TH.TrainingHazardCache(prefetch=True)
                d7 = TP.training_pools(cfg, m, cache=cache, purpose="training_smoke")["d7"]
                keys, episode = [], 0
                while len(keys) < per_seed:
                    for env in range(nenvs):
                        key = TP._dynamic().EpisodeKey(seed, env, episode, "d7_" + TASK)
                        if d7.gate.component_dose(key) and len(keys) < per_seed:
                            keys.append(key)
                    episode += 1
                if workers != "0":
                    J.prebuild_scenarios(TASK, VESSEL, d7.tier, seed, [(int(k.env), int(k.episode)) for k in keys],
                                         wall_version=d7.wall_version)
                for key in keys:
                    out = d7.assignment(key, d7.gate.level)
                    served.append((seed, int(key.env), int(key.episode), int(d7.gate.component_dose(key)), out))
                log = cache.admission_log()
                cache.close()
                logs[seed] = ({s: {x: v.get(x) for x in ("keys_served_d1", "admitted", "not_admitted",
                                                         "not_admitted_reasons", "by_dose")}
                               for s, v in log["suites"].items()}, [tuple(k[:4]) for k in log["keys"]],
                              sum(v.get("prefetched_served", 0) for v in log["suites"].values()))
            runs[workers] = (served, logs, J.scenario_memo_stats())
            print("FP-f workers %s: %d keys, logs %s, memo %s" % (
                workers, len(served), {s: (l[0], l[2]) for s, l in logs.items()}, runs[workers][2]), flush=True)
        os.environ["USVB_MB_LAYOUT_WORKERS"] = "3"
        a, b = runs["0"], runs["3"]
        self.assertEqual(len(a[0]), 2 * per_seed)
        self.assertEqual(len(a[0]), len(b[0]))
        for x, y in zip(a[0], b[0]):
            self.assertEqual(x[:4], y[:4])
            self.assertEqual(addr.sub("", repr(x[4])), addr.sub("", repr(y[4])))
            same(x[4], y[4], "served%r" % (x[:4],))
        for seed in (90001, 90002):
            self.assertEqual(a[1][seed][0], b[1][seed][0])
            self.assertEqual(a[1][seed][1], b[1][seed][1])
        self.assertTrue(all(s > 0 for s in (sum(l[2] for l in a[1].values()),)), "prefetch never served a key")
        self.assertEqual(a[2]["pool_used"], 0)
        self.assertGreaterEqual(b[2]["pool_used"], 2 * per_seed)
        self.assertEqual(b[2]["pool_fallback"], 0)
        doses = sorted({x[3] for x in a[0]})
        print("FP-f OK %d keys, doses %s, admitted %d" % (len(a[0]), doses,
                                                          sum(1 for l in a[1].values() for k in l[1] if k[3])),
              flush=True)

    def test_g_reject_branch_with_memo_hits(self):
        """Fable 12-12 item 5(b): the reject branch. Natural MB v2 rejections are absent for blueboat_v2 / tier 2 (a
        54-key scan, seeds 42 / 90001 / 90002 x 6 envs x 3 episodes: every key admitted at attempt 1), so the
        rejection is INJECTED, identically for memo off and on: the snapshot screen declares infeasible the first
        position array of candidate 1 that is screened AFTER a memo hit (found by a dry pass with the memo on).
        Then: attempts == 2 with one snapshot-sealed rejection; the memo-on trace of candidate 1 has memo hits
        before the sealed screen; memo off == memo on bit for bit (layout incl. the rejection histogram); and a
        cached False is never served (a False screen returns at once; the memo is per candidate).
        (B) the same with the seal on the bytes of the last memo-SERVED array of candidate 1: memo off == on there
        too; a memo key that is too coarse makes memo on miss that seal (break check: round2/break_test_g.py).
        History: the first test_g (sha 436d0115) searched for a NATURAL rejection after memo hits and failed in the
        12-12 full run because none exists; this injected form replaced it after that failure."""
        geo = L.geo
        real = geo.weighted_geodesic
        done = 0
        for seed, env in ((42, 0), (90001, 1)):
            gen = lambda: J.scenario_generator(seed, env, 0, J.LAYOUT_GROUP + TASK)
            state = {"cands": 0, "hit": False, "target": None}

            class Tracer(list):
                def append(self, ev):
                    if ev == "cand":
                        state["cands"] += 1
                    elif state["cands"] == 1 and ev == ("hit", True):
                        state["hit"] = True
                    list.append(self, ev)

            def spy(*a, **k):
                if state["cands"] == 1 and state["hit"] and state["target"] is None and len(a) >= 3:
                    state["target"] = a[2].tobytes()           # the first screen after a memo hit in candidate 1
                return real(*a, **k)
            MB.SNAPSHOT_MEMO_TRACE = Tracer()
            geo.weighted_geodesic = spy
            try:
                L.build_layout(TASK, 2, VESSEL, gen(), max_attempts=J.LAYOUT_MAX_ATTEMPTS)
            finally:
                geo.weighted_geodesic = real
                MB.SNAPSHOT_MEMO_TRACE = None
            target = [state["target"]]
            self.assertTrue(target[0], "no screen after a memo hit in candidate 1 of %r" % ((seed, env),))
            bad = target[0]

            class Sealed:
                feasible = False

            def inject(*a, **k):
                if len(a) >= 3 and isinstance(a[2], np.ndarray) and a[2].tobytes() == bad:
                    return Sealed()
                return real(*a, **k)
            got = {}
            for memo in (False, True):
                MB.SNAPSHOT_MEMO = memo
                trace = []
                MB.SNAPSHOT_MEMO_TRACE = trace
                geo.weighted_geodesic = inject
                try:
                    got[memo] = L.build_layout(TASK, 2, VESSEL, gen(), max_attempts=J.LAYOUT_MAX_ATTEMPTS)
                finally:
                    geo.weighted_geodesic = real
                    MB.SNAPSHOT_MEMO = True
                    MB.SNAPSHOT_MEMO_TRACE = None
                if memo:
                    self.assertNotIn(("hit", False), trace)
                    first = trace[1:trace.index("cand", 1)] if trace.count("cand") > 1 else trace[1:]
                    self.assertEqual(first[-1], ("screen", False))
                    self.assertIn(("hit", True), first)
                    hits_before = sum(1 for e in first if e == ("hit", True))
            self.assertEqual(got[True].attempts, 2)
            self.assertEqual(dict(got[True].rejections), {"static_snapshot_sealed_at_sampled_time": 1})
            same(got[False], got[True], "reject%r" % ((seed, env),))
            print("FP-g %r injected seal after %d memo hits in candidate 1: attempts %d, rejections %s, memo off == on"
                  % ((seed, env), hits_before, got[True].attempts, dict(got[True].rejections)), flush=True)

            # (B) seal on the bytes of the LAST memo-served position array of candidate 1. With a correct memo those
            # bytes were screened at their first occurrence, so memo on and off both seal there. A memo that served
            # a value for different bytes (a wrong key) would let memo on pass where memo off seals: caught here.
            seq = []
            real_mp = L.moving_positions

            def mp_spy(*a, **k):
                out = real_mp(*a, **k)
                seq.append(("pos", np.asarray(out).tobytes()))
                return out

            class Tracer2(list):
                def append(self, ev):
                    seq.append(ev)
                    list.append(self, ev)
            MB.SNAPSHOT_MEMO_TRACE = Tracer2()
            L.moving_positions = mp_spy
            try:
                L.build_layout(TASK, 2, VESSEL, gen(), max_attempts=J.LAYOUT_MAX_ATTEMPTS)
            finally:
                L.moving_positions = real_mp
                MB.SNAPSHOT_MEMO_TRACE = None
            cands_seen, last_pos, hit_bytes = 0, None, None
            for ev in seq:
                if ev == "cand":
                    cands_seen += 1
                elif cands_seen == 1 and isinstance(ev, tuple) and ev[0] == "pos":
                    last_pos = ev[1]
                elif cands_seen == 1 and ev == ("hit", True):
                    hit_bytes = last_pos
            self.assertTrue(hit_bytes, "no memo-served array in candidate 1 of %r" % ((seed, env),))
            bad = hit_bytes
            got_b = {}
            for memo in (False, True):
                MB.SNAPSHOT_MEMO = memo
                geo.weighted_geodesic = inject
                try:
                    got_b[memo] = L.build_layout(TASK, 2, VESSEL, gen(), max_attempts=J.LAYOUT_MAX_ATTEMPTS)
                finally:
                    geo.weighted_geodesic = real
                    MB.SNAPSHOT_MEMO = True
            self.assertEqual(got_b[False].attempts, 2)
            same(got_b[False], got_b[True], "reject_hitbytes%r" % ((seed, env),))
            done += 1
            print("FP-g %r injected seal on a memo-served array of candidate 1: attempts %d, memo off == on"
                  % ((seed, env), got_b[True].attempts), flush=True)
        self.assertEqual(done, 2)
    def test_h_pool_failures_are_loud(self):
        """Fable 12-12 items 2-4: handshake mismatch raises and kills the workers; short pipe reads are joined; a
        fallback is logged and the third one (with nothing consumed) raises; a fatal failure raises; a layout that
        never arrives raises MBLayoutTimeout instead of waiting forever."""
        import concurrent.futures as cf
        import io
        P = J._mb_layout_pool()
        wrong = dict(P.numpy_identity(), numpy_version="0.0.0-fake")
        with self.assertRaises(P.LayoutPoolError) as ctx:
            P.LayoutPool(2, L, identity=wrong)
        self.assertIn("different numpy", str(ctx.exception))
        print("FP-h handshake mismatch -> %s" % str(ctx.exception)[:160], flush=True)

        class Trickle(io.RawIOBase):                     # returns at most 777 bytes per read, like a pipe
            def __init__(self, data):
                self.buf = io.BytesIO(data)

            def readable(self):
                return True

            def read(self, n=-1):
                return self.buf.read(min(777, n if n >= 0 else 777))
        big = os.urandom(3_000_017)
        out = io.BytesIO()
        P._send(out, big)
        self.assertEqual(P._recv(Trickle(out.getvalue())), big)

        clear_memo()
        mkey = ("moving_basin", VESSEL, 2, 1, 2, 3)
        for i in range(1, 4):
            f = cf.Future()
            f.set_result(P.LayoutFailure("injected %d" % i))
            if i < 3:
                self.assertIsNone(J._pool_layout(f, mkey))
            else:
                with self.assertRaises(J.MBLayoutFallbackError):
                    J._pool_layout(f, mkey)
        self.assertEqual(J.scenario_memo_stats()["pool_fallback"], 3)
        f = cf.Future()
        f.set_result(P.LayoutFailure("worker said no", worker_error=True))
        self.assertIsNone(J._pool_layout(f, mkey))                       # a worker error never trips the threshold
        f = cf.Future()
        f.set_result(P.LayoutFailure("handshake of a replacement failed", fatal=True))
        with self.assertRaises(P.LayoutPoolError):
            J._pool_layout(f, mkey)
        saved = J.LAYOUT_WAIT_S
        J.LAYOUT_WAIT_S = 0.2
        try:
            with self.assertRaises(J.MBLayoutTimeout):
                J._pool_layout(cf.Future(), mkey)
        finally:
            J.LAYOUT_WAIT_S = saved
        clear_memo()


if __name__ == "__main__":
    try:
        unittest.main(verbosity=2)
    finally:
        RESTORE()
