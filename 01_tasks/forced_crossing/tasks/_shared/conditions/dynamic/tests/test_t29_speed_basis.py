"""T29 (tools_29_dynfix, default OFF) CPU tests: the speed-basis switch (speed_basis.py).

Run: PYTHONDONTWRITEBYTECODE=1 python -B -m unittest discover -s <this dir> -p "test_t29*.py" -v
Real-layout admission and the realized-TTC battery of all 12 tasks x 2 vessels live outside the tree
(tools_29_dynfix/test_t29_admission_runtime.py); these tests pin the arithmetic, the fixed-first-tier ladder
(placeholders below the first tier), the top-speed witness and the OFF identity.
"""
import dataclasses
import math
import unittest

import fixtures as f

d = f.d
from dynamic_cpu import adapters as A  # noqa: E402
from dynamic_cpu import speed_basis as S  # noqa: E402
from dynamic_cpu.config import T29_FIELDS  # noqa: E402

BB, WAMV, WAMV_OPT2 = f.VESSELS
ROUTE_TASKS = tuple(t for t in A.TASKS if t != "moving_basin")


def t29(vessel, dose=0, basis="top_speed_v1", first_tier=1):
    return d.make_suite_config(enabled=True, dose=dose, vessel_id=vessel, speed_basis=basis, first_tier=first_tier)


class TestFactoryIdentity(unittest.TestCase):
    def test_absent_and_neutral_switch_give_the_v266_class(self):
        for vessel in f.VESSELS:
            plain = d.DynamicSuiteConfig(enabled=True, dose=2, vessel_id=vessel)
            for extra in ({}, {"speed_basis": "reference"}, {"speed_basis": ""}, {"speed_basis": None},
                          {"speed_basis": "reference", "first_tier": 0}):
                with self.subTest(vessel=vessel, extra=extra):
                    made = d.make_suite_config(enabled=True, dose=2, vessel_id=vessel, **extra)
                    self.assertIs(type(made), d.DynamicSuiteConfig)
                    self.assertEqual(made, plain)
                    self.assertEqual(dataclasses.asdict(made), dataclasses.asdict(plain))
                    self.assertEqual(made.to_c4_override(), plain.to_c4_override())
                    self.assertEqual(d.pool_name_tag(made), "")

    def test_first_tier_needs_a_basis_and_unknown_basis_is_refused(self):
        with self.assertRaises(ValueError):
            d.make_suite_config(enabled=True, vessel_id=BB, first_tier=2)
        with self.assertRaises(ValueError):
            d.make_suite_config(enabled=True, vessel_id=BB, speed_basis="top_speed_v9")
        with self.assertRaises(ValueError):
            d.make_suite_config(enabled=True, vessel_id=BB, speed_basis="top_speed_v1", first_tier=5)

    def test_switch_on_class_keeps_its_fields_through_at_dose_base_and_documents(self):
        cfg = t29(BB, first_tier=3)
        self.assertIs(type(cfg), d.SpeedBasisSuiteConfig)
        at = cfg.at_dose(4)
        self.assertIs(type(at), d.SpeedBasisSuiteConfig)
        self.assertEqual((at.dose, at.speed_basis, at.first_tier), (4, "top_speed_v1", 3))
        self.assertEqual(cfg.base(), d.DynamicSuiteConfig(enabled=True, vessel_id=BB))
        self.assertIn(";speed_basis=top_speed_v1;first_tier=3", cfg.to_c4_override()["definition"])
        self.assertEqual(set(dataclasses.asdict(cfg)) - set(dataclasses.asdict(cfg.base())), set(T29_FIELDS))
        self.assertEqual(d.suite_from_document(dataclasses.asdict(cfg)), cfg)
        plain = d.DynamicSuiteConfig(enabled=True, vessel_id=BB)
        self.assertIs(type(d.suite_from_document(dataclasses.asdict(plain))), d.DynamicSuiteConfig)
        self.assertEqual(d.pool_name_tag(cfg), "__t29_top_speed_v1_ft3")

    def test_token_field_names(self):
        base = {fl.name for fl in dataclasses.fields(d.DynamicSuiteConfig)}
        self.assertEqual(d.suite_field_names(), base | {"speed_basis", "first_tier"})


class TestDoseEnvelope(unittest.TestCase):
    def test_formula_at_u_ref_reproduces_the_frozen_t_avoid_bit_for_bit(self):
        for vessel in f.VESSELS:
            env = f.envelope(vessel)
            value, components = S.t_avoid_parts(env, env.reference_speed_mps)
            self.assertEqual(value, env.t_avoid_s)
            self.assertEqual(components, env.t_avoid_components)

    def test_top_speed_values(self):
        # declared law (speed-independent yaw-rate bound, model.py:236) at the registry top speed;
        # tools_29_dynfix/diag/out/envelope_numbers.json
        want = {BB: 1.369113535502003, WAMV: 3.1798756382880904}
        for vessel, value in want.items():
            env = f.envelope(vessel)
            top = S.dose_envelope(env, "top_speed_v1")
            self.assertAlmostEqual(top.t_avoid_s, value, places=12)
            self.assertEqual(top.dose_speed_mps, env.top_speed_mps)
            self.assertEqual(top.placement_speed_mps, env.top_speed_mps)
            self.assertEqual(top.base_envelope(), env)
            self.assertEqual(top.reference_speed_mps, env.reference_speed_mps)   # nominal plan keeps u_ref
            for tier in (1, 2, 3, 4):
                self.assertAlmostEqual(S.lead_m(top, tier), d.DOSE_TTC_RATIOS[tier] * top.t_avoid_s
                                       * env.top_speed_mps + top.run_up_m, places=12)
                self.assertAlmostEqual(S.window_s(top, tier), S.lead_m(top, tier) / env.reference_speed_mps,
                                       places=12)
            same = S.dose_envelope(env, "top_placement_v1")
            self.assertEqual(same.t_avoid_s, env.t_avoid_s)
            self.assertEqual(same.placement_speed_mps, env.top_speed_mps)

    def test_run_up_is_the_registry_law_distance_to_the_cruise_speed(self):
        # closed form vs a direct numerical integration of m v dv/ds = T - a v - b v^2 (independent check)
        want = {BB: (4.97, 0.9935), WAMV: (5.68, 0.9833)}          # T29 plan doc, section 3
        for vessel, (metres, ratio) in want.items():
            env = f.envelope(vessel)
            physics = S.vessel_physics(vessel)
            cruise = S.cruise_speed_mps(physics)
            self.assertAlmostEqual(cruise / env.top_speed_mps, ratio, places=4)
            accel = (physics.thrust_fwd_total_n - physics.surge_lin * cruise
                     - physics.surge_quad * cruise ** 2) / physics.mass_kg
            self.assertAlmostEqual(accel, 0.05, places=12)                  # release.ACCEL_GUARD_MPS2
            closed = S.law_run_up_m(physics, cruise)
            self.assertAlmostEqual(S.dose_envelope(env, "top_speed_v1").run_up_m, closed, places=12)
            self.assertAlmostEqual(closed, metres, delta=0.01)
            v, s, dt = 0.0, 0.0, 1e-4
            while v < cruise:
                a = (physics.thrust_fwd_total_n - physics.surge_lin * v - physics.surge_quad * v * v) / physics.mass_kg
                step = min(dt, (cruise - v) / a)
                s += v * step + 0.5 * a * step * step
                v += a * step
            self.assertAlmostEqual(s, closed, delta=2e-3 * closed)

    def test_refusals(self):
        env = f.envelope(BB)
        with self.assertRaises(ValueError):
            S.dose_envelope(env, "nope")
        with self.assertRaises(ValueError):
            S.dose_envelope(S.dose_envelope(env, "top_speed_v1"), "top_speed_v1")


class TestFixedTierLadder(unittest.TestCase):
    """Synthetic task-shaped fixtures (fixtures.context), WITHOUT the top-speed witness search
    (build_candidate_t29_base): dose < k -> CandidateT29NA placeholder (the tier-k world relabelled), dose >= k ->
    the tier-k placement ending a straight constant-speed stretch of window_s(k); D0..D4 share t_c."""

    def check(self, task, vessel, basis, k):
        env = f.envelope(vessel)
        ctx, key = f.context(task, env), f.key(task)
        cfg = t29(vessel, basis=basis, first_tier=k)
        ladder = []
        for dose in range(5):
            try:
                ladder.append(A.build_candidate_t29_base(ctx, key, dose, cfg.at_dose(dose)))
            except d.PlacementError as error:
                ladder.append(error)
        errors = [c for c in ladder if isinstance(c, d.PlacementError)]
        if errors:
            self.assertEqual(len(errors), 5, "the fixed-tier window decides the whole ladder")
            self.assertTrue({e.reason for e in errors} <= {S.FIXED_TIER_REASON}
                            or all(not e.reason.startswith("t29") for e in errors), [e.reason for e in errors])
            return False
        t_cs = {c.request.encounter.meta("conflict_time_s") for c in ladder}
        self.assertEqual(len(t_cs), 1)
        envelope = ladder[k].request.envelope
        plan = A._nominal_plan(A.PROFILES[task], dataclasses.replace(ctx, envelope=envelope), cfg)
        t_c = t_cs.pop()
        self.assertTrue(plan.is_constant_velocity(t_c - S.window_s(envelope, k), t_c))
        for dose, cand in enumerate(ladder):
            cand.validate()
            e = cand.request.encounter
            self.assertEqual(e.dose, dose)
            self.assertIsInstance(cand.request.envelope, S.DoseSpeedEnvelope)
            if 0 < dose < k:
                self.assertIs(type(cand), A.CandidateT29NA)
                self.assertIs(e.meta("t29_not_applicable"), True)
                self.assertEqual(e.intruders, ladder[k].request.encounter.intruders)
            else:
                self.assertIs(type(cand), A.Candidate)
                self.assertEqual((e.meta("t29_first_tier"), e.meta("t29_speed_basis")), (k, basis))
                if dose:
                    self.assertAlmostEqual(e.nominal_ttc_s, d.DOSE_TTC_RATIOS[dose] * envelope.t_avoid_s, places=12)
        return True

    def test_every_route_task_both_vessels_every_tier(self):
        built = 0
        for task in ROUTE_TASKS:
            for vessel in (BB, WAMV):
                for k in (1, 2, 3, 4):
                    with self.subTest(task=task, vessel=vessel, k=k):
                        built += self.check(task, vessel, "top_speed_v1", k)
        self.assertGreater(built, 0)

    def test_placeholder_witness_is_trivial_and_the_runtime_refuses_it(self):
        env = f.envelope(WAMV)
        for task in ROUTE_TASKS:
            ctx, key = f.context(task, env), f.key(task)
            try:
                na = A.build_candidate_t29_base(ctx, key, 1, t29(WAMV, dose=1, first_tier=4))
            except d.PlacementError:
                continue
            self.assertIs(type(na), A.CandidateT29NA)
            witness, reason, sampled = A._witness_item(na)
            self.assertEqual((witness.accepted, witness.reason, reason, sampled),
                             (True, A.T29_NOT_APPLICABLE_WITNESS, "", 0))
            assignment = d.Assignment(na, witness, d.digest(na), A._witness_digest(witness), "pool")
            adapter = d.make_adapter(task)
            runtime = d.DynamicRuntimeConfig(enabled=True)
            with self.assertRaisesRegex(ValueError, "not applicable by geometry"):
                adapter.reset((0,), runtime, {0: assignment})
            return
        self.fail("no synthetic task fits the D4 window for WAM-V")

    def test_moving_basin_is_the_v266_candidate(self):
        for vessel in (BB, WAMV):
            env = f.envelope(vessel)
            ctx, key = f.context("moving_basin", env), f.key("moving_basin")
            plain = d.build_ladder(ctx, key, d.DynamicSuiteConfig(enabled=True, vessel_id=vessel))
            switched = d.build_ladder(ctx, key, t29(vessel))
            for a, b in zip(plain, switched):
                self.assertEqual(a, b)


class TestTopSpeedWitness(unittest.TestCase):
    def test_top_envelope_and_plan(self):
        for vessel in (BB, WAMV):
            env = f.envelope(vessel)
            top = S.top_envelope(S.dose_envelope(env, "top_speed_v1"))
            self.assertIsInstance(top, S.TopSpeedEnvelope)
            self.assertEqual(top.max_speed_mps, env.top_speed_mps)
            self.assertAlmostEqual(top.accel_upper_bound(env.top_speed_mps), 0.0, delta=1e-6)
            self.assertGreater(top.accel_upper_bound(0.0), top.accel_upper_bound(1.0))
            cruise = S.cruise_speed_mps(S.vessel_physics(vessel))
            goal = d.Circle(300.0, 0.0, 2.0)
            nominal = d.build_transit_plan(d.Pose(0.0, 0.0, 0.0, 0.0), env, (goal,), 0.25, 600.0)
            t_c, window = 200.0, 60.1
            t0 = S.window_start_s(nominal, t_c, window, 0.25)
            self.assertAlmostEqual(t0, 140.0, places=9)
            plan = S.build_window_top_plan(nominal, t0, t_c, top, cruise, 0.25)
            self.assertEqual(plan.states[:561], nominal.states[:561])            # the nominal plan up to t0
            speeds = [s.pose.speed for s in plan.states]
            self.assertLessEqual(max(speeds), cruise + 1e-9)
            self.assertAlmostEqual(max(speeds), cruise, delta=1e-6)
            for a, b in zip(plan.states, plan.states[1:]):        # never above the law's bound, never turning
                self.assertLessEqual(b.accel_mps2, top.accel_upper_bound(a.pose.speed) + 1e-12)
                self.assertEqual(b.pose.y, 0.0)
            end = nominal.pose_at(t_c)
            self.assertGreaterEqual(plan.states[-1].pose.x, end.x - 1e-9)
            self.assertLess(plan.states[-1].pose.x - end.x, cruise * 0.25 + 1e-9)
            with self.assertRaises(ValueError):            # the stretch must be straight and unforced
                S.window_start_s(nominal, t_c, t_c, 0.25)

    def test_applicable_tiers_carry_an_accepted_top_witness(self):
        found = 0
        for task in ("path_following", "reach", "harbour"):
            env = f.envelope(WAMV)
            ctx, key = f.context(task, env), f.key(task)
            for dose in (1, 4):
                try:
                    cand = d.build_candidate(ctx, key, dose, t29(WAMV, dose=dose, first_tier=1))
                except d.PlacementError:
                    continue
                found += 1
                self.assertIs(type(cand), A.CandidateT29)
                cand.validate()
                self.assertIsInstance(cand.top_request.envelope, S.TopSpeedEnvelope)
                self.assertTrue(cand.top_witness.accepted)
                record = dict(cand.top_reveal)
                self.assertEqual(record["version"], S.T29_TOP_WITNESS)
                self.assertIn(record["cause"], ("ttc_reveal", "cpa_reveal"))
                self.assertAlmostEqual(record["ttc_independent_over_t_avoid"], d.DOSE_TTC_RATIOS[dose],
                                       delta=0.05 * d.DOSE_TTC_RATIOS[dose])
                base = A.t29_base_view(cand)
                self.assertIs(type(base), A.Candidate)
                self.assertNotEqual(d.digest(base), d.digest(cand))       # the digest covers the top witness
                tampered = dataclasses.replace(cand, top_reveal=cand.top_reveal[:-1])
                self.assertNotEqual(d.digest(tampered), d.digest(cand))
                summary = d.assignment_summary(d.Assignment(cand, cand.top_witness, d.digest(cand),
                                                            A._witness_digest(cand.top_witness), "pool"))
                self.assertEqual(summary["t29_top_witness"]["version"], S.T29_TOP_WITNESS)
        self.assertGreater(found, 0, "no synthetic WAM-V task produced a top-speed witness")


class TestRuntimeCorridor(unittest.TestCase):
    def test_corridor_horizon_uses_the_placement_speed_only_under_the_switch(self):
        from dynamic_cpu.reveal import RevealState
        checked = 0
        for basis in (None,) + S.SPEED_BASES:
            env = f.envelope(WAMV)
            ctx, key = f.context("path_following", env), f.key("path_following")
            cfg = (d.DynamicSuiteConfig(enabled=True, vessel_id=WAMV, dose=2) if basis is None else
                   t29(WAMV, dose=2, basis=basis))
            try:
                cand = (d.build_candidate(ctx, key, 2, cfg) if basis is None
                        else A.build_candidate_t29_base(ctx, key, 2, cfg))
            except d.PlacementError:
                continue
            checked += 1
            state = RevealState(cand, "transit", v3=True)
            envelope = cand.request.envelope
            speed = envelope.reference_speed_mps if basis is None else envelope.top_speed_mps
            hy = envelope.footprint.half_extents[1]
            base_w = cand.request.encounter.intruders[0].radius_m + 3.0 * hy
            self.assertAlmostEqual(state.theta_c,
                                   math.asin(min(1.0, base_w / (speed * 4.0 * envelope.t_avoid_s))), places=12)
            self.assertEqual(state.t29 is None, basis is None)
        self.assertGreater(checked, 0)


if __name__ == "__main__":
    unittest.main()
