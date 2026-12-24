"""Outside the code tree: the tree's own exam program for one fortress segment, with the lead point of FOPOINT (follow_line.py), rays with or without
the walls, a recorder of the tracks and a scene seed of its own. Made from seg2_diag_4080\\pack\\lane_run.py.
python -B point_run.py KIND LEAD_M RAYS SPEED SCRIPT.py PREFIX DECISIONS [the exam program's arguments]   (current directory = the tree)
KIND   handover | near_gate (segment lane, drawn by the tree's own a11_relay.Relay.draw_starts, starts = train, a mix of this one kind)
       formal (segment gate, the tree's own formal start)
RAYS   masked = the 36 rays of the OBSERVATION see no fixed pillar (all at full range); the referee, collisions and the reward's rays keep every pillar
       open   = the rays as they are
SPEED  free = the policy's commands as they are;  slow = from SLOW_BEFORE_M before a narrow arc to its end the FORWARD command is at most SLOW_CAP;
       the turn command and the rest of the way are untouched. Another method, never mixed with the others.
Writes PREFIX.<KIND>.npz.  DIAGNOSIS ONLY, NEVER A SCORE. One kind per simulator start, so every run begins at the same scenes and episode numbers.
What the policy is given differs from the tree in three things only: numbers 0/1 (direction of the lead point), 2 (way left / D0_M) and, masked, the
rays. The exam loop, the referee, the policy and its own observation scaler are the tree's and the checkpoint's."""
import sys
from pathlib import Path

RUN_SEED, SMOKE_SEED, KINDS = 90017, 90018, {"handover": "lane", "near_gate": "lane", "formal": "gate"}
LEADS, RAYS, SPEEDS = (2.5, 4.0), ("masked", "open"), ("free", "slow")
SLOW_CAP, SLOW_BEFORE_M = 0.3, 2.5                # paper_check/thrust.out.txt: steady 1.3-1.5 m/s; from 2.9 to 1.65 m/s in 2.2 m
D0_M = 20.0                                       # the reach task's distance divisor: its start distance (d0_m of the reach certificates)
if __name__ == "__main__":
    kind, lead_m, rays_mode, speed_mode, script = sys.argv[1], float(sys.argv[2]), sys.argv[3], sys.argv[4], Path(sys.argv[5]).resolve()
    prefix, most, rest_args = Path(sys.argv[6]).resolve(), int(sys.argv[7]), sys.argv[8:]
    seed = int(rest_args[rest_args.index("--scene-seed") + 1])
    record_file = prefix.with_name(prefix.name + "." + kind + ".npz")
    if (script.name != "a11_relay_exam.py" or kind not in KINDS or lead_m not in LEADS or rays_mode not in RAYS or speed_mode not in SPEEDS or "--smoke" not in rest_args
            or (seed, most) not in ((RUN_SEED, 1600), (SMOKE_SEED, 300), (SMOKE_SEED, 30)) or rest_args[rest_args.index("--phases") + 1] != kind
            or rest_args[rest_args.index("--segment") + 1] != KINDS[kind] or record_file.exists()):
        raise SystemExit("point_run: REFUSED: kind, lead distance, rays, seed, number of decisions, segment or an old record")
    sys.path.insert(0, str(script.parent))
    sys.argv = [str(script)] + rest_args
import json  # noqa: E402


def install(relay, base, geometry, line_tools, np, torch, lead, masked):
    """Puts the rounded line, the lead distance, the way left and the masked rays in place. Returns what is needed to look at them."""
    F, rows = line_tools, relay.points.shape[0]
    book = {"way_m": [0.0] * rows, "arc_m": [None] * rows, "arcs": [[] for _ in range(rows)], "place0_m": [0.0] * rows}
    book["zones"] = torch.full((rows, 2, 2), float("inf"), dtype=torch.float64, device=relay.points.device)      # where SPEED slow holds
    own_end = torch.zeros(rows, dtype=torch.float64, device=relay.points.device)
    geometry.LEAD_M = lead                                                 # read by Relay.look and Relay.summary only
    place_row, look = relay.place_row, relay.look

    def placed(i, scene, zone, xy):
        place_row(i, scene, zone, xy)                                      # the tree's books: share, limit and clock stay the tree's
        old = scene.lead_line(relay.seg, relay.kind)
        new, arcs, arc = F.gate(old) if relay.name == "gate" else F.lane(old) + (min(F.IN_R, F.OUT_R),)
        line, length = F.with_tail(new)
        if len(line) > relay.points.shape[1]:
            grown = relay.points[:, -1:].repeat(1, len(line), 1)
            grown[:, :relay.points.shape[1]] = relay.points
            relay.points = grown
        relay.points[i] = torch.as_tensor(line[-1], dtype=torch.float64)
        relay.points[i, :len(line)] = torch.as_tensor(line, dtype=torch.float64)
        ends = F.lengths(line)
        relay.end[i], own_end[i] = float(ends[-1]), length                 # the lead point may run on behind the handover point
        legs = np.diff(line, axis=0)
        t = np.clip(((xy - line[:-1]) * legs).sum(-1) / np.maximum((legs ** 2).sum(-1), 1.0e-12), 0.0, 1.0)
        k = int(np.argmin(np.hypot(*(line[:-1] + t[:, None] * legs - xy).T)))
        relay.place[i] = float(ends[k] + t[k] * (ends[k + 1] - ends[k]))
        i = int(i)
        book["way_m"][i], book["arc_m"][i], book["arcs"][i], book["place0_m"][i] = length, float(arc), [list(a) for a in arcs], float(relay.place[i])
        book["zones"][i] = float("inf")
        for k, a in enumerate(arcs):
            book["zones"][i, k, 0], book["zones"][i, k, 1] = a[0] - SLOW_BEFORE_M, a[1]

    def looked(position):
        point, _ = look(position)
        return point, ((own_end - relay.place) / D0_M).clamp(0.0, 1.0)
    relay.place_row, relay.look = placed, looked
    if masked:
        observe = base._get_observations                                   # bound per instance to _journal_get_observations (hazard_nav_env.py:3154-3155)
        if observe.__func__ is not type(base)._journal_get_observations:
            raise RuntimeError("point_run: the observation is put together by another function")

        def observed():
            """The rays of the observation see the moving objects only (none in calm); everything else of the environment sees all pillars."""
            sealed, base._journal_rays = base._journal_obs_sealed, lambda mask: type(base)._journal_rays(base, base._d7_visible)
            base._journal_obs_sealed = False
            try:
                return observe()
            finally:
                base._journal_obs_sealed = sealed
                del base._journal_rays                                     # the class's own again
        base._get_observations = observed
    return book


def slowed(action, relay, book):
    """The policy's answer with the forward command capped on the narrow arcs and shortly before them (a copy)."""
    s, z = relay.place.unsqueeze(-1), book["zones"]
    on = ((s >= z[..., 0]) & (s <= z[..., 1])).any(-1).to(action.device)
    out = action.clone()
    out[:, 0] = action[:, 0].where(~on, action[:, 0].clamp_max(SLOW_CAP))
    return out


class Recorder:
    """Copies kept on the device until the end; no random number is drawn and nothing of the environment is written."""

    def __init__(self, base, torch, kind):
        self.base, self.torch, self.kind, self.fault = base, torch, kind, None
        self.scene, self.points, self.radius, self.clock = None, None, None, None
        self.dec, self.ticks = [], []

    def safe(self, work, *args):
        if self.fault is None:
            try:
                with self.torch.no_grad():
                    work(*args)
            except Exception as exc:                                       # the run goes on without the recorder
                self.fault = "%s: %s" % (type(exc).__name__, exc)
                print("TRAJ-RECORD FAULT %s" % self.fault, flush=True)

    def decision(self, obs, action):
        """At the moment the policy has answered, before its answer is carried out."""
        b, r, torch = self.base, self.base._a11.relay, self.torch
        if self.scene is None:
            self.clock = [float(v) for v in b._a11.clock_offset]
            self.scene = {}
            for i in range(int(b.num_envs)):
                sc = b._journal_scenarios[i]
                slots = list(sc.static_slots)
                self.scene[i] = {"centers": [[float(v) for v in sc.centers[k]] for k in slots], "radii": [float(sc.radii[k]) for k in slots],
                                 "bounds": [float(v) for v in sc.bounds], "inner_count": int(sc.layout.extras["inner_count"])}
            self.points, self.radius = r.points.clone(), r.line_radius.clone()
            self.ways_in = [[float(v) for v in row["axis"]] for row in r.rows]        # unit vector straight in through the segment's gate
        d = b.robot.data
        q = d.root_link_pose_w[:, 3:7]
        yaw = torch.atan2(2.0 * (q[:, 0] * q[:, 3] + q[:, 1] * q[:, 2]), 1.0 - 2.0 * (q[:, 2] ** 2 + q[:, 3] ** 2))
        rays = obs[:, 6:42].to(q)
        self.dec.append(torch.cat((d.root_link_pose_w[:, :2] - b.scene.env_origins[:, :2], yaw[:, None], d.root_com_vel_w[:, :2], d.root_com_vel_w[:, 5:6],
                                   r.lead.to(q), r.place[:, None].to(q), obs[:, :6].to(q), action[:, :2].to(q), rays.amin(-1, keepdim=True),
                                   obs[:, 42:44].to(q)), -1).clone())

    def tick(self, pose, velocity):
        """Every control tick (60 Hz), before a finished row is put back: so the last position of an episode is there."""
        b = self.base
        self.ticks.append(self.torch.cat((pose[:, :3].float(), velocity[:, :2].float(), b.episode_length_buf[:, None].float()), -1).clone())

    def write(self, rows, extra):
        import numpy as np
        torch = self.torch
        head = dict({"note": "DIAGNOSIS ONLY, NOT A SCORE", "scene_seed": int(self.base.cfg.seed), "starts": self.kind, "fault": self.fault, "scenes": self.scene,
                     "ways_in": self.ways_in, "clock_offset_s": self.clock, "rows": rows,
                     "decision_columns": ["x", "y", "yaw", "vx", "vy", "yaw_rate", "lead_x", "lead_y", "place_m", "cos", "sin", "way_left", "surge_n", "sway_n", "yaw_rate_n",
                                          "act_forward", "act_turn", "ray_min", "clock_standard", "clock_extreme"],
                     "tick_columns": ["x", "y", "yaw", "vx", "vy", "episode_ticks"], "hull": np.asarray(self.base._a11.hull_np).tolist()}, **extra)
        with open(record_file, "xb") as f:
            np.savez_compressed(f, head=np.array(json.dumps(head, default=float, ensure_ascii=False)),
                                decisions=torch.stack(self.dec).cpu().numpy().astype("float32"), ticks=torch.stack(self.ticks).cpu().numpy().astype("float32"),
                                line=self.points.cpu().numpy(), line_radius=self.radius.cpu().numpy())


def wrap(program):
    """The openings in the exam program, as in lane_run.py: under --smoke it takes exactly the seed SMOKE_SEED names (a11_relay_exam.py:157-159) and
    hands the same number to the trainer as --training-seed (:44), where the registry knows 90001 and 90002 only. So SMOKE_SEED names our seed, and
    only while the trainer's arguments are put together it is 90001 again. Scenes and starts come from the scene seed alone (base.cfg.seed)."""
    if program.SMOKE_SEED != 90001 or seed in program.FORBIDDEN_SEEDS or program.PHASES["handover"] != ("handover", 64):
        raise SystemExit("point_run: not the program this change was written for")
    own_switches, own_evaluate = program.switches, program.evaluate

    def switches(*args, **kw):
        program.SMOKE_SEED = 90001
        try:
            return own_switches(*args, **kw)
        finally:
            program.SMOKE_SEED = seed

    def traced(act, wrapped, base, torch, phases, *rest):
        relay = base._a11.relay
        geometry = sys.modules[type(relay).__module__]
        if (rest[0] != seed or relay.name != KINDS[kind] or relay.kind != "axis" or tuple(phases) != (kind,) or relay.starts != "handover" or geometry.LEAD_M != 4.0
                or geometry.MIX["lane"] != (("near_gate", 0.4), ("mid_lane", 0.3), ("handover", 0.3)) or geometry.NEAR_GATE_M["lane"] != (2.0, 5.0)
                or geometry.HANDOVER_DEG["train"] != (0.0, 45.0) or geometry.LAP_RADIUS_M != 21.8 or float(base.cfg.ray_max_range_m) != 30.0):
            raise RuntimeError("point_run: not the program this change was written for")
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        import follow_line                        # beside this file; numpy only after the simulator has started, as before
        import numpy as np
        geometry.HANDOVER_DEG["near_gate"] = geometry.HANDOVER_DEG["train"]                    # only so that Relay.summary() knows the name
        draw_of_the_tree, book = relay.draw_starts, install(relay, base, geometry, follow_line, np, torch, lead_m, rays_mode == "masked")

        def draw_starts(ids, ordinals, scenarios, starts, yaws):
            if kind == "formal":
                return draw_of_the_tree(ids, ordinals, scenarios, starts, yaws)
            mix, was, relay.starts, geometry.MIX["lane"] = geometry.MIX["lane"], relay.starts, "train", ((kind, 1.0),)
            try:
                return draw_of_the_tree(ids, ordinals, scenarios, starts, yaws)
            finally:
                relay.starts, geometry.MIX["lane"] = was, mix
        rec, mark = Recorder(base, torch, kind), relay.mark
        first = {}

        def marked(pose, velocity):
            out = mark(pose, velocity)
            rec.safe(rec.tick, pose, velocity)
            return out

        def acted(obs):
            if not first:
                first.update({k: list(book[k]) for k in ("way_m", "arc_m", "arcs", "place0_m")})
            out = act(obs) if speed_mode == "free" else slowed(act(obs), relay, book)
            rec.safe(rec.decision, obs, out)      # the command that is carried out
            return out
        relay.draw_starts, relay.mark = draw_starts, marked
        got = own_evaluate(acted, wrapped, base, torch, phases, *rest)
        relay.mark = mark
        rows = got[kind]["rows"]
        for r in rows:                            # seconds the row had: its limit less what was on the clock at the start
            r["left_s"] = r["limit_s"] - (rec.clock[r["row"]] if rec.clock else float("nan"))
        rec.safe(rec.write, rows, dict(first, lead_m=lead_m, rays=rays_mode, speed=speed_mode, d0_m=D0_M, most_decisions=most))
        print("TRAJ-RECORD %s %s: DIAGNOSIS ONLY, NOT A SCORE" % (kind, rec.fault or "written"), flush=True)
        return got
    program.SMOKE_SEED, program.SMOKE_DECISIONS = seed, most
    program.PHASES[kind] = ("handover" if kind == "formal" else kind, 64)
    program.switches, program.evaluate = switches, traced


if __name__ == "__main__":
    import a11_relay_exam as program
    wrap(program)
    print("FOPOINT %s, lead %.1f m, rays %s, speed %s, scene seed %d; the trainer is built with smoke seed 90001 as always" % (kind, lead_m, rays_mode, speed_mode, seed), flush=True)
    raise SystemExit(program.main())
