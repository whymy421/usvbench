"""What the policies of the joined fortress relay are given and what is written down (sheet RUN20261224-20). Used by whole_run.py only.
Nothing of the code tree is changed: build() makes subclasses of its splice classes (tasks/hazard_nav/a11_relay_splice.py) at run time.

  legs 0 and 1 (outer gate, corridor + inner gate)   reach 43 as in FOPOINT: the rounded line, the lead point LEAD_M ahead, the way left / D0_M. The
        code that does it is point_run.install itself, put on the splice's own two tracks. Rays: static pillars masked.
  leg 2 (centre)  kind A: the 12-11 fortress policy with the environment's own 44 numbers, untouched, pillars seen.
                  kind B: reach 43 goes on, masked: straight on the inner gate's axis from the end of leg 1's line to the centre (0, 0) and TAIL_M beyond, so
                  that the lead point stays ahead; number 2 = metres to the centre along the line / D0_M; both clocks start again at the takeover with the
                  segment's share of the course, the same rule as legs 0 and 1.
  masked  the environment's own ESTIMATED rays (its one estimate per tick), then every ray that does not end on a vessel (_d7_visible) or on the suddenly
          appearing obstacle (its own slot, once it is there) is set to exactly full range, as harbour hides its rays. A static pillar still stands in the way
          of what is behind it. Which ray ends on a moving object is read from the true scene, its length from the estimate. The fortress table has no
          moving object: there every masked ray is exactly full range, in the perception cells too.
  place   what the policies are given, where a boat is put on its line and when the next leg takes over come from env.journal_estimate only, as for PID and
          MPPI (journal_controllers.py:123-139); the bow is the true one for everyone. The states and crash places written down are true ones.
The referee, its clock, the limits and the collisions are the tree's."""
import collections
import math

import numpy as np
import torch

import follow_line as F
import point_run

LEAD_M, D0_M, KINDS = 2.5, point_run.D0_M, ("A", "B")
STATE = ("offset_m", "bow_off_axis_deg", "course_off_axis_deg", "speed_mps", "sway_mps", "yaw_rate_rps", "nearest_pillar_m")


def moving_only(env):
    """Slots the masked rays may see: vessels and the appearing obstacle, never a static pillar."""
    mask = env._d7_visible.clone()
    if getattr(env, "_appearing_bridge", None) is not None:
        slot = env._appearing_slot
        mask[:, slot] |= env.obstacle_active[:, slot]
    return mask


def masked_rays(env, obs):
    """Numbers 6 to 41 of the environment's own observation (estimated rays / full range) with everything but moving objects hidden. No estimate is made here."""
    rays, mask = obs[:, 6:42], moving_only(env)
    if not bool(mask.any()):
        return torch.ones_like(rays)
    moving, static = env._journal_rays(mask), env._journal_rays(env.obstacle_active & ~mask)
    return torch.where((moving < static).to(rays.device), rays, torch.ones_like(rays))


def build(tree, kind):
    """The namespace a11_relay_splice.Driver uses in place of the tree's module: Splice and summary."""
    if kind not in KINDS:
        raise ValueError("kind %r" % kind)
    RELAY = tree.RELAY
    RELAY.LEAD_M = LEAD_M                                                  # read by Relay.look only (Relay.summary: not used here)

    class Centre(tree.Track):
        """Kind B's third line. Relay.look is the tree's; way left as point_run.install."""

        def __init__(self, n, device):
            super().__init__(1, n, device)
            self.name, self.own_end = "centre", torch.zeros(n, dtype=torch.float64, device=device)

        def place_row(self, i, scene, zone, xy):
            a = scene.on_axis(1, scene.ends[1])
            line, length = F.with_tail(np.concatenate((a[None], F.straight(a, np.zeros(2)))))
            if len(line) > self.points.shape[1]:
                grown = self.points[:, -1:].repeat(1, len(line), 1)
                grown[:, :self.points.shape[1]] = self.points
                self.points = grown
            self.points[i] = torch.as_tensor(line[-1], dtype=torch.float64)
            self.points[i, :len(line)] = torch.as_tensor(line, dtype=torch.float64)
            ends = F.lengths(line)
            self.end[i], self.own_end[i] = float(ends[-1]), length
            legs = np.diff(line, axis=0)
            t = np.clip(((xy - line[:-1]) * legs).sum(-1) / np.maximum((legs ** 2).sum(-1), 1.0e-12), 0.0, 1.0)
            k = int(np.argmin(np.hypot(*(line[:-1] + t[:, None] * legs - xy).T)))
            self.place[i] = float(ends[k] + t[k] * (ends[k + 1] - ends[k]))

        def look(self, position):
            point, _ = super().look(position)
            return point, ((self.own_end - self.place) / D0_M).clamp(0.0, 1.0)

    class Splice(tree.Splice):
        def __init__(self, base, legs, hold, handover_by="true"):
            super().__init__(base, legs, hold, handover_by)
            if self.norms is None:
                raise ValueError("whole relay: single mode is the untouched program's")
            for track in self.tracks:
                point_run.install(track, base, RELAY, F, np, torch, LEAD_M, False)      # False: the rays are masked here, not in the environment
            self.kind, self.masked = kind, (0, 1) if kind == "A" else (0, 1, 2)
            z = lambda: torch.ones(self.n, dtype=torch.float64, device=self.device)  # noqa: E731
            self.third, self.t3, self.std3, self.ext3 = Centre(self.n, self.device), z(), z(), z()
            self.first_third, self.seen = None, None                        # control tick of the first takeover of the centre leg; the last inputs

        def believed(self, i):
            """Where row i's boat takes itself to be (the estimate its last observation was built from); after a reset it is there before the first look()."""
            return np.array([float(v) for v in self.env.journal_estimate.position[i]])

        def take(self, i, k, xy, zone):
            """The tree's, but for the place: it hands over the true one (a11_relay_splice.py:107, 168)."""
            super().take(i, k, self.believed(i), zone)

        def begin(self, i):
            super().begin(i)
            row, sc = self.rows[i], self.env._journal_scenarios[i]
            slots, scene = list(sc.static_slots), row["scene"]
            row["pillars"] = (np.asarray(sc.centers, dtype=np.float64)[slots], np.asarray(sc.radii, dtype=np.float64)[slots])
            share = (scene.length - scene.arcs[2]) / scene.length
            self.std3[i], self.ext3[i] = row["standard_s"] * share, row["limit_train_s"] * share

        def state(self, i, k, pose, velocity):
            """The true state of row i against the axis of gate k; written down only."""
            x, y, yaw = (float(v) for v in pose[i, :3])
            vx, vy, w = float(velocity[i, 0]), float(velocity[i, 1]), float(velocity[i, 5])
            p, n = self.rows[i]["scene"].axes[k]
            axis, speed = math.atan2(n[1], n[0]), math.hypot(vx, vy)
            gap = F.gaps(np.array([[x, y]]), np.array([yaw]), self.hull_np, *self.rows[i]["pillars"]).min()
            return {"tick": int(self.env.episode_length_buf[i]), "x": round(x, 4), "y": round(y, 4),
                    "offset_m": round(float(-n[1] * (x - p[0]) + n[0] * (y - p[1])), 4), "bow_off_axis_deg": round(math.degrees(RELAY.wrap(yaw - axis)), 2),
                    "course_off_axis_deg": round(math.degrees(RELAY.wrap(math.atan2(vy, vx) - axis)), 2) if speed > 1.0e-3 else 0.0, "speed_mps": round(speed, 4),
                    "sway_mps": round(-math.sin(yaw) * vx + math.cos(yaw) * vy, 4), "yaw_rate_rps": round(w, 4), "nearest_pillar_m": round(float(gap), 4)}

        def look(self):
            was = [None if r is None else (r["ordinal"], len(r["handovers"]), r["leg"]) for r in self.rows]
            super().look()
            pose = velocity = None
            for i, row in enumerate(self.rows):
                done, leg = (0, 0) if was[i] is None or was[i][0] != row["ordinal"] else was[i][1:]
                if len(row["handovers"]) == done and row["leg"] == leg:
                    continue
                if pose is None:
                    pose, velocity = self.env._journal_pose(self.env.robot.data, self.env.scene.env_origins), self.env.robot.data.root_com_vel_w
                if len(row["handovers"]) > done:                            # the line has just been crossed
                    row["handovers"][-1]["state"] = self.state(i, len(row["handovers"]) - 1, pose, velocity)
                if row["leg"] != leg:                                       # the next policy (kind B: the next line) takes over
                    row["handovers"][row["leg"] - 1]["state_at_takeover"] = self.state(i, row["leg"] - 1, pose, velocity)
                    if row["leg"] == 2:
                        self.t3[i] = float(self.env.episode_length_buf[i])
                        self.third.place_row(i, row["scene"], "handover", self.believed(i))
                        if self.first_third is None:
                            self.first_third = self.ticks

        def features(self, obs):
            out, env = super().features(obs), self.env
            if kind == "B":                                                 # as the tree's features() for its legs 0 and 1
                x = out[2] = out[2].clone()
                position, forward = env.journal_estimate.position.to(torch.float32), env._forward_2d()
                lead, way = self.third.look(env.journal_estimate.position)
                to_goal = lead.to(position) - position
                direction = to_goal / torch.norm(to_goal, dim=-1, keepdim=True).clamp_min(1.0e-6)
                x[:, 0:1] = torch.sum(forward * direction, dim=-1, keepdim=True)
                x[:, 1:2] = forward[:, 0:1] * direction[:, 1:2] - forward[:, 1:2] * direction[:, 0:1]
                x[:, 2] = way.to(position)
                t = (env.episode_length_buf.to(torch.float64) - self.t3) * self.a11.control_dt
                x[:, 42:44] = tree.A.clock_features(torch, t, self.std3, self.ext3).to(torch.float32).to(x)
            rays = masked_rays(env, obs)
            for k in self.masked:
                out[k][:, 6:42] = rays.to(out[k])
            self.seen = out
            return out

        def finish(self, i, result):
            out, row = super().finish(i, result), self.rows[i]
            out.update(kind=kind, hit=None)
            if out["termination_reason"] == "collision":                    # the place is at most one control tick (1/60 s) old
                scene, (at, radii) = row["scene"], row["pillars"]
                gap = F.gaps(np.array([row["last"][:2]]), np.array([row["last"][2]]), self.hull_np, at, radii)[0]
                k, far = int(gap.argmin()), np.hypot(*at.T)
                g = int(np.argmin([abs(far[k] - r) for r in scene.rings]))   # 0 outer, 1 inner wall
                wall = np.flatnonzero(np.abs(far - scene.rings[g]) <= np.abs(far - scene.rings[1 - g]))
                posts = wall[np.argsort(np.hypot(*(at[wall] - scene.axes[g][0]).T))[:2]]
                name = ("outer", "inner")[g]
                out["hit"] = {"segment": out["end_zone"], "what": "no pillar near" if gap[k] > 0.3 else name + (" gate post" if k in posts else " wall"),
                              "gap_m": round(float(gap[k]), 3), "pillar_xy": [round(float(v), 3) for v in at[k]], "speed_mps": round(row["last"][3], 3)}
            return out

    def summary(rows):
        out = tree.summary(rows)
        spread = lambda v: [round(float(np.percentile(v, q)), 3) for q in (0, 10, 50, 90, 100)]  # noqa: E731
        states = {}
        for k, name in enumerate(("gate->lane", "lane->centre")):
            for which in ("state", "state_at_takeover"):
                got = [r["handovers"][k][which] for r in rows if len(r["handovers"]) > k and which in r["handovers"][k]]
                states["%s %s" % (name, which)] = {"boats": len(got), **{c: spread([s[c] for s in got]) for c in STATE if got}}
        third = [r["handovers"][1]["state_at_takeover"] for r in rows if len(r["handovers"]) > 1 and "state_at_takeover" in r["handovers"][1]]
        out.update(kind=kind, lead_m=LEAD_M, d0_m=D0_M, states_min_10_50_90_max=states,
                   crashed_at=dict(collections.Counter("%s: %s" % (r["hit"]["segment"], r["hit"]["what"]) for r in rows if r["hit"])),
                   third_segment_outside_what_was_examined={           # the exam of segment 3: offset to 0.5 m, bow to 90 deg, no side speed, no yaw rate
                       "boats": len(third), "offset_over_0p5_m": sum(abs(s["offset_m"]) > 0.5 for s in third), "bow_over_45_deg": sum(abs(s["bow_off_axis_deg"]) > 45 for s in third),
                       "side_speed_over_0p1_mps": sum(abs(s["sway_mps"]) > 0.1 for s in third), "yaw_rate_over_0p1_rps": sum(abs(s["yaw_rate_rps"]) > 0.1 for s in third)},
                   limits_s={n: spread([r[n] for r in rows]) for n in ("standard_s", "limit_3p9_s", "limit_5p4_s")})
        return out

    class Module:
        pass
    Module.Splice, Module.summary = Splice, staticmethod(summary)
    return Module
