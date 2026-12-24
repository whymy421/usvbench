"""A11 stages 1-3 on the harbour-mission journal env (spec 11 'fortress, harbour: only the skeleton'; spec 18, 2026-11-26
night: the harbour progress p). Engine: tasks/_shared/a11_family.py. Built by HarborMissionEnv._journal_init only when
an env-side A11 switch is not old (else env._a11 is None).

Carried (ppo_vnext_a11.CARRIES['harbor_mission']): rw_terminal tiers5, obs_clock, rw_progress_amp, rw_progress_clawback
(A11 v6, spec 18), rw_time_cost, rw_obstacle, rw_astern, rw_circle, rw_astern_event (spec 17), obs_speed_norm,
obs_yawrate_norm.
  * tiers5 takes back the old SUCCESS and FAILURE terms only: the dock pay (version 1: reward_dock_conjunction every
    tick of the stage-2 conjunction; version 2: reward_dock_conjunction x required hold steps x the change of the hold
    fraction) and the collision terms (version 1: contact entry penalty + dwell penalty; version 2: the failure
    charge -P on the failure step).
  * rw_progress_amp vnext (spec 18; RESULT_a11_astern_event_harbour_p_20261126.md): Phi = 20 p with the harbour p below;
    OUT of the bound reward (both reward versions, recomputed exactly as the bound reward computes them): the old
    progress (reward_progress_scale x the step's potential change: version 1 the x-only stage potential, version 2 the
    metres to the active target), the milestone bonuses (reward_milestone_bonus per latch edge m1 / m2 / m3) and the
    stage bonus (reward_stage_goal_bonus + reward_stage_time_bonus x remaining fraction on the success latch) - spec
    18.5 'old per-metre progress, milestone and stage-entry bonuses all removed'. Without the switch they stay (the
    old skeleton).
  * rw_obstacle: old = the quadratic clearance barrier and the per-ray log proximity term (both in the reward);
    new = spec 5.2 over the detected disks (static / appearing: first hit of a reward ray; D7: visible).
  * time cost h = 1 except in the stage-2 dock conjunction (settled in the berth); circling: the progressed length is
    minus the distance to the active target of the mission automaton (gate midpoint / transit exit / berth point),
    a new target restarts the record; the dock conjunction rows are excluded (unchanged by spec 18: the circling
    measure of the abnormal TIER does not depend on a reward switch).
  * obs_speed_norm / obs_yawrate_norm: the kinematic numbers 3..5 of the 49-number journal observation.

Spec 18 harbour progress p (every number in the env-local frame, float64):
  legs (the task's own targets, = the reward-v2 / observation target sequence): 0 start -> departure gate 1,
      1 -> departure gate 2, 2 -> transit exit gate, 3 -> berth point; 4 = mission complete (the oracle's success).
      Spec 18.1 names three phases (departure, transit, berth); the departure phase has two ordered gates, so it is
      split into legs 0 and 1 at departure gate 1 (its interval = legs 0 + 1, each by its own reference length).
  intervals (18.1): leg k owns [lo_k, lo_k + w_k], w_k = L_k / sum L, L_k = the straight reference length of the leg
      (spawn -> gate-1 midpoint -> gate-2 midpoint -> transit-exit midpoint -> berth point); spawn phase 2 (isolated
      dock): leg 3 only, w_3 = 1.
  in-leg progress (18.2): q = clip(1 - d / d0, 0, 1), d = the distance to the leg's target: a gate = its passable
      opening (the segment midpoint +- half width along the gate line), the berth = the berth point; STRAIGHT-LINE
      distance, flagged 'distance field NOT used' (未用距离场): the harbour env has no obstacle-avoiding distance field
      (its legacy route record keeps one geodesic LENGTH per layout, no field). d0 = d at the leg's start.
  leg switch (18.3): ONLY when the mission automaton itself records a valid pass (oracle gate times / transit time /
      success latch, mirrored as env.phase and env._exit_gate_progress): on that tick p = lo of the new leg (the
      interval boundary) and the new leg's d0 = the distance from the ACTUAL position after the pass.
  berth leg (18.4): p = lo_3 + 0.8 w_3 q by distance; the last 20 % of the leg's interval only when the task confirms
      the berth (entered, aligned, slow, held: the oracle success latch, hold_s = 5 s on the journal layouts): p = 1.
  waiting (18.5): p does not change, so the potential pays only its (gamma - 1) Phi drift.
  p is clipped to [0, 1] (spec 16.1).
"""
from __future__ import annotations

import torch

from .._shared import a11_family as F

HOLD_FRACTION = 0.2                      # spec 18.4: the last 20 % of the berth leg's interval
LEGS = 4                                 # legs 0..3; 4 = complete
DISTANCE_BASIS = ("straight line to the leg target (gate opening segment / berth point); distance field NOT used "
                  "(未用距离场): the harbour env has no obstacle-avoiding distance field")
PROGRESS_RULE = ("spec 18: p = lo_k + w_k q (berth leg: lo_3 + 0.8 w_3 q, p = 1 at the oracle's confirmed berth), "
                 "q = clip(1 - d / d0, 0, 1), w_k = straight reference length share (spawn -> gate 1 -> gate 2 -> "
                 "transit exit -> berth point), leg switch only on the oracle's valid pass with p = the interval "
                 "boundary and d0 = the distance from the actual pass position")


class A11Harbour(F.A11Family):
    carrier = "harbor_mission"
    d7_slot_offset = 0                   # one storage: D7 slot s is column s

    def __init__(self, env, switches):
        super().__init__(env, switches)
        n, device = self.n, self.device
        self.target_id = torch.full((n,), -1, dtype=torch.long, device=device)
        f64 = dict(dtype=torch.float64, device=device)
        # spec 18 state (allocated always; used only with rw_progress_amp vnext)
        self.hb_lo = torch.zeros((n, LEGS + 1), **f64)
        self.hb_w = torch.zeros((n, LEGS + 1), **f64)
        self.hb_a = torch.zeros((n, 3, 2), **f64)          # gate opening endpoints (env-local)
        self.hb_b = torch.zeros((n, 3, 2), **f64)
        self.hb_berth = torch.zeros((n, 2), **f64)
        self.hb_leg = torch.zeros(n, dtype=torch.long, device=device)
        self.hb_d0 = torch.ones(n, **f64)
        self.hb_ref = torch.zeros((n, LEGS), **f64)          # reference lengths (record)
        self.hb_switches = 0
        self.hb_switch_jump_max = 0.0                        # max |p(switch tick) - p(previous tick)| (record)
        self.hb_d_now = torch.zeros(n, **f64)

    # ------------------------------------------------------------ geometry
    def reset_geometry(self, ids, geometry):
        self.target_id[ids] = -1
        if not self.progress_on:
            return
        env = self.env
        hj = env._hj
        for i in torch.as_tensor(ids).reshape(-1).tolist():
            layout = env._jlayouts[i]
            sx, sy, _ = hj.spawn_pose(layout, env._jspawn_phase)
            spawn = torch.tensor((float(sx), float(sy)), dtype=torch.float64)
            mid = torch.as_tensor(env._jgate_mid[i, :3], dtype=torch.float64)
            nrm = torch.as_tensor(env._jgate_nrm[i, :3], dtype=torch.float64)
            half = torch.as_tensor(env._jgate_half[i, :3], dtype=torch.float64)
            tangent = torch.stack((-nrm[:, 1], nrm[:, 0]), dim=-1)
            berth = torch.tensor([float(v) for v in layout.extras["berth"]["center_xy"]], dtype=torch.float64)
            if int(env._jspawn_phase) == 2:
                ref = torch.tensor((0.0, 0.0, 0.0, float(torch.linalg.vector_norm(berth - spawn))),
                                   dtype=torch.float64)
                leg, d0 = 3, float(torch.linalg.vector_norm(berth - spawn))
            else:
                pts = torch.stack((spawn, mid[0], mid[1], mid[2], berth))
                ref = torch.linalg.vector_norm(pts[1:] - pts[:-1], dim=-1)
                leg = 0
                d0 = float(_segment_distance(spawn.view(1, 2), (mid[0] - half[0] * tangent[0]).view(1, 2),
                                             (mid[0] + half[0] * tangent[0]).view(1, 2))[0])
            total = float(ref.sum())
            if not total > 0.0:
                raise F.A.A11Error("harbour progress: row %d has a zero reference route" % i)
            w = torch.zeros(LEGS + 1, dtype=torch.float64)
            w[:LEGS] = ref / total
            lo = torch.zeros(LEGS + 1, dtype=torch.float64)
            lo[1:] = torch.cumsum(w[:LEGS], dim=0)
            lo[LEGS] = 1.0
            dev = self.device
            self.hb_w[i] = w.to(dev)
            self.hb_lo[i] = lo.to(dev)
            self.hb_ref[i] = ref.to(dev)
            self.hb_a[i] = (mid - half.unsqueeze(-1) * tangent).to(dev)
            self.hb_b[i] = (mid + half.unsqueeze(-1) * tangent).to(dev)
            self.hb_berth[i] = berth.to(dev)
            self.hb_leg[i] = leg
            self.hb_d0[i] = max(d0, 1.0e-9)

    # ------------------------------------------------------------ spec 18 progress
    def _leg_now(self):
        env = self.env
        phase = env.phase.to(device=self.device, dtype=torch.long)
        exit_progress = env._exit_gate_progress.to(device=self.device, dtype=torch.long)
        return torch.where(phase == 0, exit_progress.clamp(min=0, max=1), (phase + 1).clamp(max=LEGS))

    def _leg_distance(self, pos, leg):
        rows = torch.arange(self.n, device=self.device)
        gate = leg.clamp(max=2)
        to_gate = _segment_distance(pos, self.hb_a[rows, gate], self.hb_b[rows, gate])
        to_berth = torch.linalg.vector_norm(pos - self.hb_berth, dim=-1)
        d = torch.where(leg <= 2, to_gate, to_berth)
        return torch.where(leg >= LEGS, torch.zeros_like(d), d)

    def harbour_p(self):
        env = self.env
        pos = (env.robot.data.root_link_pose_w[:, :2].to(torch.float64)
               - env.scene.env_origins[:, :2].to(torch.float64)).to(self.device)
        leg = self._leg_now()
        d = self._leg_distance(pos, leg)
        switched = leg != self.hb_leg
        self.hb_d0 = torch.where(switched, d.clamp_min(1.0e-9), self.hb_d0)
        self.hb_leg = leg
        self.hb_d_now = d
        q = torch.clamp(1.0 - d / self.hb_d0, min=0.0, max=1.0)
        rows = torch.arange(self.n, device=self.device)
        lo, w = self.hb_lo[rows, leg], self.hb_w[rows, leg]
        share = torch.where(leg == 3, torch.full_like(q, 1.0 - HOLD_FRACTION), torch.ones_like(q))
        p = torch.where(leg >= LEGS, torch.ones_like(q), lo + w * share * q)
        p = torch.clamp(p, min=0.0, max=1.0)
        if bool(switched.any()):
            self.hb_switches += int(switched.sum())
            jump = (p - self.p_now.to(p.dtype)).abs()[switched & (leg < LEGS)]
            if jump.numel():
                self.hb_switch_jump_max = max(self.hb_switch_jump_max, float(jump.max()))
        return p

    # ------------------------------------------------------------ family hooks
    def outcome(self, i):
        result = self.env._oracle.last_completed[i]
        success = bool(result.episode_success)
        return success, (float(result.time_to_success) if success else None)

    def before_inner(self):
        env = self.env
        return {"contact_prev": env._contact_prev.clone(), "f_prev": env._jdock_f_prev.clone()}

    def old_terminal(self, snap):
        env, cfg = self.env, self.env.cfg
        active = env._phase_at_step_start < 3
        if env._jreward_version == 2:
            hold_fraction = torch.clamp(env.hold_timer / float(cfg.required_hold_time_s), min=0.0, max=1.0)
            dock = cfg.reward_dock_conjunction * float(env.required_hold_steps) * (hold_fraction - snap["f_prev"])
            contact = -cfg.reward_contact_entry_penalty * env._jfailure_now.float()
        else:
            _, _, _, conjunction = env._dock_state()
            dock = cfg.reward_dock_conjunction * (active & (env._phase_at_step_start == 2) & conjunction).float()
            contact_now = env._clearance() < 0.0
            entry = active & contact_now & ~snap["contact_prev"]
            contact = (-cfg.reward_contact_entry_penalty * entry.float()
                       - cfg.reward_contact_dwell_penalty * (active & contact_now).float())
        return (dock + contact).to(torch.float64)

    def old_progress(self, snap):
        """Spec 18.5: the bound reward's old progress + milestone bonuses + stage bonus (both versions; the bound
        reward's own formulas and inputs: the step-start stage / gate index / potential of _journal_pre_physics_step,
        the latches mirrored by _journal_get_dones)."""
        env, cfg = self.env, self.env.cfg
        reward_phase = env._phase_at_step_start
        active = reward_phase < 3
        xy = env._journal_com_xy()
        if env._jreward_version == 2:
            potential = env._journal_target_potential(xy, reward_phase, env._exit_progress_at_step_start)
        else:
            potential = env._phase_potential(xy, reward_phase)
        progress = torch.where(active, potential - env._potential_at_step_start, torch.zeros_like(potential))
        edges = ((env._m1 & ~env._m1_at_step_start).float() + (env._m2 & ~env._m2_at_step_start).float()
                 + (env._m3 & ~env._m3_at_step_start).float())
        remaining_fraction = torch.clamp(
            (env.max_episode_length - env.episode_length_buf.float()) / max(float(env.max_episode_length), 1.0),
            min=0.0, max=1.0)
        stage = env._stage_goal_entry_this_step.float() * (cfg.reward_stage_goal_bonus
                                                           + cfg.reward_stage_time_bonus * remaining_fraction)
        out = cfg.reward_progress_scale * progress + cfg.reward_milestone_bonus * edges + stage
        return out.to(device=self.device, dtype=torch.float64)

    def old_obstacle(self, snap):
        env, cfg = self.env, self.env.cfg
        active = env._phase_at_step_start < 3
        clearance = env._clearance()
        proximity = torch.clamp((cfg.safe_clearance_m - clearance) / cfg.safe_clearance_m, min=0.0, max=1.0)
        barrier = cfg.reward_clearance_scale * env.control_step_s * proximity.square()
        rays = env._ray_ranges_m()
        cap = cfg.safe_clearance_m + cfg.half_beam_m
        prox = (-cfg.reward_prox_scale * env.control_step_s
                * torch.log(rays.clamp(cfg.prox_ray_floor_m, cap) / cap).mean(dim=-1)) * active.float()
        return (-barrier - prox).to(torch.float64)

    def _settled(self):
        env = self.env
        _, _, _, conjunction = env._dock_state()
        return (conjunction & (env.phase == 2)).to(self.device)

    def progress_now(self):
        env = self.env
        phase = env.phase
        exit_progress = env._exit_gate_progress
        target = env._journal_reward_target(phase, exit_progress)
        distance = torch.norm(target - env._journal_com_xy(), dim=-1).to(torch.float64)
        target_id = (phase.to(torch.long) * 3 + exit_progress.to(torch.long).clamp(min=0, max=2)).to(self.device)
        restart = target_id != self.target_id
        self.target_id = target_id
        p = self.harbour_p() if self.progress_on else None
        return {"p": p, "progressed_m": -distance, "excluded": self._settled(), "restart": restart}

    def navigating(self):
        return ~self._settled()

    def obstacle_h(self):
        env = self.env
        pose = env.robot.data.root_link_pose_w
        yaw = F.yaw_of(pose[:, 3:7])
        forward = env._forward_2d().to(torch.float64)
        left = torch.stack((-forward[:, 1], forward[:, 0]), dim=-1)
        cosine = torch.cos(env._ray_angles).view(1, -1, 1).to(torch.float64)
        sine = torch.sin(env._ray_angles).view(1, -1, 1).to(torch.float64)
        directions = cosine * forward.unsqueeze(1) + sine * left.unsqueeze(1)
        point = env._jd7_point_slots.view(1, -1).expand_as(env.obstacle_active)
        seen = env.obstacle_active | env._d7_visible
        centers = env.obstacle_centers.to(torch.float64)
        radii = env.obstacle_radii.to(torch.float64)
        hit = F.TM.first_hit_mask(pose[:, :2].to(torch.float64), directions, centers, radii,
                                  float(env.cfg.ray_max_range_m), seen & ~point)
        detected = hit | (env._d7_visible & point)
        velocity = torch.zeros(centers.shape, dtype=torch.float64, device=self.device)
        rows = (env._d7_visible & detected & point).any(dim=-1).nonzero().flatten().tolist()
        velocity = self.d7_velocities(velocity, rows, centers.shape[1])
        return self.obstacle_intensity(pose[:, :2].to(torch.float64), yaw, centers, radii, velocity, detected)

    def summary(self):
        out = super().summary()
        out["stage3"]["harbour_progress"] = (
            {"rule": PROGRESS_RULE, "distance_basis": DISTANCE_BASIS, "distance_field_used": False,
             "hold_fraction": HOLD_FRACTION, "leg_switches": self.hb_switches,
             "max_switch_jump_p": self.hb_switch_jump_max,
             "removed_old": "reward_progress_scale x potential change, milestone bonuses, stage bonus"}
            if self.progress_on else None)
        return out


def _segment_distance(p, a, b):
    """[n] distance from points p [n, 2] to the segments a -> b ([n, 2] each), float64."""
    e = b - a
    den = (e * e).sum(-1).clamp_min(1.0e-30)
    t = (((p - a) * e).sum(-1) / den).clamp(0.0, 1.0)
    return torch.linalg.vector_norm(p - (a + t.unsqueeze(-1) * e), dim=-1)


def build(env):
    return F.build(env, A11Harbour)


__all__ = ["A11Harbour", "HOLD_FRACTION", "DISTANCE_BASIS", "PROGRESS_RULE", "build"]
