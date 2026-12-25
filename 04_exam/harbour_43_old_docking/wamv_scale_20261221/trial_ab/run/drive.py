"""The trial itself (run machine, Isaac): the tree's ORIGINAL evaluator (env, referee, episode grid, certificate) with
the learned agent's action replaced by the splice controller.

python -B drive.py --setup setup.json --tree <sim tree> --trial A|F1|F2|F3 --log episodes.jsonl -- <eval_v6_frozen
arguments>
[--rounds 2] (trial A only; default 1): every env plays its episodes 0 and 1 one after the other (evaluator --episodes =
2 x envs).  The evaluator resets an env when its episode ends, as always; here the env then gets a NEW, unused episode
object (controller, tracker, adapters), so nothing of the finished one can be carried over.  The policies are stateless.

The evaluator's certificate still names the --checkpoint it was given: it is NOT that policy's certificate (the log
says which trial drove).  Nothing of the tree is edited."""
import json
import runpy
import sys
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
import hooks  # noqa: E402

import numpy as np  # noqa: E402


class Driver:
    def __init__(self, setup, trial_key, log_path, rounds=1):
        from splice import config as C, policy_io as P, runsetup as R
        self.trial, self.rounds = trial_key, int(rounds)
        if self.rounds not in (1, 2) or (self.rounds != 1 and trial_key != "A"):
            raise ValueError("--rounds is 1, or 2 for trial A")
        self.geom = R.geometry_from(setup)
        self.hull = np.asarray(setup["hull"])
        self.setup, self.R, self.C, self.P = setup, R, C, P
        self.log = open(log_path, "x", encoding="utf-8")
        self.env = None
        self.episodes = None
        self.written = set()
        self.planner = None

    def build(self):
        from splice import trial as T
        base = self.env.unwrapped
        policies = {t: self.P.TorchRunner(p) for t, p in self.setup["checkpoints"].items()}
        chosen = self.setup.get("docking_policy")
        if chosen is not None and policies["docking"].sha256 != chosen["sha256"]:
            raise RuntimeError("the docking checkpoint is not the one of the setup file")
        if self.setup.get("chain") is not None and {t: p.sha256 for t, p in policies.items()} != self.setup["chain_sha256"]:
            raise RuntimeError("the three checkpoints are not those of chain %s" % self.setup["chain"])

        def new_episode():
            adapters = self.R.make_adapters(self.trial, self.geom, self.hull, policies,
                                            self.setup.get("dock_hide_rays_behind_x"),
                                            self.setup.get("exit_hide_rays_ahead_x"))
            return (T.HarbourEpisode(self.geom, adapters) if self.trial == "A"
                    else T.FortressEpisode(self.trial, adapters, self.hull))

        n = int(base.num_envs)
        self.episodes = [new_episode() for _ in range(n)]
        self.waiting = [[new_episode() for _ in range(self.rounds - 1)] for _ in range(n)]
        self.round, self.start = [0] * n, [None] * n
        if self.trial in ("F2", "F3"):
            self.planner = self.make_planner(base)
        self.origins = base.scene.env_origins[:, :2].detach().cpu().numpy().astype(np.float64)

    @staticmethod
    def make_planner(base):
        """The classical memory-map planner, as classical_planner_pid builds it; only its route is used."""
        import classical_planner_pid as cp
        import journal_controllers as jc
        vessel = str(base.cfg.vehicle)
        scale = jc.length_scale(vessel)
        planner = cp.JournalMemoryPlannerController(
            base, replan_every=60, waypoint_spacing_m=2.0 * scale, accept_radius_m=1.0 * scale,
            plan_cell_m=0.25 * scale, ladder=cp.journal_memory_ladder(vessel), gains=jc.load_gains(vessel),
            max_range_m=jc.ray_max_range(base.cfg), vessel=vessel)
        planner.mode = "goal"          # the centre only: never the env's gate waypoints
        return planner

    def act(self):
        import torch
        from splice.adapter import HarbourState, RayFan
        if self.episodes is None:
            self.build()
        base = self.env.unwrapped
        if self.planner is not None:
            self.planner.act()         # updates the ray memory and replans; the action is thrown away
        est = base.journal_estimate
        pos = est.position.detach().cpu().numpy().astype(np.float64)
        vel = est.velocity.detach().cpu().numpy().astype(np.float64)
        rays = est.rays.detach().cpu().numpy().astype(np.float64)
        q = base.robot.data.root_link_pose_w[:, 3:7].detach().cpu().numpy().astype(np.float64)
        yaw = np.arctan2(2.0 * (q[:, 0] * q[:, 3] + q[:, 1] * q[:, 2]), 1.0 - 2.0 * (q[:, 2] ** 2 + q[:, 3] ** 2))
        ticks = base.episode_length_buf.detach().cpu().numpy()
        phase = base.phase.detach().cpu().numpy() if self.trial == "A" else None
        gates = base._oracle.gate_passed() if self.trial == "A" else None
        gates = None if gates is None else np.asarray(gates.detach().cpu() if hasattr(gates, "detach") else gates)
        fan = RayFan(int(base.cfg.ray_count), float(base.cfg.ray_max_range_m), 0.0)
        actions = np.zeros((int(base.num_envs), self.C.ACTION_DIM), np.float32)
        for i, ep in enumerate(self.episodes):
            if i in self.written:
                continue
            state = HarbourState(tick=int(ticks[i]), pos_xy=pos[i], yaw=float(yaw[i]), body_vel=vel[i], rays=rays[i],
                                 ray_fan=fan, stage_flag=0 if phase is None else int(phase[i]))
            if self.rounds > 1 and self.start[i] is None:
                self.start[i] = {"tick": state.tick, "x": float(pos[i, 0]), "y": float(pos[i, 1]), "yaw_rad": float(yaw[i]),
                                 "speed_mps": state.speed(), "stage_flag": state.stage_flag}
            if self.trial == "A":
                actions[i] = ep.step(state, oracle_gate=gates[i, 2])
            elif self.planner is None:
                actions[i] = ep.step(state)
            else:
                plan = self.planner.plans[i]
                actions[i] = ep.step(state, plan=None if plan is None else plan - self.origins[i],
                                     wp_index=int(self.planner.wp_index[i]))
        return torch.as_tensor(actions, device=base.device)

    def finish(self, env_index, outcome):
        from splice import trial as T
        env_index = int(env_index)
        if self.episodes is None or env_index in self.written:
            return
        if self.rounds > 1 and int(outcome["ep"]) != self.round[env_index]:
            raise RuntimeError("env %d finished episode %s, the driver played %d" % (env_index, outcome["ep"], self.round[env_index]))
        rec = T.episode_record(self.trial, env_index, self.episodes[env_index], outcome)
        rec["scenario_hashes"] = outcome.get("scenario_hashes")
        if self.setup.get("docking_policy") is not None:
            rec["docking_policy_sha256"] = self.setup["docking_policy"]["sha256"]
        if self.setup.get("chain") is not None:                 # the formal exam: which chain drove, all three checkpoints
            rec["chain"], rec["chain_sha256"] = self.setup["chain"], self.setup["chain_sha256"]
        if self.rounds > 1:
            rec["start"] = self.start[env_index]
        self.log.write(json.dumps(rec, default=str) + "\n")
        self.log.flush()
        if self.waiting[env_index]:
            self.episodes[env_index] = self.waiting[env_index].pop(0)
            self.round[env_index] += 1
            self.start[env_index] = None
        else:
            self.written.add(env_index)


def main():
    own, rest = sys.argv[1:sys.argv.index("--")], sys.argv[sys.argv.index("--") + 1:]
    opt = dict(zip(own[::2], own[1::2]))
    setup = json.loads(Path(opt["--setup"]).read_text(encoding="utf-8"))
    driver = Driver(setup, opt["--trial"], opt["--log"], int(opt.get("--rounds", 1)))
    import gymnasium
    make = gymnasium.make

    def capturing_make(*a, **k):
        driver.env = make(*a, **k)
        return driver.env

    gymnasium.make = capturing_make

    def patch_ppo(ppo):
        ppo.load = lambda self, path: None          # the env's own network is never used

        def act(self, states, *a, **k):
            actions = driver.act()
            return actions, None, {"mean_actions": actions}

        ppo.act = act

    def patch_cert(cert_class):
        finish = cert_class.finish_episode

        def finish_and_log(self, env, record):
            result = finish(self, env, record)          # the original referee's verdict of this episode
            driver.finish(env, result)
            return result

        cert_class.finish_episode = finish_and_log

    hooks.after_import("skrl.agents.torch.ppo.ppo", "PPO", patch_ppo)
    hooks.after_import("cert_v3", "CertificateRun", patch_cert)
    script = Path(opt["--tree"]) / "scripts" / "eval_v6_frozen.py"
    sys.path.insert(0, str(script.parent))
    sys.argv = [str(script)] + rest
    runpy.run_path(str(script), run_name="__main__")


if __name__ == "__main__":
    main()
