"""Drive the REAL HazardNavEnv of one tree on the tree's own stubbed Isaac Lab (CPU) and write everything it produced.
usage: python -B env_probe.py <tree> <task> <out.pt>      (the start variant comes from the environment, as in the exam)"""
import importlib.util
import json
import sys
from pathlib import Path
sys.dont_write_bytecode = True
import torch

tree, task, out = Path(sys.argv[1]).resolve(), sys.argv[2], sys.argv[3]
torch.set_num_threads(1)
folder = tree / "tasks" / "hazard_nav"
sys.path.insert(0, str(folder))
import journal_test_support as S  # noqa: E402
S.install_isaaclab_stubs()
F = S.load_family()
SEED, N = 11002, 6
cfg = S.journal_cfg(F, task, "blueboat_v2", tokens=(), seed=SEED, num_envs=N,
                    pool=S.admitted_pool(F, task, "blueboat_v2", num_envs=N, episodes=(0, 1), seed=SEED))
env = S.make_env(F, cfg)


def snap(x, depth=0):
    if isinstance(x, torch.Tensor):
        return x.detach().clone()
    if isinstance(x, (bool, int, float, str, type(None))):
        return x
    if isinstance(x, (list, tuple)):
        return [snap(y, depth + 1) for y in x]
    if isinstance(x, dict):
        return {str(k): snap(y, depth + 1) for k, y in x.items()}
    return str(type(x).__name__)


def state():
    own = {k: snap(x) for k, x in vars(env).items() if isinstance(x, torch.Tensor)}
    own.update({"robot." + k: snap(x) for k, x in vars(env.robot.data).items() if isinstance(x, torch.Tensor)})
    own.update({"twin." + k: snap(x) for k, x in vars(env._journal_twin).items() if isinstance(x, torch.Tensor)})
    own["scenarios"] = [json.dumps(s.summary(), sort_keys=True) for s in env._journal_scenarios]
    own["hashes"] = snap(env._journal_family_hash)
    return own


obs, _ = env.reset()
log = {"obs0": snap(obs["policy"]), "state0": state(), "steps": []}
for k in range(12):
    if k == 8:
        env._journal_twin.deadline[:] = 10 * F.plans.CONTROL_DT_S      # all rows finish and start their next question
    o, r, te, tr, _ = env.step(torch.tensor([[0.8, 0.3 * (-1) ** (k + i)] for i in range(N)], dtype=torch.float32))
    log["steps"].append([snap(o["policy"]), snap(r), snap(te), snap(tr)])
log["state1"] = state()
log["records"] = [json.dumps(r, sort_keys=True, default=str) for r in env.journal_completed_records]
torch.save(log, out)
print("ok", sum(r != "null" for r in log["records"]))
