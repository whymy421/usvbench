"""Check 2, step 1 (run machine, Isaac): record what the ORIGINAL evaluator feeds one policy and what it gets back.

python -B record_obs.py --tree <code tree> --out F.npz --steps 300 -- <a11_eval_launch.py switches, --a11-script
<tree>/scripts/eval_v6_frozen.py, then the evaluator's own arguments>

The tree is not edited: skrl's PPO.act is wrapped in this process.  After `steps` calls the npz is written and the
process ends (no certificate is produced or needed); it is also written every SAVE_EVERY calls, so a run whose
episodes all end earlier leaves its last full block."""
import os
import runpy
import sys
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import hooks  # noqa: E402

SAVE_EVERY = 40       # calls between two writes of the npz (12-21: the reach run ended before 600 calls, nothing saved)


def main():
    own, rest = sys.argv[1:sys.argv.index("--")], sys.argv[sys.argv.index("--") + 1:]
    opt = dict(zip(own[::2], own[1::2]))
    out, steps = Path(opt["--out"]), int(opt["--steps"])
    if out.exists():
        raise SystemExit("REFUSE %s exists" % out)
    obs, act = [], []

    def patch(ppo):
        original = ppo.act

        def act_and_record(self, states, *a, **k):
            result = original(self, states, *a, **k)
            import numpy as np
            import torch
            mean = result[-1].get("mean_actions", result[0])
            obs.append(states.detach().cpu().numpy().astype(np.float32).copy())
            act.append(torch.clamp(mean, -1.0, 1.0).detach().cpu().numpy().astype(np.float32).copy())
            if len(obs) % SAVE_EVERY == 0 or len(obs) >= steps:       # short episodes (reach ~9 s) end before `steps`
                tmp = str(out) + ".tmp.npz"
                np.savez_compressed(tmp, obs=np.concatenate(obs), action=np.concatenate(act), num_envs=obs[0].shape[0],
                                    allow_tf32=bool(torch.backends.cuda.matmul.allow_tf32),
                                    matmul_precision=torch.get_float32_matmul_precision())
                os.replace(tmp, out)
                print("RECORDED %d steps -> %s" % (len(obs), out), flush=True)
                sys.stdout.flush()
            if len(obs) >= steps:
                os._exit(0)
            return result

        ppo.act = act_and_record

    hooks.after_import("skrl.agents.torch.ppo.ppo", "PPO", patch)
    launcher = Path(opt["--tree"]) / "scripts" / "a11_eval_launch.py"
    sys.path.insert(0, str(launcher.parent))
    sys.argv = [str(launcher)] + rest
    runpy.run_path(str(launcher), run_name="__main__")
    raise SystemExit("record ended before %d steps were seen" % steps)


if __name__ == "__main__":
    main()
