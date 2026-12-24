"""Outside the code tree: runs one of the tree's programs unchanged with a hard cap on torch's own GPU memory.
python -B cap_run.py FRACTION SCRIPT.py [its arguments]   (current directory = the tree)
The cap is set right after the simulator app is up, before the environment is built. Nothing else is touched.
(= the fortress relay's cap_run.py of 12-23 for the trainer; the evaluator starts its app itself, so there AppLauncher is wrapped.)"""
import sys
from pathlib import Path

fraction, script = float(sys.argv[1]), Path(sys.argv[2]).resolve()
if not 0.0 < fraction <= 0.25 or script.name not in ("train_journal_ppo.py", "a11_eval_launch.py"):
    raise SystemExit("cap_run: REFUSED")
sys.path.insert(0, str(script.parent))
sys.argv = [str(script)] + sys.argv[3:]

# fewer worker threads and no multi-GPU renderer: about 250 MB less committed memory; nothing about physics or the task
KIT = ("--/plugins/carb.tasking.plugin/threadCount=8 --/plugins/omni.tbb.globalcontrol/maxThreadCount=8 "
       "--/renderer/multiGpu/enabled=false --/renderer/multiGpu/autoEnable=false")
if any(a.startswith("--kit_args") for a in sys.argv[1:]):
    raise SystemExit("cap_run: REFUSED: the command has its own --kit_args")


def cap(torch):
    torch.cuda.set_per_process_memory_fraction(fraction, 0)
    print("CAP-RUN torch memory fraction %.3f" % fraction, flush=True)


if script.name == "train_journal_ppo.py":
    import train_journal_ppo as program  # noqa: E402
    _start = program.isaac_backend

    def capped_backend(app_argv, device):
        backend = _start(list(app_argv) + ["--kit_args=" + KIT], device)
        cap(backend.torch)
        return backend

    program.isaac_backend = capped_backend
else:
    import a11_eval_launch as program  # noqa: E402
    import gymnasium  # noqa: E402,F401  (the evaluation launcher imports it before the evaluator, too)
    from isaaclab.app import AppLauncher  # noqa: E402
    _init = AppLauncher.__init__

    def capped_init(self, launcher_args, **kwargs):
        launcher_args.kit_args = KIT                                  # the evaluator's parsed arguments; empty there (see above)
        _init(self, launcher_args, **kwargs)
        import torch
        cap(torch)

    AppLauncher.__init__ = capped_init
raise SystemExit(program.main())
