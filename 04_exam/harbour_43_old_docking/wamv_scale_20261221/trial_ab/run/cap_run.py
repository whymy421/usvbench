"""Runs one of the harbour splice's programs unchanged with a hard cap on torch's own GPU memory.
python -B cap_run.py FRACTION record_obs.py|drive.py|run_trial.py|wave_rebuild.py [its arguments]
record_obs.py and drive.py start the simulator through the tree's evaluator: AppLauncher is wrapped, the cap is set right after the
app is up, before the environment is built. run_trial.py is only its replay step, wave_rebuild.py has no simulator either (torch alone): the cap comes first.
(= pack_4090\\cap_run.py of the DK43S training, same simulator arguments; only the program names differ.)"""
import runpy
import sys
from pathlib import Path

fraction, script = float(sys.argv[1]), Path(sys.argv[2]).resolve()
if not 0.0 < fraction <= 0.25 or script.name not in ("record_obs.py", "drive.py", "run_trial.py", "wave_rebuild.py"):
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


if script.name in ("run_trial.py", "wave_rebuild.py"):
    if script.name == "run_trial.py" and "--replay-child" not in sys.argv:
        raise SystemExit("cap_run: REFUSED: only the replay step of run_trial.py")
    import torch  # noqa: E402
    cap(torch)
else:
    import gymnasium  # noqa: E402,F401  (both programs import it before the evaluator, too)
    from isaaclab.app import AppLauncher  # noqa: E402
    _init = AppLauncher.__init__

    def capped_init(self, launcher_args, **kwargs):
        launcher_args.kit_args = KIT                                  # the evaluator's parsed arguments; empty there (see above)
        _init(self, launcher_args, **kwargs)
        import torch
        cap(torch)

    AppLauncher.__init__ = capped_init
runpy.run_path(str(script), run_name="__main__")
