"""Run a function the first time a module attribute appears (skrl / cert_v3 are imported by the tree's own evaluator,
after the simulator starts; nothing of the tree is edited)."""
import builtins
import sys


def after_import(module_name, attribute, fn):
    real = builtins.__import__
    done = []

    def hooked(*args, **kwargs):
        out = real(*args, **kwargs)
        if not done:
            mod = sys.modules.get(module_name)
            obj = getattr(mod, attribute, None) if mod is not None else None
            if obj is not None:
                done.append(True)
                fn(obj)
        return out

    builtins.__import__ = hooked
    return done
