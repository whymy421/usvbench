"""B01 (2026-11-26): every MPPI variant - the A07 heading / connected-scan family included - is capture-safe.

On the 5070 every v3-family cell failed at its first CUDA-graph capture: rollout() built the heading term's probe
offsets with torch.tensor(...) (a host-to-device copy, illegal while a stream captures). CPU stand-in for the capture
rule: CaptureGuardBackend (g9_fixtures.ReplayBackend) runs the captured step under a TorchDispatchMode that refuses
the ops a CUDA capture forbids or that sync the host:
  aten.lift_fresh / lift_fresh_copy  (torch.tensor / torch.as_tensor from host data),
  aten._local_scalar_dense            (.item(), bool(tensor), float(tensor): host sync).
Then, for every variant of mppi_g39_fix.VARIANTS selectable by USVBENCH_MPPI_VARIANT, both vessels (frozen
journal parameters, K / H reduced), modes goal / gates / hold / dock: graph replay and eager rollout bitwise equal
step by step (g9_fixtures.run_side_by_side), v3kr with a valid heading reference on one env.
The guard is shown to be live: a step that calls torch.tensor inside the capture is refused.
Run: python -B -m pytest -p no:cacheprovider scripts/tests_g9/test_g9_heading_capture.py -q
"""
from __future__ import annotations

import os
import sys

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pytest  # noqa: E402
from torch.utils._python_dispatch import TorchDispatchMode  # noqa: E402

import g9_fixtures as fx  # noqa: E402
from g9_fixtures import mc, torch  # noqa: E402
import mppi_g39_fix as g39  # noqa: E402

FORBIDDEN = ("aten.lift_fresh", "aten.lift_fresh_copy", "aten._local_scalar_dense")
MODES = ("goal", "gates", "hold", "dock")


class CaptureIllegal(RuntimeError):
    pass


class _Guard(TorchDispatchMode):
    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        name = str(func)
        if any(name == f or name.startswith(f + ".") for f in FORBIDDEN):
            raise CaptureIllegal("capture-illegal op inside the captured step: %s" % name)
        return func(*args, **(kwargs or {}))


class CaptureGuardBackend(fx.ReplayBackend):
    """ReplayBackend whose capture (and every replay) runs under the capture-rule guard."""

    def capture(self, fn):
        with _Guard():
            return super().capture(fn)

    def replay(self, handle):
        with _Guard():
            return super().replay(handle)


@pytest.fixture
def variant_env():
    old = os.environ.get(g39.VARIANT_ENV)

    def use(variant):
        os.environ[g39.VARIANT_ENV] = variant
    yield use
    if old is None:
        os.environ.pop(g39.VARIANT_ENV, None)
    else:
        os.environ[g39.VARIANT_ENV] = old


def test_guard_is_live():
    dynamics, params = fx.frozen("blueboat_v2", K=8, H=4)
    _eager, inner = fx.controllers(2, params, dynamics)
    graph = mc.CudaGraphMPPI(inner, backend=CaptureGuardBackend())
    original = inner.rollout

    def leaky(state, **kwargs):
        torch.tensor([1.0, 2.0])
        return original(state, **kwargs)
    inner.rollout = leaky
    with pytest.raises(mc.GraphCaptureError, match="capture-illegal op"):
        fx.call(graph, fx.make_inputs("goal", 2, 0))


@pytest.mark.parametrize("vessel", fx.VESSELS)
@pytest.mark.parametrize("variant", [v for v in g39.VARIANTS])
def test_every_variant_captures_and_matches_eager(variant, vessel, variant_env):
    variant_env(variant)
    dynamics, params = fx.frozen(vessel, K=16, H=6)
    flags = g39.variant_flags(variant)
    assert (params.w_heading_m_per_rad > 0.0) == bool(flags.get("heading", False))
    scale = mc.vessel_length_scale(vessel)
    for mode in MODES:
        eager, inner = fx.controllers(2, params, dynamics)
        if params.heading_reference:
            direction = torch.tensor([[0.6, 0.8], [1.0, 0.0]])
            valid = torch.tensor([True, False])
            eager.set_heading_reference(direction, valid)
            inner.set_heading_reference(direction, valid)
        graph = mc.CudaGraphMPPI(inner, backend=CaptureGuardBackend())
        fx.run_side_by_side(eager, graph, mode, 3, 2, scale=scale, resets=((1, [False, True], None),))
        assert graph.captured_graphs == 1 and graph.recaptures == 0, (variant, vessel, mode)
