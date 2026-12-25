"""Frozen normaliser and frozen policy of a trained sub-policy (skrl PPO checkpoint), and the training record next to it.

Normaliser = skrl RunningStandardScaler in evaluation:  clip((x - mean) / (sqrt(var) + eps), -clip, +clip)  in float32
(skrl/resources/preprocessors/torch/running_standard_scaler.py; the agent yaml has state_preprocessor_kwargs null ->
epsilon 1e-8, clip_threshold 5.0).  Policy = GaussianMixin MLP 128-128-64 ELU, evaluation action = the mean, clipped to
[-1, 1] (agent yaml clip_actions True).  torch is imported only when a checkpoint is loaded.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

EPSILON = 1.0e-8
CLIP = 5.0


def sha256_file(path, block=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(block), b""):
            h.update(chunk)
    return h.hexdigest()


class FrozenNormalizer:
    """The checkpoint's state preprocessor, never updated."""

    def __init__(self, mean, variance, epsilon=EPSILON, clip=CLIP, backend="auto", device="cpu"):
        """backend: 'torch' (the evaluator's float32 ops: torch's float32 sqrt is NOT correctly rounded, numpy's is, so the
        two differ in the last bit), 'numpy', or 'auto' (torch when importable)."""
        self.mean = np.asarray(mean, dtype=np.float64).reshape(-1).copy()
        self.variance = np.asarray(variance, dtype=np.float64).reshape(-1).copy()
        if self.mean.shape != self.variance.shape:
            raise ValueError("normaliser mean %r / variance %r differ in shape" % (self.mean.shape, self.variance.shape))
        self.epsilon, self.clip = float(epsilon), float(clip)
        self._m32 = self.mean.astype(np.float32)
        self._s32 = np.sqrt(self.variance.astype(np.float32)) + np.float32(self.epsilon)
        self.backend = backend
        self._t = None
        if backend in ("auto", "torch"):
            try:
                import torch
                self._t = (torch, torch.as_tensor(self.mean, device=device).float(),
                           torch.sqrt(torch.as_tensor(self.variance, device=device).float()), device)
                self.backend = "torch"
            except ImportError:
                if backend == "torch":
                    raise
                self.backend = "numpy"

    @property
    def width(self):
        return int(self.mean.size)

    def __call__(self, obs):
        x = np.asarray(obs, dtype=np.float32).reshape(-1)
        if x.size != self.width:
            raise ValueError("observation has %d numbers, the frozen normaliser %d" % (x.size, self.width))
        if self._t is not None:
            torch, m, s, dev = self._t
            t = torch.as_tensor(x, device=dev)
            return torch.clamp((t - m) / (s + self.epsilon), min=-self.clip, max=self.clip).cpu().numpy().astype(np.float32)
        return np.clip((x - self._m32) / self._s32, np.float32(-self.clip), np.float32(self.clip)).astype(np.float32)

    def fingerprint(self):
        return hashlib.sha256(self.mean.tobytes() + self.variance.tobytes()).hexdigest()[:16]

    @classmethod
    def identity(cls, width):
        return cls(np.zeros(width), np.ones(width) - EPSILON * 0.0)


class FrozenPolicy:
    """Deterministic evaluation policy.  `layers` = [(W, b), ...] (the last pair is the mean-action layer)."""

    def __init__(self, layers, activation="elu"):
        self.layers = [(np.asarray(w, dtype=np.float32), np.asarray(b, dtype=np.float32)) for w, b in layers]
        self.activation = activation

    @property
    def input_width(self):
        return int(self.layers[0][0].shape[1])

    @property
    def action_dim(self):
        return int(self.layers[-1][0].shape[0])

    def __call__(self, obs_norm):
        h = np.asarray(obs_norm, dtype=np.float32).reshape(-1)
        for i, (w, b) in enumerate(self.layers):
            h = w @ h + b
            if i < len(self.layers) - 1:
                h = np.where(h > 0, h, np.expm1(np.minimum(h, 0))) if self.activation == "elu" else np.tanh(h)
        return np.clip(h, -1.0, 1.0).astype(np.float32)


@dataclass
class LoadedPolicy:
    path: str
    sha256: str
    normalizer: FrozenNormalizer
    policy: FrozenPolicy
    widths: dict
    action_dim: int

    def act(self, obs_raw):
        return self.policy(self.normalizer(obs_raw))


def load_checkpoint(path):
    """skrl PPO checkpoint -> LoadedPolicy (torch needed; CPU, weights only)."""
    import torch
    data = torch.load(str(path), map_location="cpu", weights_only=False)
    pre = data["state_preprocessor"]
    norm = FrozenNormalizer(pre["running_mean"].double().numpy(), pre["running_variance"].double().numpy())
    sd = data["policy"]
    layers = []
    for idx in (0, 2, 4):
        layers.append((sd["net_container.%d.weight" % idx].float().numpy(), sd["net_container.%d.bias" % idx].float().numpy()))
    layers.append((sd["policy_layer.weight"].float().numpy(), sd["policy_layer.bias"].float().numpy()))
    widths = {"state_preprocessor": norm.width, "policy_in": int(layers[0][0].shape[1]),
              "value_in": int(data["value"]["net_container.0.weight"].shape[1]) if "value" in data else None,
              "action_out": int(layers[-1][0].shape[0])}
    return LoadedPolicy(str(path), sha256_file(path), norm, FrozenPolicy(layers), widths, widths["action_out"])


class TorchRunner:
    """The same policy with the torch ops of the evaluator (float32 torch.clamp / Linear / ELU): the form to use for the
    byte-for-byte replay check on the run machine (numpy's matmul may differ from torch's in the last bit)."""

    def __init__(self, path, device="cpu"):
        import torch
        from torch import nn
        self.torch = torch
        self.device = device
        data = torch.load(str(path), map_location="cpu", weights_only=False)
        pre = data["state_preprocessor"]
        self.mean = pre["running_mean"].float()
        self.std = torch.sqrt(pre["running_variance"].to(device).float())     # on the run device: cpu and cuda sqrt differ in the last bit
        sd = data["policy"]
        mods = []
        for idx in (0, 2, 4):
            lin = nn.Linear(sd["net_container.%d.weight" % idx].shape[1], sd["net_container.%d.weight" % idx].shape[0])
            lin.weight.data = sd["net_container.%d.weight" % idx].float()
            lin.bias.data = sd["net_container.%d.bias" % idx].float()
            mods += [lin, nn.ELU()]
        head = nn.Linear(sd["policy_layer.weight"].shape[1], sd["policy_layer.weight"].shape[0])
        head.weight.data, head.bias.data = sd["policy_layer.weight"].float(), sd["policy_layer.bias"].float()
        self.net, self.head = nn.Sequential(*mods).eval(), head.eval()
        self.mean = self.mean.to(device)
        self.net.to(device)
        self.head.to(device)
        self.sha256 = sha256_file(path)

    def act_batch(self, obs_raw):
        torch = self.torch
        with torch.inference_mode():
            x = torch.as_tensor(np.asarray(obs_raw, dtype=np.float32), device=self.device)
            z = torch.clamp((x - self.mean) / (self.std + EPSILON), min=-CLIP, max=CLIP)
            return torch.clamp(self.head(self.net(z)), -1.0, 1.0).cpu().numpy()

    def act(self, obs_raw):
        return self.act_batch(np.asarray(obs_raw, dtype=np.float32).reshape(1, -1)).reshape(-1)


def read_ppo_fix(path):
    """ppo_fix.json -> the facts the checks compare (obs_dim, base, hold, decision hz, switches, kext table name)."""
    doc = json.loads(Path(path).read_text(encoding="utf-8"))
    a11 = doc.get("a11_vnext") or {}
    block = a11.get("block") or {}
    sw = block.get("switches") or {}
    budget = block.get("budget") or {}
    gamma = block.get("gamma_vnext") or {}
    return {"path": str(path), "task": block.get("task"), "obs_dim": block.get("obs_dim"), "obs_base": block.get("obs_base"),
            "obs_extra": block.get("obs_extra"), "hold_ticks": budget.get("hold_ticks") or block.get("hold_ticks"),
            "decision_hz": gamma.get("decision_hz") or sw.get("decision_hz"),
            "agent_obs_dim": (a11.get("agent") or {}).get("obs_dim"), "switches": dict(sw),
            "kext_table": sw.get("kext_table", "v1"), "obs_frames": sw.get("obs_frames", 1),
            "obs_speed_norm": sw.get("obs_speed_norm"), "obs_yawrate_norm": sw.get("obs_yawrate_norm"),
            "obs_dock_motion": sw.get("obs_dock_motion", "off")}


def find_by_sha256(sha, roots, pattern="agent_*.pt", size=None):
    """First file under `roots` named like `pattern` (and of `size` bytes when given) with this sha256, else None.
    Used to find the checkpoint a certificate sidecar names (it only carries the path of the rental machine)."""
    sha = str(sha).lower()
    for root in roots:
        root = Path(root)
        if not root.exists():
            continue
        for p in root.rglob(pattern):
            try:
                if size is not None and p.stat().st_size != size:
                    continue
                if sha256_file(p) == sha:
                    return p
            except OSError:
                continue
    return None
