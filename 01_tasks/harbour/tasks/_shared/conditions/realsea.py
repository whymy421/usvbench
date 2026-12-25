"""G64 (R5): real-sea replay cases for the hydro_v2 condition layer (schema 3).

A replay case is one locked hour of real sea state off Hayling Island (NC 56 sections 8-10; owner lock
2026-10-30): the typical day 2025-10-17 16:00-17:00 GMT and the rough day 2025-06-06 15:00-16:00 GMT. A case
file (``realsea_cases/<case>.json``, written by scripts/g64_realsea_prepare.py from the raw downloads) holds
the raw records, the derived values with their rules, a tabulated wave spectrum and the exact schema-3 values
of the waves, wind and current suites.

Selection: the suite token ``realsea=<case>`` (journal_config) replaces the waves, wind and current suites by
the case values (a declared C1 conflict with any waves / wind / current level or parameter);
``realsea.current=model`` (default) keeps the Copernicus model current at the window centre, ``D1``..``D4``
puts the main-table current level instead (same measured direction). Without the token nothing here runs.

Waves: ``WavesTabulatedV3`` (config_v3) carries ``spectrum = realsea_table_v1`` plus the case id and the
SHA-256 of its spectrum table; the condition layer then builds ``TabulatedSeaState``: the C2 SeaState v2 grid,
draws and Hs renormalisation, with the JONSWAP density replaced by linear interpolation of the table
(zero below the first row, ``f^-5`` above the last row when ``spectrum_tail = "f-5"``). Every draw keeps its
position in the stream, so phases and directional draws of a case equal those of a JONSWAP dose with the
same Hs/Tp/spreading.

G64-REALSEA-b (owner approval 2026-11-02): the spectrum of both cases is MEASURED in shape: the CCO real-time
spectral densities (mean of the two half-hour records of the hour, 64 bands 0.025-0.58 Hz, f^-5 above), scaled
by one constant so that 4 sqrt(m0) = the QC hour-mean Hm0 (the real-time Hm0 is ~5 % higher; the runtime
renormalises Hs to hs_m per realisation anyway). The earlier JONSWAP PLACEHOLDER case files (G64-REALSEA, used by
the 2026-11-02 5070 smoke) are kept unchanged in realsea_cases/placeholder_20261102/ and are not loaded.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch

from ..sea_state import SeaState

REALSEA_VERSION = "usvbench.realsea/1"
CASE_SCHEMA = "usvbench.realsea_case/1"
SPECTRUM_KINDS = ("realsea_table_v1",)
SPECTRUM_TAILS = ("f-5", "none")
CASE_DIR = Path(__file__).resolve().parent / "realsea_cases"
# case id -> SHA-256 of the case file bytes (fail closed on any change; regenerate + re-pin together)
CASES = {
    "hayling_20251017T16": "dffd9872583fe689d2de852e577e8642e4fed4b039fa50ba419b5c9a15c85c66",
    "hayling_20250606T15": "ac56a2b9c4e0ea3b6db3815b29d5d2b51b66bba790c0d53e866ad2c66edf1136",
    # A14 small-boat windy day (2026-11-26): rough rule with the Hs cap at 0.80 m; measured CCO real-time spectrum
    # 2025-08-09T16h02Z + 16h31Z (same G64-REALSEA-b procedure as the two cases above)
    "hayling_20250809T16": "07fdf623ac2bec7197541743aab6d84fe32b1f24a7e25a89e511cd8414e1fc3d",
}
CURRENT_SOURCES = ("model", "D1", "D2", "D3", "D4")
SUITES_OWNED = ("waves", "wind", "current")
_CACHE = {}


class RealSeaError(ValueError):
    """A replay case or a tabulated spectrum is unknown, tampered or inadmissible."""


def canonical_sha(value):
    text = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(text.encode("ascii")).hexdigest()


def load_case(case_id):
    """The pinned case document (verified against CASES; cached)."""
    if case_id not in CASES:
        raise RealSeaError(f"unknown real-sea case {case_id!r}; cases: {sorted(CASES)}")
    if case_id not in _CACHE:
        raw = (CASE_DIR / f"{case_id}.json").read_bytes()
        digest = hashlib.sha256(raw).hexdigest()
        if digest != CASES[case_id]:
            raise RealSeaError(f"real-sea case file {case_id}.json has sha256 {digest}, pinned {CASES[case_id]}")
        case = json.loads(raw.decode("ascii"))
        if case.get("schema") != CASE_SCHEMA or case.get("case_id") != case_id:
            raise RealSeaError(f"{case_id}.json is not a {CASE_SCHEMA} document for this case")
        table = case["spectrum"]["table"]
        if canonical_sha(table) != case["spectrum"]["table_sha256"] or \
                case["schema3"]["waves"]["spectrum_sha256"] != case["spectrum"]["table_sha256"]:
            raise RealSeaError(f"{case_id}.json: spectrum table digest mismatch")
        _CACHE[case_id] = case
    return _CACHE[case_id]


def spectrum_arrays(case_id, sha256):
    """(f_hz, S_m2_per_hz) float64 of a case table whose digest must equal ``sha256``."""
    case = load_case(case_id)
    if case["spectrum"]["table_sha256"] != sha256:
        raise RealSeaError(f"spectrum_sha256 {sha256} is not the table of case {case_id}")
    table = np.asarray(case["spectrum"]["table"], dtype=np.float64)
    f, s = table[:, 0], table[:, 1]
    if f.ndim != 1 or f.size < 4 or not np.all(np.isfinite(table)) or np.any(f <= 0) or \
            np.any(np.diff(f) <= 0) or np.any(s < 0) or not np.any(s > 0):
        raise RealSeaError(f"case {case_id}: the spectrum table needs >= 4 rows, f > 0 strictly increasing, "
                           "S >= 0 finite and not all zero")
    return f, s


def density_numpy(f_table, s_table, f, tail):
    """Linear interpolation of the table at ``f`` (zero below the first row; tail above the last)."""
    f = np.asarray(f, dtype=np.float64)
    out = np.interp(f, f_table, s_table, left=0.0, right=0.0)
    if tail == "f-5":
        above = f > f_table[-1]
        out = np.where(above, s_table[-1] * (np.where(above, f, f_table[-1]) / f_table[-1]) ** -5, out)
    return out


def _trapezoid(y, x):
    """Trapezoid rule written out (numpy < 2.0, e.g. the Isaac Sim env, has no np.trapezoid)."""
    return float(np.sum(0.5 * (y[1:] + y[:-1]) * np.diff(x)))


def table_moments(f_table, s_table, tail, f_hi=50.0, points=400001):
    grid = np.linspace(f_table[0], f_hi, points)
    spec = density_numpy(f_table, s_table, grid, tail)
    return _trapezoid(spec, grid), _trapezoid(spec * grid ** 2, grid)


def steepness_tabulated(waves):
    """DNV-RP-C205 3.5.4 steepness of a tabulated dose: Sp from (Hs, Tp), Ss from the table's own Tz."""
    from .config_v3 import DNV_SP_LIMIT, DNV_SS_LIMIT, GENERATOR_LIMIT, GRAVITY
    f, s = spectrum_arrays(waves.spectrum_case, waves.spectrum_sha256)
    m0, m2 = table_moments(f, s, waves.spectrum_tail)
    tz = math.sqrt(m0 / m2)
    sp = 2.0 * math.pi * float(waves.hs_m) / (GRAVITY * float(waves.tp_s) ** 2)
    ss = 2.0 * math.pi * float(waves.hs_m) / (GRAVITY * tz ** 2)
    return {"sp": sp, "ss": ss, "tz_s": tz, "tz_source": "tabulated spectrum m0/m2 (with the declared tail)",
            "table_hm0_m": 4.0 * math.sqrt(m0),
            "dnv_admitted": sp <= DNV_SP_LIMIT and ss <= DNV_SS_LIMIT, "generator_admitted": sp <= GENERATOR_LIMIT}


def check_tabulated(waves):
    """Raise unless a tabulated wave dose is admissible (validate_v3 calls this for WavesTabulatedV3)."""
    if waves.spectrum not in SPECTRUM_KINDS:
        raise ValueError(f"waves.spectrum must be one of {SPECTRUM_KINDS}")
    if waves.spectrum_tail not in SPECTRUM_TAILS:
        raise ValueError(f"waves.spectrum_tail must be one of {SPECTRUM_TAILS}")
    if not waves.enabled or waves.hs_m <= 0:
        raise ValueError("a tabulated wave spectrum needs waves.enabled and hs_m > 0")
    try:
        report = steepness_tabulated(waves)
    except RealSeaError as error:
        raise ValueError(str(error)) from None
    if abs(report["table_hm0_m"] - waves.hs_m) > 0.05 * waves.hs_m:
        raise ValueError("tabulated spectrum Hm0 %.4f m differs from waves.hs_m %.4f m by more than 5 %%"
                         % (report["table_hm0_m"], waves.hs_m))
    if not report["generator_admitted"]:
        raise ValueError("wave dose exceeds the generator breaking guard Sp <= 1/7")
    if waves.steepness_rule == "dnv_rp_c205_3_5_4" and not report["dnv_admitted"]:
        raise ValueError("tabulated wave dose fails DNV-RP-C205 3.5.4 admission: Sp=%.4f Ss=%.4f"
                         % (report["sp"], report["ss"]))
    return report


def midpoint_variance(waves, band_fp, n):
    """Float64 mirror of TabulatedSeaState's grid (= C2 SeaState v2 grid) with Hs renormalisation.

    Returns (freqs_hz, component variance a_i^2 / 2), the tabulated twin of
    green_water_formula.midpoint_spectrum.
    """
    lo, hi = band_fp
    n = max(int(n), 256, math.ceil((hi - lo) / 0.0125))
    step = (hi - lo) / n
    fp = 1.0 / waves.tp_s
    f = (lo + step * (np.arange(n) + 0.5)) * fp
    ft, st = spectrum_arrays(waves.spectrum_case, waves.spectrum_sha256)
    e = density_numpy(ft, st, f, waves.spectrum_tail) * step * fp
    if waves.hs_m > 0:
        e = e * ((waves.hs_m / 4.0) ** 2 / e.sum())
    return f, e


class TabulatedSeaState(SeaState):
    """C2 SeaState (physics_version 2) whose spectral density is a tabulated S(f).

    Only ``_jonswap`` is replaced: the per-realisation grid, every keyed draw (Hs, Tp, gamma, heading,
    phases, spreading, in the same order) and the Hs renormalisation are the parent's.
    """

    def __init__(self, cfg, num_envs, device, physics_version=2, *, f_table, s_table, tail):
        if physics_version != 2:
            raise ValueError("a tabulated sea state exists for physics_version 2 only")
        if tail not in SPECTRUM_TAILS:
            raise ValueError(f"tail must be one of {SPECTRUM_TAILS}")
        self._table_f = torch.as_tensor(np.ascontiguousarray(f_table, dtype=np.float64))
        self._table_s = torch.as_tensor(np.ascontiguousarray(s_table, dtype=np.float64))
        self._tail = tail
        super().__init__(cfg, num_envs, device, physics_version=2)

    def _jonswap(self, hs, tp, gamma, env_ids=None):
        f = self.freqs if env_ids is None else self.freqs[env_ids]
        table_f = self._table_f.to(device=f.device, dtype=torch.float64)
        table_s = self._table_s.to(device=f.device, dtype=torch.float64)
        x = f.to(torch.float64).contiguous()
        idx = torch.searchsorted(table_f, x).clamp(1, table_f.numel() - 1)
        f0, f1 = table_f[idx - 1], table_f[idx]
        s0, s1 = table_s[idx - 1], table_s[idx]
        value = s0 + (x - f0) / (f1 - f0) * (s1 - s0)
        value = torch.where(x < table_f[0], torch.zeros_like(value), value)
        above = x > table_f[-1]
        tail = (table_s[-1] * (x / table_f[-1]).pow(-5) if self._tail == "f-5" else torch.zeros_like(value))
        value = torch.where(above, tail, value)
        return value.clamp(min=0.0).to(f.dtype)


def schema3_values(case_id, current="model"):
    """{"waves": {...}, "wind": {...}, "current": {...}} schema-3 values of a case (copies)."""
    if current not in CURRENT_SOURCES:
        raise RealSeaError(f"realsea.current must be one of {CURRENT_SOURCES}, got {current!r}")
    case = load_case(case_id)
    values = json.loads(json.dumps(case["schema3"]))
    if current != "model":
        from .presets_v3 import JOURNAL_PRESETS
        level = JOURNAL_PRESETS[f"journal.current.{current}"]["values"]["current"]["speed_mps"]
        values["current"]["speed_mps"] = float(level)
    return values


# G67 twin (2026-11-06): the SYNTHETIC twin of a case = the main-table generator fed with the case numbers.
# Waves: plain WavesV3 (JONSWAP, the main-table gamma, the case Hs / Tp / measured spreading half-width, the
# case band / components / strata / DNV rule); wind and current: the case's schema-3 values unchanged (U10,
# gust intensity, correlation time, speed, measured relative offsets). Only the spectral density differs from
# the replay (measured table -> JONSWAP gamma 3.3); every keyed draw keeps its stream position (TabulatedSeaState
# replaces only _jonswap), so twin and replay episodes are paired draw for draw.
TWIN_VERSION = "usvbench.realsea_twin/1"
TWIN_WAVE_DROP = ("spectrum", "spectrum_case", "spectrum_sha256", "spectrum_tail")


def twin_schema3_values(case_id):
    """{"waves", "wind", "current"} schema-3 values of the synthetic twin of a case (copies)."""
    from .presets_v3 import GAMMA
    values = schema3_values(case_id, "model")
    waves = {key: value for key, value in values["waves"].items() if key not in TWIN_WAVE_DROP}
    waves["gamma"] = float(GAMMA)
    values["waves"] = waves
    return values


def twin_provenance(case_id):
    """JSON-native stamp block of a synthetic twin (journal_config stamp ``realsea_twin``)."""
    from .presets_v3 import GAMMA
    case = load_case(case_id)
    return {"version": TWIN_VERSION, "case_id": case_id, "label": case["label"],
            "window_gmt": list(case["window_gmt"]), "case_sha256": CASES[case_id],
            "waves": f"JONSWAP gamma {float(GAMMA)} (main-table generator) at the case Hs / Tp / spreading",
            "wind": "case U10, gust intensity, correlation time and offset (main-table OU wind model)",
            "current": "case model speed and offset (main-table uniform current)",
            "direction_rule": case["derived"]["directions"]["rule"]}


def provenance(case_id, current="model"):
    """JSON-native stamp block of a replay (journal_config stamp ``realsea``)."""
    case = load_case(case_id)
    derived = case["derived"]
    return {"version": REALSEA_VERSION, "case_id": case_id, "label": case["label"],
            "window_gmt": list(case["window_gmt"]), "site": case["site"], "case_sha256": CASES[case_id],
            "selection_rule": case["selection_rule"],
            "kinds": {"waves_parameters": "MEASURED (CCO Hayling Island buoy)",
                      "waves_spectrum": case["spectrum"]["status"],
                      "wind": "MEASURED (CCO Lymington), U10 by neutral log profile, OU gust intensity calibrated",
                      "current": ("MODEL (Copernicus NWS), window centre" if current == "model" else
                                  f"main-table level {current}, measured direction")},
            "current_source": current, "spectrum_status": case["spectrum"]["status"],
            "direction_rule": derived["directions"]["rule"],
            "missing": list(case["missing"])}


__all__ = ["REALSEA_VERSION", "CASES", "CURRENT_SOURCES", "SPECTRUM_KINDS", "SPECTRUM_TAILS", "SUITES_OWNED",
           "RealSeaError", "load_case", "spectrum_arrays", "density_numpy", "steepness_tabulated",
           "check_tabulated", "midpoint_variance", "TabulatedSeaState", "schema3_values", "provenance",
           "TWIN_VERSION", "twin_schema3_values", "twin_provenance"]
