"""G64 (R5): build the two real-sea replay case files from the downloaded 2025 data.

Read-only on the raw data. Writes tasks/_shared/conditions/realsea_cases/<case>.json
(one file per locked replay hour, NC 56 sections 8-10 and the 2026-10-30 owner lock).

Run with a python that has numpy + xarray (the Copernicus venv on the owner PC):
    python -I scripts/g64_realsea_prepare.py --data-root "E:/Storage/Projects/USVBench/<real-data folder>" \
        --out tasks/_shared/conditions/realsea_cases

Raw inputs (relative to --data-root):
    HaylingIsland_CCO/extract_2025/HgI_waves2025.txt        CCO Hayling Island Datawell DWR MkIII, QC data,
                                                            30-min bursts, stamp = burst START, GMT,
                                                            Dirp = direction waves come FROM (deg, magnetic N)
    CCO_met/Lymington_met_2025/Lym_met2025.txt              CCO Lymington met, 10-min means at 7.24 m OD,
                                                            gust = max 3-s average in the 10 min, stamp = START
    CCO_met/SandownPier_met_2025/SdP_met2025.txt            CCO Sandown Pier met (cross-check only), 11.38 m OD
    Copernicus_currents/cur_Hayling_2025.nc                 cmems_mod_nws_phy-cur_anfc_1.5km-2D_PT1H-i,
                                                            hourly instantaneous uo/vo (flow TO, east/north)

What is MEASURED and what is MODELLED here (written into every case file):
* wave Hm0, Tp, Tz, peak direction and directional spread: measured (buoy parameters);
* the wave SPECTRUM S(f): NOT available in the downloaded QC files (parameters only). The table written here
  is a PLACEHOLDER: a JONSWAP shape at the measured Hm0 and Tp with the DNV-RP-C205 (2010) 3.5.5.5 gamma rule
  gamma(Tp / sqrt(Hs)); the measured Tz is recorded next to the placeholder's own Tz so the misfit is visible.
  Replace it with the buoy's measured spectral densities when they are obtained (--spectrum-file);
* wind: measured 10-min means and 3-s gusts; U10 from the neutral log profile (z0 = 2e-4 m, NC 56 section 10);
  the OU gust intensity is CALIBRATED so that the simulator's gust model (OU, correlation time 2 s, the
  journal default) reproduces the measured hourly gust factor (mean over the six records of gust / mean)
  for the station's own definition (1 Hz samples, max of the 3-s running mean over 10 min);
* current: Copernicus NWS model (not measured), window-centre value = mean of the T and T+1 h instantaneous
  fields (NC 56 section 9).
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import math
from pathlib import Path

import numpy as np

SCHEMA = "usvbench.realsea_case/1"
Z0_M = 2.0e-4
LYMINGTON_Z_M = 7.24
SANDOWN_Z_M = 11.38
OU_TAU_S = 2.0                      # journal wind preset gust_correlation_time_s (presets_v3.py)
GUST_MC_REALISATIONS = 20000
GUST_MC_SEED = 20261102
TABLE_F_MIN_HZ = 0.01
TABLE_F_MAX_HZ = 1.0
TABLE_DF_HZ = 0.0025
CURRENT_CELL = (50.7162, -0.9697)
CASES = {
    "hayling_20251017T16": {"start": "2025-10-17T16:00:00", "label": "typical day",
                            "label_zh": "平常天", "rule": "NC 56 section 9 calm rule (v2), owner lock 2026-10-30"},
    "hayling_20250606T15": {"start": "2025-06-06T15:00:00", "label": "rough day",
                            "label_zh": "大风天", "rule": "NC 56 sections 8/9 rough rule, owner lock 2026-10-30"},
    # A14 (2026-11-26): small-boat windy day = the locked rough rule (r4_robust_align_v2, with the tide-turn check)
    # with the Hs cap lowered to 0.80 m (A14_prep_20261126/select_windy_formal_a14.py, rank 1 at that cap)
    "hayling_20250809T16": {"start": "2025-08-09T16:00:00", "label": "windy day (A14, Hs cap 0.80 m)",
                            "label_zh": "大风天（A14，浪高上限 0.80 米）",
                            "rule": "NC 56 sections 8/9 rough rule with the Hs cap lowered to 0.80 m (A14 prep "
                                    "2026-11-26 section 7.2, option B)"},
}
MISSING = [
    "Measured wave spectral densities S(f) (and directional moments per frequency) of the CCO Hayling Island "
    "Datawell buoy for the bursts 2025-10-17 16:00 and 16:30 GMT and 2025-06-06 15:00 and 15:30 GMT. The "
    "downloaded CCO QC files (HgI_waves2025.txt) hold parameters only. Source to ask: Channel Coastal "
    "Observatory (cco@channelcoast.org) spectral / raw displacement data for Hayling Island (format UNVERIFIED).",
    "A tide-station (or tidal-diamond) current series at the replay site: none downloaded; the current here is "
    "the Copernicus NWS model at the 1.5 km cell off Hayling (a lower bound in the harbour mouth, NC 56 s.10).",
    "Wind direction reference (true vs magnetic) of the CCO met stations is not stated in "
    "MetStation_CCO_Metadata.pdf (UNVERIFIED); waves are magnetic (DWR metadata p.27). Declination near "
    "Portsmouth in 2025 is about 1 deg or less (UNVERIFIED), below the hourly scatter of the records.",
]
# G64-REALSEA-b: replaces MISSING[0] when a measured spectrum file is given
MISSING_MEASURED_SPECTRUM = (
    "The measured spectrum used is the CCO REAL-TIME spectrum (web table view, 64 bands 0.025-0.58 Hz; not the QC "
    "product); the QC .spt files need a CCO login. Directional moments per frequency are not used (the replay keeps "
    "the parametric spreading). The table is scaled to the QC Hm0 (shape only); the real-time Hm0 is ~5 % higher.")


def sha256_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def canonical_sha(value):
    text = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(text.encode("ascii")).hexdigest()


def read_table(path):
    rows = []
    with open(path, encoding="latin-1") as handle:
        next(handle)
        for line in handle:
            parts = line.split()
            if len(parts) < 4:
                continue
            t = dt.datetime.strptime(parts[0] + " " + parts[1], "%d-%b-%Y %H:%M:%S")
            rows.append((t, [float(x) for x in parts[2:]]))
    return rows


def circular_mean_deg(values):
    rad = np.radians(np.asarray(values, dtype=float))
    return float(np.degrees(math.atan2(np.sin(rad).mean(), np.cos(rad).mean())) % 360.0)


def wrap_deg(value):
    return (float(value) + 180.0) % 360.0 - 180.0


def log_factor(z_m):
    return math.log(10.0 / Z0_M) / math.log(z_m / Z0_M)


def dnv_gamma(hs, tp):
    """DNV-RP-C205 (2010) 3.5.5.5: gamma from phi = Tp / sqrt(Hs)."""
    phi = tp / math.sqrt(hs)
    if phi <= 3.6:
        return 5.0, phi
    if phi >= 5.0:
        return 1.0, phi
    return math.exp(5.75 - 1.15 * phi), phi


def jonswap(f, hs, tp, gamma):
    """Same arithmetic as tasks/_shared/sea_state.jonswap_spectrum (alpha 5/16 Hs^2 fp^4, sigma 0.07/0.09)."""
    fp = 1.0 / tp
    alpha = 5.0 / 16.0 * hs ** 2 * fp ** 4
    pm = alpha * f ** -5 * np.exp(-1.25 * (fp / f) ** 4)
    sigma = np.where(f <= fp, 0.07, 0.09)
    return pm * gamma ** np.exp(-0.5 * ((f - fp) / (sigma * fp)) ** 2)


def table_moments(f, s, tail="f-5", f_hi=50.0):
    """m0, m2 of the tabulated spectrum with the declared tail above the last row (trapezoid, fine grid)."""
    grid = np.linspace(f[0], f_hi, 400001)
    spec = np.interp(grid, f, s, left=0.0, right=0.0)
    if tail == "f-5":
        above = grid > f[-1]
        spec[above] = s[-1] * (grid[above] / f[-1]) ** -5
    m0 = float(np.trapezoid(spec, grid))
    m2 = float(np.trapezoid(spec * grid ** 2, grid))
    return m0, m2


def band_tz(f, s, lo=0.025, hi=0.58, tail="f-5"):
    grid = np.linspace(lo, hi, 20001)
    spec = np.interp(grid, f, s, left=0.0, right=0.0)
    if tail == "f-5":
        above = grid > f[-1]
        spec[above] = s[-1] * (grid[above] / f[-1]) ** -5
    return math.sqrt(np.trapezoid(spec, grid) / np.trapezoid(spec * grid ** 2, grid))


def gust_peak_factor_table():
    """Unit OU (tau 2 s) sampled at 1 Hz (exact transition), 600 s, max of the 3-sample running mean.

    Returns (mean of the max of the 3-s mean, mean of the 600-s mean) per unit sigma, from a fixed-seed
    Monte Carlo; used to solve E[(1 + I max3) / (1 + I mean600)] = G for the gust intensity I.
    """
    rng = np.random.default_rng(GUST_MC_SEED)
    a = math.exp(-1.0 / OU_TAU_S)
    b = math.sqrt(1.0 - a * a)
    n = GUST_MC_REALISATIONS
    x = rng.standard_normal(n)                          # stationary start
    samples = np.empty((n, 600))
    for k in range(600):
        samples[:, k] = x
        x = a * x + b * rng.standard_normal(n)
    run3 = (samples[:, :-2] + samples[:, 1:-1] + samples[:, 2:]) / 3.0
    return run3.max(axis=1), samples.mean(axis=1)


def solve_intensity(gust_factor, max3, mean600):
    lo, hi = 0.0, 1.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        ratio = float(np.mean((1.0 + mid * max3) / (1.0 + mid * mean600)))
        if ratio < gust_factor:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def load_spectrum_file(path):
    """Optional measured spectrum: two whitespace/comma columns f_hz S_m2_per_hz (header lines with #)."""
    rows = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        a, b = line.replace(",", " ").split()[:2]
        rows.append((float(a), float(b)))
    return rows


def build_case(case_id, meta, root, mc, spectrum_file=None):
    import xarray as xr
    start = dt.datetime.fromisoformat(meta["start"])
    end = start + dt.timedelta(hours=1)
    wave_path = root / "HaylingIsland_CCO/extract_2025/HgI_waves2025.txt"
    lym_path = root / "CCO_met/Lymington_met_2025/Lym_met2025.txt"
    sdp_path = root / "CCO_met/SandownPier_met_2025/SdP_met2025.txt"
    cur_path = root / "Copernicus_currents/cur_Hayling_2025.nc"
    waves = [(t, v) for t, v in read_table(wave_path) if start <= t < end]
    lym = [(t, v) for t, v in read_table(lym_path) if start <= t < end]
    sdp = [(t, v) for t, v in read_table(sdp_path) if start <= t < end]
    if len(waves) != 2 or any(v[2] != 0 for _, v in waves):
        raise SystemExit(f"{case_id}: need two QC-0 wave bursts in the window, got {len(waves)}")
    if len(lym) != 6 or any(v[-1] != 0 for _, v in lym):
        raise SystemExit(f"{case_id}: need six QC-0 Lymington records, got {len(lym)}")
    wave_rows = [{"start_gmt": t.isoformat(), "hs_m": v[3], "hmax_m": v[4], "tp_s": v[5], "tz_s": v[6],
                  "dirp_from_deg_magnetic": v[7], "spread_deg": v[8]} for t, v in waves]
    hm0 = float(np.mean([r["hs_m"] for r in wave_rows]))
    tp = float(np.mean([r["tp_s"] for r in wave_rows]))
    tz = float(np.mean([r["tz_s"] for r in wave_rows]))
    wave_from = circular_mean_deg([r["dirp_from_deg_magnetic"] for r in wave_rows])
    spread = float(np.mean([r["spread_deg"] for r in wave_rows]))
    wind_rows = [{"start_gmt": t.isoformat(), "mean_mps": v[0], "dir_from_deg": v[1], "gust_mps": v[2],
                  "gust_factor": v[2] / v[0]} for t, v in lym]
    sdp_rows = [{"start_gmt": t.isoformat(), "mean_mps": v[0], "dir_from_deg": v[1], "gust_mps": v[2],
                 "flag": int(v[-1])} for t, v in sdp]
    mean_raw = float(np.mean([r["mean_mps"] for r in wind_rows]))
    factor = log_factor(LYMINGTON_Z_M)
    u10 = mean_raw * factor
    wind_from = circular_mean_deg([r["dir_from_deg"] for r in wind_rows])
    gust_factor = float(np.mean([r["gust_factor"] for r in wind_rows]))
    intensity = solve_intensity(gust_factor, *mc)
    ds = xr.open_dataset(cur_path)
    cell = ds.sel(latitude=CURRENT_CELL[0], longitude=CURRENT_CELL[1], method="nearest")
    times = [start - dt.timedelta(hours=1), start, end, end + dt.timedelta(hours=1)]
    cur_rows = []
    for t in times:
        sel = cell.sel(time=np.datetime64(t.isoformat()))
        u, v = float(sel.uo), float(sel.vo)
        cur_rows.append({"time_gmt": t.isoformat(), "u_east_mps": u, "v_north_mps": v, "speed_mps": math.hypot(u, v)})
    uc = 0.5 * (cur_rows[1]["u_east_mps"] + cur_rows[2]["u_east_mps"])
    vc = 0.5 * (cur_rows[1]["v_north_mps"] + cur_rows[2]["v_north_mps"])
    cur_speed = math.hypot(uc, vc)
    cur_to = math.degrees(math.atan2(uc, vc)) % 360.0           # compass, clockwise from north, flow TO
    wave_to = (wave_from + 180.0) % 360.0
    wind_to = (wind_from + 180.0) % 360.0
    # simulator angles are counter-clockwise (strata.py); compass angles are clockwise -> sign flip
    wind_offset_deg = -wrap_deg(wind_to - wave_to)
    cur_offset_deg = -wrap_deg(cur_to - wave_to)
    gamma, phi = dnv_gamma(hm0, tp)
    if spectrum_file is None:
        f = np.round(np.arange(TABLE_F_MIN_HZ, TABLE_F_MAX_HZ + 0.5 * TABLE_DF_HZ, TABLE_DF_HZ), 6)
        s = jonswap(f, hm0, tp, gamma)
        m0, _ = table_moments(f, s)
        s = s * ((hm0 / 4.0) ** 2 / m0)                       # table Hm0 = measured Hm0 (with the f^-5 tail)
        status, source = "PLACEHOLDER", ("JONSWAP shape at the measured Hm0 and Tp, gamma from DNV-RP-C205 "
                                         "3.5.5.5 (Tp/sqrt(Hs)); tabulated 0.01-1.0 Hz step 0.0025 Hz, f^-5 above; "
                                         "scaled to 4 sqrt(m0) = measured Hm0")
        measured_info = None
    else:
        # G64-REALSEA-b (owner approval 2026-11-02): the SHAPE of the measured densities, the LEVEL of the QC hour
        # mean. The measured file is the CCO real-time spectrum (not QC); its own Hm0 is ~5 % above the QC Hm0
        # and check_tabulated admits a table only within 5 % of hs_m, so the table is scaled by one constant
        # factor until 4 sqrt(m0) (with the f^-5 tail, as everywhere) = the QC Hm0. The runtime renormalises Hs
        # per realisation to hs_m anyway (C2 SeaState, realsea.midpoint_variance), so only the shape matters.
        rows = load_spectrum_file(spectrum_file)
        f = np.array([r[0] for r in rows]); s = np.array([r[1] for r in rows])
        m0_raw, m2_raw = table_moments(f, s)
        hm0_raw = 4.0 * math.sqrt(m0_raw)
        scale = (hm0 / hm0_raw) ** 2
        s = s * scale
        measured_info = {"file": Path(spectrum_file).name, "file_sha256": sha256_file(spectrum_file),
                         "raw_table_hm0_m": hm0_raw, "raw_table_tz_full_s": math.sqrt(m0_raw / m2_raw),
                         "raw_table_tz_buoy_band_s": band_tz(f, s / scale), "scale_factor_on_S": scale,
                         "kind": "CCO real-time spectrum (web table view, not QC), mean of the two half-hour "
                                 "records of the case hour; 64 bands 0.025-0.58 Hz"}
        status, source = "MEASURED", ("measured spectral SHAPE from %s (CCO real-time, not QC; mean of the two "
                                      "half-hour records), every S multiplied by %.6f so that 4 sqrt(m0) with the "
                                      "f^-5 tail = the QC hour-mean Hm0 %.4f m (raw table Hm0 %.4f m)"
                                      % (Path(spectrum_file).name, scale, hm0, hm0_raw))
    table = [[float("%.6g" % a), float("%.6g" % b)] for a, b in zip(f, s)]
    ft = np.array([r[0] for r in table]); st = np.array([r[1] for r in table])
    m0, m2 = table_moments(ft, st)
    table_sha = canonical_sha(table)
    spreading_rad = math.sqrt(3.0) * math.radians(spread)    # uniform +/-a law with the measured SD
    schema3 = {
        "waves": {"enabled": True, "hs_m": round(hm0, 6), "tp_s": round(tp, 6), "gamma": 1.0,
                  "spreading_rad": round(spreading_rad, 9), "band_min_over_fp": 0.2, "band_max_over_fp": 4.0,
                  "band_policy": "raise_to_vessel", "n_components": 1024, "recurrence_min_s": 480.0,
                  "direction_mode": "strata", "steepness_rule": "dnv_rp_c205_3_5_4",
                  "spectrum": "realsea_table_v1", "spectrum_case": case_id, "spectrum_sha256": table_sha,
                  "spectrum_tail": "f-5"},
        "wind": {"enabled": True, "u10_mps": round(u10, 6), "reference": "u10",
                 "gust_intensity": round(intensity, 6), "gust_correlation_time_s": OU_TAU_S,
                 "direction_mode": "strata", "direction_offset_rad": round(math.radians(wind_offset_deg), 9)},
        "current": {"enabled": True, "speed_mps": round(cur_speed, 6), "direction_mode": "strata",
                    "direction_offset_rad": round(math.radians(cur_offset_deg), 9)},
    }
    return {
        "schema": SCHEMA, "case_id": case_id, "label": meta["label"], "label_zh": meta["label_zh"],
        "window_gmt": [start.isoformat(), end.isoformat()], "selection_rule": meta["rule"],
        "site": "Hayling Island, outside Portsmouth / Langstone / Chichester harbour entrances (UK)",
        "sources": {
            "waves": {"file": "HaylingIsland_CCO/extract_2025/HgI_waves2025.txt", "sha256": sha256_file(wave_path),
                      "kind": "MEASURED", "licence": "OGL v3; copyright New Forest DC; ack. Channel Coastal Observatory"},
            "wind": {"file": "CCO_met/Lymington_met_2025/Lym_met2025.txt", "sha256": sha256_file(lym_path),
                     "kind": "MEASURED", "anemometer_m_od": LYMINGTON_Z_M},
            "wind_crosscheck": {"file": "CCO_met/SandownPier_met_2025/SdP_met2025.txt",
                                "sha256": sha256_file(sdp_path), "kind": "MEASURED", "anemometer_m_od": SANDOWN_Z_M},
            "current": {"file": "Copernicus_currents/cur_Hayling_2025.nc", "sha256": sha256_file(cur_path),
                        "kind": "MODEL (Copernicus NWS cmems_mod_nws_phy-cur_anfc_1.5km-2D_PT1H-i)",
                        "cell": [float(cell.latitude), float(cell.longitude)]}},
        "records": {"waves": wave_rows, "wind_lymington": wind_rows, "wind_sandown": sdp_rows, "current": cur_rows},
        "derived": {
            "waves": {"hm0_m": hm0, "tp_s": tp, "tz_s_measured": tz, "dirp_from_deg_magnetic": wave_from,
                      "spread_deg": spread, "spreading_rule": "uniform +/-a, a = sqrt(3) x measured spread SD",
                      "spreading_half_width_deg": math.degrees(spreading_rad),
                      "dnv_gamma": gamma, "dnv_phi_tp_over_sqrt_hs": phi},
            "wind": {"mean_mps_at_anemometer": mean_raw, "u10_factor_log_z0_2e-4": factor, "u10_mps": u10,
                     "dir_from_deg": wind_from, "gust_factor_hour": gust_factor,
                     "gust_rule": ("mean over the six 10-min records of (max 3-s gust / 10-min mean); OU intensity I "
                                   "solved from E[(1 + I max3s) / (1 + I mean600s)] = gust factor, unit OU tau 2 s at 1 Hz, "
                                   "%d realisations, seed %d" % (GUST_MC_REALISATIONS, GUST_MC_SEED)),
                     "gust_intensity": intensity, "ou_mean_max3s_unit": float(np.mean(mc[0])),
                     "journal_ladder_gust_intensity": 0.15},
            "current": {"u_east_mps": uc, "v_north_mps": vc, "speed_mps": cur_speed, "flow_to_compass_deg": cur_to,
                        "rule": "mean of the instantaneous fields at T and T+1 h (window centre), NC 56 s.9"},
            "directions": {"wave_to_compass_deg": wave_to, "wind_to_compass_deg": wind_to,
                           "current_to_compass_deg": cur_to,
                           "wind_offset_ccw_deg": wind_offset_deg, "current_offset_ccw_deg": cur_offset_deg,
                           "rule": ("the replay keeps the MEASURED angles between waves, wind and current; the "
                                    "mean wave propagation direction takes the shared compass-8 stratum relative to "
                                    "the task axis (balanced over episodes, as the main table); offsets are "
                                    "counter-clockwise (simulator convention) = minus the clockwise compass difference")}},
        "spectrum": {"status": status, "source": source, "tail": "f-5", "units": ["Hz", "m^2/Hz"],
                     "table": table, "table_sha256": table_sha, "table_hm0_m": 4.0 * math.sqrt(m0),
                     "table_tz_full_s": math.sqrt(m0 / m2), "table_tz_buoy_band_s": band_tz(ft, st),
                     "tz_measured_s": tz,
                     "note": ("buoy band for Tz assumed 0.025-0.58 Hz (Datawell DWR MkIII, UNVERIFIED for CCO "
                              "processing); a large Tz misfit means the real spectrum is not JONSWAP-shaped"),
                     **({} if measured_info is None else {"measured": measured_info})},
        "schema3": schema3,
        "missing": MISSING if measured_info is None else [MISSING_MEASURED_SPECTRUM] + MISSING[1:],
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data-root", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--case", choices=sorted(CASES), action="append")
    parser.add_argument("--spectrum-file", type=Path, default=None,
                        help="measured two-column spectrum (only with one --case)")
    args = parser.parse_args(argv)
    cases = args.case or sorted(CASES)
    if args.spectrum_file is not None and len(cases) != 1:
        parser.error("--spectrum-file needs exactly one --case")
    mc = gust_peak_factor_table()
    args.out.mkdir(parents=True, exist_ok=True)
    for case_id in cases:
        case = build_case(case_id, CASES[case_id], args.data_root, mc, args.spectrum_file)
        text = json.dumps(case, indent=1, sort_keys=True, ensure_ascii=True) + "\n"
        path = args.out / f"{case_id}.json"
        path.write_bytes(text.encode("ascii"))
        d = case["derived"]
        print(case_id, "sha256", hashlib.sha256(text.encode("ascii")).hexdigest())
        print("  waves Hm0 %.3f Tp %.3f Tz %.3f from %.1f spread %.1f gamma_dnv %.3f | table Tz full %.3f band %.3f"
              % (d["waves"]["hm0_m"], d["waves"]["tp_s"], d["waves"]["tz_s_measured"],
                 d["waves"]["dirp_from_deg_magnetic"], d["waves"]["spread_deg"], d["waves"]["dnv_gamma"],
                 case["spectrum"]["table_tz_full_s"], case["spectrum"]["table_tz_buoy_band_s"]))
        print("  wind mean %.3f U10 %.3f from %.1f G %.4f I %.4f | current %.3f m/s to %.1f | offsets wind %.1f cur %.1f"
              % (d["wind"]["mean_mps_at_anemometer"], d["wind"]["u10_mps"], d["wind"]["dir_from_deg"],
                 d["wind"]["gust_factor_hour"], d["wind"]["gust_intensity"], d["current"]["speed_mps"],
                 d["current"]["flow_to_compass_deg"], d["directions"]["wind_offset_ccw_deg"],
                 d["directions"]["current_offset_ccw_deg"]))


if __name__ == "__main__":
    main()
