"""Paths, constants and the per-policy facts of the harbour splice trial (2026-12-19).

Everything here is read from the code trees / run records that were checked in 核对结果.md; each number names its
source.  Nothing here starts a simulation, trains, or changes a reward / referee / task file.

Frame: every position is env-local (the env origin subtracted), x along the harbour axis, y lateral, yaw counter-
clockwise from +x, body velocity = (surge, sway, yaw rate).  The harbour layout puts the boat at (0, 0).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

# relocatable: ROOT = the folder that mirrors E:\Storage\Projects\USVBench (on the run machine: the copied bundle);
# CHECK_DIR = the folder holding this `splice` package (trial_ab: a copy of harbour_splice_check_20261219)
CHECK_DIR = Path(__file__).resolve().parents[1]
ROOT = CHECK_DIR.parents[1]
SPLICE_DIR = CHECK_DIR / "splice"
RRS = ROOT / "reach_reward_scale_20261219"

# code trees (核对结果.md section 0; ids = scripts/code_tree.manifest_from_tree, first 8 hex)
TREE_DIRS = {
    "reach": RRS / "tree",
    "forced_crossing": RRS / "forced_crossing_src" / "tree",
    "scatter": RRS / "scatter_src" / "tree",
    "docking": RRS / "docking_src" / "tree",
    "path_hazard": RRS / "path_hazard_src" / "tree",
    "ring": CHECK_DIR / "ring42_tree_aad52527",
}
# the 797-file copy of the 5070 tree: its whole-tree hash (11eb1677, measured) is NOT 3d91c168 -> kept out of TREE_DIRS
PH_TRAIN_COPY = CHECK_DIR / "src" / "ph_train"
KNOWN_TREE_IDS = {"reach": "99ff5aa9", "forced_crossing": "d6cd215b", "docking": "96cee879",
                  "path_hazard": "3d91c168", "ring": "aad52527"}      # scatter: measured, see seeds/summary
HARBOUR_ENV_DIR = CHECK_DIR / "src" / "harbour_r6_work" / "port_obs57" / "tasks" / "harbor_mission"

CONTROL_HZ = 60
CONTROL_DT_S = 1.0 / 60.0
ACTION_DIM = 2                      # [surge, yaw], each in [-1, 1] (journal_env_mixin.py:866-875)
VESSEL = "blueboat_v2"
TIER = 2                            # journal geometry tier of every run in the record (核对结果 section 2)

# BlueBoat constants as the trainer reads them (a11_family: top_speed = referee.U_TOP_MPS, r_max from
# ppo_vnext_a11_terms.vessel_constants).  geometry.vessel_constants() re-reads them from the tree; the literals are the
# fallback and the value a test pins.
U_TOP_MPS = 3.000326502719915       # journal_referee_vnext.U_TOP_MPS['blueboat']
R_MAX_RPS = 1.582519769668579       # vessel_constants('blueboat_v2')['r_max_rps']
SPEED_SCALE_FIXED_MPS = 2.0         # obs_superset.SPEED_SCALE_MPS = ppo_vnext_a11_terms.SPEED_SCALE_FIXED_MPS
YAW_RATE_SCALE_FIXED_RPS = 1.0      # cfg.yaw_rate_obs_scale_rad_s on hazard_nav / docking / harbour
DOCK_DISTANCE_SCALE_M = 25.0        # docking_env_cfg.observation_distance_scale_m (25 x s, s = 1)
RAY_COUNT = 36
RAY_MAX_RANGE_M = 30.0              # journal_cfg_v2.RAY_SENSOR_MAX_RANGE_REF_M x s

# k tables of the TRAINING clock (a11_family.py:181-187, ppo_vnext_a11.load_train_table); name -> file in tasks/_shared
KEXT_FILES = {"v1": "referee_vnext_kext_v1.json", "v2": "referee_vnext_kext_v2_r4.json",
              "bing": "referee_kext_bing_v1.json"}
KEXT_SHA8 = {"v1": "d696b50e", "v2": "922b0da6", "bing": "2397dd92"}

REFERENCE_TOTAL_TIME_S = 41.53      # task sheet: "三段合计用时和 41.53 s 的差"

# decision rule of the sheet
HANDOVER_FAIL_WINDOW_S = 3.0        # a failure within 3 s after a handover is a "换手失败"
X_H_RANGE = (50.0, 65.0)            # x_h must land here, else stop
X_H_M = 53.0                        # 总管 12-19: formal docking start = 12 m from the gate line -> x_h = 65 - 12
VIRTUAL_END_1_AFTER_GATE_M = 8.0    # segment 1 virtual end: 8 m behind gate 2 -> (23, 0)

SEGMENTS = ("exit", "field", "dock")


@dataclass(frozen=True)
class PolicySpec:
    """What one small-task policy needs from an observation (all from ppo_fix.json / expected_plan, 核对结果 s3)."""
    key: str
    task: str
    carrier: str                    # hazard_nav | docking | path_hazard
    obs_dim: int
    obs_base: int
    speed_norm: str                 # fixed2 | vessel_top
    yawrate_norm: str               # fixed | vessel_rmax
    kext_table: str                 # v1 | bing  (table of the clock)
    dwell_s: float = 0.0
    dock_motion: bool = False
    decision_hz: int = 10
    hold_ticks: int = 6
    obs_frames: int = 1
    ray_count: int = RAY_COUNT
    ray_max_range_m: float = RAY_MAX_RANGE_M
    action_dim: int = ACTION_DIM
    tree_key: str = ""
    tree_dwell_from_referee: bool = True
    note: str = ""

    @property
    def clock(self) -> bool:
        return self.obs_dim >= self.obs_base + 2


# widths: reach 44, forced crossing 44, path_hazard 48, docking 49, ring 44, scatter 44 (核对结果 s3; scatter = expected_plan
# SC-BB-42M2 a11.obs_dim 44 / obs_extra 2 and the three scatter44 backup ppo_fix.json, this task).
SPECS = {
    "reach": PolicySpec("reach", "reach", "hazard_nav", 44, 42, "vessel_top", "fixed", "v1", tree_key="reach",
                        note="plan RE-BB-43M2: obs_speed_norm vessel_top, no kext_table switch (= v1)"),
    "forced_crossing": PolicySpec("forced_crossing", "forced_crossing", "hazard_nav", 44, 42, "vessel_top", "fixed",
                                  "bing", tree_key="forced_crossing",
                                  note="ppo_fix FCB-BB-4xM2: obs_speed_norm vessel_top, kext_table bing"),
    "scatter": PolicySpec("scatter", "scatter", "hazard_nav", 44, 42, "fixed2", "fixed", "v1", tree_key="scatter",
                          note="ppo_fix SC-BB-44M2x1: obs_speed_norm fixed2, no kext_table switch (= v1)"),
    "docking": PolicySpec("docking", "docking", "docking", 49, 44, "vessel_top", "fixed", "bing", dwell_s=5.0,
                          dock_motion=True, tree_key="docking",
                          note="ppo_fix D02-DK-BB-43V2Cx3: 44 base (6 + 36 + entered + hold) + clock 2 + dock motion 3"),
    "path_hazard": PolicySpec("path_hazard", "path_hazard", "path_hazard", 48, 46, "vessel_top", "vessel_rmax", "bing",
                              tree_key="path_hazard", note="not a segment of A / B; width registered for the record"),
    "ring": PolicySpec("ring", "ring", "hazard_nav", 44, 42, "vessel_top", "fixed", "bing", tree_key="ring",
                       note="not a segment of A / B; width registered for the record"),
}

# which policy drives which segment
SCHEMES = {
    "F1": ("ring",),                                    # fortress method jia
    "F2": ("forced_crossing", "scatter", "reach"),      # fortress method yi
    "F3": ("scatter",),                                 # fortress method bing
    "A": ("reach", "scatter", "docking"),
    "B": ("forced_crossing", "scatter", "docking"),
}
