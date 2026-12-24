"""The numbers behind the scenario fingerprints of two fortress certificates (this exam's and PID's), episode by episode.  Pure Python.
(= scene_compare.py of harbour_formal_4080_20261224; changed: the places are the fortress's, there is no contract record in a fortress record,
and the name of PID's own program variant is left out of the header.)
Rule (controller, 2026-12-23): the same fingerprint is the same.  Another one: the numbers behind it, each side's own, first have to give
that side's fingerprint again; then numbers the programs computed may differ by 1e-6, relative or absolute, angles the shortest way
round, and the largest difference is kept.  Parameters, seeds, random-number keys and episode numbers have to be exactly equal.
What cannot be opened like this is `cannot`, never a pass.  (Same rule as shared\\scene_check\\scene_check.py.)
Reads no outcome: only conditions and scenario_hashes."""
import importlib.util
import math
from pathlib import Path

LIMIT = 1e-6
ANGLES = {"world_flow_to_rad", "reference_axis_rad", "mean_direction_rad", "direction_world_rad"}
COMPUTED = {"applied_vessel_height_speed_mps", "gust_sigma_mps", "pos_noise_ar1_coefficient", "band_required_max_over_fp", "group_repeat_s",
            "sp", "ss", "tz_s", "component_frequency_range_hz", "band_edges_hz"}          # worked out by the program, not a setting
CONTEXT = ("vehicle", "family", "observation_contract", "physics_dt_s", "control_dt_s", "hydrodynamics_model", "vessel_profile", "physics_version",
           "direction_strata", "direction_offsets_rad", "resolved", "scenario_protocol_version", "grid_width", "footprint_filter", "froude_krylov_horizontal")
HEADER = ("task_id", "vessel", "level", "num_envs", "episodes_per_env", "physics_version", "hydrodynamics_model", "scientific_environment")
PLACES = ("layout", "rotation", "spawn_pose")                     # rebuilt by wave_rebuild.py with the tree's own layout code


def load_pairing(tree):
    """conditions/pairing.py of the tree: the code that made the fingerprints (json and hashlib only)."""
    spec = importlib.util.spec_from_file_location("harbour_pairing", str(Path(tree) / "tasks/_shared/conditions/pairing.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def header(h):
    pool = h.get("dynamic_hazards_header") or {}
    env = {k: v for k, v in (h.get("scientific_environment") or {}).items() if k != "USVBENCH_PID_VARIANT"}
    return dict({k: h.get(k) for k in HEADER}, scientific_environment=env, pool=[pool.get("pool_digest"), pool.get("pool_file_sha256")])


class Found:
    """wrong = not the same scenario, cannot = no way to tell, largest = {what: the largest difference that was let through or not}"""
    def __init__(self):
        self.wrong, self.cannot, self.largest = [], [], {}

    def number(self, item, name, ep, x, y):
        d = abs(math.remainder(x - y, 2.0 * math.pi)) if name in ANGLES else abs(x - y)
        r = d / abs(y) if y else (0.0 if d == 0.0 else math.inf)
        if d != 0.0:                                                      # not a number: != is true
            t = self.largest.setdefault("%s %s" % (item, name), {"different": 0, "max_abs": 0.0, "largest_of_the_smaller": 0.0})
            t["different"] += 1
            t["max_abs"], t["largest_of_the_smaller"] = max(t["max_abs"], d), max(t["largest_of_the_smaller"], min(d, r))
        if not (d <= LIMIT or r <= LIMIT):
            self.wrong.append("%s %s, episode %d/%d: differs by %.3g" % (item, name, *ep, d))

    def walk(self, item, ep, x, y, name="", exact=False):
        plain = (int, float)
        if isinstance(x, dict) and isinstance(y, dict) and set(x) == set(y):
            for k in sorted(x):
                self.walk(item, ep, x[k], y[k], k, exact)
        elif isinstance(x, list) and isinstance(y, list) and len(x) == len(y):
            for u, v in zip(x, y):
                self.walk(item, ep, u, v, name, exact)
        elif not exact and name in ANGLES | COMPUTED and type(x) in plain and type(y) in plain:
            self.number(item, name, ep, x, y)
        elif type(x) is not type(y) or x != y:
            self.wrong.append("%s %s, episode %d/%d: has to be exactly equal and is not" % (item, name, *ep))

    def settings(self, ep, a, b, seed):
        """Compared in every episode of every cell, also when all fingerprints are equal."""
        x, y = a["conditions"], b["conditions"]
        p, q = (dict(z["parameters"], presets=sorted(z["parameters"].get("presets") or [])) for z in (x, y))      # their order is no setting
        self.walk("parameters", ep, p, q, exact=True)
        for z, who in ((x, "this cell"), (y, "PID")):
            if (z["runtime"]["env_index"], z["runtime"]["episode_index"]) != ep or z["parameters"]["seed"] != seed:
                self.wrong.append("episode %d/%d of %s: another number or seed inside" % (*ep, who))
        for k in CONTEXT:
            self.walk("setting", ep, x["context"].get(k), y["context"].get(k), k)

    def items(self, P, ep, a, b, names):
        """The condition items whose fingerprints differ (direction, wind, current, position bias ...)."""
        for name in names:
            if name not in P.CONDITION_PRIMITIVES:
                continue
            sides = []
            for r, who in ((a, "this cell"), (b, "PID")):
                try:
                    c = P._effective(r["conditions"])[name]
                    if P.primitive_hash(name, c) != r["scenario_hashes"][name]:
                        raise ValueError("another fingerprint")
                    sides.append(dict(c) if isinstance(c, dict) else c)
                except (KeyError, TypeError, ValueError) as exc:
                    self.cannot.append("%s, episode %d/%d: the numbers of %s do not give its fingerprint (%s)" % (name, *ep, who, exc))
            if len(sides) == 2:
                if name == "waves" and all(isinstance(c, dict) for c in sides):       # the sea itself: wave_rebuild.py
                    for c in sides:
                        c.pop("realisation_sha256", None)
                    self.walk("waves", ep, *({k: v for k, v in r["conditions"]["runtime"]["waves"].items() if k != "realisation_sha256"} for r in (a, b)))
                self.walk(name, ep, *sides)
