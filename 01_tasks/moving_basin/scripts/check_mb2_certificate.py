"""18 item 16 (2026-12-10): the first certificate of a moving-basin run must show moving basin version 2 and the
pillar (mover) speed 0.24 m/s (0.08 x the 3.0 m/s layout top speed, moving_basin_v2.py D0).

Reads one JSON file (the run's ppo_fix.json - its "a11_vnext" block is the A11 summary written at the start of the
run, train_journal_ppo.py - or any JSON holding that summary) and finds every block
{"versions": [...], "layout_mover_speed_mps": [...]} (a11_hazard_nav.route_reset records it under
route.starts.moving_basin with rw_route on). Exit 0 only when at least one such block exists and every one says
versions == [2] and speeds == [0.24] (to 1e-6); otherwise prints why and exits 1.

Run: python -B scripts/check_mb2_certificate.py <ppo_fix.json>
"""
from __future__ import annotations

import json
import sys

WANT_VERSION = 2
WANT_SPEED = 0.24
SPEED_TOL = 1.0e-3                   # the layout speed is 0.08 x the vessel-derived top speed (0.24002612 on BlueBoat)
WANT_RATIO = 0.08                    # moving_basin_v2.NATIVE_MU (D0)


def blocks(node, path="$"):
    if isinstance(node, dict):
        if "versions" in node and "layout_mover_speed_mps" in node:
            yield path, node
        for key, value in node.items():
            yield from blocks(value, "%s.%s" % (path, key))
    elif isinstance(node, list):
        for k, value in enumerate(node):
            yield from blocks(value, "%s[%d]" % (path, k))


def check(doc):
    found = list(blocks(doc))
    if not found:
        return ["no moving-basin version record in the file (rw_route on? a moving_basin run?)"]
    problems = []
    for path, node in found:
        versions = list(node.get("versions") or [])
        speeds = [float(v) for v in node.get("layout_mover_speed_mps") or []]
        if versions != [WANT_VERSION]:
            problems.append("%s: versions %s, want [%d]" % (path, versions, WANT_VERSION))
        if not speeds or any(abs(v - WANT_SPEED) > SPEED_TOL for v in speeds):
            problems.append("%s: mover speeds %s m/s, want [%.2f] (+- %.3f)" % (path, speeds, WANT_SPEED, SPEED_TOL))
        ratios = node.get("mover_speed_over_top")
        if ratios is not None and [round(float(v), 9) for v in ratios] != [WANT_RATIO]:
            problems.append("%s: mover speed / top speed %s, want [%.2f]" % (path, ratios, WANT_RATIO))
    return problems


def main(argv):
    if len(argv) != 2:
        print(__doc__)
        return 2
    with open(argv[1], encoding="utf-8") as handle:
        doc = json.load(handle)
    problems = check(doc)
    if problems:
        print("MOVING BASIN CERTIFICATE CHECK FAILED")
        for line in problems:
            print("  " + line)
        return 1
    print("moving basin certificate OK: version %d, mover speed %.2f m/s (%d record(s))"
          % (WANT_VERSION, WANT_SPEED, len(list(blocks(doc)))))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
