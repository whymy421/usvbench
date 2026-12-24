"""State-anchored hazards (rule state_anchored_v3 since commit 13, release rule predict2s_backstop_v1 since stage 1b):
core.py (rule arithmetic), contact.py (exact contact of a delivered hazard), bridge.py (env-side runtime), tables.py
(vessel parameters from the registry and the MEASURED manoeuvring table manoeuvre_table_v1.json, tier / avoidability /
NA tables, the certificate header)."""
from . import core
from . import contact
from .core import RULE_VERSION, DYNAMIC_SUITE_VERSION, APPEARING_SUITE_VERSION, SPEED_MULTIPLES
from .bridge import SAHazardBridge, RowSpec, l_ref_fallback
from .tables import (vessel_for, vessel_for_c12, header, tier_table, na_table, turn_rate, load_manoeuvre_table,
                     MANOEUVRE_TABLE_SHA256)
from . import twin

__all__ = ["core", "contact", "RULE_VERSION", "DYNAMIC_SUITE_VERSION", "APPEARING_SUITE_VERSION", "SPEED_MULTIPLES",
           "SAHazardBridge", "RowSpec", "l_ref_fallback", "vessel_for", "vessel_for_c12", "header", "tier_table",
           "na_table", "turn_rate", "load_manoeuvre_table", "MANOEUVRE_TABLE_SHA256", "twin"]
