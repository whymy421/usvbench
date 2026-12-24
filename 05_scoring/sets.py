"""Certificate folders (absolute paths). name: (vessel, task, method, seed, model, role, folder, stem prefix, note)"""
X = r"<LOCAL>" + "\\"
D = r"<LOCAL>/D_Consolidated_20260929\claude code\codex_tasks\20261106_g77_ppo_step1\work\reward_audit_20261112" + "\\"
F = X + r"fc_exam_20261215\pulled" + "\\"
M = D + r"PULL_HZEXAM_M2_20261211" + "\\"
H = D + r"PULL_HZEXAM_20261210" + "\\"
C = X + r"clocktwin_20261218\rollout\certcopy_20261218" + "\\"
E8 = X + r"exam08_20261218" + "\\"
S = X + r"reach_reward_scale_20261219" + "\\"
SETS = [
 ("forced_crossing", 42, "FCB42M2", F + r"fcb42_<RENTED>_20261216T000622Z\x\q_FCB42M2\certs", "hz_FCB42M2_"),
 ("forced_crossing", 43, "FCB43M2", F + r"fcb43_<RENTED>_20261215T230740Z\x\q_FCB43M2\certs", "hz_FCB43M2_"),
 ("forced_crossing", 44, "FCB44M2", F + r"fcb44_<RENTED>_20261215T230805Z\x\q_FCB44M2\certs", "hz_FCB44M2_"),
 ("forced_crossing", 42, "FC42M2", M + r"fc_<RENTED>_20261211T194329Z\x\q_FC42M2\certs", "hz_FC42M2_"),
 ("forced_crossing", 43, "FC43M2", M + r"fc_<RENTED>_20261211T200855Z\x\q_FC43M2\certs", "hz_FC43M2_"),
 ("forced_crossing", 44, "FC44M2", M + r"fc_<RENTED>_20261211T201331Z\x\q_FC44M2\certs", "hz_FC44M2_"),
 ("forced_crossing", 42, "FC42n", H + r"4080\q_hz_FC42\certs", "hz_FC42_"),
 ("forced_crossing", 43, "FC43n", H + r"4080\q_hz_FC43\certs", "hz_FC43_"),
 ("forced_crossing", 44, "FC44n", H + r"4080\q_hz_FC44\certs", "hz_FC44_"),
 ("ring", 44, "RIL44M2", X + r"ring44_exam_20261217\pulled_4080\q_RIL44M2\certs", "hz_RIL44M2_"),
 ("ring", 43, "RIL43M2", X + r"wamv_scale_20261221\paper_check_20261222\from_5070\ril43_q_RIL43M2\certs", "hz_RIL43M2_"),
 ("ring", 42, "RI42n", H + r"4080\q_hz_RI42\certs", "hz_RI42_"),
 ("ring", 43, "RI43n", H + r"4080\q_hz_RI43\certs", "hz_RI43_"),
 ("iceberg", 42, "IB42n", H + r"5070\q_hz_IB42\certs", "hz_IB42_"),
 ("iceberg", 43, "IB43n", H + r"5070\q_hz_IB43\certs", "hz_IB43_"),
 ("iceberg", 44, "IB44n", H + r"5070\q_hz_IB44\certs", "hz_IB44_"),
 ("docking", 43, "DK43V2C", X + r"dock43_exam_20261215\scores\snap\dk_42r6L", "d01_dk_bb_ppo_"),
 ("docking", 42, "DK42V2C", S + r"docking_src\exam_certs\q42", "d01_dk_bb_ppo_"),
 ("docking", 42, "DK42r6L", D + r"PULL_D01DOCK_42r6L_20261206\q42r6L\certs", "d01_dk_bb_ppo_"),
 ("path_following", 42, "PF42L2", D + r"PULL_PFEXAM_42L2_20261208\q_pfexam\certs", ""),
 ("path_following", 43, "PF43M2", C + "4080_PF43M2", "hz_PF43M2_"),
 ("path_following", 44, "PF44M2", C + "4080_PF44M2", "hz_PF44M2_"),
 ("reach", 42, "RE42M2", C + "5070_RE42M2", "hz_RE42M2_"),
 ("reach", 43, "RE43M2", C + "5070_RE43M2", "hz_RE43M2_"),
 ("reach", 44, "RE44M2", C + "4080_RE44M2", "hz_RE44M2_"),
 ("station_keeping", 42, "SK42M2", S + r"定点_src\certs_SK42M2", "hz_SK42M2_"),
 ("station_keeping", 43, "SK43M2", S + r"定点_src\certs_SK43M2", "hz_SK43M2_"),
 ("station_keeping", 44, "SK44M2", S + r"定点_src\certs_SK44M2", "hz_SK44M2_"),
 ("moving_basin", 43, "MW43M2", E8 + "MW43M2_stage1", "t11_MW43M2_"),
 ("moving_basin", 43, "MW43M2", E8 + "MW43M2_stage2", "t11_MW43M2_"),
 ("path_hazard", 43, "PHT43M2", E8 + "PHT43M2_stage2", "t11_PHT43M2_"),
 ("path_hazard", 44, "PHT44M2", E8 + "PHT44M2_stage2", "t11_PHT44M2_"),
 ("path_hazard", 0, "PHTcheck", E8 + "waves_D4_check", ""),
]# 2026-12-22 afternoon: original exam packages copied back from the 5070 (appended after every old row)
N = X + r"wamv_scale_20261221\truncated_tables_20261222\extracted_20261222" + "\\"
P = "<LOCAL>/Apps\\usvb_remote_drivers\\PACK_PFEXAM_M2_20261211\\"
ADDED = [
 ("reach", 42, "RE42M2_exam", N + r"RE42M2\q_RE42M2\certs", "hz_RE42M2_"),
 ("iceberg", 43, "IB43M2", N + r"IB43M2\q_IB43M2\certs", "hz_IB43M2_"),
 ("iceberg", 44, "IB44nN", N + r"IB44nN\q_IB44nN\certs", "hz_IB44nN_"),
 ("ring", 42, "RI42M2", N + r"RI42M2\q_RI42M2\certs", "hz_RI42M2_"),
 ("ring", 43, "RI43M2", N + r"RI43M2\q_RI43M2\certs", "hz_RI43M2_"),
 ("ring", 44, "RI44M2", N + r"RI44M2\q_RI44M2\certs", "hz_RI44M2_"),
 ("scatter", 42, "SC42M2", N + r"SC42M2\q_SC42M2\certs", "hz_SC42M2_"),
 ("scatter", 43, "SC43M2", N + r"SC43M2\q_SC43M2\certs", "hz_SC43M2_"),
 ("scatter", 44, "SC44M2", N + r"SC44M2\q_SC44M2\certs", "hz_SC44M2_"),
 # path following: the original exam packages were on this PC all along; 43 / 44 carry _exam because the hazard retest rows already use the plain name
 ("path_following", 42, "PF42M2", P + r"results_port<RENTED>_fromfs\extracted_20261211T191405Z\q_42M2\certs", "pf_bb_42M2_"),
 ("path_following", 43, "PF43M2_exam", P + r"results_port<RENTED>_fromfs\extracted_20261211T191405Z\q_43M2\certs", "pf_bb_43M2_"),
 ("path_following", 44, "PF44M2_exam", P + r"results_port<RENTED>_20261211T160641Z\extracted_20261211T191405Z\q_44M2\certs", "pf_bb_44M2_"),
]
# 2026-12-22 evening, fifth batch from the 5070 (from_5070_backup_20261222\\batch5_certs_20261222), appended after every older row
B5 = X + r"from_5070_backup_20261222\batch5_certs_20261222" + "\\"
N5 = X + r"wamv_scale_20261221\truncated_tables_20261222\batch5_20261222\extracted" + "\\"
ADDED5 = [
 ("reach", 43, "RE43M2_exam", N5 + r"RE43M2\q_RE43M2\certs", "hz_RE43M2_"),
 ("reach", 44, "RE44M2_exam", N5 + r"RE44M2\q_RE44M2\certs", "hz_RE44M2_"),
 ("iceberg", 42, "IB42M2", N5 + r"IB42M2\q_IB42M2\certs", "hz_IB42M2_"),      # the same tar also holds q_IB42n (old model): not read
 ("iceberg", 44, "IB44M2", N5 + r"IB44M2\q_IB44M2\certs", "hz_IB44M2_"),
 ("path_hazard", 43, "PHT43M2_full", B5 + r"exam08_PHT\PHT43M2\q_PHT43M2\certs", "t11_PHT43M2_"),
 ("path_hazard", 44, "PHT44M2_full", B5 + r"exam08_PHT\PHT44M2\q_PHT44M2\certs", "t11_PHT44M2_"),
]
# hazard cells picked one by one. A cell whose first-round certificate carries CLOCK_NOT_DELIVERED (obstacle never released) comes from the
# clkroll re-run; the unmarked first-round cells stay; IB42 app_D3 is the accepted trial of RUN20261218-05 section 4 (clk1218b).
_h = lambda m, c, d: (c, B5 + "hazexam\\" + d + r"\certs\hz_%s_%s.json" % (m, c))
_roll = lambda m, cs: [_h(m, c, "clkroll\\q_" + m) for c in cs.split()]
_first = lambda m, cs: [_h(m, c, "q_" + m) for c in cs.split()]
_t11 = lambda m: [(c, B5 + r"exam08_PHT\%s\clkroll\q_%s\certs\t11_%s_%s.json" % (m, m, m, c)) for c in "app_D1 app_D2 app_D3 app_D4 dyn_D3 dyn_D4".split()]
PICKED5 = [
 ("path_hazard", 43, "PHT43M2_full", _t11("PHT43M2")),
 ("path_hazard", 44, "PHT44M2_full", _t11("PHT44M2")),
 ("path_following", 42, "PF42M2_haz", _first("PF42M2", "app_D1") + _roll("PF42M2", "app_D2 app_D3 app_D4 dyn_D3 dyn_D4 calm")),
 ("scatter", 42, "SC42M2_haz", _first("SC42M2", "app_D1") + _roll("SC42M2", "app_D2 app_D3 app_D4 dyn_D3 dyn_D4 calm")),
 ("scatter", 43, "SC43M2_haz", _roll("SC43M2", "app_D1 app_D2 app_D3 app_D4 dyn_D3 dyn_D4 calm")),
 ("iceberg", 42, "IB42M2_haz", _first("IB42M2", "app_D1") + _roll("IB42M2", "app_D2") + [_h("IB42M2", "app_D3", "clk1218b\\q_IB42M2")] + _roll("IB42M2", "app_D4 dyn_D3 dyn_D4") + _first("IB42M2", "calm")),
 ("forced_crossing", 42, "FCB42M2_haz", _first("FCB42M2", "app_D1 app_D2") + _roll("FCB42M2", "app_D3 app_D4 calm")),
 ("forced_crossing", 43, "FCB43M2_haz", _roll("FCB43M2", "app_D1 app_D2 app_D3 app_D4 calm")),
 ("reach", 42, "RE42M2_haz", _first("RE42M2", "app_D1") + _roll("RE42M2", "app_D2 app_D3 app_D4 dyn_D3 dyn_D4 calm")),
 ("reach", 43, "RE43M2_haz", _roll("RE43M2", "app_D1 app_D2 app_D3 app_D4 dyn_D3 dyn_D4 calm")),
]
