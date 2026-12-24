"""Merge per_cell\*.json -> cells.csv, episodes.csv.gz, totals.csv, inventory.csv. Rewrites only its own four files."""
import collections,csv,gzip,json,os,statistics,sys
sys.stdout.reconfigure(encoding="utf-8")
T=os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0,T)
from sets import SETS,X,D
from truncate_cells import CLASSES,cells,TASKS
PAPER={"RIL43M2","RIL44M2","FCB42M2","FCB43M2","FCB44M2","DK42V2C","DK43V2C","SK42M2","SK43M2","SK44M2","D01","RE42M2_exam","IB43M2","SC42M2","SC43M2","SC44M2","PF42M2","PF43M2_exam","PF44M2_exam","RE43M2_exam","RE44M2_exam","IB42M2","IB44M2"}    # RI42M2 is the old reward: moved to old_version on 2026-12-22
HAZ={"PF42M2_haz","SC42M2_haz","SC43M2_haz","IB42M2_haz","FCB42M2_haz","FCB43M2_haz","RE42M2_haz","RE43M2_haz"}; FULL={"PHT43M2_full","PHT44M2_full"}
RETEST={"RE42M2","RE43M2","RE44M2","PF43M2","PF44M2"}|HAZ; LATER={"MW43M2","PHT43M2","PHT44M2"}|FULL
# older groups whose certificates are all inside a later group that also has the traces (fifth batch): never add the two together
SUPERSEDED={"RE42M2":"RE42M2_haz","RE43M2":"RE43M2_haz","PHT43M2":"PHT43M2_full","PHT44M2":"PHT44M2_full"}
role=lambda m:"current" if m in PAPER else "current_hazard_retest_only" if m in RETEST else "current_partial_or_new" if m in LATER else "old_version"
# cells kept in cells.csv but left out of the totals (RIL43M2 waves_D4 left this list on 2026-12-22, see 例外_浪D4开局就坏的局.md)
NOT_IN_TOTAL=set()    # SK44M2 and IB44nN waves_D4 left it on 2026-12-22 too (rule signed by the controller)
def split(c):
    a,_,l=c.rpartition("_")
    return (a,l) if a and l[:1] in "DL" and l[1:].isdigit() else (c,"")
def stats(rows):
    cnt=[r for r in rows if r["status"]=="counted"]; c=collections.Counter(r["class"] for r in cnt)
    o={"n_records":len(rows),"n_total":len(cnt)}; o.update({k:c[k] for k in CLASSES})
    assert sum(c.values())==len(cnt) and set(c)<=set(CLASSES)
    cl=[r["min_clearance_m"] for r in cnt if r.get("min_clearance_m") is not None]
    o["min_clearance_m_min"]=round(min(cl),4) if cl else ""; o["min_clearance_m_median"]=round(statistics.median(cl),4) if cl else ""
    o["n_clearance"]=len(cl); o["n_clearance_missing_no_trace"]=sum(r.get("clearance_source")=="missing_no_trace" and r.get("cert_min_clearance_m") is not None for r in cnt)
    o["cert_collision_raw"]=sum(r["cert_collision"] for r in rows)
    o["cert_collision_counted_episodes"]=sum(r["cert_collision"] for r in cnt)
    o["collision_removed_by_cut"]=o["cert_collision_counted_episodes"]-c["collision"]
    o["post_limit_danger_all_types"]=sum(bool(r.get("post_limit_event")) for r in cnt)
    o["n_broken_start_released"]=sum(r["status"]=="broken_start" for r in rows); o["broken_start_envs"]=" ".join(str(r["env"]) for r in rows if r["status"]=="broken_start")
    o["n_not_applicable"]=sum(r["status"]=="not_applicable" for r in rows)
    na=[r for r in cnt if not r["pool_not_admitted"]]
    o["n_pool_not_admitted_kept"]=len(cnt)-len(na); c2=collections.Counter(r["class"] for r in na)
    o.update({"adm_"+k:c2[k] for k in CLASSES}); return o
def write(name,rows):
    with open(os.path.join(T,name),"w",newline="",encoding="utf-8-sig") as fh:
        w=csv.DictWriter(fh,list(rows[0])); w.writeheader(); w.writerows(rows)
out=[];group=collections.defaultdict(list);miss=[];got={}
ef=["vessel","task","method","seed","model","condition","level","env","ep","status","class","event_s","limit_s","standard_s","k_extreme","direct_run_time_s","recorded_limit_s","elapsed_s","finish_s","past_limit","post_limit_event","termination_reason","outcome","cert_collision","first_contact_s","min_clearance_m","clearance_source","clearance_missing_samples","cert_min_clearance_m","pool_not_admitted","line_share","line_ok"]
r6=lambda v:round(v,6) if isinstance(v,float) else v
with gzip.open(os.path.join(T,"episodes.csv.gz"),"wt",newline="",encoding="utf-8",compresslevel=5) as fh:
    w=csv.DictWriter(fh,ef,extrasaction="ignore",restval=""); w.writeheader()
    for key,m in cells():
        p=os.path.join(T,"per_cell",key+".json")
        if not os.path.exists(p): miss.append(key); continue
        d=json.load(open(p,encoding="utf-8")); me=d["meta"]; got[key]=me; con,lev=split(m["cond"])
        h=dict(vessel=m["vessel"],task=m["task"],method=m["method"],seed=m["seed"],condition=con,level=lev,model=m["model"],role=role(m["model"]))
        for r in d["rows"]:              # a certificate's own clearance leaves out the added obstacles (checked on the traced cells)
            if r.get("clearance_source")=="certificate_ended_inside" and (con=="app" or (con=="dyn" and m["task"]!="moving_basin")):
                r["min_clearance_m"]=None; r["clearance_source"]="missing_no_trace"
        for r in d["rows"]: w.writerow({k:r6(v) for k,v in dict(h,**r).items()})
        ks={r["k_extreme"] for r in d["rows"] if r.get("k_extreme")}
        out.append(dict(h,**stats(d["rows"]),k_extreme="/".join("%g"%k for k in sorted(ks)),has_trace=int(me["traced"]),table_sha256=me["table_sha256"][:8],cert_recorded_table="/".join(me["recorded_table"]),note=m["note"],cert=m["cert"],cert_sha256=me["cert_sha256"]))
        if (m["model"],m["cond"]) not in NOT_IN_TOTAL: group[tuple(h[k] for k in("vessel","task","method","seed","model","role"))].append(d["rows"])
write("cells.csv",out)
tot=[]
for g,rr in group.items():
    s=stats([r for rs in rr for r in rs]); s.pop("broken_start_envs"); tot.append(dict(zip(("vessel","task","method","seed","model","role"),g),n_cells=len(rr),**s))
# owner side ruling 2026-12-22 (RUN20261212-07 addendum 2, section 6): this seed is listed alone, never in a three-seed mean or variance
# changed later by the owner (controller's message of 2026-12-24): all three seeds count. That seed 44 stopped before its planned steps stays written.
MEAN_NOTE={"SK44M2":"没练满；三颗都算进平均（12-22 原定不进平均，作者后来改定）"}
for r in tot: r["seed_mean_note"]=MEAN_NOTE.get(r["model"],""); r["superseded_by"]=SUPERSEDED.get(r["model"],"")
write("totals.csv",tot)
print("cells",len(out),"missing",miss[:10],len(miss))
# ---- inventory
Q=X+r"迁回_20261215\第二批_论文和重判\解开\rejudge_bing_20261215"+"\\"
score={"FCB":X+r"fc_exam_20261215\scores\judge_cells.csv","DK43":X+r"dock43_exam_20261215\scores","DK42V":X+r"dock42_exam_20261216\scores","DK42r":Q+r"offline\out_DK42r6L\cells_v2_bing.csv",
 "SK":Q+r"sk\out\bing_SK%sM2_with_exceptions\judge_cells.csv","RE":Q+r"reach_scatter\out\bing_RE%sM2_full\judge_cells.csv","SC":Q+r"reach_scatter\out\bing_SC%sM2_full\judge_cells.csv",
 "RI_M2":Q+r"ring\out\bing_with_exceptions\judge_cells.csv","IB_M2":Q+r"offline\out_IB_M2\cells_v2_bing.csv","n":Q+r"offline\out_%s\cells_v2_bing.csv","PF":Q+r"pf\quick\from_4090\out_full_bing__judge.json",
 "D01":Q+r"pidmppi_d01\rejudge_cells_wavesd4_bing.csv","WAMV":X+r"wamv_scale_20261221\kext\out_v2\wamv_classical_rejudge_v2.csv","MW42":X+r"mwexam_add1_20261217\score_mw_MW42M2.csv","PHT42":X+r"mwexam_add1_20261217\score_t11_PHT42M2.csv"}
inv=[]
def add(v,t,me,s,mo,ro,nc,nt,cl,sc,missing,note=""):
    if sc and not os.path.exists(sc): sc="缺（%s 不在）"%sc
    inv.append(dict(vessel=v,task=t,method=me,seed=s,model=mo,role=ro,n_cert_cells=nc,n_trace_cells=nt,cert_location=cl or "缺",score_file=sc or "缺",missing=missing,note=note,status="" if me!="ppo" else "没学会、无正式成绩" if (t,int(s)) in(("docking",44),("moving_basin",44)) or mo=="RIB-BB-42M2" else "待定" if mo in("PHT42M2","PHT43M2","PHT44M2","MW42M2")or mo in FULL else "待取" if nc==0 and mo.endswith("_haz") else "不是成绩" if ro=="not_a_result" else "有正式成绩"))
SKT={"SK42M2":r"station_hold\work\SK42M2\q_SK42M2\certs（原 tar 在 from_5070_backup_20261222\batch6_sk_hold_20261222\SK42M2_exam_<RENTED>）","SK43M2":r"extracted_20261222\SK43M2\q_SK43M2\certs","SK44M2":r"station_hold\work\SK44M2\q_SK44M2\certs（原 tar 在 from_5070_backup_20261222\batch6_sk_hold_20261222\SK44M2_exam_4080）"}
byg=collections.defaultdict(list)
for r in out: byg[r["vessel"],r["task"],r["method"],r["seed"],r["model"]].append(r)
for (v,t,me,s,mo),rs in byg.items():
    nt=sum(r["has_trace"] for r in rs); n=len(rs); cl="; ".join(sorted({os.path.dirname(r["cert"]) for r in rs}))
    if mo=="D01": sc=score["WAMV"] if v=="wamv" else score["PF"] if t=="path_following" else score["D01"]
    else:
        k=mo[:2]; sc=score["FCB"] if mo[:3]=="FCB" else score["DK43"] if mo=="DK43V2C" else score["DK42V"] if mo=="DK42V2C" else score["DK42r"] if mo=="DK42r6L" else score["SK"]%s if k=="SK" else score["RE"]%s if k=="RE" else score["SC"]%s if k=="SC" else score["PF"] if mo in("PF42M2","PF43M2","PF44M2","PF43M2_exam","PF44M2_exam") else score["n"]%mo if mo in("FC42n","FC43n","FC44n","IB42n","IB43n","IB44n") else score["IB_M2"] if mo=="IB43M2" else score["RI_M2"] if mo in("RI42M2","RI43M2","RI44M2") else None
    ms=[]; note=""
    if mo=="RE42M2": ms.append("正式考试 46 格另列为 RE42M2_exam")
    elif mo in("PF43M2","PF44M2"): ms.append("正式考试 46 格另列为 %s_exam"%mo)
    elif mo in RETEST: ms.append("正式考试的 46 格证书和轨迹缺，只有险情补考 %d 格"%n)
    if mo[:3]=="PHT": ms.append("正式考试其余格的证书和轨迹缺，只有险情格、静水、浪 D4 共 %d 格"%n)
    if mo in SKT: nt=46; note="带轨迹的原包已在本机："+SKT[mo]+"，46 张证书和这里逐个 sha 相同，每格 64 条轨迹；cells.csv 的旧行没改，has_trace 仍是 0"
    elif nt<n: ms.append("轨迹缺 %d 格"%(n-nt))
    if mo=="PF42L2": note="旧版模型"
    if mo in("DK42V2C","DK42r6L"): note="另有 waves_D4_r2 重跑一格，没算（论文用 waves_D4）"
    if mo=="RIL43M2": note="第二段（只把迟到的到达分降 15），RIL-BB-43M2 第 12800 步；waves_D4 在 5070 被拒收，总管 2026-12-22 定按论文第 280 行的规矩算进合计，见 例外_浪D4开局就坏的局.md"; sc=None
    if mo=="RIL44M2": note="第二段（只把迟到的到达分降 15）"
    if mo=="RE42M2_exam": note="RE42M2 的正式考试（第 32000 步），5070 原包；表里加 _exam 是为了和同名的险情补考分开；waves_D4 按论文补签的例外计入"
    if mo in("PF42M2","PF43M2_exam","PF44M2_exam"): note="正式考试原包，一直在本机 C 盘，2026-12-22 晚才并进来；成功规则 line90_2m；"+("险情补考另列为 PF42M2_haz" if mo=="PF42M2" else "加 _exam 是为了和同名的险情补考分开；waves_D4 被自检拒收，按总管签的浪 D4 规则算进合计")
    if mo[:2]=="SC": note="5070 考试原包，2026-12-22 拷回；waves_D4 被自检拒收，按总管签的浪 D4 规则算进合计，七条都用证书查过"
    if mo=="IB43M2": note="5070 原包，第 28800 步；waves_D4 按论文口径计入"
    if mo=="IB44nN": note="另一个旧模型存档（HZR-IB-BB-44n 第 19200 步），不是 IB44n（第 22400 步），也不是论文用的 IB44M2；从没正式判过；waves_D4 被拒收，2026-12-12 签过放行例外（ee4b98af），但没开过判；2026-12-22 起按总管签的浪 D4 规则算进合计；论文不用这个模型"
    if mo in("RI42M2","RI43M2","RI44M2"): note="5070 原包，第一段奖励；waves_D4 按论文签过的例外计入"+("；现行是 RIB-BB-42M2（没学会）。2026-12-22 由现行改标旧版。来历见 model_provenance.csv：训练记录 2026-12-22 从 5070 拷回，训练树 b8c8f30d" if mo=="RI42M2" else "；现行已换成 RIL")
    if mo in("RI42n","RI43n","FC42n","FC43n","FC44n","IB42n","IB43n","IB44n"): note="旧版 n 模型"
    if mo in("FC42M2","FC43M2","FC44M2"): note="旧奖励，论文已换成 FCB"
    if mo=="SK44M2": note+="；waves_D4 自 2026-12-22 起按总管签的浪 D4 规则算进合计，12-14 的“仍记无效”作废；没有训练记录"
    if mo=="DK43V2C": note="证书目录名叫 dk_42r6L，内容是种子 43（ep_DK43.csv 逐局对过）"
    if mo in RETEST|{"PHT43M2","PHT44M2","MW43M2"}: note=(note+" twin_* 配对重放格没算").strip()
    if mo in("RE43M2","RE44M2"): ms=[q for q in ms if not q.startswith("正式考试的 46 格")]; ms.insert(0,"正式考试 46 格另列为 %s_exam"%mo)
    if mo in("PHT43M2","PHT44M2"): ms=[q for q in ms if not q.startswith("正式考试其余格")]
    if mo in SUPERSEDED: note=(note+" 这几格的证书全在 %s 里（那边带轨迹），两行是同一批局，别加在一起。看 %s 就行"%(SUPERSEDED[mo],SUPERSEDED[mo])).strip()
    if mo in("RE43M2_exam","RE44M2_exam","IB42M2","IB44M2"):
        ms=[]; sc=score["IB_M2"] if mo[:2]=="IB" else score["RE"]%s
        note="正式考试原包，第五批 2026-12-22 从 5070 拷回；"+{"RE43M2_exam":"加 _exam 是为了和同名的险情补考分开；waves_D4 被自检拒收，有签过的例外（280ce507，判分报告引用）","RE44M2_exam":"加 _exam 是为了和同名的险情补考分开；waves_D4 没被拒收","IB42M2":"同一个包里还有旧模型 IB42n 的对照重放，按存档 sha 分开，没取；waves_D4 被自检拒收，有签过的例外（RUN20261211-17 补记，ab845462）","IB44M2":"waves_D4 被自检拒收，有签过的例外（RUN20261211-17 补记，ab845462）"}[mo]
    if mo in HAZ:
        ms=[]; sc=X+r"from_5070_backup_20261222\batch5_certs_20261222\hazexam\clkroll\rollout_results.json"
        note="险情补考，第五批 2026-12-22 从 5070 拷回，正式险情格 %d 格加静水对照 1 格；首轮带 CLOCK_NOT_DELIVERED（障碍一局都没放出来）的格换成 clkroll 重跑的；twin_* 配对重放没算"%(n-1)+("；突现 D3 用 clk1218b 的试跑证书，RUN20261218-05 第 4 节写明算、不重跑" if mo=="IB42M2_haz" else "")
    if mo in FULL:
        ms=[]; sc=X+r"exam08_20261218\PHT43M2_breakdown_20261219.txt" if mo=="PHT43M2_full" else None
        note="完整 53 格：正式考试 47 格加险情 6 格，第五批 2026-12-22 从 5070 拷回，都有轨迹。险情那一段重录的静水和 twin_* 没算"
    add(v,t,me,s,mo,role(mo),n,nt,cl,sc,"；".join(ms) or "无",note)
A="证书缺、轨迹缺"
for s in(42,43,44):
    for t_,m_ in(("path_following","PF"),("scatter","SC"),("iceberg","IB"),("forced_crossing","FCB")):
        if (m_,s) in(("SC",44),("IB",43),("IB",44),("FCB",44)): add("blueboat",t_,"ppo",s,"%s%dM2_haz"%(m_,s),"current_hazard_retest_only",0,0,None,None,A,"险情补考。5070 上只有空壳目录，多半在 4080，等 12-23 开机再取，先留空")
add("blueboat","docking","ppo",44,"","current",0,0,None,None,A,r"现行，没学会，没正式考过。出处：paper_r9_drafts_20261222\替换句清单_20261222.md 第 1356 行；挑档的十个点见 dock44_results_20261216\ten_points_route.txt")
add("blueboat","moving_basin","ppo",42,"MW42M2","current_partial_or_new",0,0,None,score["MW42"],A,"打分表的碰撞列恒为 0，不可信（score_table.py:21 数错字）")
add("blueboat","moving_basin","ppo",44,"","current",0,0,None,None,A,r"现行，没学会，没正式考过。出处：paper_r9_drafts_20261222\替换句清单_20261222.md 第 1190、1356 行；静水 64 局成功 0，见 exam08_20261218 的 RUN20261218-08 考试单第 1 节")
add("blueboat","path_hazard","ppo",42,"PHT42M2","current_partial_or_new",0,0,None,score["PHT42"],A,"打分表的碰撞列恒为 0，不可信（score_table.py:21 数错字）")
add("blueboat","ring","ppo",42,"RIB-BB-42M2","current",0,0,None,None,"没有证书（没正式考过）",r"现行，没学会，没正式考过，没有证书。训练记录在 ring4244_bing_20261216\results_42\runs\RIB-BB-42M2，代码树 aad52527，12-16 训完 32000 步；加训一段 RIB-BB-42M2x1，本机只有它第 8000 步的选档证书 ring42_x1_20261217\look8000")
add("blueboat","ring","ppo",42,"RI42n (<RENTED> or <RENTED>, stopped)","not_a_result",0,0,os.path.join(X,r"wamv_scale_20261221\truncated_tables_20261222\extracted_20261222\RI42n_stopped\q_RI42n\certs"),None,"没考完，停在第 2 格，不能当成绩","租机上 12-12 重跑的 2 格；和表里 RI42n（4080 上 12-10 考的 q_hz_RI42，48 格）是同一个存档、不同的代码树和不同批次。第 2 格 env 56 对照不一致（那边撞了，这边成功），PARITY-MISMATCH，12-12 12:48Z 停。没并进任何表")
for r in inv: r["seed_mean_note"]=MEAN_NOTE.get(r["model"],"")
write("inventory.csv",sorted(inv,key=lambda r:(r["vessel"],r["task"],r["method"],str(r["seed"]),r["model"])))
for r in tot: print(r["vessel"][:4],r["task"],r["method"],r["seed"],r["model"],r["role"],"cells",r["n_cells"],"n",r["n_total"],[r[k] for k in CLASSES],"raw",r["cert_collision_raw"],"removed",r["collision_removed_by_cut"],"clr",r["min_clearance_m_min"],r["min_clearance_m_median"])