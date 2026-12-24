import csv,collections,math,sys,statistics as st
import importlib.util as U_; _s=U_.spec_from_file_location("strata_",r"C:\usvb\crossflow_work\_dkx_src\tasks\_shared\conditions\strata.py"); S=U_.module_from_spec(_s); sys.modules["strata_"]=S; _s.loader.exec_module(S)
SP={1:.25,2:.5,3:1.,4:1.5}; DIRN={0.:"following",180.:"head",90.:"cross",270.:"cross"}
def label(U,t):
    p=t%180.; p=min(p,180.-p)
    if U*math.sin(math.radians(max(0.,p-15.)))>.3: return "a"
    return "b" if (abs(U-.5)<1e-9 and p==45.) or (abs(U-.25)<1e-9 and p==90.) else "c"
D=r"C:\usvb\newmix_src\paper_bing_quick_20261215\from4090_scores"; Q=r"C:\usvb\crossflow_work\work\reward_audit_20261112\PPO_DESIGN_20261210\scripts\scores_offline\d01_main_v31_20261210"
rd=lambda p:csv.DictReader(open(p,encoding="utf-8-sig"))
V={}
for bc,p in {"bb_pid":Q+r"\bb_pid\episodes.csv","bb_mppi":Q+r"\bb_mppi\episodes.csv","wamv_pid":D+r"\wamv_pid_episodes.csv","wamv_mppi":D+r"\wamv_mppi_episodes.csv"}.items():
    for r in rd(p):
        if r["task"] in ("docking","harbour_mission"): V[r["cell"],r["env"],r["episode"]]=r
E=[]
for r in rd(r"C:\usvb\newmix_src\rejudge_bing_20261215\d01\out_final_RUN20261215-01\per_episode_final.csv"):
    if r["task"] not in("dk","harb"): continue
    s=r["suite_short"]; U=SP[int(s[-1])] if s.startswith("cur_D") else (.25 if s.startswith("allsuites") else 0.)
    i=int(S.stratum_indices([int(r["episode"])*64+int(r["env"])],41041)[0]); th=S.STRATA[i][1]
    r["lab"]=label(U,th) if U else "c"; r["dir"]=DIRN.get(th,"oblique"); E.append(r)
suc=("on_time","late"); kind=lambda c:"S" if c in suc else {"dangerous_terminal":"D","safe_failure":"F","abnormal_manoeuvre_timeout":"A"}.get(c,c)
def cnt(x,k): c=collections.Counter(kind(r[k]) for r in x); n=len(x); return f"n{n} S{c['S']}({100*c['S']/n:.1f}) D{c['D']}({100*c['D']/n:.1f}) F{c['F']} A{c['A']}"
for t in("dk","harb"):
  for b in("bb","wamv"):
    for c in("pid","mppi"):
        X=[r for r in E if (r["task"],r["boat"],r["ctrl"])==(t,b,c)]
        for nm,f in(("all",lambda r:1),("a",lambda r:r["lab"]=="a"),("b",lambda r:r["lab"]=="b"),("no a",lambda r:r["lab"]!="a"),("no a, no cur_D4",lambda r:r["lab"]!="a" and r["suite_short"]!="cur_D4"),("no cur_D4",lambda r:r["suite_short"]!="cur_D4")):
            Y=[r for r in X if f(r)]; print(t,b,c,nm,"| v2",cnt(Y,"class_v2"),"| bing",cnt(Y,"class_new"))
        sa=[r for r in X if r["lab"]!="a"]
        for k in("class_v2","class_new"): pass
        sev=[float(V[r["cell"],r["env"],r["episode"]]["severity"] or 0) for r in sa if (r["cell"],r["env"],r["episode"]) in V]; print("    safety without a (v2 severity)",round(100*(1-st.mean(sev)),2),len(sev))
print("== direction table, small vessel, class a: v2 -> bing  D/F/A/S, median impact of bing dangers")
for t in("dk","harb"):
  for c in("pid","mppi"):
    for lv in(1,2,3,4):
      for d in("head","oblique","cross","following"):
        X=[r for r in E if r["task"]==t and r["boat"]=="bb" and r["ctrl"]==c and r["suite_short"]==f"cur_D{lv}" and r["dir"]==d]
        ch=[(r["env"],r["class_v2"],r["class_new"]) for r in X if kind(r["class_v2"])!=kind(r["class_new"])]
        im=[float(V[r["cell"],r["env"],r["episode"]]["impact_v_mps"]) for r in X if r["class_new"]=="dangerous_terminal" and V[r["cell"],r["env"],r["episode"]]["impact_v_mps"]]
        print(t,c,f"D{lv}",d,X[0]["lab"],cnt(X,"class_v2"),"->",cnt(X,"class_new"),"med v",round(st.median(im),2) if im else "-",ch[:6])
print("== berth latency example"); 
for c in("pid","mppi"):
    for b in("bb","wamv"):
        for lv in(1,2,3,4):
            X=[r for r in E if r["task"]=="dk" and r["boat"]==b and r["ctrl"]==c and r["suite_short"]==f"plat_D{lv}"]; print(b,c,f"plat_D{lv}",cnt(X,"class_v2"),"->",cnt(X,"class_new"),"k",X[0]["k_v2"],X[0]["k_new"])
            if lv and [1 for r in X if r["env"]=="0"]: print("     env0 ep0",[(r["class_v2"],r["class_new"]) for r in X if r["env"]=="0"])