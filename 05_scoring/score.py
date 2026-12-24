"""Safety / quality / task scores of the D01 PID and MPPI voyages under the bing limits (table 2397dd92), from the saved per-episode
scores; only the episodes listed in need_trace.csv are re-scored from their traces, with the unchanged v3 scorer.
usage: python -X utf8 -B score_bing.py traces|table"""
import sys,csv,os,json,collections,math,importlib.util,glob
W=r"C:\usvb\safety_bing_20261215"; sys.path.insert(0,W+r"\prog")
B=r"C:\usvb\newmix_src\paper_bing_quick_20261215\from4090_scores"; S=r"C:\usvb\crossflow_work\work\reward_audit_20261112\PPO_DESIGN_20261210\scripts\scores_offline\d01_main_v31_20261210"
csv.field_size_limit(10**9); rd=lambda p:csv.DictReader(open(p,encoding="utf-8-sig")); f=lambda s:float(s) if s not in("",None) else None
SUC=("on_time","late"); UT={"bb":3.000326502719915,"wamv":2.2590}
F={"bb_pid":S+r"\bb_pid\episodes.csv","bb_mppi":S+r"\bb_mppi\episodes.csv","wamv_pid":B+r"\wamv_pid_episodes.csv","wamv_mppi":B+r"\wamv_mppi_episodes.csv"}
m=lambda v:sum(v)/len(v) if v else float("nan")
def traces():
    from trace_reader import load_config,read_trace
    from safety_score import episode_safety
    from quality_score import episode_quality
    sp=importlib.util.spec_from_file_location("fk",r"C:\usvb\newmix_src\rejudge_bing_20261215\d01\job\failmode_krefit.py"); fk=importlib.util.module_from_spec(sp); sys.modules["fk"]=fk; sp.loader.exec_module(fk)
    cfg=load_config(W+r"\prog\config_scores_v3.json"); out=[]; bad=collections.Counter(); ex=[]
    OLD={}
    need=list(rd(W+r"\need_trace.csv")); keys={(r["cell"],r["env"],r["episode"]) for r in need}
    for bc,p in F.items():
        for r in rd(p):
            if (r["cell"],r["env"],r["episode"]) in keys: OLD[r["cell"],r["env"],r["episode"]]=r
    for r in need:
        k=(r["cell"],r["env"],r["episode"]); ep=read_trace(os.path.join(W,"traces",r["cell"],r["trace"]))
        U=UT[r["bc"].split("_")[0]]; res={}
        for tag,ext,cl in(("v2",float(r["ext_v2"]),r["v2"]),("bing",float(r["ext_bing"]),r["bing"])):
            n=min(ep.n,fk._limit_step(ext,ep.dt)+1); row={"class":cl,"samples_within_limit":str(n)}
            a=episode_safety(ep,U,cfg,row,cl in SUC); q=episode_quality(ep,U,cfg,row); res[tag]=(n,a,q)
        o=OLD[k]; n,a,q=res["v2"]
        chk={"samples":int(o["samples_judged"])==n,"severity":abs(float(o["severity"] or 0)-a["severity"])<1e-5,"0.75U":abs(float(o["sev_coll_0.75U"] or o["severity"] or 0)-a.get("sev_coll_0.75U",a["severity"]))<1e-5,"quality":(f(o["quality"]) is None and q["quality"] is None) or (f(o["quality"]) is not None and q["quality"] is not None and abs(f(o["quality"])-q["quality"])<1e-3)}
        for c,v in chk.items(): bad[c,v]+=1
        if not all(chk.values()) and len(ex)<8: ex.append((k,chk,o["samples_judged"],n,o["severity"],a["severity"],o["quality"],q["quality"]))
        n2,a2,q2=res["bing"]; out.append([*k,n,n2,a["severity"],a2["severity"],a2["severity_from"],a2.get("sev_coll_0.75U",a2["severity"]),"" if q["quality"] is None else q["quality"],"" if q2["quality"] is None else q2["quality"]])
    w=csv.writer(open(W+r"\trace_scores.csv","w",newline="",encoding="utf-8")); w.writerow("cell,env,episode,n_v2,n_bing,sev_v2,sev_bing,from_bing,sev075_bing,q_v2,q_bing".split(",")); w.writerows(out)
    print("v2 check on",len(out),"episodes:",{str(k):v for k,v in bad.items()}); [print(" MISMATCH",e) for e in ex]
def labels():
    def find(d):
        if isinstance(d,dict):
            v=d.get("direction_stratum")
            if isinstance(v,dict) and "class" in v: yield v
            for x in d.values(): yield from find(x)
        elif isinstance(d,list):
            for x in d: yield from find(x)
    L={}; sp={1:.25,2:.5,3:1.,4:1.5}; names=collections.Counter()
    for p in glob.glob(W+r"\certs_cur\*.json"):
        c=os.path.basename(p)[:-5]; U=sp[int(c[-1])] if "_cur_D" in c else .25
        for r in json.load(open(p,encoding="utf-8"))["records"]:
            v=next(find(r)); cl=v["class"]; names[cl]+=1
            phi=0. if cl in("head","following","ahead","astern","bow","stern") else 90. if "beam" in cl or "cross" in cl else 45. if "quarter" in cl or "oblique" in cl or "bow" in cl else None
            assert phi is not None,v
            la="a" if U*math.sin(math.radians(max(0.,phi-15.)))>.3 else "b" if (U==.5 and phi==45.) or (U==.25 and phi==90.) else "c"
            L[c,str(int(r["env"])),str(int(r["ep"]))]=la
    print("direction classes",dict(names)); return L
def table():
    T={(r["cell"],r["env"],r["episode"]):r for r in rd(W+r"\trace_scores.csv")}; need={(r["cell"],r["env"],r["episode"]):r for r in rd(W+r"\need_trace.csv")}
    R={(r["cell"],r["env"],r["ep"]):r for r in rd(r"C:\usvb\newmix_src\rejudge_bing_20261215\pidmppi_d01\out_bing_c5\per_episode_rejudge.csv")}
    O={(r["cell"],r["env"],r["episode"]):(r["class"],r["tenk"]) for r in rd(B+r"\final_fig_20261205_episodes.csv")}
    V1=json.load(open(r"C:\usvb\deadline_sensitivity_20261212\inputs_from_4090\referee_vnext_kext_v1.json"))["k_extreme"]
    MAP={"waves":"waves","wind":"wind","cur":"current","actcap":"actuator.cap","actgain":"actuator.gain","actlag":"actuator.lag","actres":"actuator.resistance","pnoise":"perception.noise","pbias":"perception.bias","plat":"perception.latency","pdrop":"perception.dropout","dyn":"dynamic","app":"appearing"}
    def kold(s): return 2.6 if s.startswith("calm") or "_D" not in s or s.rsplit("_D",1)[0] not in MAP else V1[MAP[s.rsplit("_D",1)[0]]][s.rsplit("_D",1)[1]]
    L=labels(); A=collections.defaultdict(lambda:collections.defaultdict(list)); note=collections.Counter(); hit=collections.defaultdict(list); fm={}; rows=[]
    lc=collections.Counter(); stop=collections.Counter()
    def fmo(cell):
        if cell not in fm: fm.clear(); fm[cell]={(x["env"],x["episode"]):x for x in rd(os.path.join(W,"fm",cell+".csv"))}
        return fm[cell]
    for bc,p in F.items():
        boat,ctrl=bc.split("_")
        for r in rd(p):
            if r["q_class"]=="not_applicable": continue
            k=(r["cell"],r["env"],r["episode"]); x=R[k]; t=r["task"]; q,b=r["q_class"],x["C5_verdict"]; e1,e2=float(x["x1.0_extreme_s"]),float(x["C5_extreme_s"])
            s=float(r["severity"] or 0); s7=float(r["sev_coll_0.75U"] or s); v=f(r["impact_v_mps"]); ob=r["impact_category"]; n2,n7=s,s7
            if b=="dangerous_terminal" and q!=b:
                o=fmo(r["cell"])[r["env"],r["episode"]]; v=float(o["impact_normal_speed_mps"]); ob=o["impact_object"]; U=UT[boat]
                n2=.4+.6*min(1,v/(2*U)); n7=.4+.6*min(1,v/(.75*U)); note["new danger, severity from saved impact speed"]+=1
            elif k in T and need[k]["nm"]: n2=float(T[k]["sev_bing"]); n7=float(T[k]["sev075_bing"]); note["safety from trace"]+=1; note["  of which severity changed"]+=abs(n2-s)>1e-6
            elif k in T and abs(float(T[k]["sev_bing"])-s)>1e-6: n2=float(T[k]["sev_bing"]); n7=float(T[k]["sev075_bing"]); note["safety changed by the berth exemption"]+=1
            qv=None
            if b in SUC:
                if k in T: qv=f(T[k]["q_bing"])
                else:
                    qv=f(r["quality"]); 
                    if r["beyond_limit"]=="True" and abs(e1-e2)>1e-6: note["kept old quality though trace runs past the old limit: "+t]+=1
            std=float(r["standard_time_s"]) if r["standard_time_s"] else float(x["C5_standard_s"])
            def ts(cl,ext):
                o=O.get(k)
                if cl in SUC:
                    if t=="station_keeping": return None if o is None or o[1]=="" or o[0] not in SUC else float(o[1])
                    if cl=="on_time": return 1e4
                    tt=f(r["episode_time_s"]) if q in SUC and r["episode_time_s"] else f(x["t_ref_s"]); return None if tt is None else 1e4*std/tt
                if t=="harbour_mission":
                    if o is None or o[1]=="": return None
                    if o[0] in SUC: a=.6; note["harbour failure now, success in 12-05: full partial credit"]+=ext==e2
                    elif float(o[1])==0: return 0.
                    else:
                        ra=min(1.,std/(kold(x["suite"])*float(x["t_d_s"])+float(x["dwell_s"]))); a0=float(o[1])/1e4/ra; a=min((.2,.4,.6),key=lambda z:abs(z-a0)); note["harbour stage read back, error > 0.03"]+=abs(a-a0)>.03 and ext==e2
                    return 1e4*a*min(1.,std/ext)
                return 0.
            t1,t2=ts(q,e1),ts(b,e2)
            if b=="dangerous_terminal" and v is not None: hit[boat,"vessel" if ob in("vessel","intruder") else "other"].append((v/UT[boat],ctrl,r["cell"],r["env"]))
            keys=[(boat,t,ctrl),(boat,"ALL",ctrl)]
            lk=(r["cell"].replace("_wamv_","_bb_"),r["env"],r["episode"])
            la=L.get(lk,"c") if t in("docking","harbour_mission") else None
            if la: lc[bc,t,la]+=1
            if la and la!="a": keys.append((boat,t+" without infeasible",ctrl))
            if la=="a" and boat=="wamv" and t=="docking": stop[ctrl,r["cell"][-2:],b]+=1
            for g in keys:
                a=A[g]; a["n"].append(1); a["s1"].append(s); a["s2"].append(n2); a["s17"].append(s7); a["s27"].append(n7); a["d1"].append(q=="dangerous_terminal"); a["d2"].append(b=="dangerous_terminal"); a["ok"].append(b in SUC)
                if t1 is not None: a["t1"].append(t1)
                if t2 is not None: a["t2"].append(t2)
                if f(r["quality"]) is not None and q in SUC: a["q1"].append(f(r["quality"]))
                if qv is not None: a["q2"].append(qv)
                elif b in SUC: note["no quality"]+=1
    print("notes",dict(note)); print("labels",dict(sorted(lc.items())))
    H="vessel,task,controller,n,task_v2,task_bing,safety_v2,safety_bing,safety075_v2,safety075_bing,quality_v2,quality_bing,n_quality_v2,n_quality_bing,danger_v2,danger_bing,success_bing_pct".split(","); w=csv.writer(open(W+r"\scores_bing.csv","w",newline="",encoding="utf-8-sig")); w.writerow(H); print(*H)
    Z={}
    for g in sorted(A):
        a=A[g]; sc=lambda k:round(100*(1-m(a[k])),2); row=[*g,len(a["n"]),round(m(a["t1"]),1),round(m(a["t2"]),1),sc("s1"),sc("s2"),sc("s17"),sc("s27"),round(m(a["q1"]),2),round(m(a["q2"]),2),len(a["q1"]),len(a["q2"]),sum(a["d1"]),sum(a["d2"]),round(100*m(a["ok"]),1)]; Z[g]=(1-m(a["s2"]),1-m(a["s27"]),row); w.writerow(row); print(*row)
    print("rank, safety 2U vs 0.75U"); fl=0
    for bo in("bb","wamv"):
        for t in sorted({g[1] for g in A}):
            x,y=Z[bo,t,"pid"],Z[bo,t,"mppi"]; d2,d7=x[0]-y[0],x[1]-y[1]; fl+=d2*d7<0; print("  ",bo,t,"PID-MPPI 2U %.3f  0.75U %.3f"%(100*d2,100*d7),"CHANGED" if d2*d7<0 else "")
    fo=[(bo+"_"+c,Z[bo,"ALL",c][0],Z[bo,"ALL",c][1]) for bo in("bb","wamv") for c in("pid","mppi")]; print("rank changes",fl,"| four combos 2U",[a[0] for a in sorted(fo,key=lambda z:-z[1])],"0.75U",[a[0] for a in sorted(fo,key=lambda z:-z[2])])
    for k,v in sorted(hit.items()): print("impact/U",k,"n",len(v),"max",[(round(z[0],3),z[1],z[2],z[3]) for z in sorted(v,reverse=True)[:3]],">=2U",sum(z[0]>=2 for z in v))
    print("large-vessel docking, class a rule, by current level",dict(sorted(stop.items())))
{"traces":traces,"table":table}[sys.argv[1]]()