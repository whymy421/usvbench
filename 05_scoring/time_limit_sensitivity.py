import csv,collections
O=r"C:\usvb\newmix_src\paper_bing_quick_20261215"; P={"2.0":r"C:\usvb\newmix_src\rejudge_bing_20261215\pidmppi_d01\out_bing_c5\per_episode_rejudge.csv","2.5":O+r"\sens_k25\per_episode_rejudge.csv","3.0":O+r"\sens_k30\per_episode_rejudge.csv"}
W=csv.writer(open(O+r"\item4_sensitivity.csv","w",newline="",encoding="utf-8-sig")); W.writerow("scope,boat,ctrl,k,n,success_pct,danger_pct,on_time_pct,no_data,no_data_pct".split(","))
PR={("cur","4"),("dyn","3"),("dyn","4"),("app","4")}
for k,p in P.items():
    A=collections.defaultdict(collections.Counter)
    for r in csv.DictReader(open(p,encoding="utf-8-sig")):
        s=r["suite"].rsplit("_D",1); pres=tuple(s) in PR
        for sc in (["all"] if pres else ["all","no pressure cells"]):
            for nm,col in ([(k,"K4_verdict")]+([("bing","C5_verdict")] if k=="2.0" else [])):
                for q in (sc,)+((sc+", no fortress",) if r["task"]!="fort" else ()): A[q,r["boat"],r["ctrl"],nm][r[col]]+=1
    for g in sorted(A):
        c=A[g]; n=sum(c.values()); f=lambda *v:round(100*sum(c[x] for x in v)/n,1); row=[*g,n,f("on_time","late"),f("dangerous_terminal"),f("on_time"),c["no_data"],f("no_data")]; W.writerow(row); print(*row) if g[0].startswith("no") else None