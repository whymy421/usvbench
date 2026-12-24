import sys,csv,collections; sys.path.insert(0,r"C:\usvb\newmix_src\paper_bing_quick_20261215")
from pairs import *
W=csv.writer(open(r"C:\usvb\newmix_src\paper_bing_quick_20261215\item1_pairs.csv","x",newline="",encoding="utf-8-sig"))
W.writerow("rule,boat,table,matched_conditions,with_any_danger,pid_more,mppi_more,pid_success_pct,mppi_success_pct,pid_danger_pct,mppi_danger_pct,diff_points,ci_lo,ci_hi,pid_on_time_pct,mppi_on_time_pct,pid_late_pct,mppi_late_pct".split(","))
for lab,kw in (("success within 5",{}),("success within 3",{"tol":3.0}),("success within 10",{"tol":10.0}),("on time within 5",{"key":"on_time"}),("no selection",{"tol":None})):
    for nm,rows in (("v2",v),("bing",b)):
        for boat,x in pair(rows,**kw).items():
            r=[lab,boat,nm,x["matched"],x["any"],x["pid_more"],x["mppi_more"],*x["succ"],*x["dang"],x["diff"],*x["ci"],*x["ont"],*x["late"]]; W.writerow(r); print(r)
def keys(rows):
    out={}
    D=collections.defaultdict(dict)
    for r in rows: D[r["boat"],r["task"],r["suite"]][r["ctrl"]]=r
    for k,d in D.items():
        if len(d)<2: continue
        p,m=d["pid"],d["mppi"]; n1,n2=int(p["rel_n"]),int(m["rel_n"])
        if not n1 or not n2: continue
        a,c=int(p["rel_success"]),int(m["rel_success"])
        if abs(100*a/n1-100*c/n2)<=5+1e-9 and not(a==n1 and c==n2): out[k]=(int(p["rel_dangerous_terminal"])/n1,int(m["rel_dangerous_terminal"])/n2)
    return out
K2,K3=keys(v),keys(b)
for bt in ("bb","wamv"):
    a={k for k in K2 if k[0]==bt}; c={k for k in K3 if k[0]==bt}; print(bt,"common",len(a&c),"left",len(a-c),collections.Counter(k[1] for k in a-c),"joined",len(c-a),collections.Counter(k[1] for k in c-a))
    print("  MPPI more under bing",[k[1:] for k in c if K3[k][1]>K3[k][0]]," under v2",[k[1:] for k in a if K2[k][1]>K2[k][0]])