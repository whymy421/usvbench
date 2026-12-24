"""Large vessel, PID and MPPI, own time limits (cells_v2.csv). Every formula is first run on the old table and checked against r16. Writes values as json for build_r17c.py."""
import csv,json,re,collections,numpy as np
J='E:/Storage/Projects/USVBench/迁回_20261215/第二批_论文和重判/解开/rejudge_bing_20261215/pidmppi_d01/rejudge_cells_wavesd4_bing.csv'
Q='E:/Storage/Projects/USVBench/wamv_scale_20261221/classical_episodes_20261224/small_tables/'
M={'re':'reach','pf':'path_following','sk':'station_keeping','dk':'docking','ph':'path_hazard','sc':'scatter','ice':'iceberg','ring':'ring','fort':'fortress','fc':'forced_crossing','mb':'moving_basin','harb':'harbour_mission'}
rd=lambda p:list(csv.DictReader(open(p,encoding='utf-8-sig')))
I=lambda r,k:int(r['rel_'+k] or 0); A=rd(J)
old={(M[r['task']],r['ctrl'],r['suite']):dict(n=I(r,'n'),ont=I(r,'on_time'),late=I(r,'late'),s=I(r,'success'),d=I(r,'dangerous_terminal')) for r in A if r['boat']=='wamv'}
C=rd(Q+'cells_v2.csv'); new={(r['task'],r['controller'],r['condition']):dict(n=int(r['episodes']),ont=int(r['on_time']),late=int(r['late']),s=int(r['success']),d=int(r['dangerous']),x=int(r['not_arrived_no_danger'])+int(r['record_incomplete'])) for r in C if r['in_paper_totals']=='1'}
print('cells',len(old),len(new),'only old',sorted(set(old)-set(new)),'only new',sorted(set(new)-set(old)),'n differs',[(k,old[k]['n'],new[k]['n']) for k in new if k in old and old[k]['n']!=new[k]['n']][:5])
assert all(v['ont']+v['late']==v['s'] and v['s']+v['d']+v['x']==v['n'] for v in new.values())
print('on time or danger changed',[(k,old[k],new[k]) for k in new if k in old and new[k]['ont']!=old[k]['ont']][:6],'danger',sum(new[k]['d']!=old[k]['d'] for k in new if k in old))
hz=lambda c:c.startswith(('dyn','app','ladder')); T=list(M.values()); REG=[t for t in T if t not in('fortress','harbour_mission','station_keeping')]
def agg(D,f): K=[k for k in D if f(k)]; return {q:sum(D[k][q] for k in K) for q in('n','ont','late','s','d')}|{'c':len(K)}
pc=lambda a,b,k=1:round(100*a/b+1e-9,k)
def pair(D,tol=5.,key='s'):
    S=[]
    for t in T:
        for c in {k[2] for k in D if k[0]==t}:
            if (t,'pid',c) not in D or (t,'mppi',c) not in D: continue
            p,m=D[t,'pid',c],D[t,'mppi',c]
            if tol is not None and (abs(100*p[key]/p['n']-100*m[key]/m['n'])>tol+1e-9 or(p[key]==p['n'] and m[key]==m['n'])): continue
            S.append((t,re.sub(r'_D[1-4]$','',c),p,m))
    N,O=sum(x[2]['n'] for x in S),sum(x[3]['n'] for x in S); inv={v:k for k,v in M.items()}; G=collections.defaultdict(lambda:np.zeros(4))
    for t,g,p,m in S: G[inv[t],g]+=np.array([p['d'],p['n'],m['d'],m['n']],float)
    B=np.array([G[k] for k in sorted(G)]); i=np.random.default_rng(0).integers(0,len(B),(10000,len(B))); U=B[i].sum(1); ci=np.percentile(100*(U[:,0]/U[:,1]-U[:,2]/U[:,3]),[2.5,97.5]); f=lambda j,k,n:100*sum(x[j][k] for x in S)/n
    return dict(c=len(S),n=[N,O],s=[f(2,'s',N),f(3,'s',O)],d=[f(2,'d',N),f(3,'d',O)],diff=f(2,'d',N)-f(3,'d',O),ci=[round(float(q),1) for q in ci],ont=[f(2,'ont',N),f(3,'ont',O)],late=[f(2,'late',N),f(3,'late',O)],pid_more=sum(x[2]['d']/x[2]['n']>x[3]['d']/x[3]['n'] for x in S),mppi_more=sum(x[2]['d']/x[2]['n']<x[3]['d']/x[3]['n'] for x in S))
def allv(D):
    o={}
    for t in T:
        for c in('pid','mppi'):
            a=agg(D,lambda k:k[:2]==(t,c) and not hz(k[2]) and k[2]!='cur_D4'); b=agg(D,lambda k:k[:2]==(t,c) and not hz(k[2])); o['T1',t,c]=(pc(a['s'],a['n']),pc(a['d'],a['n'])); o['S19',t,c]=(b['c'],b['n'],b['s'],b['ont'],b['late'],b['n']-b['s']-b['d'],b['d'],a['s'],a['d'],a['n'])
    for nm,kw in(('5',{}),('3',dict(tol=3.)),('10',dict(tol=10.)),('ont',dict(key='ont')),('all',dict(tol=None))): o['S4',nm]=pair(D,**kw)
    for c in('pid','mppi'):
        for x in('cur_D4','dyn_D3','dyn_D4','app_D4'): a=agg(D,lambda k:k[1]==c and k[2]==x); o['S12',x,c]=(a['n'],a['s'],a['ont'],a['late'],a['d'])
        for x in('app_D1','app_D2','app_D3','app_D4','dyn_D3','dyn_D4'): a=agg(D,lambda k:k[1]==c and k[2]==x and k[0]!='moving_basin'); o['S14',x,c]=(a['n'],pc(a['s'],a['n']),pc(a['d'],a['n']))
        a=agg(D,lambda k:k[1]==c and k[2] not in('cur_D4','dyn_D3','dyn_D4','app_D4') and not(k[0]=='moving_basin' and k[2].startswith('app'))); o['S11',c]=(a['n'],a['s'],pc(a['s'],a['n']),pc(a['d'],a['n']),pc(a['ont'],a['n']))
        for x,y in(('calm',['calm']),('curD3',['cur_D3']),('curD4',['cur_D4']),('wind',['wind_D3','wind_D4'])): a=agg(D,lambda k:k[1]==c and k[2] in y); o['x',x,c]=pc(a['s'],a['n'])
        o['fam',c]=sorted((pc(*(lambda a:(a['s'],a['n']))(agg(D,lambda k:k[1]==c and k[2] in(f+'_D3',f+'_D4')))),f) for f in('wind','waves','cur','pnoise','pbias','plat','pdrop','actcap','actgain','actlag','actres'))[:4]
        o['totd',c]={t:agg(D,lambda k:k[:2]==(t,c))['d'] for t in T}
    o['fewer']=sum(o['totd','mppi'][t]<o['totd','pid'][t] for t in T); o['more']=[t for t in T if o['totd','mppi'][t]>o['totd','pid'][t]]
    K=[k for k in D if k[1]=='pid' and (k[0],'mppi',k[2]) in D]; g=lambda t,c,s:D[t,c,s]; rv=[(k[0],k[2]) for k in K if (lambda p,m:(p['s']/p['n']-m['s']/m['n'])*(p['d']/p['n']-m['d']/m['n'])>0)(D[k],D[k[0],'mppi',k[2]])]; o['rev']=(len(rv),len(K),sum(D[t,'pid',s]['s']>D[t,'mppi',s]['s'] for t,s in rv))
    nb=lambda x:x in('cur_D4','dyn_D3','dyn_D4','app_D4')
    return o
# pooled pressure-cell success over the nine regular tasks, both vessels (small vessel stays on the old table)
sm={(M[r['task']],r['ctrl'],r['suite']):dict(n=I(r,'n'),s=I(r,'success')) for r in A if r['boat']=='bb'}
pool=lambda D,x:pc(sum(v['s'] for E in(sm,D) for k,v in E.items() if k[0] in REG and k[2]==x),sum(v['n'] for E in(sm,D) for k,v in E.items() if k[0] in REG and k[2]==x))
o,w=allv(old),allv(new); po,pw={x:pool(old,x) for x in('cur_D4','dyn_D3','dyn_D4','app_D4')},{x:pool(new,x) for x in('cur_D4','dyn_D3','dyn_D4','app_D4')}
# --- old table must give r16
b=open('E:/Storage/Projects/USVBench/paper_r9_drafts_20261222/r16_draft_20261224/body.tex',encoding='utf-8').read(); NM={'reach':'Reaching a point','path_following':'Path following','station_keeping':'Station keeping','docking':'Docking','path_hazard':'Path with hazards','scatter':'Scatter','iceberg':'Iceberg avoidance','ring':'Ring','fortress':'Fortress','forced_crossing':'Forced crossing','moving_basin':'Moving basin','harbour_mission':'Harbour mission'}
miss=[]
for t in T:
    s='& %.1f / %.1f & %.1f / %.1f \\\\'%(o['T1',t,'pid']+o['T1',t,'mppi']); s in b or miss.append(('T1',t,s))
    for c in('pid','mppi'):
        v=o['S19',t,c]; s=' & %s & %d & %s & %s (%.1f\\%%) & %s & %s & %s & %s & %s / %s / %s \\\\'%(c.upper(),v[0],f'{v[1]:,}',f'{v[2]:,}',pc(v[2],v[1]),*(f'{q:,}' for q in v[3:10])); s in b or miss.append(('S19',t,c,s))
for nm,z in(('5','72 & 89.8 & 90.7 & 8.0 & 3.9 & 4.1 (1.4 to 7.8)'),('3','50 & 88.8 & 89.2 & 8.6 & 4.0 & 4.6 (0.5 to 9.8)'),('10','104 & 85.1 & 85.9 & 12.3 & 7.6 & 4.7 (2.6 to 7.3)'),('ont','160 & 84.5 & 87.5 & 14.6 & 5.4 & 9.2 (4.2 to 15.0)'),('all','602 & 89.9 & 88.0 & 9.4 & 6.5 & 2.9 (0.8 to 5.2)')):
    q=o['S4',nm]; s='%d & %.1f & %.1f & %.1f & %.1f & %.1f (%.1f to %.1f)'%(q['c'],*q['s'],*q['d'],q['diff'],*q['ci']); s==z or miss.append(('S4',nm,s,z))
for k,z in((('S12','cur_D4','pid'),(768,266,106,160,371)),(('S12','cur_D4','mppi'),(768,38,18,20,339)),(('S12','app_D4','mppi'),(448,331,10,321,67)),(('S14','app_D3','pid'),(448,15.0,85.0)),(('S14','app_D2','mppi'),(448,86.4,0.0)),(('S11','pid'),(36539,34199,93.6,6.0,88.9)),(('S11','mppi'),(36539,33481,91.6,3.7,69.5)),(('fewer',),8),(('rev',),(41,602))):
    v=o[k] if len(k)>1 else o[k[0]]; v=v[:2] if k==('rev',) else v; v==z or miss.append((k,v,z))
print('OLD CHECK misses:',*miss,sep='\n  '); print('pool old',po,'new',pw); print('rev old',o['rev'],'new',w['rev'])
TK={(r['task'],r['controller']):r for r in rd(Q+'tasks_v2.csv') if r['selection']=='paper episodes'}; NF={(r['task'],r['controller']):r for r in rd(Q+'tasks_v2.csv') if r['selection']!='paper episodes'}
print('NEW'); [print(k,v) for k,v in w.items() if k[0]!='S19' and k[0]!='totd']
sc=lambda t,c:(float(TK[t,c]['task_score']),float(TK[t,c]['safety_score']),float(TK[t,c]['safety_score_075U']))
print('split',[t for t in T if (sc(t,'pid')[0]-sc(t,'mppi')[0])*(sc(t,'pid')[1]-sc(t,'mppi')[1])<0],'pid higher task lower safety',[t for t in T if sc(t,'pid')[0]>sc(t,'mppi')[0] and sc(t,'pid')[1]<sc(t,'mppi')[1]],'rank flips 0.75U',[t for t in T+['ALL'] if (sc(t,'pid')[1]-sc(t,'mppi')[1])*(sc(t,'pid')[2]-sc(t,'mppi')[2])<=0],'quality min',min((float(r['manoeuvre_quality']),k) for k,r in TK.items()))
print('infeasible docking',{c:(int(TK['docking',c]['dangerous'])-int(NF['docking',c]['dangerous']),int(TK['docking',c]['not_arrived_no_danger'])-int(NF['docking',c]['not_arrived_no_danger'])) for c in('pid','mppi')})
json.dump({'|'.join(k) if isinstance(k,tuple) else k:v for k,v in w.items()}|{'pool':pw,'scores':{f'{t}|{c}':sc(t,c) for t in T+['ALL'] for c in('pid','mppi')}},open('E:/Storage/Projects/USVBench/paper_r9_drafts_20261222/r17_scripts/large_v2_values.json','w'),indent=0,default=float)
