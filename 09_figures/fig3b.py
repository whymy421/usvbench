"""Outcomes at similar success, r17. Small vessel from the re-judged table (matched within 5 points); large vessel by the same rule from large_v2_values.json."""
import csv,collections,sys,json
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
J='<LOCAL>/迁回_20261215/第二批_论文和重判/解开/rejudge_bing_20261215/pidmppi_d01/rejudge_cells_wavesd4_bing.csv'
plt.rcParams.update({'font.family':'Arial','pdf.fonttype':42,'svg.fonttype':'none'})
R=[r for r in csv.DictReader(open(J,encoding='utf-8-sig')) if r['boat']=='bb']; I=lambda r,k:int(r['rel_'+k] or 0); C=collections.defaultdict(dict)
for r in R: C[r['task'],r['suite']][r['ctrl']]=r
S=[d for d in C.values() if len(d)==2 and abs(I(d['pid'],'success')/I(d['pid'],'n')-I(d['mppi'],'success')/I(d['mppi'],'n'))<=.05+1e-9 and not all(I(q,'success')==I(q,'n') for q in d.values())]
V={}
for c in('pid','mppi'):
    n=sum(I(d[c],'n') for d in S); v=[100*sum(I(d[c],k) for d in S)/n for k in('on_time','late','dangerous_terminal')]; V[c]=[v[0],v[1],100-sum(v),v[2]]
assert (len(S),n)==(122,7803) and [round(x,1) for x in V['pid']]==[74.1,6.6,2.2,17.1] and [round(x,1) for x in V['mppi']]==[68.9,12.8,6.8,11.5]
q=json.load(open(r'<LOCAL>/paper_r9_drafts_20261222/r17_scripts/large_v2_values.json'))['S4|5']; assert (q['c'],q['n'])==(73,[4671,4671]); U={c:[q['ont'][i],q['late'][i],100-q['ont'][i]-q['late'][i]-q['d'][i],q['d'][i]] for i,c in enumerate(('pid','mppi'))}; print({c:[round(x,1) for x in v] for c,v in U.items()})
W,H=131,47.5; fig=plt.figure(figsize=(W/25.4,H/25.4)); ax=fig.add_axes([0,0,1,1]); ax.set_xlim(0,W); ax.set_ylim(0,H); ax.axis('off')
COL=['#00BED5','#500778','#8C9096','#AC145A']; X0,X1=10,74; xc=[83,96,108.5,123]; INK='#0D0C1D'
T=lambda x,y,s,z=7,**k: ax.text(x,y,s,fontsize=z,color=k.pop('color',INK),va='center',**k)
T(.3,44.5,'Share of voyages (%)',7,fontweight='bold')
for x,l,c in zip(xc,('On time','Late','Safely\nstopped','Dangerous'),COL): T(x,44.5,l,7,ha='center',fontweight='bold',linespacing=.95); ax.plot([x-5,x+5],[40.6]*2,color=c,lw=1.5)
def head(y,a,b,col=INK): T(.3,y,a,7,fontweight='bold'); T(X1,y,b,6.5,ha='right',color=col)
head(39.2,'Small vessel','122 conditions, 7,803 voyages per controller'); head(20.7,'Large vessel','73 conditions, 4,671 voyages per controller')
for c,y in(('pid',34),('mppi',27.8)):
    T(X0-1.8,y,c.upper(),7,ha='right'); l=X0
    for v,k in zip(V[c],COL): w=(X1-X0)*v/100; ax.add_patch(Rectangle((l,y-2.2),w,4.4,fc=k,ec='w',lw=.5)); l+=w
    for x,v in zip(xc,V[c]): T(x,y,f'{v:.1f}',7.5,ha='center')
ax.plot([0,W],[24.2]*2,color='#C9CDD3',lw=.5)
for c,y in(('pid',15.6),('mppi',9.4)):
    T(X0-1.8,y,c.upper(),7,ha='right'); l=X0
    for v,k in zip(U[c],COL): w=(X1-X0)*v/100; ax.add_patch(Rectangle((l,y-2.2),w,4.4,fc=k,ec='w',lw=.5)); l+=w
    for x,v in zip(xc,U[c]): T(x,y,f'{v:.1f}',7.5,ha='center')
ax.plot([X0,X1],[5.4]*2,color=INK,lw=.6)
for q in(0,25,50,75,100): x=X0+(X1-X0)*q/100; ax.plot([x,x],[5.4,4.5],color=INK,lw=.6); T(x,2.8,str(q),6.5,ha='center')
for e in('pdf','svg','png'): fig.savefig(sys.argv[1]+'/outcomes_matched_r17e.'+e,dpi=200)
