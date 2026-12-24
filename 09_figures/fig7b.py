"""Fig. 7b (12-24): the second hand-over of the 64 calm-water harbour voyages in the main examination (chain of seed-42 policies).
Source: harbour42_result_20261224 (per-voyage table, read only). Right is drawn on the right: signs of the source are reversed."""
import csv,sys
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
H='<LOCAL>/wamv_scale_20261221/docking/harbour42_result_20261224/'
plt.rcParams.update({'font.family':'Arial','font.size':6.5,'svg.fonttype':'none','pdf.fonttype':42,'axes.linewidth':.5})
INK='#0D0C1D'; C={'on_time':'#00BED5','late':'#500778','dangerous_terminal':'#AC145A'}; mm=1/25.4
R=[r for r in csv.DictReader(open(H+'每局明细.csv',encoding='utf-8-sig')) if r['cell']=='calm']; assert len(R)==64
for r in R: r['x'],r['y']=-float(r['ho_y']),-float(r['ho_yaw'])
G={k:[r for r in R if r['cls']==k] for k in C}; assert [len(v) for v in G.values()]==[49,5,10]
def n(f): v=[r for r in R if f(r)]; return len(v),sum(r['cls']=='dangerous_terminal' for r in v)
RR=n(lambda r:r['x']>=.9 and r['y']>1); LL=n(lambda r:r['x']<=-.9 and r['y']<-1); print('right and bow right',RR,'left and bow left',LL); assert RR==(7,7) and LL==(17,2)
sp=[float(r['ho_v']) for r in R]; print('speed',min(sp),sorted(sp)[31:33],max(sp))
W={'右边墙端':'right','左边墙端':'left','泊位里头的墙':'back'}; K={k:[r for r in G['dangerous_terminal'] if r['what'].startswith(w)] for w,k in W.items()}; print({k:[r['env'] for r in v] for k,v in K.items()}); assert [len(v) for v in K.values()]==[7,1,2]
f=plt.figure(figsize=(145*mm,66*mm)); a=f.add_axes([.085,.135,.58,.77]); a.axhline(0,color='#C9CDD1',lw=.6,zorder=0); a.axvline(0,color='#C9CDD1',lw=.6,zorder=0)
for k in('on_time','late'): a.scatter([r['x'] for r in G[k]],[r['y'] for r in G[k]],s=13,color=C[k],lw=0,zorder=3)
M={'right':'X','left':'P','back':'D'}
for k,v in K.items(): a.scatter([r['x'] for r in v],[r['y'] for r in v],s=24 if k!='back' else 17,marker=M[k],color=C['dangerous_terminal'],ec='white',lw=.3,zorder=4)
a.set_xlim(-3.4,2.7); a.set_ylim(-78,27); a.set_xticks(range(-3,3)); a.set_xticklabels(['3','2','1','0','1','2']); a.set_yticks([-60,-40,-20,0,20]); a.set_yticklabels(['60','40','20','0','20'])
for s in('top','right'): a.spines[s].set_visible(False)
a.tick_params(length=2,width=.5,labelsize=6.5); a.set_xlabel('Sideways offset from the berth axis (m)',labelpad=2); a.set_ylabel('Bow away from the berth axis (°)',labelpad=2)
kw=dict(fontsize=6,color='#46505A',transform=a.transAxes); a.text(0,-.105,'left of the axis',**kw); a.text(1,-.105,'right of the axis',ha='right',**kw); a.text(.012,.985,'bow to the right',va='top',**kw); a.text(.012,.015,'bow to the left',**kw)
f.text(.004,.965,'Second hand-over in the main examination, calm water, 64 voyages',fontsize=7.5,weight='bold',color=INK,va='center')
b=f.add_axes([.69,.135,.31,.77]); b.set_xlim(0,10); b.set_ylim(0,10); b.axis('off'); y=9.2
def key(m,c,s,t):
    global y
    b.scatter([.35],[y],marker=m,s=s,color=c,ec='white',lw=.3); b.text(1.0,y,t,va='center',fontsize=6.5,color=INK); y-=.85
b.text(0,y+.1,'Arrived, 54',weight='bold',va='center',color=INK); y-=.85; key('o',C['on_time'],15,'On time, 49'); key('o',C['late'],15,'Late, 5'); y-=.35
b.text(0,y+.1,'Collided, 10',weight='bold',va='center',color=C['dangerous_terminal']); y-=.85; key('X',C['dangerous_terminal'],24,'Right-hand end of the mouth, 7'); key('P',C['dangerous_terminal'],24,'Left-hand end of the mouth, 1'); key('D',C['dangerous_terminal'],17,'Back wall of the berth, 2')
for e in('pdf','svg','png'): f.savefig(sys.argv[1]+'/q5b_handover_r17k.'+e,dpi=300)