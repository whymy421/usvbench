"""Two figures whose results are not in yet. Without a data file the panels stay orange; with it they are drawn from the file.
usage: slot_figs.py gap [gap.csv] | repair [repair.csv]
gap.csv     width_m,controller,voyages,collisions,not_completed      controller = PPO 42, PPO 43, PPO 44, PID or MPPI
repair.csv  part,before,after,voyages      part = same or moved; before and after = on_time, late, stopped or dangerous"""
import sys,csv
from ex_flat_lib import *
from ex_compose import ti,out
from matplotlib.patches import Rectangle
PO,PT='#FFE9D4','#B8480B'; CT={'PPO':'#003D6B','PID':'#4C8DBF','MPPI':'#A3C4DC'}
def ax(f,x,y,w,h):
    W,HH=f.get_size_inches()/mm; a=f.add_axes([x/W,y/HH,w/W,h/HH]); a.spines[['top','right']].set_visible(False); a.tick_params(width=.5,length=2,labelsize=6); return a
def wait(a): a.set_facecolor(PO); a.text(.5,.5,'Results pending',transform=a.transAxes,ha='center',va='center',color=PT,fontsize=7,weight='bold')
WID=(2.93,2.73,2.53,2.33,2.13,1.83); ORIG=2.93
LINE=[('PPO seed 42','PPO 42','#003D6B','-'),('PPO seed 43','PPO 43','#003D6B','--'),('PPO seed 44','PPO 44','#003D6B',':'),('PID','PID','#4C8DBF','-'),('MPPI','MPPI','#7FAFD0','-.')]
def gap(p=None):
    """Widths at which no controller succeeded in 60 of 64 voyages are shaded grey: numbers are listed there and nothing is concluded."""
    R=list(csv.DictReader(open(p,encoding='utf-8-sig'))) if p else []; f=plt.figure(figsize=(180*mm,64*mm)); HH=64
    names={n for _,n,_,_ in LINE}; assert {r['controller'] for r in R}<=names,{r['controller'] for r in R}-names; assert {float(r['width_m']) for r in R}<=set(WID) and all(int(r['voyages'])==64 for r in R)
    f.text(1/180,1-3.2/HH,'Forced crossing with the gap made narrower',fontsize=7.5,weight='bold',color=INK,va='center')
    best={w:max([64-int(r['collisions'])-int(r['not_completed']) for r in R if float(r['width_m'])==w],default=None) for w in WID}; grey=[i for i,w in enumerate(WID) if best[w] is not None and best[w]<60]
    for j,(k,s) in enumerate((('collisions','Collisions (of 64 voyages)'),('not_completed','Not completed, no collision (of 64 voyages)'))):
        a=ax(f,13+90*j,18,72,34); a.set_xlim(-.4,5.4); a.set_ylim(0,64); a.set_yticks((0,16,32,48,64)); a.set_xticks(range(6),[f'{w:.2f}'+('\noriginal' if w==ORIG else '') for w in WID]); a.set_xlabel('Gap width (m), narrower to the right',fontsize=6.5,labelpad=1); a.set_title(s,fontsize=6.5,loc='left',color=INK)
        if not R: wait(a)
        for i in grey: a.axvspan(i-.5,i+.5,color='#E3E7EA',lw=0,zorder=0)
        for l,c,col,ls in LINE:
            q=sorted((WID.index(float(r['width_m'])),int(r[k])) for r in R if r['controller']==c)
            if q: a.plot(*zip(*q),marker='o',ms=2.8,lw=1.3,color=col,ls=ls,clip_on=False)
    o=f.add_axes([0,0,1,1],zorder=9); o.set_xlim(0,180); o.set_ylim(0,HH); o.axis('off'); x=8
    for l,c,col,ls in LINE: o.plot([x,x+7],[4,4],color=col,lw=1.4,ls=ls); o.text(x+8.5,4,l,fontsize=6.5,va='center',color=INK); x+=25 if 'PPO' in l else 18
    o.add_patch(Rectangle((x,2.8),5,2.4,fc='#E3E7EA',ec='none')); o.text(x+6.5,4,'No controller reached 60 of 64, numbers only',fontsize=6.5,va='center',color=INK)
    out(f,'ex_q4')
def repair(p=None):
    R=list(csv.DictReader(open(p,encoding='utf-8-sig'))) if p else []; f=plt.figure(figsize=(180*mm,66*mm)); K=list(C)
    f.text(1/180,1-3.2/66,'The same docking voyages before and after the repair',fontsize=7.5,weight='bold',color=INK,va='center')
    for j,(k,s) in enumerate((('same','Main examination'),('moved','Starts moved'))):
        a=ax(f,26+90*j,12,58,40); a.set_xlim(-.5,3.5); a.set_ylim(3.5,-.5); a.set_title(s,fontsize=6.5,loc='left',color=INK,weight='bold'); a.set_xticks(range(4),[N[q] for q in K]); a.set_yticks(range(4),[N[q] for q in K]); a.set_xlabel('After the repair',fontsize=6.5); a.set_ylabel('Before the repair',fontsize=6.5)
        M={(r['before'],r['after']):int(r['voyages']) for r in R if r['part']==k}
        if not M: wait(a); continue
        for y,b in enumerate(K):
            t=sum(M.get((b,c),0) for c in K)
            for x,c in enumerate(K):
                n=M.get((b,c),0); a.add_patch(Rectangle((x-.48,y-.46),.96,.92,fc=C[c],alpha=.06+.6*n/max(t,1),ec='none')); a.text(x,y,f'{n:,}',ha='center',va='center',fontsize=7,color=INK)
    out(f,'ex_q7')
if __name__=='__main__': globals()[sys.argv[1]](*sys.argv[2:3])
