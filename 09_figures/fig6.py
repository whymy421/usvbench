"""Fig. 6 of r17h. a, closer starts, read from the table of the twelve versions in the draft. b, narrower gaps, orange until the results are in.
usage: fig_q4_r17h.py <body.tex> [gap.csv]"""
import re,sys,csv
from slot_figs import *
body=open(sys.argv[1],encoding='utf-8').read(); R=list(csv.DictReader(open(sys.argv[2],encoding='utf-8-sig'))) if len(sys.argv)>2 else []
i=body.index('\\caption{The twelve versions of three tasks'); T=body[body.rindex('\\begin{tabular}',0,i):i]; DATA=[]
for head,m in(('Docking',6),('Forced crossing',4),('Iceberg avoidance',2)):
    q=T[T.index('\\textbf{'+head+'}'):]; l=next(x for x in q.split('\n') if x.startswith(f'Start {m} m closer')); c=[x.strip().rstrip('\\') for x in l.split('&')[1:]]; assert len(c)==5
    for n,x in zip(('PPO seed 42','PPO seed 43','PPO seed 44','PID','MPPI'),c):
        if x!='--': a,b,k=map(int,x.split('/')); DATA.append((f'{head}, start {m} m closer',n,k,64-a-b-k))
print(DATA); assert [(k,n) for h,_,k,n in DATA if h[0]=='D']==[(17,2),(8,0),(0,1)] and sum(k for h,_,k,_ in DATA if h[0]=='F')==3
HH=84; f=plt.figure(figsize=(180*mm,HH*mm)); o=f.add_axes([0,0,1,1],zorder=9); o.set_xlim(0,180); o.set_ylim(0,HH); o.axis('off'); t=lambda x,y,s,**k:o.text(x,y,s,va='center',color=k.pop('color',INK),fontsize=k.pop('fs',6.5),**k)
t(1,HH-3.2,'a',weight='bold',fs=8); t(5,HH-3.2,'Starts moved closer to the goal',weight='bold',fs=7.5); t(91,HH-3.2,'b',weight='bold',fs=8); t(95,HH-3.2,'Forced crossing with the gap made narrower',weight='bold',fs=7.5)
t(5,HH-7.4,'Voyages that did not succeed, out of 64',color=MUT)
y=HH-13; h0=None; sc=1.8
for h,n,k,m in DATA:
    if h!=h0: y-=1.2 if h0 else 0; t(5,y,h,weight='bold'); y-=4; h0=h
    t(22,y,n,ha='right'); o.plot([24,24],[y-2,y+2],color=INK,lw=.5); x=24
    if k: o.add_patch(Rectangle((x,y-1.4),k*sc,2.8,fc=C['dangerous'],ec='none')); x+=k*sc
    if m: o.add_patch(Rectangle((x,y-1.4),m*sc,2.8,fc=C['stopped'],ec='none')); x+=m*sc
    t(x+1.2,y,'0' if not k+m else ' and '.join([f'{k} collided']*(k>0)+[f'{m} not completed']*(m>0)) if k+m else '0',fs=6); y-=4
for j,(k,s) in enumerate((('collisions','Collisions (of 64 voyages)'),('not_completed','Not completed, no collision (of 64 voyages)'))):
    a=ax(f,101,50-32*j,76,22); a.set_xlim(-.4,5.4); a.set_ylim(0,64); a.set_yticks((0,32,64)); a.set_xticks(range(6),[(f'{w:.2f}'+('\noriginal' if w==ORIG else '')) if j else '' for w in WID]); a.set_title(s,fontsize=6.5,loc='left',color=INK,pad=2)
    if j: a.set_xlabel('Gap width (m), narrower to the right',fontsize=6.5,labelpad=1)
    if not R: wait(a)
    best={w:max([64-int(r['collisions'])-int(r['not_completed']) for r in R if float(r['width_m'])==w],default=None) for w in WID}
    for i,w in enumerate(WID):
        if best[w] is not None and best[w]<60: a.axvspan(i-.5,i+.5,color='#E3E7EA',lw=0,zorder=0)
    for l,c,col,ls in LINE:
        q=sorted((WID.index(float(r['width_m'])),int(r[k])) for r in R if r['controller']==c)
        if q: a.plot(*zip(*q),marker='o',ms=2.8,lw=1.3,color=col,ls=ls,clip_on=False)
x=95
for l,c,col,ls in LINE: o.plot([x,x+5],[5.6,5.6],color=col,lw=1.4,ls=ls); t(x+6,5.6,l.replace('seed ',''),fs=6); x+=17 if 'PPO' in l else 14
o.add_patch(Rectangle((95,1),5,2.2,fc='#E3E7EA',ec='none')); t(101,2.1,'No controller reached 60 of 64, numbers only',fs=6)
out(f,'q4_merged_r17h')
