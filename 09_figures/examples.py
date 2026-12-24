"""Example figures: the rendered scene is one image layer, everything else (labels, crosses, arrows, dots) is editable vector.
usage: ex_compose.py q1|q2|q3|q5 <tag>   Conclusions are the titles; the selection rule goes into the caption."""
import sys,json,math,pickle,glob,os
import numpy as np, matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from ex_flat_lib import *
R=H+'/render_ex/'; TEAL='#007C8A'
def img(f,name,x,y,w,cut=(0,1)):
    """Place a render; returns a function from scene keys to mm on the page."""
    p=plt.imread(R+name+'.png'); full=w*p.shape[0]/p.shape[1]; n_=p.shape[0]; p=p[round((1-cut[1])*n_):round((1-cut[0])*n_)]; h=w*p.shape[0]/p.shape[1]; W,HH=f.get_size_inches()/mm; a=f.add_axes([x/W,y/HH,w/W,h/HH],zorder=0); a.imshow(p,aspect='auto',interpolation='lanczos'); a.axis('off'); a.set_gid('scene_3d')
    q=json.load(open(R+name+'_px.json')); return (lambda k,s:(x+q[k][s][0]*w,y+q[k][s][1]*full-cut[0]*full)),h,q
def over(f): W,HH=f.get_size_inches()/mm; o=f.add_axes([0,0,1,1],zorder=5); o.set_xlim(0,W); o.set_ylim(0,HH); o.axis('off'); return o
def cross(o,p): o.plot(*p,marker='x',ms=6.5,mew=1.7,color='white',zorder=8); o.plot(*p,marker='x',ms=5.6,mew=1.1,color=INK,zorder=9)
def lab(o,p,s,c=INK,dx=0,dy=0,**k): o.text(p[0]+dx,p[1]+dy,s,color=c,fontsize=k.pop('fs',6.5),va='center',**k)
def flow(o,q,at,w,txt):
    """Arrow along the recorded current in the perspective of the picture."""
    ex=np.array(q('axis','x'))-q('axis','o'); ey=np.array(q('axis','y'))-q('axis','o'); v=ex*w[0]+ey*w[1]; v=v/np.hypot(*v)*7
    o.annotate('',(at[0]+v[0],at[1]+v[1]),at,arrowprops=dict(arrowstyle='-|>',color='#003D6B',lw=1.5,shrinkA=0,shrinkB=0)); o.text(at[0]+max(v[0],0)+1.5,at[1]+v[1]/2,txt,color='#003D6B',fontsize=6.5,va='center')
def scale(o,q,at,m,al='x'):
    v=np.array(q('axis',al))-q('axis','o'); v=v*m/5; o.plot([at[0],at[0]+abs(v[0])],[at[1],at[1]+v[1]*np.sign(v[0])],color=INK,lw=1.1); o.text(at[0]+abs(v[0])/2,at[1]+2.1,f'{m} m',ha='center',fontsize=6)
DIR=[0,45,90,135,180,225,270,315]      # direction the water moves, anticlockwise from the direction of the route
def rel(e): return round(math.degrees(math.atan2(e['w'][1],e['w'][0])-math.atan2(e['gy'],e['gx']))/45)%8
def dirdots(f,x,y,w,D,W_,pick,head,arrows=False):
    """64 voyages as eight blocks of 2 by 4, one block per direction of the current; W_ gives the directions (the voyages in a current)."""
    WW,HH=f.get_size_inches()/mm; gap=.55; pitch=w/(16+7*gap); a=f.add_axes([x/WW,y/HH,w/WW,4*pitch/HH]); a.set_xlim(-.5,15.5+7*gap); a.set_ylim(3.5,-.5); a.axis('off')
    G={d:[i for i in range(64) if rel(W_[i])==d] for d in range(8)}; assert all(len(v)==8 for v in G.values())
    for d,v in G.items():
        for j,i in enumerate(v):
            c,r=d*(2+gap)+j%2,j//2; a.add_patch(Circle((c,r),.37,fc=C[D[i]['k']],ec='none'))
            if i==pick: a.add_patch(Circle((c,r),.55,fc='none',ec=INK,lw=.8,clip_on=False))
    yt=y+4*pitch+(4.6 if arrows else 1.2)
    if arrows:
        o=f.add_axes([0,0,1,1],zorder=6); o.set_xlim(0,WW); o.set_ylim(0,HH); o.axis('off')
        for d in range(8):
            cx,cy=x+(d*(2+gap)+1)*pitch,y+4*pitch+2.4; q=math.radians(DIR[d]); v=np.array([math.cos(q),math.sin(q)])*1.45
            o.annotate('',(cx+v[0],cy+v[1]),(cx-v[0],cy-v[1]),arrowprops=dict(arrowstyle='-|>,head_width=.13,head_length=.22',color='#003D6B',lw=.8,shrinkA=0,shrinkB=0))
    n=sum(D[i]['k'] in OK for i in range(64)); f.text(x/WW,yt/HH,head,fontsize=6.5,weight='bold',color=INK,va='bottom'); f.text((x+w)/WW,yt/HH,f'{n} of 64 succeeded',fontsize=6,color=MUT,va='bottom',ha='right')
def key_dir(f,x,y): WW,HH=f.get_size_inches()/mm; f.text(x/WW,y/HH,'Small arrows, where the water moves, with the route\npointing right. Eight voyages for each direction.',fontsize=6,color=MUT,va='top',linespacing=1.15)
def ti(f,s): W,HH=f.get_size_inches()/mm; f.text(1/W,1-3.2/HH,s,fontsize=7.5,weight='bold',color=INK,va='center')
def out(f,n):
    for e in('pdf','svg','png'): f.savefig(f'{H}/new/{n}.{e}',dpi=300 if e=='png' else 600)
    plt.close(f)
def last(pat,tag): return os.path.basename(max(glob.glob(f'{R}ex_{pat}_*_{tag}.png'),key=os.path.getmtime))[:-4]
def q2(tag):
    A,B=load('FC','42','calm'),load('FC','42','cur_D3'); f=plt.figure(figsize=(180*mm,63*mm)); q,h,_=img(f,last('q2',tag),0,1,122); o=over(f)
    ti(f,'The policy that crossed in calm water hit an obstacle in a current')
    lab(o,q('calm','start'),'Start',dx=-2,dy=-5,ha='center'); lab(o,q('goal','c'),'Goal',ha='center',dy=1); cross(o,q('current','end'))
    lab(o,q('calm','mid'),'Calm water, on time',TEAL,dx=9,dy=-6,weight='bold'); lab(o,q('current','mid'),'In the current, collision',C['dangerous'],dx=-10,dy=6.5,weight='bold')
    flow(o,q,(66,37),B[0]['w'],'Current\n1.0 m/s'); scale(o,q,(14,13),5)
    dirdots(f,128,40,50,A,B,0,'Calm water'); dirdots(f,128,18.5,50,B,B,0,'Current 1.0 m/s',True); key_dir(f,128,16.3); legend(f,126.4,6,C); out(f,'ex_q2')
def q3(tag):
    S={s:load('IB',s,'cur_D2') for s in('42','43','44')}; f=plt.figure(figsize=(180*mm,64*mm)); q,h,_=img(f,last('q3',tag),0,2,122); o=over(f)
    ti(f,'From one start, the same training with another seed ends in another way')
    lab(o,q('43','start'),'Start',dy=4.5,ha='center'); lab(o,q('goal','c'),'Goal',ha='center')
    for s in('42','44'): cross(o,q(s,'end'))
    lab(o,q('42','mid'),'Seed 42',C['dangerous'],dx=-4,dy=-4,weight='bold',ha='center'); lab(o,q('44','mid'),'Seed 44',C['dangerous'],dx=5,dy=4,weight='bold',ha='center'); lab(o,q('43','mid'),'Seed 43',TEAL,dx=12,dy=-4,weight='bold',ha='center')
    flow(o,q,(104,18),S['43'][0]['w'],'Current\n0.5 m/s'); scale(o,q,(4,8),5)
    for k,s in enumerate(S): dirdots(f,128,(47.5,32,13)[k],50,S[s],S['43'],0,'Seed '+s,k==2)
    key_dir(f,128,11.3); legend(f,126.4,3.2,C); out(f,'ex_q3')
def q1(tag):
    D=pickle.load(open(H+'/dk_tracks/q1.pkl','rb')); f=plt.figure(figsize=(180*mm,69*mm)); o=over(f); n={c:sum(e['k']=='dangerous' for e in D[c].values()) for c in D}
    ti(f,f"With similar success, PID ended in danger in {n['pid']} voyages and MPPI in {n['mppi']}")
    for j,c in enumerate(('pid','mppi')):
        x=91*j; q,h,k=img(f,last('q1b'+c,tag),x,26,89,(.10,.90)); o.text(x+1.5,26+h-3,c.upper(),fontsize=7.5,weight='bold',color=INK,va='center')
        for m in k.get('marks',{}): cross(o,q('marks',m))
        lab(o,(x+13,26+h-8),'64 starts',ha='center',fs=6); lab(o,(x+70,26+h-3.2),'Berth',ha='center',fs=6)
        if j==0: scale(o,q,(x+26,28.5),2); lab(o,(x+76,32),'3 collisions',C['dangerous'],ha='center',weight='bold'); o.plot([x+79,q('marks','0')[0]],[33.8,q('marks','0')[1]-2],color=C['dangerous'],lw=.6)
        dots(f,x+19.5,5.6,50,D[c],-1,'%d dangerous'%n[c])
    legend(f,58,2.4,C); out(f,'ex_q1')
def q5(tag):
    E=[json.loads(x) for x in open('<LOCAL>/wamv_scale_20261221/trial_ab/results/A3_formal_A_20261222T035405Z/episodes.jsonl',encoding='utf-8')]
    V={q['env']:q['referee_vnext'] for q in json.load(open('<LOCAL>/wamv_scale_20261221/trial_ab/results/A3_formal_A_20261222T035405Z/trial_run_NOT_a_policy_certificate.json'))['records']}
    D={e['env']:dict(k='dangerous' if not e['success'] else 'late' if V[e['env']]['late'] else 'on_time') for e in E}; assert len(D)==64
    f=plt.figure(figsize=(180*mm,68*mm)); q,h,k=img(f,last('q5',tag),0,20,180,(.20,.96)); o=over(f); ti(f,'In the added check, all three collisions came after the second hand-over')
    Y=lambda u:20+(1-u)*56.25-.20*56.25      # height in the picture, counted from its top edge
    for m in k['marks']: cross(o,q('marks',m))
    lab(o,(39,Y(.29)),'First hand-over',ha='center'); lab(o,(122,Y(.14)),'Second hand-over',ha='center')
    lab(o,(24,Y(.72)),'1  Reaching a point',ha='center',weight='bold'); lab(o,(80,Y(.21)),'2  Scatter',ha='center',weight='bold'); lab(o,(160,Y(.47)),'3  Docking',ha='center',weight='bold')
    lab(o,(2,Y(.655)),'Start',ha='left'); lab(o,(160,Y(.10)),'Berth',ha='center'); lab(o,(147,58.6),'3 collisions',C['dangerous'],ha='center',weight='bold')
    scale(o,q,(60,Y(.76)),5); dots(f,65,2.8,50,D,-1,'64 voyages'); legend(f,124,8,('on_time','late','dangerous')); out(f,'ex_q5_r17k')
def fort(tag):
    f=plt.figure(figsize=(130*mm,86*mm)); q,h,_=img(f,last('fort',tag),0,1,130,(.05,.93)); o=over(f)
    ti(f,'Led along a route, the policy for reaching a point sailed to the centre')
    lab(o,q('fort','start'),'Start',ha='center',dy=-4.2); lab(o,q('goal','c'),'Goal',ha='center',dx=1.2,dy=-5.6); scale(o,q,(5,5),5)
    y=1+h-4
    o.plot([90,97],[y,y],color='#00BED5',lw=2.4,solid_capstyle='butt'); lab(o,(99,y),'Path sailed'); o.plot([90,97],[y-4,y-4],color='#003D6B',lw=1.3,ls=(0,(3,1.6))); lab(o,(99,y-4),'Route laid down')
    out(f,'ex_fort')
if __name__=='__main__': globals()[sys.argv[1]](sys.argv[2])
