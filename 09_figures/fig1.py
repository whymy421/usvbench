"""Main figure, round 3 (after the outsider test; made by data/patch_r3.py): two columns, panel a seen obliquely from above. Uses render/a2_<el>.png when present, else a drawn stand-in with the same camera.
python -X utf8 make_main_r2.py"""
import os,re,sys
import numpy as np
import matplotlib; matplotlib.use('Agg')
H=os.path.dirname(os.path.abspath(__file__)); src=open(H+'/make_main_v4.py',encoding='utf-8').read()
# reuse the checked imports, colours and helpers of draft 4 (lines 1-22) without drawing it
g=globals(); exec(src.split('W,HT=180.,200.')[0].replace('os.path.dirname(os.path.abspath(__file__))','H'),g)
from matplotlib.transforms import Affine2D
from matplotlib.patches import FancyArrowPatch
V=X+'/wamv_scale_20261221/truncated_tables_20261222/dock_variants_20261222/'; S=pickle.load(open(V+'work/tr.pkl','rb')); E=list(csv.DictReader(open(V+'dock_variants_episodes.csv',encoding='utf-8-sig')))
D=json.load(open(H+'/data/scene_a.json')); B=S['ppo','base',15]; assert B['ok']
n={(c,v):sum(r['class']=='collision' for r in E if r['controller']==c and r['variant']==v) for c in('ppo','pid','mppi') for v in('base','var_near')}
assert [n[c,'var_near'] for c in('ppo','pid','mppi')]==[17,8,0] and not any(n[c,'base'] for c in('ppo','pid','mppi'))
G=X+'/Figures_20261215/render/'; sys.path.insert(0,X+'/Figures_20261215/source'); sys.dont_write_bytecode=True
import layout as LY
SC=['01_reach','02_path_following','03_station_keeping','04_docking','05_path_hazard','06_scatter','07_iceberg','08_ring','09_fortress','10_forced_crossing','11_moving_basin','12_harbour']
NM=['Reaching a point','Path following','Station keeping','Docking','Path with hazards','Scatter','Iceberg avoidance','Ring','Fortress','Forced crossing','Moving basin','Harbour mission']
MUT='#46505A'; W,HT=180.,200.; PEND='#B8480B'; PF='#FFE9D4'; TEAL='#00899A'; GR='#62676D'; HEX={'pid':ON,'mppi':STOP,'ppo':DANG}
def begin():
    global fig,ax
    fig=plt.figure(figsize=(W/25.4,HT/25.4)); ax=fig.add_axes([0,0,1,1]); ax.set_xlim(0,W); ax.set_ylim(0,HT); ax.axis('off')
T=lambda x,y,s,z=6,c=INK,**k: ax.text(x,y,s,fontsize=z,color=c,**{**dict(va='center',ha='left'),**k})
def L(xs,ys,c=INK,w=.6,**k): return ax.plot(xs,ys,color=c,lw=w,**{**dict(solid_capstyle='round'),**k})
def letter(x,y,s,t): T(x,y,s,8,fontweight='bold'); T(x+4,y,t,7,fontweight='bold')
def end(kind,x,y,r=1.0,z=9):
    c={'on':ON,'late':LATE,'stop':STOP,'dang':DANG}[kind]
    if kind in('on','late'): ax.add_patch(Circle((x,y),r*.8,fc='w',ec=c,lw=1.1,zorder=z))
    elif kind=='stop': L([x,x],[y-r,y+r],c,1.6,zorder=z)
    else: L([x-r*.8,x+r*.8],[y-r*.8,y+r*.8],c,1.5,zorder=z); L([x-r*.8,x+r*.8],[y+r*.8,y-r*.8],c,1.5,zorder=z)
def key(x,y,dx):
    for i,(k,t,c) in enumerate((('on','On time',TEAL),('stop','Safely stopped',GR),('dang','Dangerous',DANG))):
        q=x+dx[i]; L([q,q+6-(.8 if k in('on','late') else 0)],[y,y],{'on':ON,'late':LATE,'stop':STOP,'dang':DANG}[k],1.6); end(k,q+6,y); T(q+8,y,t,6,c,fontweight='bold')
def badge(x,y,i,c=INK,z=20): ax.add_patch(Circle((x,y),1.75,fc=c,ec='w',lw=.5,zorder=z)); T(x,y-.08,str(i),6,'w',ha='center',fontweight='bold',zorder=z+1)
bx=dict(fc='white',ec='none',alpha=.85,pad=1.0)
# ---- b
def tasks(x0,y0,nc,tw,gx,gy):
    for i,k in enumerate(SC):
        r,c=divmod(i,nc); x=x0+c*(tw+gx); y=y0-r*(tw+gy)-tw
        tt=LY.map_at(i)[1]; xy=LY.map_at(i)[2]; im=Image.fromarray((np.asarray(Image.open(G+k+'.png').convert('RGB'))*np.array([.86,.93,.965])).astype('uint8')); w_,h_=im.size; sd=min(w_,h_); lx,ty=(w_-sd)/2,(h_-sd)/2
        ax.imshow(im.crop((int(lx),int(ty),int(lx+sd),int(ty+sd))),extent=(x,x+tw,y,y+tw),aspect='auto',zorder=1,interpolation='lanczos')
        m=LY.W/w_; o=[xy(*p) for p in tt['track']]; ln=ax.plot([x+(a/m-lx)/sd*tw for a,b in o],[y+tw-(b/m-ty)/sd*tw for a,b in o],color=NAVY,lw=.9,zorder=2)[0]; ln.set_clip_path(Rectangle((x,y),tw,tw,transform=ax.transData)); T(x+tw/2,y-.5,NM[i].replace(' ','\n',1) if ' ' in NM[i] and nc==6 else NM[i],5.5,ha='center',va='top',linespacing=.95)
def dist(x,y,w):
    T(x,y,'11 disturbances, 2 hazards',6.2,NAVY,fontweight='bold')
    for i,(a,b) in enumerate((('Wind, waves, current','3'),('Thruster faults, drag','4'),('Position, sensing faults','4'),('Approaching vessel, obstacle','2'))):
        T(x,y-4-i*2.9,a,5.4); T(x+w,y-4-i*2.9,b+' kinds',5.4,ha='right')
    T(x,y-15.7,'Each at up to 4 strengths',5.4)
    for j,c in enumerate(('#D5DEE4','#A3B4C0','#5F7685','#22333F')): ax.add_patch(Rectangle((x+j*w/4,y-18.7),w/4-.5,1.5,fc=c,lw=0)); T(x+(j+.5)*w/4,y-20.1,'D%d'%(j+1),5.5,MUT,ha='center')
def vessels(x,y,k=2.5):
    T(x,y,'2 vessels',6.2,NAVY,fontweight='bold'); yy=y-4.5
    for f,ln,lab in(('blue_plan',1.2,'1.2 m'),('wamv_plan',5.37,'5.4 m')):
        im=Image.open(G+f+'.png').convert('RGBA'); im=im.crop(im.getchannel('A').getbbox()); w=ln*k; im=im.convert('RGBa').resize((int(w*24),int(w*24*im.size[1]/im.size[0])),Image.BOX).convert('RGBA'); h=w*im.size[1]/im.size[0]
        ax.imshow(im,extent=(x,x+w,yy-h/2,yy+h/2),aspect='auto',zorder=2); T(x+w+1.2,yy,lab,5.4); yy-=h/2+5
def ctrls(x,y):
    T(x,y,'3 controllers',6.2,NAVY,fontweight='bold'); T(x,y-4,'PID, MPPI',6,fontweight='bold'); T(x,y-6.6,'hand-designed',5.4,MUT); T(x,y-10.2,'PPO',6,fontweight='bold'); T(x,y-12.8,'learned',5.4,MUT)
    T(x,y-17,'[N] judged voyages',6,PEND,fontweight='bold')
# ---- inferences
Q=['As safe as another with\nequal success','Good in disturbed water','Same training gives another\ngood policy','Safe when the task\nis changed','Each stretch mastered,\nwhole mission done','Single-disturbance results\npredict recorded seas','Old results still valid\nafter one repair']
VD=['No','No','No','No',None,'Largely',None]
NT=['Small vessel, 122 conditions of similar success','Iceberg avoidance, current (m/s)','PPO training seed, iceberg, 0.5 m/s current','Docking, start moved, 64 voyages','Harbour mission','Predicted distance off the line (m)','Repair and re-test']
rr=[r for r in csv.DictReader(open(X+r'\迁回_20261215\论文数_第1到5项\item1_pairs.csv',encoding='utf-8-sig')) if r['rule']=='success within 5' and r['boat']=='bb' and r['table']=='bing'][0]
key_=lambda D_,c: c if c in D_ else 'clean'
JP=X+r'\迁回_20261215\第二批_论文和重判\解开\paper_latest\旧底稿_v3.5到v3.6.5g_抢救自临时目录_20261215\v363\in4\judge.json'; cl=json.load(open(JP,encoding='utf-8'))['cells']; ks=[k for k in cl if re.match(r'sea16_(pid|mppi)_h\d\d',k)]; assert len(ks)==32
def plot(i,x,y,w,h):
    a=fig.add_axes([x/W,y/HT,w/W,h/HT]); a.set_facecolor('none'); a.spines[['top','right']].set_visible(False); a.spines[['left','bottom']].set_linewidth(.5); a.tick_params(width=.5,length=1.6,labelsize=5.5,pad=1.2); yl=lambda s: a.set_ylabel(s,fontsize=5.5,labelpad=1.2); t=lambda x,y,s,c=INK,z=5.4,**k: a.text(x,y,s,fontsize=z,color=c,**{**dict(ha='center'),**k})
    if i==0:
        su=[float(rr['pid_success_pct']),float(rr['mppi_success_pct'])]; da=[17.1,11.5]
        a.bar([0,.8],su,.72,color='#B9E9EF'); a.bar([2,2.8],da,.72,color=DANG); [t(p,v+3,'%.1f'%v) for p,v in zip((0,.8,2,2.8),su+da)]; a.set_xlim(-.6,3.4)
        a.set_xticks([0,.8,2,2.8],['PID','MPPI','PID','MPPI'],fontsize=5.5); a.set_ylim(0,112); a.set_yticks([0,50,100]); yl('Voyages (%)'); t(.4,101,'Success',TEAL); t(2.4,38,'Dangerous',DANG)
    if i==1:
        for w_,(zs,c,o) in {'PPO':(['42','43','44'],CT['PPO'],0),'PID':(['pid'],CT['PID'],-6),'MPPI':(['mppi'],CT['MPPI'],6)}.items():
            ys=[]
            for k in('calm','cur_D1','cur_D2','cur_D3'): R=[C['ice',z][key_(C['ice',z],k)] for z in zs]; ys.append(100*sum(q[1]+q[2] for q in R)/sum(q[0] for q in R))
            a.plot([0,.25,.5,1],ys,color=c,lw=1.2,marker='o',ms=2.2); t(1.05,ys[-1]+o,w_,'#6E9CBE' if w_=='MPPI' else c,ha='left',va='center')
        a.set_xlim(-.05,1.3); a.set_ylim(0,108); a.set_yticks([0,50,100]); a.set_xticks([0,.5,1]); yl('Success (%)')
    if i==2:
        for j,z in enumerate(('42','43','44')):
            v0,v1=[100*(q[1]+q[2])/q[0] for q in(C['ice',z][key_(C['ice',z],'calm')],C['ice',z]['cur_D2'])]; a.bar(j,v1,.6,color='#B9E9EF'); a.plot([j-.36,j+.36],[v0,v0],color=INK,lw=.9); t(j,v1/2,'%.0f'%v1,va='center')
        a.set_xticks([0,1,2],['seed 42','seed 43','seed 44']); a.set_ylim(0,124); a.set_yticks([0,50,100]); yl('Success (%)'); t(1,107,'black lines, calm water',INK,5.5)
    if i==3:
        for j,c in enumerate(('ppo','pid','mppi')): v=n[c,'var_near']; a.bar(j,v,.6,color=DANG); t(j,v+.6,str(v))
        a.set_xticks([0,1,2],['PPO','PID','MPPI']); a.set_ylim(0,21); a.set_yticks([0,10,20]); yl('Collisions')
        t(2.4,13,'original start,\n0 for all three',MUT,5.5,ha='right',va='bottom')
    if i in(4,6):
        a.set_xticks([]); a.set_yticks([]); [q.set_visible(False) for q in a.spines.values()]; a.add_patch(Rectangle((.0,.30),1,.40,transform=a.transAxes,fc='none',ec='#E3B48F',lw=.6,ls=(0,(3,2)))); a.text(.5,.5,'to be filled',transform=a.transAxes,ha='center',va='center',fontsize=5.6,color=PEND)
    if i==5:
        a.plot([.4,1.35],[.4,1.35],color=HAIR,lw=.7,zorder=0)
        for w_,c in(('pid',CT['PID']),('mppi',CT['MPPI'])): kk=[k for k in ks if w_ in k]; sc_=dict(s=7,fc=NAVY,ec=NAVY,lw=.3) if w_=='pid' else dict(s=7,fc='w',ec=NAVY,lw=.6); a.scatter([cl[k]['pred']['off'] for k in kk],[cl[k]['off'] for k in kk],**sc_,zorder=3); yy=1.25 if w_=='pid' else 1.09; a.scatter([.45],[yy],**sc_); t(.49,yy,w_.upper(),INK,ha='left',va='center')
        assert sum(cl[k]['hit_off'] for k in ks)==30; t(1.34,.47,'30 of 32 in\npredicted range',MUT,5.5,ha='right',va='bottom'); t(1.14,1.24,'equal',MUT,5.5,ha='right',va='center'); a.set_xlim(.4,1.35); a.set_ylim(.4,1.35); a.set_xticks([.5,1]); a.set_yticks([.5,1]); yl('Measured (m)')
LC=lambda i: INK if VD[i]=='No' else NAVY if VD[i] else PEND
def branch(i,p,q):
    """No: an arrow struck through. Largely: solid arrow that arrives. Pending: dotted."""
    p,q=np.array(p,float),np.array(q,float); u=(q-p)/np.linalg.norm(q-p); v=np.array([-u[1],u[0]]); c=LC(i)
    if VD[i]=='No': ax.add_patch(FancyArrowPatch(p,q,arrowstyle='-|>',mutation_scale=7,color=c,lw=1.3,shrinkA=0,shrinkB=0,zorder=6)); e=p+(q-p)*.42; d_=u*.75+v*1.9; L(*zip(e-d_,e+d_),'w',4.2,zorder=7); L(*zip(e-d_,e+d_),c,1.6,zorder=8)
    elif VD[i]: ax.add_patch(FancyArrowPatch(p,q,arrowstyle='-|>',mutation_scale=8,color=c,lw=2.0,shrinkA=0,shrinkB=0,zorder=6))
    else: L(*zip(p,q),c,1.4,ls=(0,(1,1.6)),dash_capstyle='butt')
def save(k):
    small=[t.get_text() for t in fig.findobj(matplotlib.text.Text) if t.get_text() and t.get_fontsize()<5]; assert not small,small
    fig.savefig(H+f'/mainfig_r1{k}.pdf',dpi=300); fig.savefig(H+f'/mainfig_r1{k}.png',dpi=220); plt.close(fig)

QB=['it is as safe as another\nwith equal success?','it also does well in\ndisturbed water?','the same training gives\nanother good policy?','it stays safe when the\ntask is changed?','policies trained part by part\ncan sail a whole mission?','results with one disturbance\nhold in recorded sea states?','the old results still hold\nafter the policy is repaired?']
AX0,AX1,AY0,AY1=2.5,86.5,79.,189.; AW,AHH=AX1-AX0,AY1-AY0; DIST=34.; YAW=np.radians(12)
def camera(EL):
    """Fits target and lens so that the scene fills the frame."""
    el=np.radians(EL); pts=[(x+r*u,y+r*v,z) for x,y,r in D['posts'] for u,v in((1,0),(-1,0),(0,1),(0,-1)) for z in(-.0,.55)]+[(-7.35,1.5,0),(-7.35,-1,0),(.2,4.5,0)]
    ct=np.array([1.,1.,0.]); gf=np.array([np.cos(YAW),np.sin(YAW),0])
    for _ in range(60):
        cp=ct+DIST*np.array([-np.cos(el)*gf[0],-np.cos(el)*gf[1],np.sin(el)]); fw=(ct-cp)/DIST; rt=np.cross(fw,[0,0,1]); rt/=np.linalg.norm(rt); up=np.cross(rt,fw)
        q=np.array([[((np.array(p)-cp)@rt)/((np.array(p)-cp)@fw),((np.array(p)-cp)@up)/((np.array(p)-cp)@fw)] for p in pts]); lo,hi=q.min(0),q.max(0); mid=(lo+hi)/2; ct=ct+DIST*(mid[0]*rt+mid[1]/np.sin(el)*gf)
    f=.97*36*min(1/((hi-lo)[0]),AHH/AW/((hi-lo)[1])); return dict(tgt=ct.tolist(),dist=DIST,lens=float(f),asp=AW/AHH,yaw=float(YAW))
def proj(EL,cm):
    el=np.radians(EL); ct=np.array(cm['tgt']); y_=cm['yaw']; cp=ct+cm['dist']*np.array([-np.cos(el)*np.cos(y_),-np.cos(el)*np.sin(y_),np.sin(el)]); fw=(ct-cp)/cm['dist']; rt=np.cross(fw,[0,0,1]); rt/=np.linalg.norm(rt); up=np.cross(rt,fw)
    def P(s,l,z=.05): v=np.array([s,l,z])-cp; d=v@fw; return AX0+AW/2+AW*cm['lens']/36*(v@rt)/d,AY0+AHH/2+AW*cm['lens']/36*(v@up)/d
    return P
MZ=np.load(X+'/Figures_20261215/source/models/meshes.npz'); ZB=-(min(MZ[k][:,2].min() for k in MZ.files if k.startswith('blue_') and k.endswith('_v'))+.22)
from matplotlib.collections import PolyCollection
def boat(P,s0,l0,hd,c,al,z):
    """The real hull mesh, flat shaded, painter's order."""
    h=np.radians(hd); R=np.array([[np.cos(h),-np.sin(h)],[np.sin(h),np.cos(h)]]); po,co,dp=[],[],[]
    for k in MZ.files:
        if not k.endswith('_v') or not k.startswith(('blue_','deck_')): continue
        v=MZ[k].copy(); F=MZ[k[:-1]+'f']; v[:,:2]=v[:,:2]@R.T+[s0,l0]; v[:,2]+=ZB; u=np.array([P(*p) for p in v]); tri=v[F[:,:3]]; nn=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]); nn/=np.linalg.norm(nn,axis=1,keepdims=True)+1e-9
        sh=.62+.38*np.abs(nn@np.array([-.35,.35,.87])); b=np.array(matplotlib.colors.to_rgb(c if k.startswith('blue_') else '#2B333D')); po+=list(u[F]); co+=list(np.clip(b[None]*sh[:,None]+.10*(sh[:,None]>.93),0,1)); dp+=list(tri[:,:,2].mean(1))
    o=np.argsort(dp); w=lambda q:q*al+np.array([.90,.945,.965])*(1-al)
    ax.add_collection(PolyCollection([po[i] for i in o],facecolors=[w(co[i]) for i in o],edgecolors='none',antialiaseds=False,zorder=z,rasterized=True)); ax.set_xlim(0,W); ax.set_ylim(0,HT)
tr=D['tracks']; LIMI=int(18.3485*60); N={'pid':len(tr['pid']['s'])-1,'mppi':min(len(tr['mppi']['s'])-1,LIMI),'ppo':len(tr['ppo']['s'])-1}
GH={'pid':[2,4],'mppi':[4],'ppo':[]}; AL={2:.40,4:.60,10:.75}; TC={'pid':TEAL,'mppi':GR,'ppo':DANG}
CAMS={str(e):camera(e) for e in(40,50)}; json.dump(CAMS,open(H+'/data/cam_a2c.json','w')); print('start, new and original (m along the berth):',round(D['tracks']['ppo']['s'][0],2),round(float(B['s'][0])+7,2))
def figure(EL):
    P=proj(EL,CAMS[str(EL)]); begin(); letter(2.5,197,'a','One start, three controllers, three endings'); key(3,192.3,(0,22,52)); clip=Rectangle((AX0,AY0),AW,AHH,transform=ax.transData)
    ren=H+f'/render/a2c_{EL}.png'; real=os.path.exists(ren)
    if real: ax.imshow(Image.open(ren),extent=(AX0,AX1,AY0,AY1),aspect='auto',zorder=0,interpolation='lanczos')
    else:
        ax.add_patch(Rectangle((AX0,AY0),AW,AHH,fc='#E5F0F5',lw=0,zorder=0)); th=np.linspace(0,2*np.pi,49)
        for x,y,r in sorted(D['posts'],key=lambda p:-p[0]):
            lo=np.array([P(x+r*np.cos(t),y+r*np.sin(t),0) for t in th]); hi=np.array([P(x+r*np.cos(t),y+r*np.sin(t),.55) for t in th]); sd=np.array([P(x+.30+r*np.cos(t),y-.34+r*np.sin(t),0) for t in th]); zz=3-x*.02
            ax.add_patch(Polygon(sd,fc='#C6D8E1',lw=0,zorder=.5)); half=(np.cos(th-YAW)<=0); ax.add_patch(Polygon(np.vstack([lo[half],hi[half][::-1]]),fc='#66717C',lw=0,zorder=zz)); ax.add_patch(Polygon(hi,fc='#AEB7BF',ec='#8A939B',lw=.35,zorder=zz+.001))
    bs=[P(a+7,b) for a,b in zip(B['s'],B['l'])]; real or ax.plot(*zip(*bs),color=INK,lw=.9,ls=(0,(3.2,1.8)),zorder=4)[0].set_clip_path(clip)
    for c in('mppi','pid','ppo'):
        q=tr[c]; m=N[c]; pt=[P(a,b) for a,b in zip(q['s'][:m+1],q['l'][:m+1])]; real or L(*zip(*pt),HEX[c],1.9,zorder=6)
        if not real:
            for t in GH[c]: i=t*60; boat(P,q['s'][i],q['l'][i],q['h'][i],HEX[c],AL[t],5)
            boat(P,q['s'][m],q['l'][m],q['h'][m],HEX[c],1,5.5)
        e_xy=pt[m] if c!='ppo' else P(-.35,1.82,.55)
        if c=='ppo': [L([e_xy[0]-1.65,e_xy[0]+1.65],[e_xy[1]-1.65*k,e_xy[1]+1.65*k],'w',4.2,zorder=11.5) for k in(1,-1)]; [L([e_xy[0]-1.65,e_xy[0]+1.65],[e_xy[1]-1.65*k,e_xy[1]+1.65*k],DANG,2.5,zorder=12) for k in(1,-1)]
        elif c=='mppi': [L([e_xy[0]-2.1,e_xy[0]+2.1],[e_xy[1]]*2,k,w,solid_capstyle='butt',zorder=z) for k,w,z in(('w',4.0,11.5),('#5E646A',2.4,12))]
        else: end('on',*e_xy,1.3,z=12)
    q=tr['pid']
    if not real: boat(P,q['s'][0],q['l'][0],q['h'][0],'#0D2C46',1,6.5)
    for c,t,ds,dl in(('pid',2,-.55,-1.05),('pid',4,-1.15,-.34),('mppi',4,0,1.05)): x,y=P(tr[c]['s'][t*60]+ds,tr[c]['l'][t*60]+dl); T(x,y,'%d s'%t,5.8,TC[c],ha='center',fontweight='bold',zorder=11)
    x,y=P(-6.35,.35); T(x,y,'Start, moved\n6 m closer',6.4,NAVY,fontweight='bold',linespacing=1.12,zorder=11)
    cx,cy=P(-.35,1.82,.55); px,py=P(tr['pid']['s'][N['pid']],tr['pid']['l'][N['pid']]); mx,my=P(tr['mppi']['s'][N['mppi']],tr['mppi']['l'][N['mppi']]); LS=dict(fontweight='bold',linespacing=1.15,zorder=11)
    T(4,py+9,'PID docked on\ntime at 12.4 s',6.4,TEAL,**LS); L([25,px-1.2],[py+8.6,py+.4],TEAL,.7,zorder=13)
    T(4,py-.5,'MPPI circled round,\nnot docked by the\n18.3 s limit',6.4,GR,**LS); L([25.5,mx-.5],[py-1.5,my],GR,.7,zorder=13)
    T(4,cy+17.2,'PPO reached the\nmouth before lining\nup, hit it at 2.4 s',6.4,DANG,**LS); L([24,cx-.6],[cy+13.0,cy+2.2],DANG,.7,zorder=11); badge(5.7,cy+10.0,4); T(8.3,cy+10.0,'one of the 17 in c',5.6,DANG,zorder=11)
    near=min((p for p in bs if p[0]>AX0),key=lambda p:abs(p[1]-AY0-15)); T(6.5,AY0+5,'Same PPO from the original\nstart, docked on time',5.8,INK,linespacing=1.12,zorder=11,fontweight='bold'); L([9,near[0]+.3],[AY0+8,near[1]-.6],INK,.6,zorder=11)
    p,q=P(-4.6,-1.75,0),P(-4.6,-3.75,0); L([p[0],q[0]],[p[1],q[1]],INK,1.1); T((p[0]+q[0])/2,p[1]+1.9,'2 m',5.6,ha='center')
    if not real: T(AX1-1,AY0+1.8,'layout sketch, not yet rendered',5,PEND,ha='right')
    # b
    letter(2.5,74.4,'b','The same examination for every controller'); T(2.5,70.2,'12 tasks',6.2,NAVY,fontweight='bold'); tasks(2.5,68.4,6,12.6,1.68,5.2); dist(2.5,26.0,34); vessels(41,26.0,1.95); ctrls(63,26.0)
    # c
    letter(92,197,'c','What follows from a pass?'); ax.add_patch(Rectangle((92,187),58,5.6,fc=NAVY,lw=0,zorder=5)); T(94,189.8,'A controller has passed. Does it follow that …',6.4,'w',fontweight='bold',zorder=6); T(152,189.8,'Passed means completed\nsafely and in time',5.5,MUT,linespacing=1.1)
    RH=26.9; sx=95.; yc=lambda i:177.5-i*RH; L([sx,sx],[187,yc(6)],NAVY,2.4,solid_capstyle='butt')
    for i in range(7):
        y=yc(i); c=LC(i); branch(i,(sx+1,y),(sx+10,y)); badge(sx+12.6,y,i+1,c); T(sx+15.4,y,QB[i],5.9,linespacing=1.12); T(sx+15.4,y-6.2,VD[i] or 'Not yet known',8 if VD[i] else 6.2,c,fontweight='bold')
        if i==3: T(sx+15.4,y-10.2,'One case is drawn in a',5.4,MUT)
        plot(i,146.5,y-9.5,31,15.5); T(162,y-(6.9 if i in(4,6) else 13.9),NT[i].replace(', start 6 m closer','').replace(' of similar success','').replace('PPO training seed, iceberg','PPO, icebergs'),5.5,MUT,ha='center')
        if i<6: L([sx+10,177.5],[y-16]*2,HAIR,.4)
    fig.savefig(H+f'/mainfig_r5_hd.pdf',dpi=600); fig.savefig(H+f'/mainfig_r5_hd.svg',dpi=600); fig.savefig(H+f'/mainfig_r5_hd.png',dpi=600); small=[t.get_text() for t in fig.findobj(matplotlib.text.Text) if t.get_text() and t.get_fontsize()<5.35]; assert not small,small; plt.close(fig)
matplotlib.rcParams.update({'svg.fonttype':'none','pdf.fonttype':42})
for e_ in(40,): figure(e_)
print({k:(np.round(v['tgt'],2),round(v['lens'],1)) for k,v in CAMS.items()})
