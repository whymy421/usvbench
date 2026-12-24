# -*- coding: utf-8 -*-
"""USVBench Supplementary Fig. 1. Original voyage selection and reward calculations.
Usage: python -B -X utf8 make_supp_fig_ring42_brady.py
Uses the neighbouring original script only up to the start of its plot, not its outputs.
No modification of the reference images or numbers. No new simulations.
Requires original project data, Arial, NumPy, Matplotlib and ReportLab.
"""
from pathlib import Path
import json,math,sys,os,hashlib
import numpy as np
from reportlab.pdfgen.canvas import Canvas
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.colors import HexColor

ROOT=Path(r'<LOCAL>/ring42_x1_20261217/look8000/supp_fig_ring42/')   # inputs, read only
OUTD=Path(__file__).resolve().parent/'new'
TMP=OUTD/'tmp_ring'
TMP.mkdir(exist_ok=True,parents=True)
STEM='supp_fig_ring42_r17e'
ORIGINAL=ROOT/'make_supp_fig_ring42.py'
REF=json.loads((ROOT/'supp_fig_ring42_numbers.json').read_text(encoding='utf-8-sig'))
def input_data():
    # Both 64-voyage pools, the original selection distance and the median tie rule.
    # Keep the original plot/export section out of the execution path.
    src=ORIGINAL.read_text(encoding='utf-8')
    assert hashlib.sha256(ORIGINAL.read_bytes()).hexdigest()=='fcfce84a5934a73929d3a44f13b562badf23394467f2071068960ba04f60d75c'
    cutoff='\nW = 180 / 25.4'
    assert src.count(cutoff)==1
    g={'__file__':str(ORIGINAL),'__name__':'ring_figure_inputs'}
    exec(compile(src.split(cutoff)[0],str(ORIGINAL),'exec'),g)
    assert len(g['E42'])==len(g['E43'])==64
    assert len(g['C'])==REF['ring42']['circled_n']==21
    def equal(u,v):
        assert math.isclose(u,v,abs_tol=1.e-9,rel_tol=1.e-10),(u,v)
    for seed,key in [(42,'ring42'),(43,'ring43')]:
        ref=REF[key];e=g['e'+str(seed)];s=e['series']
        for field in ('tier','env','lag_cap_t'):assert e[field]==ref[field]
        for field in ('total','T_end'):equal(e[field],ref[field])
        for field,val in ref['sums'].items():equal(val,e['sums'][field])
        equal(s['t'][-1],e['T_end'])
        equal(np.mean([u['total'] for u in g['E'+str(seed)]]),ref['all64_mean_total'])
        assert np.allclose(np.diff(s['t']),g['DT']) and len(s['posts'])==15
        for side in ('tp','ts'):
            assert np.isnan(s[side][0]) and np.isfinite(s[side][1:]).all()
        for term,values in s['cum'].items():equal(values[-1],ref['sums'][term])
        s['X'],s['Y']=g['frame'](s)(s['x'],s['y'])
        s['goal']=g['frame'](s)(s['gx'],s['gy'])
        s['obstacles']=[(*g['frame'](s)(p[1],p[2]),p[3])for p in s['posts']]
        s['windows']=g['runs'](s['circ'])
    e=g['e42'];equal(e['in_loop']['seconds'],REF['ring42']['circle_s'])
    for term,val in REF['ring42']['in_loop'].items():equal(e['in_loop'][term],val)
    for term,val in REF['ring42']['circled_mean_in_loop'].items():equal(g['M'][term],val)
    equal(REF['ring42']['circled_mean_total'],np.mean([u['total']for u in g['C']]))
    assert e['env']==27 and g['e43']['env']==2 and not g['e43']['series']['windows']
    assert len(e['series']['windows'])==2 and e['lag_cap_t']==13.4
    assert np.array_equal(REF['axes']['thrust_limits'],[g['F_FWD'],-g['F_REV']])
    return [g['e42'],g['e43']],g['DT']

U=72/25.4
WIDTH=160.0
HEIGHT=6.5*25.4*160/180       # old page after placement in the 160 mm slot
LEFT=(11.58,90.10)
COL=67.72
TMAX=REF['axes']['time_max']
FWD,REV=REF['axes']['thrust_limits']
INK='#0D0C1D';NAVY='#003D6B';CYAN='#00BED5';GREY='#A08A5B'
PINK='#4C8DBF';PURPLE='#2F7D5B';WHITE='#FFFFFF';MID='#6FA8D3'
POST='#C9CDD2';RIM='#848991';SHADE='#E3E9EE';ZERO='#CBD3DB';DARKGREY='#566372'
AX='#242C34'
COLORS={'progress':NAVY,'lag':PINK,'time':GREY,'circle':PURPLE,'terminal':INK}
for fam,fn in [('A','arial.ttf'),('B','arialbd.ttf')]:
    pdfmetrics.registerFont(TTFont(fam,str(Path(os.environ.get('WINDIR','C:/Windows'))/'Fonts'/fn)))
def width(t,fs=7.15,b=False):return pdfmetrics.stringWidth(t,'B' if b else 'A',fs)/U
def number(v):return str(v).replace('-','−')
def pp(v,n=2):return number(f'{v:+.{n}f}')
class Sheet:
    """Page geometry is in mm, line weights and type are in PDF points."""
    def __init__(self,dest):
        self.c=Canvas(str(dest),pagesize=(WIDTH*U,HEIGHT*U),initialFontName='A',pageCompression=1,invariant=True)
        self.c.setTitle('Supplementary Fig. 1 | Thruster use and reward terms in the ring')
        self.c.setAuthor('USVBench')
        self.c.setCreator('USVBench | ReportLab')
        self.c.setSubject('Seed 42, env 27 and seed 43, env 2. Offline evaluation in calm water.')
        self.c.setLineCap(1);self.c.setLineJoin(1)
        self.labels=[];self.notes={}
    def txt(self,k,x,y,t,fs=7.15,b=False,align='l',color=INK,rot=0):
        assert 7.<=fs<=8. and rot in (0,90)
        w=width(t,fs,b);h=fs/U
        xx=x+{'l':.5,'r':-.5,'c':0}[align]*w if not rot else x
        c=self.c;c.saveState();c.translate(xx*U,(HEIGHT-y)*U);c.rotate(rot)
        c.setFont('B' if b else 'A',fs);c.setFillColor(HexColor(color))
        c.drawCentredString(0,-.344*fs,t)
        c.restoreState()
        dx,dy=(w/2,.459*h) if not rot else (.459*h,w/2)
        self.labels.append([k,t,fs,[xx-dx,y-dy,xx+dx,y+dy]])
    def pen(self,col,lw,dash=None,fill=None,cap=1):
        c=self.c
        if col:c.setStrokeColor(HexColor(col))
        if fill:c.setFillColor(HexColor(fill))
        c.setLineWidth(lw);c.setLineCap(cap);c.setLineJoin(1)
        c.setDash([] if dash is None else [a*U for a in dash])
    def line(self,pts,col=INK,lw=.56,dash=None,cap=1):
        self.pen(col,lw,dash,cap=cap)
        p=self.c.beginPath()
        for j,(x,y) in enumerate(pts):
            (p.lineTo if j else p.moveTo)(x*U,(HEIGHT-y)*U)
        self.c.drawPath(p)
    def seg(self,x0,y0,x1,y1,*args,**kw):
        self.line([(x0,y0),(x1,y1)],*args,**kw)
    def rect(self,x,y,w,h,fill=None,col=None,lw=.50):
        self.pen(col,lw,fill=fill)
        self.c.rect(x*U,(HEIGHT-y-h)*U,w*U,h*U,stroke=int(bool(col)),fill=int(bool(fill)))
    def dot(self,x,y,r,fill=INK,col=None,lw=.5):
        self.pen(col,lw,fill=fill)
        self.c.circle(x*U,(HEIGHT-y)*U,r*U,stroke=int(bool(col)),fill=int(bool(fill)))
    def tri(self,x,y,r=.82,c=PINK):
        self.pen(None,.5,fill=c)
        p=self.c.beginPath();p.moveTo((x-r)*U,(HEIGHT-y+.65*r)*U)
        p.lineTo((x+r)*U,(HEIGHT-y+.65*r)*U);p.lineTo(x*U,(HEIGHT-y-r)*U);p.close()
        self.c.drawPath(p,stroke=0,fill=1)
    def block(self,x,y,r=.61):
        self.rect(x-r,y-r,2*r,2*r,INK,WHITE,.31)
    def clip(self,x,y,w,h):
        self.c.saveState()
        p=self.c.beginPath();p.rect(x*U,(HEIGHT-y-h)*U,w*U,h*U)
        self.c.clipPath(p,stroke=0,fill=0)
    def restore(self):self.c.restoreState()
    def save(self):
        self.c.showPage();self.c.save()
        pairs=[]
        for i,(n,t,_,(l,r,u,v)) in enumerate(self.labels):
            if l<0 or r<0 or u>WIDTH or v>HEIGHT:pairs.append([n,t,'edge'])
            for m,z,_,(a,b,c,d) in self.labels[:i]:
                if min(c,u)-max(l,a)>.05 and min(d,v)-max(r,b)>.05:pairs.append([n,t,m,z])
        (TMP/'layout_brady.json').write_text(json.dumps(dict(info=self.notes,labels=self.labels,overlaps=pairs),indent=1,ensure_ascii=False,default=float),encoding='utf8')
        print('Label checks',pairs)
        assert not pairs
class XY:
    def __init__(self,j,title,x,top,w,h,xlim,ylim):
        self.left=x;self.top=top;self.bottom=top+h;self.right=x+w
        self.w=w;self.h=h;self.xlim=xlim;self.ylim=ylim;self.title=title;self.j=j
        self.sx=w/(xlim[1]-xlim[0]);self.sy=h/(ylim[1]-ylim[0])
    def X(self,u):return self.left+(u-self.xlim[0])*self.sx
    def Y(self,v):return self.bottom-(v-self.ylim[0])*self.sy
    def pt(self,u,v):return (self.X(u),self.Y(v))
    def path(self,u,v):return zip(self.X(u),self.Y(v))
    def axes(self,a,xticks,yticks,name='',label=True,xname='',ty=2.55):
        a.line([(self.left,self.top),(self.left,self.bottom),(self.right,self.bottom)],AX,.53)
        for v in yticks:
            a.seg(self.left-.92,self.Y(v),self.left,self.Y(v),AX,.51)
            a.txt('y tick',self.left-1.62,self.Y(v),number(v),7.05,align='r')
        for u in xticks:
            a.seg(self.X(u),self.bottom,self.X(u),self.bottom+.82,AX,.50)
            if label:a.txt('x tick',self.X(u),self.bottom+ty,number(u),7.05,align='c')
        if name and not self.j:
            a.txt('y axis',2.20,(self.top+self.bottom)/2,name,7.36,align='c',rot=90)
        if xname:a.txt('x axis',self.left+self.w/2,self.bottom+ty+3.34,xname,7.35,align='c')
    def bands(self,a,s):
        for k0,k1 in s['windows']:
            t=s['t']
            x,y=self.X(t[k0]),self.X(t[min(len(t)-1,k1)])
            a.rect(x,self.top,y-x,self.h,SHADE)
    def note(self,a):
        a.notes[self.title]=dict(bounds=[self.left,self.top,self.w,self.h],xlim=self.xlim,ylim=self.ylim)
def panel(a,ch,j,y):
    a.txt('Panel',4.80 if not j else 83.69,y,ch,7.98,True)
def legend(a,x,y,name,linecolor,lw=.93,dash=None,fs=7.12,w=5.4):
    a.seg(x,y,x+w,y,linecolor,lw,dash)
    a.txt('Legend',x+w+1.28,y,name,fs)
    return x+w+1.28+width(name,fs)
def loop_key(a,x,y,txt):
    a.rect(x,y-1.21,4.32,2.42,SHADE)
    a.txt('Circling key',x+5.74,y,txt,7.13)
def path_marks(a,m,s,dt,inset=False):
    times=range(30,66,5) if inset else (range(5,26,5) if not m.j else (5,10))
    for sec in times:
        i=round(sec/dt)
        u,v=m.pt(s['X'][i],s['Y'][i])
        d=(.56 if sec%10==0 else .43) if inset else (.29 if m.j==0 and sec<=15 else .405)
        a.dot(u,v,d,INK,WHITE,.30 if d<.4 else .37)
    a.block(*m.pt(s['X'][-1],s['Y'][-1]),.73 if inset else .62)
def path(a,m,s,dt,inset=False):
    x,y=s['X'],s['Y']
    if inset:
        # Exact left-edge crossing of the incoming path. No off-page PDF geometry.
        first=int(np.flatnonzero(x>=m.xlim[0])[0])
        assert first>0 and min(x[first:])>=m.xlim[0] and max(x[first:])<=m.xlim[1]
        edge_y=float(np.interp(m.xlim[0],x[first-1:first+1],y[first-1:first+1]))
        assert m.ylim[0]<edge_y<m.ylim[1]
        a.clip(m.left,m.top,m.w,m.h)
    for i,j in s['windows']:
        a.line(m.path(x[i:j],y[i:j]),SHADE,5.35 if inset else 2.12)
    if inset:a.line(m.path(np.r_[m.xlim[0],x[first:]],np.r_[edge_y,y[first:]]),INK,.70)
    else:a.line(m.path(x,y),INK,.86)
    if inset:a.restore()
    if not inset:a.dot(*m.pt(x[0],y[0]),.56 if m.j==0 else .64,WHITE,INK,.72)
    path_marks(a,m,s,dt,inset)
def stamp(a,m,s,dt,sec,dx,dy,align='c',guide=False):
    idx=int(round(sec/dt))
    px,py=m.pt(s['X'][idx],s['Y'][idx]);t=f'{sec} s'
    tx,ty=px+dx,py+dy
    if guide:
        end=(tx+(.5 if align=='r' else -.5 if align=='l' else 0),ty)
        a.line([(px,py),end],DARKGREY,.43)
        a.dot(px,py,.45,INK,WHITE,.36)
    a.txt('Map time',tx,ty,t,7.05,align=align)
def inset(a,m,s,dt):
    # Inset lives in the unused water between the ring and the goal.
    xl=(4.86,6.60);yl=(-.005,2.39)
    side=m.X(12.96)
    ww=m.X(27.73)-side;hh=ww*(yl[1]-yl[0])/(xl[1]-xl[0])
    z=XY(0,'inset',side,m.top+(m.h-hh)/2,ww,hh,xl,yl)
    z.note(a)
    x0,y0=m.pt(xl[0],yl[1]);x1,y1=m.pt(xl[1],yl[0])
    a.rect(x0,y0,x1-x0,y1-y0,None,NAVY,.59)
    a.rect(z.left,z.top,ww,hh,WHITE)
    path(a,z,s,dt,True)
    a.rect(z.left,z.top,ww,hh,None,'#8197A9',.51)
    a.txt('Detail',z.left+.1,z.top-2.35,'Circling detail',7.15,True)
    # Labels stay beyond the envelope, with thin leaders to recorded times.
    anchors=[(30,5.74,2.14,'l'),(40,6.50,1.75,'r'),(50,5.80,.27,'c'),(60,4.97,.52,'l')]
    for sec,xx,yy,align in anchors:
        i=int(round(sec/dt));ux,uy=z.pt(s['X'][i],s['Y'][i])
        tx,ty=z.pt(xx,yy)
        t=str(sec)+' s'
        cx=tx+width(t,7.05)*{'l':.5,'r':-.5,'c':0}[align]
        ex=cx;ey=ty+(1.43 if ty<uy else -1.43)
        kink={40:[z.pt(6.156,1.25)]}.get(sec,[])
        guide=[(ux,uy),*kink,(ex,ey)]
        a.line(guide,WHITE,1.04)
        a.line(guide,DARKGREY,.46)
        a.dot(ux,uy,.565,INK,WHITE,.38)
        a.txt('Inset time',tx,ty,t,7.05,align=align)
    u,v=z.left+.5,z.bottom+2.27
    a.seg(u,v,u+.5*z.sx,v,INK,.77)
    for q in (u,u+.5*z.sx):a.seg(q,v-.40,q,v+.40,INK,.53)
    a.txt('Inset scale',u+.5*z.sx+1.28,v,'0.5 m',7.05)
def map_row(a,j,e,dt):
    s=e['series'];l=LEFT[j]
    xlim=(-12.80,33.36);ylim=(-13.36,13.36)
    h=COL*(ylim[1]-ylim[0])/(xlim[1]-xlim[0])
    m=XY(j,'ab'[j],l,5.29,COL,h,xlim,ylim);m.note(a)
    panel(a,'ab'[j],j,2.14)
    a.txt('Heading',l,2.14,('Ring, seed 42 (did not learn)','Ring, seed 43 (learned)')[j],7.94,True)
    if not j:
        a.seg(m.X(6.60),m.Y(2.39),m.X(12.96),m.Y(6.35),'#859CB0',.48)
        a.seg(m.X(6.60),m.Y(-.005),m.X(12.96),m.Y(-8.47),'#859CB0',.48)
    for x,y,r in s['obstacles']:
        a.dot(*m.pt(x,y),r*m.sx,POST,RIM,.46)
    gx,gy=m.pt(*s['goal'])
    a.dot(gx,gy,s['gr']*m.sx,None,NAVY,.8)
    a.seg(gx-.60,gy,gx+.60,gy,NAVY,.70);a.seg(gx,gy-.60,gx,gy+.60,NAVY,.70)
    a.txt('Goal',gx,gy+s['gr']*m.sx+2.19,'Goal',7.10,align='c')
    path(a,m,s,dt)
    if j==0:
        stamp(a,m,s,dt,10,-1.74,-.42,'r')
        stamp(a,m,s,dt,20,.05,-2.62)
        inset(a,m,s,dt)
    else:
        stamp(a,m,s,dt,10,1.05,-2.05,'l')
        x,y=m.X(13.8),m.Y(-7.02)
        a.dot(x,y,.64,WHITE,INK,.75);a.txt('Key',x+1.78,y,'Start',7.12)
        a.block(x+12.04,y);a.txt('Key',x+13.84,y,'End',7.12)
        a.dot(x,y+4.30,.415,INK)
        a.txt('Key',x+1.78,y+4.30,'Every 5 s',7.12)
    m.axes(a,range(-10,31,5),range(-10,11,5),'y (m)',True,'x (m)')

def thrust_row(a,j,e):
    left=LEFT[j];s=e['series'];t=s['t'];xmax=(0,TMAX)
    panel(a,'cd'[j],j,55.66)
    m=XY(j,'cd'[j],left,58.87,COL,25.60,xmax,(REV-6,FWD+6))
    m.note(a);m.bands(a,s)
    for z in (FWD,REV):
        a.seg(m.left,m.Y(z),m.right,m.Y(z),RIM,.54,[1.12,.80])
    a.seg(m.left,m.Y(0),m.right,m.Y(0),ZERO,.45)
    for key,col in [('tp',NAVY),('ts',MID)]:
        a.line(m.path(t[1:],s[key][1:]),col,.53)
    m.axes(a,range(0,TMAX+1,10),[-20,0,20,40],'Thrust (N)',False)
    if not j:
        a.txt('Row header',left,55.66,'Thruster commands',7.66,True)
        loop_key(a,left+40.40,55.66,'Circling')
    else:
        u=legend(a,left,55.66,'Port',NAVY,1.09)
        u=legend(a,u+4.12,55.66,'Starboard',MID,1.09)
        legend(a,u+4.12,55.66,'Motor limits',RIM,.57,[1.12,.8])
        for lim,lab,sign in [(FWD,pp(FWD,1)+' N',1),(REV,pp(REV,1)+' N',-1)]:
            a.txt('Thrust limit',m.right-1.06,m.Y(lim)+sign*2.31,lab,7.06,align='r')
    # The slim yaw trace is part of c/d as specified by the manuscript caption.
    z=XY(j,'cd'[j]+'_yaw',left,86.32,COL,11.53,xmax,(-1.6,1.6))
    z.note(a);z.bands(a,s)
    a.seg(z.left,z.Y(0),z.right,z.Y(0),ZERO,.45)
    a.line(z.path(t,s['r']),INK,.51)
    z.axes(a,range(0,TMAX+1,10),[-1,0,1],'r (rad/s)',True)

def reward_row(a,j,e,dt):
    s=e['series'];left=LEFT[j];t=s['t']
    panel(a,'ef'[j],j,105.18)
    m=XY(j,'ef'[j],left,108.16,COL,30.47,(0,TMAX),tuple(REF['axes']['reward_y']))
    m.note(a)
    m.bands(a,s)
    a.txt('Reward header',left,105.18,'Cumulative reward',7.66,True)
    a.txt('Episode timing',m.right,105.18,('Timeout at ' if not j else 'Arrival at ')+f'{e["T_end"]:.1f} s',7.15,align='r')
    a.seg(m.left,m.Y(0),m.right,m.Y(0),ZERO,.46)
    for key in ('progress','lag','time','circle'):
        a.line(m.path(t,s['cum'][key]),COLORS[key],.86 if key!='time' else .89)
    tx,ty=m.pt(e['T_end'],e['sums']['terminal'])
    a.seg(tx,m.Y(0),tx,ty,INK,.78,[1.00,.78])
    a.dot(tx,ty,.58,INK)
    if j:
        a.txt('Ending reward',tx+1.36,ty,pp(e['sums']['terminal'],1),7.1)
    else:
        a.txt('Ending reward',tx-1.35,ty,number(int(e['sums']['terminal'])),7.1,align='r')
    if e['lag_cap_t'] is not None:
        k=int(round(e['lag_cap_t']/dt))
        ux,uy=m.pt(t[k],s['cum']['lag'][k])
        a.tri(ux,uy,.88)
        a.txt('Cap',ux+3.58,uy+2.49,'Lag cap of '+number(round(s['cum']['lag'][k]))+' at %.1f s'%e['lag_cap_t'],7.12,True,'c')
        # A compact account of the *two flagged intervals only*.
        vals=e['in_loop']
        x=m.left+2.57;y=m.top+3.00
        a.txt('Circling arithmetic',x,y,'During %.1f s of circling'%vals['seconds'],7.11,True)
        for r,(key,label) in enumerate([('progress','Progress'),('time','Time penalty'),('circle','Circling penalty')]):
            vy=y+3.50*(r+1)
            a.seg(x,vy,x+2.85,vy,COLORS[key],1.00)
            a.txt('Circling component',x+4.11,vy,label,7.05)
            a.txt('Circling amount',x+31.32,vy,pp(vals[key]),7.05,align='r')
        a.seg(x,y+12.46,x+31.32,y+12.46,ZERO,.48)
        net=sum(v for k,v in vals.items() if k!='seconds')
        a.txt('Net',x,y+14.52,'Net',7.07,True)
        a.txt('Net value',x+31.32,y+14.52,pp(net),7.10,True,'r')
    else:
        for idx,(name,key) in enumerate([('Progress','progress'),('Lag penalty','lag'),('Time penalty','time'),('Circling penalty','circle'),('Terminal','terminal')]):
            yy=m.top+3.10+idx*3.78
            legend(a,m.left+39.75,yy,name,COLORS[key],.86,[.99,.72] if key=='terminal' else None,7.13)
    m.axes(a,range(0,TMAX+1,10),range(-20,61,20),'Reward (points)',True,'Time (s)',2.75)

def main():
    episodes,dt=input_data()
    proof='--proof' in sys.argv
    target=(TMP if proof else OUTD)/(STEM+'.pdf')
    a=Sheet(target)
    for j,e in enumerate(episodes):map_row(a,j,e,dt)
    for j,e in enumerate(episodes):thrust_row(a,j,e)
    for j,e in enumerate(episodes):reward_row(a,j,e,dt)
    a.save()
    print('Output',target,WIDTH,HEIGHT)
if __name__=='__main__':main()
