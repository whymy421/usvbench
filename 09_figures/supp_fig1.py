"""Figure 1 | true task layouts, one MPPI path each, and the worked timing example."""
from art import *
from layout import W,HEIGHTS,X0,GAP,map_at,rot,SPECS
import math
from shapely.geometry import LineString
a=Art('fig1_overview','Task scenarios and outcome rules',125.6)
T0=[4.6,28.45,57.35]
def title(key,x,y,s):a.text(key,x,y,s,7.4,'bold')
panels=[]
for i in range(12):
    r=i//4;j=i%4
    k,t,xy,s,h,ang,bar,bl=map_at(i)
    X=X0+j*(W+GAP);Y=T0[r]
    panels.append((i,k,t,xy,s,h,ang,bar,bl,X,Y))
a.layer('01   Orthographic scenes')
for i,k,t,xy,s,h,ang,bar,bl,X,Y in panels:
    a.photo(k,ROOT/'render'/(k+'.png'),X,Y,W,h)
a.layer('02   Planned route and obstacle motion')
for i,k,t,xy,s,h,ang,bar,bl,X,Y in panels:
    def p(q):
        x,y=xy(*q);return x+X,y+Y
    if 'route' in t:a.line(k+' route',[p(q) for q in t['route']],GREY,.62,[1,.75])
    if i==10:
        for j in t['visible']:
            z=t['kinds'][j]
            if not z.startswith('moving'):continue
            u,v,_=t['obstacles'][j]
            x,y=p((u,v))
            if z=='moving_disc':
                a.line('Disc travel',[p((u,-8.25)),p((u,8.25))],OB,.5,arrow='<>',head=.84)
            else:
                # The two complete column rows move together. One arrow per row.
                ghost=v+(1.82 if z=='moving_row1' else -1.82)
                if abs(ghost)<8.8:
                    gx,gy=p((u,ghost))
                    a.oval('Ghost '+str(j),gx,gy,s*.8,s*.8,'#A0B1BE',.51)
        for x,y in [(6,4.40),(14,5.1)]:
            a.line('Row travel '+str(x),[p((x+2.18,y-2.265)),p((x+2.18,y+2.265))],OB,.59,arrow='<>',head=.74)
a.layer('03   MPPI paths | calm water | environment 0')
for i,k,t,xy,s,h,ang,bar,bl,X,Y in panels:
    pts=[(X+x,Y+y) for x,y in [xy(*q) for q in t['track']]]
    a.line(k+' MPPI',pts,NAVY,1.05)
a.layer('03b   Direction of travel')
# Arc-length positions chosen to leave clear water on both sides of each marker.
stations=[(.67,),(.39,.895),(.59,),(.63,),(.668,.950),(.655,),(.884,),(.187,.75),(.203,.958),(.722,),(.535,.864),(.303,.816)]
for i,k,t,xy,s,h,ang,bar,bl,X,Y in panels:
    path=LineString([(X+x,Y+y) for x,y in (xy(*q) for q in t['track'])])
    for j,f in enumerate(stations[i]):
        ref=path.length*f
        length,width=(1.58,1.34) if i in (4,6,8) else (1.72,1.52)
        lo=path.interpolate(ref-length/2)
        hi=path.interpolate(ref+length/2)
        theta=math.degrees(math.atan2(hi.y-lo.y,hi.x-lo.x))
        a.direction(k+' travel '+str(j),(lo.x+hi.x)/2,(lo.y+hi.y)/2,theta,length,width,NAVY)
a.layer('04   Goal regions and gates')
for i,k,t,xy,s,h,ang,bar,bl,X,Y in panels:
    pts=t['gates'] if 'gates' in t else [t['goal']]
    for idx,q in enumerate(pts):
        x,y=xy(*q);radius=t['goal_r']*s
        waypoint=idx<len(pts)-1
        period=math.pi*radius/3
        a.oval(k+' goal '+str(idx),X+x,Y+y,radius,radius,NAVY,.59 if waypoint else .73,
               dash=[period*.47,period*.53] if waypoint else None)
        if not waypoint:
            a.dot(k+' goal centre',X+x,Y+y,max(.26,min(.46,radius*.325)),NAVY)
            if k=='04_docking':
                # The berth target is a precise point inside a wider acceptance circle.
                cross(a,k+' berth target',X+x,Y+y,.77,NAVY,.54)
    for u,v,w in t['line_gates']:
        x,y=xy(u,v)
        a.seg('Harbour gate',X+x,Y+y-w*s/2,X+x,Y+y+w*s/2,NAVY,.89)
    if i==2:
        a.text('Dwell',X+W-1.2,Y+2.6,'Hold 80 s',7.05,'ar','end')
    if i==0:
        a.text('Start reference',X+xy(*t['track'][0])[0],Y+5.05,'Start',7.08,'ar','middle')
        a.text('Goal reference',X+xy(*t['goal'])[0],Y+5.05,'Goal',7.08,'ar','middle')
a.layer('05   Enlarged starting vessels')
for i,k,t,xy,s,h,ang,bar,bl,X,Y in panels:
    x,y=xy(*t['track'][0])
    boat(a,k+' start',X+x,Y+y,bl,t['heading']+ang)

a.layer('06   Scale bars')
for i,k,t,xy,s,h,ang,bar,bl,X,Y in panels:
    length=s*bar
    if i in (1,4,8):x=X+1.25
    else:x=X+W-max(length,5.7)-1.15
    if i==5:x=X+1.25;bar=5;length=s*bar
    y=Y+h-1.05
    if i==8:y=Y+4.18
    a.seg(k+' scale',x,y,x+length,y,INK,.76)
    for u in (x,x+length):a.seg(k+' scale tick',u,y-.43,u,y+.12,INK,.55)
    a.text(k+' length',x+length/2,y-1.88,str(bar)+' m',7.04,'ar','middle')
a.layer('07   Titles and task groups')
for i,k,t,xy,s,h,ang,bar,bl,X,Y in panels:
    a.text(k+' name',X+.08,Y-2.33,t['name'],7.35,'bold')
    if i==11:
        a.box('Composite frame',X,Y,W,h,None,INK,1.06)
        a.text('Composite',X+W-1.0,Y+2.45,'Composite',7.05,'bold','end')
a.text('panel a',.22,2.2,'a',8.75,'bold')
for nm,y1,y2 in [('Single-capability',T0[0]-.75,T0[0]+HEIGHTS[0]+.65),('Dual-capability',T0[1]-3.5,T0[2]+HEIGHTS[2])]:
    a.text(nm,1.78,(y1+y2)/2,nm,7.05,'ar','middle',INK,-90)
    a.seg(nm+' rule',4.13,y1+.6,4.13,y2-.48,'#9AADB9',.85)
a.layer('08   Shared map key')
y=81.65
legend=[('Start (vessel not to scale)',4.0),('MPPI path',5.2),('Goal',2.6),('Waypoint',2.6),('Gate',1.1),('Obstacle',2.5),('Motion',3.95),('Route',4.4)]
widths=[measure(st,7.05)+len0+.78 for st,len0 in legend]
gap=(PW-1.75-sum(widths))/(len(widths)-1)
assert gap>=1.65, 'Check the space between legend items at 131 mm'
x=1.0
for j,((st,w),width) in enumerate(zip(legend,widths)):
    mid=x+w/2
    if j==0:boat(a,'Start marker',mid,y,3.6,0)
    if j==1:
        a.seg('Path',x,y,x+w,y,NAVY,1.05)
        a.direction('Travel direction',mid+.25,y,0,fill=NAVY)
    if j==2:
        a.oval('Goal',mid,y,1.15,1.15,NAVY,.73)
        a.dot('Goal centre',mid,y,.39,NAVY)
    if j==3:a.oval('Waypoint',mid,y,1.13,1.13,NAVY,.59,dash=[.556,.627])
    if j==4:a.seg('Gate',mid,y-1.13,mid,y+1.13,NAVY,1.1)
    if j==5:a.dot('Column',mid,y,1.07,OB)
    if j==6:a.seg('Motion',x,y,x+w,y,OB,.65,arrow='<>',head=.97)
    if j==7:a.seg('Plan',x,y,x+w,y,GREY,.63,[.9,.65])
    a.text(st+' label',x+w+.78,y,st,7.05)
    x+=width+gap

a.layer('09   Time intervals')
a.seg('Divider',.35,85.02,130.65,85.02,'#BCCBD3',.55)
a.text('panel b',.22,88.32,'b',8.75,'bold')
x0=24.75
fx=lambda s:x0+104.4*s/70
direct=67.38/3.0003
standard_sec,limit_sec=1.5*direct,2.*direct
std=fx(standard_sec);lim=fx(limit_sec)
lo=92.55;hi=114.9
a.box('Within standard time',x0,lo,std-x0,hi-lo,'#E9F8FA')
a.box('Late interval',std,lo,lim-std,hi-lo,'#F3EEF7')
for nm,t in [('Standard time',standard_sec),('Time limit',limit_sec)]:
    x=fx(t)
    a.seg(nm,x,lo,x,hi,INK,.60,[.84,.66])
    a.text('Threshold '+nm,x,87.69,nm,7.1,'bold','middle')
    a.text('Value '+nm,x,90.72,f'{t:.1f} s',7.12,'ar','middle')
a.layer('10   Outcome examples')
for i,(nm,col,tt) in enumerate([('On time',CYAN,28.),('Late',PURPLE,39.),('Safely stopped',GREY,limit_sec),('Dangerous',PINK,19.)]):
    y=95.48+i*5.52;xx=fx(tt)
    a.text(nm,x0-2.3,y,nm,7.38,'bold','end')
    a.seg(nm+' duration',x0,y,xx,y,col,1.17)
    if i<2:a.dot(nm+' end',xx,y,1.06,PAPER,col,1.12)
    elif i==2:a.seg('Stop mark',xx,y-1.2,xx,y+1.2,col,1.2)
    else:
        for z in [1,-1]:a.seg('Incident',xx-1.12,y-z*1.12,xx+1.12,y+z*1.12,col,1.15)
a.layer('11   Extended limits')
a.text('Condition',5.4,88.32,'Path with hazards',7.4,'bold')
a.text('Base',28.85,88.32,'·  Calm water',7.1)
a.text('Extended label',lim+2.0,95.10,'Time limit with current',7.18,'bold')
for i,(lvl,q) in enumerate([('D3',2.7*direct),('D4',3.*direct)]):
    y=99.62+i*7.52
    a.text('Current '+lvl,lim+2.0,y,lvl,7.1,'bold')
    a.text('Current limit '+lvl,fx(q),y,f'{q:.1f} s',7.1,'ar','end')
    a.seg(lvl+' extension',lim,y+2.35,fx(q),y+2.35,OB,.7,arrow='>',head=1.38)
a.layer('12   Elapsed time')
a.seg('Axis',x0,hi,fx(70),hi,INK,.61)
for j in range(0,71,10):
    a.seg('Tick',fx(j),hi,fx(j),hi+.88,INK,.55)
    a.text('Tick '+str(j),fx(j),hi+2.98,str(j),7.07,'ar','middle')
a.text('Axis label',fx(35),122.5,'Time since start (s)',7.32,'ar','middle')
a.export()

