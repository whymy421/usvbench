"""True-scale approach and berth views; time and severity of each recorded voyage."""
from visual import *

def row(a,k,d):
    m=d['measurements'];letter_id=m['panel'];lv=m['dose_level'];status=m['outcome'];col=COLS[status]
    p=d['poses']; distances=arc(p); tag=letter_id+'   '+lv
    y=2.03+k*25.44
    v=Frame(a,'dock',.12,y+2.83,54.0)
    z=Frame(a,'berth',v.x+v.w+1.22,v.y,v.h*4/3)
    a.layer(tag+' | scene')
    v.background(); z.background()
    a.layer(tag+' | labels')
    letter(a,letter_id,.13,y)
    a.text('Delay level',4.26,y,'Sensing delay '+lv,7.45,'bold')
    a.text('Delay dose',28.05,y,'%.2f s'%float(m['dose']),7.15)
    a.seg('Class segment',39.3,y,43.1,y,col,1.17)
    finish_mark(a,43.1,y,status,.88)
    a.text('Voyage outcome',45.1,y,status,7.25,'bold')
    event=('Docked','Docked','Limit','Impact')[k]
    a.text('Event time',z.x+z.w-.05,y,event+' %.2f s'%m['judged_s'],7.18,align='end')
    if not k:
        v.scale(2.1,4.08,5)
        a.text('Start',v.x+1.42,v.y+10.65,'Start',7)
    # The four corner ticks delimit the exact extent of the neighbouring detail.
    for X,sx in [(z.x0,1),(z.x1,-1)]:
        for Y,sy in [(z.y1,1),(z.y0,-1)]:
            u,w=v(X,Y)
            a.line('Detail extent',[(u+sx*1.20,w),(u,w),(u,w+sy*.86)],AX,.55)
    a.layer(tag+' | trajectories and dock')
    for frame in (v,z):
        r=frame.s*GEO['dock']['goal_radius']; cx,cy=frame(0,0)
        a.oval('Dock zone contrast',cx,cy,r,r,PAPER,1.22,dash=[1.13,.81])
        a.oval('Dock zone',cx,cy,r,r,NAVY,.62,dash=[1.13,.81])
        arr=frame.clipped(p)
        a.line('Track | '+frame.key,arr,col,1.12)
        if frame is v:
            for offset in (4.5,10.5):
                arrow_path(a,frame,p,distances,offset,col,1.73,1.5)
        rr=.67 if frame is v else .83
        cross(a,'Berth target rim',cx,cy,rr,PAPER,1.43)
        cross(a,'Berth target',cx,cy,rr,NAVY,.84)
    a.layer(tag+' | recorded hull poses')
    for s in range(0,math.ceil(distances[-1]-1.6),3):
        i=bisect_left(distances,s)
        if math.dist(p[i][1:3],p[-1][1:3])>1.55:v.boat('Pose at %d m'%s,p[i])
    v.boat('Final pose | approach',p[-1])
    z.boat('Final pose | detail',p[-1])
    if d['contact']:
        cx,cy=d['contact']['point']
        for view,rad in [(v,.72),(z,.99)]:
            mark_x(a,'Recorded point of contact',*view(cx,cy),r=rad,halo=True)
    return v,z

def times(a,ds):
    a.layer('e   Timing')
    left=84.83
    X=lambda x:91.65+x*(37.24/20)
    std=ds[0]['measurements']['standard_s']
    letter(a,'e',left,2.03)
    a.text('Timing heading',89.2,2.03,'Time since start (s)',7.6,'bold')
    a.text('Standard time label',X(std)-1.18,7.3,'Standard time %.2f s'%std,7,align='end')
    a.seg('Standard time',X(std),6.75,X(std),35.22,INK,.65,[.91,.79])
    for idx,d in enumerate(ds):
        m=d['measurements'];col=COLS[m['outcome']];y=12.42+idx*6.49
        a.text('Delay level',X(0)-1.63,y,m['dose_level'],7.18,'bold','end')
        x= X(m['judged_s']);xi=X(m['limit_s'])
        a.seg('Row extent',X(0),y,xi,y,GRID,.56)
        a.seg('Elapsed',X(0),y,x,y,col,1.15)
        a.seg('Time limit',xi,y-1.73,xi,y+1.73,INK,.68)
        if m['outcome']=='Safely stopped':
            a.seg('Stopped at limit',x,y-1.03,x,y+1.03,GREY,1.2)
        else:finish_mark(a,x,y,m['outcome'],.86)
    horiz_axis(a,X,[0,5,10,15,20],35.22)
    a.seg('Limit symbol',86.63,43.09,86.63,45.99,INK,.75)
    a.text('Limit key',88.68,44.56,'Time limit',7.12)
    for y,level,r in [(44.56,'D1–D3',ds[0]),(48.22,'D4',ds[3])]:
        a.text('Limit row',109.11,y,level,7.05)
        a.text('Limit value',129.39,y,'%.2f s'%r['measurements']['limit_s'],7.05,align='end')

def severity(a,d):
    a.layer('f   Collision severity')
    X=lambda x:92.43+x*17.62
    Y=lambda y:92.14-y*25.34
    letter(a,'f',84.83,52.91)
    a.text('Severity heading',89.2,52.91,'Collision severity',7.6,'bold')
    for i,(code,desc) in enumerate([('main','Main rule'),('comparison','Stricter rule')]):
        x=85.55+i*21.75;y=58.49
        a.seg(code+' legend',x,y,x+5.6,y,INK if i==0 else AX,1.05,[1.18,.81] if i else None)
        a.text(code+' legend',x+6.91,y,desc,7.0)
    a.seg('Vertical axis',X(0),Y(0),X(0),Y(1.12),INK,.55)
    for t,lab in [(0,'0'),(.4,'0.4'),(1,'1')]:
        a.seg('Tick',X(0)-.76,Y(t),X(0),Y(t),INK,.55)
        a.text('Tick '+lab,X(0)-1.48,Y(t),lab,7.0,'ar','end')
        if t:a.seg('Reference',X(0),Y(t),X(2.1),Y(t),GRID,.51)
    horiz_axis(a,X,[0,.5,1,1.5,2],Y(0))
    a.seg('x extent',X(2),Y(0),X(2.12),Y(0),INK,.55)
    a.text('Speed axis',X(1),99.12,'Impact speed / top speed',7.18,align='middle')
    for cap,code,colour,dash in [(.75,'Stricter rule',AX,[1.24,.83]),(2,'Main rule',INK,None)]:
        points=[(X(u),Y(min(1,.4+.6*u/cap))) for u in (0,cap,2.11)]
        a.line(code,points,colour,1.01,dash)
    hit=d['contact'];x=X(hit['ratio']);y=Y(hit['severity'])
    a.line('Measured event pointer',[(x+.66,y+.60),(x+3.86,y+5.59),(x+5.16,y+5.59)],AX,.56)
    mark_x(a,'D4 measured severity',x,y,r=1.04,lw=1.18,halo=True)
    a.text('Event',x+6.16,y+5.59,'D4   %.2fU,  %.2f'%(hit['ratio'],hit['severity']),7.08,'bold')
    a.text('Closing speed',x+6.16,y+9.53,'Impact %.2f m/s'%hit['speed'],7.03)
    a.text('Shorter cap',X(.75),Y(1)-2.28,'0.75U',7.0,align='middle')
    a.text('Main cap',X(2),Y(1)-2.28,'2U',7.0,align='middle')

def plot():
    ds=voyages(4)
    assert len(ds)==4
    a=Art(FIGS[0],'How a voyage is judged',101.0)
    for k,d in enumerate(ds): row(a,k,d)
    times(a,ds);severity(a,ds[-1]);a.export()

if __name__=='__main__':plot()
