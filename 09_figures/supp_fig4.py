"""Five recorded voyages. All maps share the same orientation, bounds and physical scale."""
from visual import *
L=.12
GAP=1.94
W=(131-L*2-2*GAP)/3
PITCH=39.33
H=W*28.8/42.8
TOP=9.45
B=TOP+H+PITCH
def xy(i):
    return L+(i%3)*(W+GAP),2.01+PITCH*(i//3)

def panel(a,i,d,calm):
    m=d['measurements'];p=d['poses'];letter_id=m['panel'];tag=letter_id+'   '+m['condition']
    status=m['outcome'];col=COLS[status];distances=arc(p)
    x,y=xy(i)
    a.layer(tag+' | labels')
    letter(a,letter_id,x,y)
    title=m['condition']+(' D3' if i else '')
    a.text('Condition',x+4.11,y,title,7.56,'bold')
    if i:
        dose=m['dose']+('%' if i==3 else ' '+m['unit'])
        a.text('Dose',x+W-.12,y,dose,7.05,align='end')
    yy=y+4.25
    a.seg('Outcome key',x+4.27,yy,x+7.76,yy,col,1.13)
    finish_mark(a,x+7.76,yy,status,.85)
    a.text('Outcome',x+9.67,yy,status,7.05)
    a.text('Time',x+W-.12,yy,'%.2f s'%m['judged_s'],7.25,'bold','end')
    a.layer(tag+' | scene')
    v=Frame(a,'ice',x,TOP+PITCH*(i//3),W)
    v.background()
    a.layer(tag+' | paths')
    if i:
        a.line('Calm water reference',v.clipped(calm['poses']),GREY,1.18,[1.46,.81])
    a.line('Recorded track',v.clipped(p),col,1.11)
    for portion in (.202,.798):
        arrow_path(a,v,p,distances,distances[-1]*portion,col,1.98,1.82)
    a.layer(tag+' | symbols')
    v.boat('Start | enlarged',p[0],3.13)
    gx,gy=v(*GEO['ice']['goal'])
    goal(a,gx,gy,GEO['ice']['goal_radius']*v.s)
    if i==1:
        # Recorded water velocity in this voyage: 1.0 m/s, square to the start-goal line, towards the top of the panel.
        ax_=v.x+2.6
        a.seg('Current direction',ax_,v.y+8.6,ax_,v.y+3.4,NAVY,1.25)
        a.direction('Current direction head',ax_,v.y+2.7,-90,2.5,2.3,NAVY)
        a.text('Current label',v.x+4.7,v.y+3.6,'Current',7.05,fill=NAVY)
    if i==0:
        a.text('First position',x+1.49,v.y+v.h/2-4.44,'Start',7.05)
        a.text('Target label',gx,v.y+v.h/2-4.44,'Goal',7.05,align='middle')
        v.scale(1.62,4.63,10)

def timing(a,ds):
    a.layer('f   Arrival time')
    x,y=xy(5)
    letter(a,'f',x,y);a.text('Arrival heading',x+4.11,y,'Arrival time (s)',7.56,'bold')
    X=lambda t:x+4.63+(t-16)*(W-15.30)/13
    yy=y+4.25
    std=ds[0]['measurements']['standard_s']
    a.seg('Standard mark',x+1.03,yy-1.26,x+1.03,yy+1.26,INK,.62,[.66,.59])
    a.text('Standard time',x+4.11,yy,'Standard %.2f s'%std,7.05)
    a.text('Difference header',x+W-.36,yy,'Δt (s)',7.1,'bold','end')
    bottom=B-4.16
    top=y+7.68
    a.seg('Standard time rule',X(std),top-.47,X(std),bottom,INK,.67,[.98,.79])
    for i,d in enumerate(ds):
        m=d['measurements'];colour=COLS[m['outcome']]
        y0=top+1.96+i*(bottom-top-4.19)/4
        a.text('Panel '+m['panel'],X(16)-2.44,y0,m['panel'],7.46,'bold','middle')
        t=m['judged_s']
        a.seg('Time row',X(16),y0,X(29),y0,LIGHT,.54)
        a.seg('Elapsed time',X(std),y0,X(t),y0,colour,1.14)
        finish_mark(a,X(t),y0,m['outcome'],.82)
        a.text('Time minus standard',x+W-.36,y0,('%+.2f'%(t-std)).replace('-','−'),7.16,align='end')
    horiz_axis(a,X,[16,20,24,28],bottom,2.87)
    a.seg('End axis',X(28),bottom,X(29),bottom,INK,.55)

def legend(a):
    a.layer('Legend')
    y=B+4.29
    a.photo('Recorded BlueBoat',ROOT/'render/blue_marker.png',.0,y-1.94,4.38,3.89)
    a.text('Start marker',5.31,y,'Start (vessel not to scale)',7.05)
    goal(a,42.72,y,1.17)
    a.text('Goal marker',45.08,y,'Goal',7.05)
    a.seg('Calm line',56.95,y,63.42,y,GREY,1.2,[1.36,.8])
    a.text('Reference path',64.69,y,'Calm-water path',7.05)
    for xx,label in [(89.15,'On time'),(114.18,'Late')]:
        a.seg(label,xx,y,xx+5.42,y,COLS[label],1.15)
        a.direction(label,xx+3.86,y,0,1.9,1.65,COLS[label])
        a.text(label,xx+6.67,y,label,7.05)
def plot():
    ds=voyages(5)
    assert len(ds)==5 and len({d['measurements']['standard_s'] for d in ds})==1
    a=Art(FIGS[1],'One disturbance at a time',B+6.76)
    for i,d in enumerate(ds):panel(a,i,d,ds[0])
    timing(a,ds);legend(a);a.export()
if __name__=='__main__':plot()
