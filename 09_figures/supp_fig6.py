"""Vector icon sheet with four severity columns. Values 1 to 11 are read from the brief."""
from art import *
import re
import math
src=next((ROOT/'input').glob('C_*.md')).read_text(encoding='utf-8-sig')
groups=['Environment','Actuation','Sensing','Obstacle hazards']
table=[]
for l in src.splitlines():
    if not l.startswith('| '):continue
    cells=[v.strip() for v in l.split('|')[1:-1]]
    if cells[0] in groups:table.append(cells)
assert len(table)==13
units=['m/s','m','m/s','% remaining','% remaining','s','× baseline','m','m','s','s','× avoidance time','× avoidance time']
rows=[]
for j,(group,name,zh,val,icon) in enumerate(table):
    if j<11:
        nums=re.findall(r'\d+(?:\.\d+)?',val)
    else:
        assert '4、3、2、1.25' in src and '来船只考 D3 和 D4' in src
        nums=['4','3','2','1.25']
        if j==11:nums[:2]=['—','—']
    assert len(nums)==4
    rows.append([group,name,units[j],*nums])
import csv
with (ROOT/'source/disturbance_values.csv').open('w',encoding='utf-8-sig',newline='') as f:
    wr=csv.writer(f);wr.writerow(['group','condition','unit','D1','D2','D3','D4']);wr.writerows(rows)
a=Art('disturbance_levels','Disturbances and obstacle hazards',112.65)
NAV=NAVY
M='#627B8D'
L='#ABBBC5'
def icon(idx,x,y):
    name=rows[idx][1]
    def line(pts,c=NAV,w=.7,d=None,ar='',head=.85):
        a.line(name,[(x+u,y+v) for u,v in pts],c,w,d,ar,head)
    def dot(u,v,r,c=NAV,b=None,w=.52):a.dot(name,x+u,y+v,r,c,b,w)
    def boat(cx,cy,sc=1,angle=0,c=NAV,ghost=False):
        cs=math.cos(math.radians(angle));sn=math.sin(math.radians(angle))
        def tr(u,v):return (cx+sc*(cs*u-sn*v),cy+sc*(sn*u+cs*v))
        for side in [-1,1]:
            z=side*.99
            # Rounded stern, two dark hulls and filled, tapered bows.
            pen=min(1.2,1.48*sc)
            line([tr(-1.58,z),tr(.88,z)],c,pen,[.42,.45] if ghost else None)
            px,py=tr(1.27,z)
            a.direction(name+' bow',x+px,y+py,angle,1.02*sc,pen/U,c)
        for u in [-.92,.71]:
            line([tr(u,-.94),tr(u,.94)],c,max(.52,.68*sc))
    if idx==0:
        for u,v,r in [(1.5,.11,.85),(-1.42,-1.42,.60),(-.65,1.35,.60)]:
            sign=1 if v<=0 else -1
            curve=[(u+r*math.cos(math.radians(t)),v-r*sign+r*sign*math.sin(math.radians(t))) for t in range(90,-160,-10)]
            line([(-5.25 if abs(v)<1 else -4.28,v)]+curve,NAV,.70)
        boat(4.22,.53,.8,90)
    elif idx==1:
        for y0 in [-.74,1.26]:
            line([(v/10,y0+.89*math.sin(v*math.pi/24)) for v in range(-51,52,2)],NAV,.74)
    elif idx==2:
        for r in [-1,0,1]:
            line([(-5,r*1.74),(.02-r*.44,r*1.74)],NAV,.61,ar='>',head=1.01)
        boat(3.1,0,.94,-59)
    elif idx in (3,4):
        boat(-2.76,0,1.22)
        for k in [-1,1]:
            delta=2.8 if idx==3 or k<0 else 5.22
            line([(-.07,1.21*k),(delta,1.21*k)],NAV,.84,ar='>',head=1.03)
            if delta<5:line([(delta+.74,1.21*k),(5.2,1.21*k)],L,.56,[.39,.45])

    elif idx==5:
        line([(-5,1.7),(-2.7,1.7),(-2.7,-1.85),(4.95,-1.85)],M,.63,[.77,.56])
        line([(-5,1.8)]+[(-2.7+j*.23,-1.85+3.65*math.exp(-j*.088)) for j in range(34)],NAV,.85)
    elif idx==6:
        boat(2.5,0,1.11)
        for j in range(-1,2):
            line([(-.15,1.46*j),(-4.76+.96*abs(j),1.46*j)],NAV,.72,ar='>',head=.85)
    elif idx==7:
        for u,v in [(-3.91,.79),(-3.25,-1.44),(-2.08,2.22),(-.75,-2.35),(1.23,2.3),(2.72,-1.86),(3.34,1.17),(4.33,-.15),(-2.77,-.2),(.68,-1.64),(4.29,1.91)]:
            dot(u,v,.283,M)
        boat(0,0,.92)
    elif idx==8:
        boat(-2.62,.93,.92)
        boat(2.62,-1.06,.92,0,M,True)
        line([(-.9,.34),(.81,-.35)],NAV,.52,ar='>',head=.76)
    elif idx==9:
        boat(-3.22,0,.85,0,M,True)
        boat(3.22,0,.85)
        a.oval('Clock',x,y,1.23,1.23,NAV,.56)
        line([(0,-.77),(0,0),(.52,.4)],NAV,.56)
    elif idx==10:
        line([(-5,1.1),(-4.04,1.1),(-4.04,-1.45),(-2.5,-1.45),(-2.5,1.1),(-1.4,1.1)],NAV,.71)
        line([(1.4,1.1),(2.42,1.1),(2.42,-1.45),(4.1,-1.45),(4.1,1.1),(5,1.1)],NAV,.71)
        for d in [-1,1]:line([(d*.43-.42,1.67),(d*.43+.42,-1.69)],M,.61)
    elif idx==11:
        boat(-3.95,.24,.73);boat(3.95,-.24,.73,180,OB)
        line([(-2.22,.24),(-.4,.24)],NAV,.62,ar='>',head=.84)
        line([(2.22,-.24),(.4,-.24)],OB,.62,ar='>',head=.84)
    else:
        boat(-3.65,.17,.87);line([(-1.67,.17),(.25,.17)],NAV,.62,ar='>',head=.74)
        dot(2.91,.17,1.13,OB)
        for q in range(0,360,45):
            if q==180:continue
            u=math.cos(math.radians(q));v=math.sin(math.radians(q))
            line([(2.91+1.60*u,.17+1.60*v),(2.91+2.39*u,.17+2.39*v)],OB,.63)

a.layer('01   Group boundaries')
xv=[80.55+14.2*j for j in range(4)]
sep=[0,3,7,11,13]
step=7.05
ybase=17.65
def yy(i):return ybase+i*step
for g,grp in enumerate(groups):
    top=yy(sep[g]-.5);bot=yy(sep[g+1]-.5)
    a.seg('Rule '+grp,.6,top,130.4,top,'#9AABB5',.65)
    y=(top+bot)/2
    if g<3:a.text(grp,.9,y,grp,7.26,'bold')
    else:
        a.text(grp+' 1',.9,y-1.60,'Obstacle',7.26,'bold')
        a.text(grp+' 2',.9,y+1.60,'hazards',7.26,'bold')
    a.seg('Group '+grp,17.9,top+1.25,17.9,bot-1.25,'#C4D0D7',.5)
a.seg('Base',.6,yy(12.5),130.4,yy(12.5),'#9AABB5',.65)
for j in range(1,13):
    if j in sep:continue
    a.seg('Subrule',19.4,yy(j-.5),130.4,yy(j-.5),'#DFE7EC',.5)
a.layer('02   Conditions and units')
a.text('Group',.9,10.67,'Group',7.55,'bold')
a.text('Condition',19.55,10.67,'Condition',7.55,'bold')
a.text('Unit',64.52,10.67,'Unit',7.55,'bold','middle')
for i,r in enumerate(rows):
    _,name,unit,*values=r
    a.text(name,32.05,yy(i),name,7.22)
    if i>=11:
        a.text(name+' unit 1',64.52,yy(i)-1.33,'× avoidance',7.04,'ar','middle')
        a.text(name+' unit 2',64.52,yy(i)+1.38,'time',7.04,'ar','middle')
    elif unit=='% remaining':
        a.text(name+' unit 1',64.52,yy(i)-1.33,'% thrust',7.04,'ar','middle')
        a.text(name+' unit 2',64.52,yy(i)+1.38,'remaining',7.04,'ar','middle')
    else:a.text(name+' unit',64.52,yy(i),unit,7.1,'ar','middle')
a.layer('03   Ordered levels')
a.text('Single condition',.9,2.76,'One condition per run',7.72,'bold')
a.text('Severity order',73.8,2.76,'Increasing severity',7.17,'bold')
a.seg('D1 to D4',98.05,2.76,129.05,2.76,NAVY,.76)
a.direction('Severity direction',128.98,2.76,0,1.98,1.69,NAVY)
for j,(x,shade) in enumerate(zip(xv,['#D5DEE4','#A3B4C0','#5F7685','#22333F'])):
    a.box('Severity '+str(j+1),x-6.75,5.99,13.50,1.47,shade)
    a.text('Level '+str(j+1),x,10.67,'D'+str(j+1),7.65,'bold','middle')
    for i,r in enumerate(rows):
        a.text(r[1]+' D'+str(j+1),x,yy(i),str(r[j+3]),7.37,'ar','middle')
for gi,group in enumerate(groups):
    a.layer('0'+str(4+gi)+'   '+group+' | pictograms')
    for j in range(sep[gi],sep[gi+1]):
        icon(j,25.35,yy(j))
a.layer('08   Key')
a.text('Hazard unit',.95,109.25,'Hazard values show time to collision divided by the time needed to avoid it.',7.08)
a.text('Icon scale',97.9,109.25,'Icons not to scale',7.08,'ar','middle')
a.text('Missing level',130,109.25,'—  Not tested',7.12,'ar','end')
a.export()

