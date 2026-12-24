"""Two vessel plans, drawn with one shared scale in mm per metre."""
from art import *
import numpy as np,shapely as shp
pack=np.load(ROOT/'source/models/meshes.npz')
def plan_outline(prefix):
    parts=[]
    for nm in pack:
        if not nm.endswith('_v') or not nm.startswith(prefix):continue
        tri=pack[nm][pack[nm[:-1]+'f']][:,:,:2]
        faces=shp.polygons(tri)
        parts.append(shp.unary_union(faces[shp.area(faces)>1.e-8],grid_size=.00035))
    merged=shp.unary_union(parts,grid_size=.0005).buffer(.00065).buffer(-.00065).simplify(.003)
    for p in shp.get_parts(merged):
        if p.area<.0001:continue
        yield p.exterior
        for contour in p.interiors:
            if shp.Polygon(contour).area>.003:yield contour
a=Art('vessel_comparison','BlueBoat and WAM-V at the same scale',53.3)
S=13.55
Y=28.8
specs=[('Small vessel (BlueBoat)',17.85,1.20,.93,'17.26 kg','3.0 m/s',1.39,800/900,.006,.047,[-.514, .408,-.314]),
       ('Large vessel (WAM-V)',83.6,5.37,2.49,'283.4 kg','2.26 m/s',5.62,1160/2200,.1331,0,[-2.387,1.027,-1.027])]
rule='#89959D'
def dim_x(x1,x2,y,y0,label):
    for x in (x1,x2):a.seg('Length extension',x,y0+.65,x,y+.93,rule,.50)
    c=(x1+x2)*.5;tw=measure(label,7.2)/2+.89
    for sgn,x in [(-1,x1),(1,x2)]:
        a.seg('Length',c+sgn*tw,y,x,y,INK,.57,arrow='>',head=1.12)
    a.text('Length '+label,c,y,label,7.2,'ar','middle')
def dim_y(y1,y2,x,x0,label):
    for y in (y1,y2):a.seg('Beam extension',x0+.58,y,x+1.02,y,rule,.50)
    a.seg('Beam',x,y1,x,y2,INK,.57,arrow='<>',head=1.12)
    a.text('Beam '+label,x+2.55,(y1+y2)/2,label,7.2,'ar','middle',INK,-90)
def thruster(x,y,r=.84):
    a.dot('Drive backing',x,y,r+.24,PAPER)
    a.dot('Drive centre',x,y,r,INK)
    a.dot('Drive hub',x,y,r*.42,PAPER)
a.layer('01   Vessel models | shared orthographic scale')
for i,(name,cx,L,B,m,v,span,asp,offx,offy,drive) in enumerate(specs):
    w=S*span;h=w*asp
    a.photo(name,ROOT/'render'/('blue_plan.png' if i==0 else 'wamv_plan.png'),cx-w/2,Y-h/2,w,h)
a.layer('01b   Vector contours from the original meshes')
for i,(name,cx,L,B,m,v,span,asp,offx,offy,drive) in enumerate(specs):
    for edge in plan_outline(('blue_','deck_') if i==0 else ('wamv_',)):
        a.line('Hull edge',[(cx+(x-offx)*S,Y-(y-offy)*S) for x,y in edge.coords],INK,.50)
a.layer('02   Vessel names and specifications')
for i,(name,cx,L,B,m,v,span,asp,offx,offy,drive) in enumerate(specs):
    mid=cx+1.67
    a.text('Vessel name',mid,2.45,name,7.65,'bold','middle')
    a.text('Mass and speed',mid,6.89,m+'   ·   Max. '+v,7.22,'ar','middle')
    a.seg('Guide',.8 if i==0 else 41,10.08,38.4 if i==0 else 130.2,10.08,'#B9C6CE',.61)
a.layer('03   Overall dimensions in metres')
for i,(name,cx,L,B,m,v,span,asp,offx,offy,drive) in enumerate(specs):
    left=cx-L*S/2;right=cx+L*S/2;yt=Y-B*S/2;yb=Y+B*S/2
    dim_x(left,right,yb+4.01,yb,f'{L:.2f} m')
    dim_y(yt,yb,right+3.35,right,f'{B:.2f} m')
a.layer('04   Thruster centres')
for name,cx,L,B,m,v,span,asp,offx,offy,drive in specs:
    for yy in drive[1:]:
        thruster(cx+(drive[0]-offx)*S,Y-(yy-offy)*S)
thruster(8.35,13.88)
a.text('Key',12.65,13.88,'Stern thruster',7.15)
a.layer('04b   Orientation of both vessels')
a.seg('Bows face right',5.60,18.02,11.1,18.02,NAVY,.83)
a.direction('Bow direction',10.55,18.02,0,1.85,1.7,NAVY)
a.text('Bow key',12.65,18.02,'Bow direction',7.15)
a.layer('05   One metre')
a.seg('Scale',9.35,48.9,9.35+S,48.9,INK,1.16)
for dx in (0,S/2,S):a.seg('Scale tick',9.35+dx,48.9-(.62 if dx==S/2 else 1.02),9.35+dx,49.1,INK,.71)
a.text('Scale length',24.55,48.72,'1 m',7.12)
a.export()

