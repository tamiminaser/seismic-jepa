"""Generate a geological atlas directly from the 3D grid of every distinct map."""
from pathlib import Path
import csv
from reportlab.pdfgen.canvas import Canvas
from reportlab.lib.colors import HexColor
from reportlab.lib.utils import ImageReader
from PIL import Image
import numpy as np
from geology import roster as r

OUT=r.ROOT/'paper'
INK='#122e44'
TEAL='#007665'
DIM='#405b6c'
C=['#bad2bd','#569db5','#36d2b6','#e5b661','#30557b','#f58549','#c6b4e1','#7585a8','#223950','#f4f4fa']
RGB=np.array([list(bytes.fromhex(c[1:])) for c in C])
A={x['case']:x for x in csv.DictReader((r.ROOT/'geology/manifest.csv').open())}
IDS=[k for k in r.ALL if A[k]['map_id']==k]

def image(a,shade=1):
    return ImageReader(Image.fromarray(np.rint(RGB[a]*shade).clip(0,255).astype('uint8')))

def face(p,x,y,dx,dy,ex,ey,data,shade=1):
    p.saveState()
    p.transform(dx,dy,ex,ey,x,y)
    p.drawImage(image(data,shade),0,0,1,1)
    p.restoreState()
    p.setStrokeColor(HexColor('#6d8492'));p.setLineWidth(.38)
    path=p.beginPath();path.moveTo(x,y);path.lineTo(x+dx,y+dy)
    path.lineTo(x+dx+ex,y+dy+ey);path.lineTo(x+ex,y+ey);path.close()
    p.drawPath(path,stroke=1,fill=0)

def block(p,x,y,w,k,mark=True):
    q=r.shot(k)
    i,j,z=np.array(q.xyz_m)//32
    a=q.ids
    h=w*80/96
    ux=(96-j)*w/96*.52
    uy=.53*ux
    face(p,x,y,w,0,0,h,a[:,j,:])
    face(p,x+w,y,ux,uy,0,h,a[:,j:,-1],.78)
    face(p,x,y+h,w,0,ux,uy,a[0,j:][::-1],.99)
    if mark:
        p.setStrokeColor(HexColor('#ffffff'));p.setLineWidth(1.35)
        p.setFillColor(HexColor('#b92435'))
        p.circle(x+w*(i+.5)/96,y+h-h*(z+.5)/80,3.8,stroke=1,fill=1)
    return q

def text(p,x,y,s,n=11,b=False,c=INK):
    p.setFillColor(HexColor(c))
    p.setFont('Helvetica-Bold' if b else 'Helvetica',n)
    p.drawString(x,y,s)

def atlas():
    groups=[['T'+str(j+i) for j in range(6)] for i in [1,7]]+[
        ['Z1','Z2','Z3','Z4','Z5','Z6'],['V1','V2','V3','N1','N2','N3'],
        ['B1','B2','B3','Y1','Y2','Y3'],['X01','X02','X03','X04','X05','X06'],
        ['X07','X08','X09','X10','X11','X12'],['W1','W2','W3','W4','W5','W6'],
        ['F1','F2','F3','F4','F5','F6'],['F7','F8','G1','G2','G3','G4'],
        ['G5','G6','G7','G8'],['X01-lens','X05-lens','X09-lens','P1','P2']]
    titles=['Basin training grids','Basin training grids','Training across contacts',
            'Validation and test basins','Repeated sources and channels','Rifts and salt canopies',
            'Salt canopies and thrust wedges','Karst, calderas and clinoforms','Folded and eroded strata',
            'Pipes, fans and boudins','Slumps and tablemounts','Buried perturbations']
    assert sorted(sum(groups,[]))==sorted(IDS) and len(IDS)==69
    p=Canvas(str(OUT/'Geology-Atlas.pdf'),pagesize=(880,1050),invariant=1)
    p.setTitle('The 69 layered 3D geological grids | Seismic JEPA')
    p.setAuthor('Seismic JEPA research project')
    for page,(group,title) in enumerate(zip(groups,titles)):
        text(p,35,1012,'SEISMIC JEPA     /     GEOLOGICAL ATLAS                                         69 GRIDS     /     84 SHOT DESIGNS     /     168 RECORDS',12,True,TEAL)
        text(p,35,969,title,28,True)
        text(p,35,940,'Each block is cut through the source (red dot). Front shows x and depth. Right shows a plan slice at source depth, y increasing down.',12,False,DIM)
        text(p,35,920,'Grid spacing is 32 m. Front spans 3.072 × 2.560 km. The same layers are used in VTI and isotropic runs. The suffix i selects isotropy.',12,False,DIM)
        for idx,k in enumerate(group):
            x=35+(idx%2)*415;y=665-(idx//2)*260
            a=A[k]
            label=k+'    '+a['family']
            text(p,x,y+211,label,15,True)
            text(p,x+307,y+212,a['split'].upper(),10.5,True,TEAL)
            q=block(p,x,y+23,171,k)
            ix,iy,iz=np.array(q.xyz_m)//32
            side=118
            face(p,x+258,y+23,side,0,0,side,q.ids[iz])
            p.setFillColor(HexColor('#b92435'));p.setStrokeColor(HexColor('#ffffff'));p.setLineWidth(1.1)
            p.circle(x+258+side*(ix+.5)/96,y+23+side*(95.5-iy)/96,3.3,stroke=1,fill=1)
            text(p,x+258,y+151,f'z = {q.xyz_m[2]:,} m',10,True,DIM)
            also=[s for s in r.ALL if s!=k and A[s]['map_id']==k]
            text(p,x,y+4,f'y = {q.xyz_m[1]:,} m    /    {q.hz:g} Hz    /    '+a['source']+('     /    Also '+', '.join(also) if also else ''),10,False,DIM)
        if page==10:
            text(p,35,316,'How to read a pair',16,True)
            for j,line in enumerate(['Each 3D grid contains 737,280 material labels. The VTI case assigns six material properties to each label.',
                'Its paired case preserves density and vertical P and S speeds and sets epsilon, delta and gamma to zero.',
                'A layer boundary can therefore reflect energy in either case. Source details and material values vary by case.',
                'The labels shown here describe modeled structures. These are synthetic scenarios with no site calibration.',
                'See geology/manifest.csv for the full inventory. Use the explorer to inspect different cuts and physical properties.']):
                text(p,35,284-22*j,line,12,False,DIM)
        if page==11:
            for j,line in enumerate(['P1 and P2 share a source.', 'The limestone top moves', 'from 1,456 m to 2,096 m.', 'Compare their signed traces', 'in the Reflections view.']):
                text(p,500,307-24*j,line,14,j==0,TEAL if not j else INK)
        p.setStrokeColor(HexColor('#adbec6'));p.line(35,121,841,121)
        for j,rock in enumerate(r.earth.ROCK):
            x=35+163*(j%5);y=91-23*(j//5)
            p.setFillColor(HexColor(C[j]));p.rect(x,y-2,12,12,stroke=1,fill=1)
            text(p,x+17,y,rock[0],11)
        text(p,35,31,'SYNTHETIC LITHOLOGY    /    96 × 96 × 80    /    +z DOWN',10,True,DIM)
        text(p,802,31,f'{page+1:02d} / 12',11,True)
        p.showPage()
    p.save()
if __name__=='__main__':atlas()
