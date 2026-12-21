"""Generate the paper's line plots, categorical sections and gathers from solver samples."""
from pathlib import Path
import numpy as np,json
from reportlab.pdfgen import canvas
from reportlab.lib.colors import HexColor
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from io import BytesIO
from PIL import Image
from reportlab.lib.utils import ImageReader
root=Path(__file__).resolve().parent
out=root.parent/'figures'
out.mkdir(exist_ok=True)
read=lambda f:json.loads((root/f).read_text())
aud=read('audit.json')
print('audit',len(aud))
assert len(aud)==28
a={(r['id'],r['mode']):r for r in aud}
dark='#122e44';teal='#007768';blue='#215a9d';gold='#b55528';gray='#496074';light='#e0e8eb';aqua='#eff7f5'
font=Path('/System/Library/Fonts/Supplemental')
if (font/'Arial.ttf').exists():
    for n,f in [('h','Arial.ttf'),('b','Arial Bold.ttf')]:pdfmetrics.registerFont(TTFont(n,str(font/f)))
else:
    for n,f in [('h','Helvetica'),('b','Helvetica-Bold')]:
        pdfmetrics.registerFont(pdfmetrics.Font(n,f,'WinAnsiEncoding'))
W=464
def page(name,h):
 global g,H
 H=h;g=canvas.Canvas(str(out/(name+'.pdf')),pagesize=(W,H),invariant=True);g.setTitle(name);g.setAuthor('Wavefield study')
def text(x,y,t,size=9,color=dark,b=False,align='l'):
 g.setFillColor(HexColor(color));g.setFont('b' if b else 'h',size)
 {'l':g.drawString,'r':g.drawRightString,'c':g.drawCentredString}[align](x,H-y,str(t))
def line(pts,c=light,w=.65,dash=None):
 g.setStrokeColor(HexColor(c));g.setLineWidth(w);g.setDash(dash or []);g.setLineJoin(1)
 p=g.beginPath()
 for i,(x,y) in enumerate(pts):(p.lineTo if i else p.moveTo)(x,H-y)
 g.drawPath(p)
def rect(x,y,w,h,c):
 g.setFillColor(HexColor(c));g.rect(x,H-y-h,w,h,fill=1,stroke=0)
def legend(x,y,t,c,d=None):
 line([(x,y-3),(x+14,y-3)],c,1.6,d);text(x+18,y,t,8.6,gray)
def finish():g.showPage();g.save()
page('receiver',148)
l=a['legacy0','L'];f=a['legacy0','F']
u=np.array(l['lines']).reshape(-1,47,3)[:,27,:]
r=np.array(f['lines']).reshape(-1,47,3)[:,27,:]
peak=max(abs(u[:,0]));t=np.arange(136,321,8)
text(2,10,'A    Vertical displacement',10,dark,True)
text(244,10,'B    Prediction minus reference',10,dark,True)
legend(6,26,'Reference',dark);legend(103,26,'Learned + detail',teal,[3,2])
legend(248,26,'Fixed + detail',gold);legend(350,26,'Learned + detail',teal)
for j,(data,rng) in enumerate([([(u[:,0],dark,2.1,[]),(u[:,0]+u[:,2],teal,1.3,[3,2])],1),([(r[:,2],gold,1.25,[]),(u[:,2],teal,1.45,[])],np.ceil(100*max(np.max(abs(r[:,2])),np.max(abs(u[:,2])))/peak)/100)]):
 X=lambda k:28+242*j+180*(k-136)/184
 Y=lambda v:76-38*v/rng
 for k in [-rng,0,rng]:
  line([(X(136),Y(k)),(X(320),Y(k))],light if k else '#b4c4ce')
  text(X(136)-4,Y(k)+3,f'{k:g}',8.3,gray,align='r')
 for k in [136,184,232,280,320]:text(X(k),128,k,8,gray,align='c')
 for vals,c,w,d in data:line([(X(k),Y(v/peak)) for k,v in zip(t,vals)],c,w,d)
 text(X(228),144,'Time (ms)',8.6,gray,align='c')
finish()
page('sections',150)
geo=read('sections.json');cols=[r['color'] for r in geo['rocks']]
for j,title in enumerate(['Salt basin','Faulted basin','Folded trap']):
 x=23+152*j;y=20;side=111
 text(x,10,'ABC'[j]+'    '+title,9.6,dark,True)
 for z,row in enumerate(geo['views'][j]):
  for i,k in enumerate(row):rect(x+i*side/49,y+z*side/49,side/49+.085,side/49+.085,cols[k])
 for v in [0,320,640]:
  text(x+side*v/640,143,str(v),8,gray,align='c')
  if not j:text(x-4,y+side*v/640+2.5,str(v),8,gray,align='r')
finish()
page('rollout',162)
legend(31,10,'Fixed, linear',gold,[3,2]);legend(130,10,'Learned, linear',blue,[4,1.5]);legend(244,10,'Fixed + detail',gold);legend(352,10,'Learned + detail',teal)
for j,(id,title,ymax,step) in enumerate([('legacy0','12 Hz vertical force',6,2),('legacy6','16 Hz explosion',40,10)]):
 f,l=[np.array(a[id,k]['errors']) for k in ['F','L']]
 t=l[:,0]
 ymax=int(step*np.ceil(100*max(f[:,1:3].max(),l[:,1:3].max())/step))
 print(id,'peaks',f[:,1:3].max(axis=0),l[:,1:3].max(axis=0))
 X=lambda k:26+238*j+184*(k-t[0])/(320-t[0])
 Y=lambda v:130-84*v/ymax
 text(2+238*j,31,'AB'[j]+'    '+title,10,dark,True)
 for v in range(0,ymax+1,step):
  line([(X(t[0]),Y(v)),(X(320),Y(v))],light);text(X(t[0])-4,Y(v)+2.7,str(v)+'%',8,gray,align='r')
 for k in [int(t[0]),184 if not j else 160,232 if not j else 216,280 if not j else 272,320]:text(X(k),142,k,8,gray,align='c')
 for vals,c,d in [(f[:,1],gold,[3,2]),(l[:,1],blue,[4,1.5]),(f[:,2],gold,[]),(l[:,2],teal,[])]:
  line([(X(k),Y(v*100)) for k,v in zip(t,vals)],c,1.1 if d else 1.65,d)
 text(X((t[0]+320)*.5),157,'Time (ms)',8.6,gray,align='c')
finish()
page('gathers',287)
def color(v):
 p=np.clip(v,-1,1)[...,None];white=np.array([249,250,248]);c=np.where(p<0,[25,79,145],[173,65,31])
 return np.uint8(white+(c-white)*abs(p))
for k,s in enumerate(['Reference','Fixed + detail residual','Learned + detail residual']):
 text(103+144*k,10,s,9.7,dark,True,'c')
for j,id in enumerate(['legacy0','legacy6']):
 l=a[id,'L'];f=a[id,'F']
 data=np.array(l['lines']).reshape(-1,47,3)
 r=np.array(f['lines']).reshape(-1,47,3)
 peak=np.max(abs(data[:,:,0]))
 t0=l['handoff']+8
 scale=max(np.max(abs(r[:,:,2])),np.max(abs(data[:,:,2])))/peak
 scale=np.ceil(scale*100)/100
 y=37+j*119
 text(1,y-9,'AB'[j]+'    '+('12 Hz vertical force' if not j else '16 Hz explosion'),9.2,dark,True)
 text(456,y-9,'Residual limits   ±'+f'{scale:.2f}'+' of peak reference',8.5,gray,align='r')
 for k,field in enumerate([data[:,:,0]/peak,r[:,:,2]/peak/scale,data[:,:,2]/peak/scale]):
  x=37+k*144;w=131;h=88
  img=Image.fromarray(color(field))
  g.drawImage(ImageReader(img.resize((47*10,field.shape[0]*10),Image.Resampling.NEAREST)),x,H-y-h,w,h)
  if not k:
   for ts in [t0,(320+t0)//2,320]:
    text(x-4,y+((ts-t0)/(320-t0)*(1-1/len(field))+.5/len(field))*h+2.7,str(ts),8.2,gray,align='r')
  if j:
   for i,tick in enumerate([13,320,627]):text(x+w*(.5+23*i)/47,y+h+11,str(tick),8,gray,align='c')
g.saveState();g.translate(7,205);g.rotate(90);g.setFont('h',8);g.drawCentredString(0,0,'Time (ms)');g.restoreState()
text(38,279,'Receiver position along X (m)',8.5,gray)
for i in range(101):rect(305+i,271,1.1,7,'#%02x%02x%02x'%tuple(color(np.array([i/50-1]))[0]))
text(301,278,'Negative',8,gray,align='r');text(410,278,'Positive',8,gray)
finish()

page('boundaries',151)
s=np.array(read('surface.json')[0]['traces'])
ex=read('bounds-vertical.json')
ty=np.array([q[0] for q in ex['48']])
def bottom(p):return np.array([q[5] for q in ex[str(p)]])
for j in range(2):
 x0=27+237*j
 if j==0:
  tx=s[:,0];v1=s[:,2];v2=s[:,1];lo=-1;end=190
  title='A    Free surface   /   P displacement';ticks=[0,40,80,120,160];legs=['Incident only','With reflection']
 else:
  tx=ty;v1=np.linalg.norm(bottom(1)-bottom(48),axis=1);v2=np.linalg.norm(bottom(16)-bottom(48),axis=1)
  lo=0;end=320;title='B    Salt basin   /   Base residual';ticks=[0,80,160,240,320];legs=['Wall control','Sponge']
 X=lambda x:x0+185*x/end
 Y=lambda y:119-79*(y-lo)/(1-lo)
 vmax=max(max(abs(v1)),max(abs(v2)))
 text(x0-23,11,title,10,dark,True)
 legend(x0-12,27,legs[0],gold,[4,2]);legend(x0+85,27,legs[1],teal)
 if j:rect(X(144),40,X(320)-X(144),79,'#ecf5f3')
 for y in np.linspace(lo,1,3):
  line([(X(0),Y(y)),(X(end),Y(y))]);text(x0-5,Y(y)+3,f'{y:g}',8,gray,align='r')
 for x in ticks:text(X(x),132,str(x),8,gray,align='c')
 for vals,c,d in [(v2,teal,[]),(v1,gold,[4,2])]:line([(X(t),Y(y/vmax)) for t,y in zip(tx,vals)],c,1.3,d)
 text(x0+89,147,'Time (ms)',8.5,gray,align='c')
finish()
