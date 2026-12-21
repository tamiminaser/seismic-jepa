"""Analytic synthetic onshore rock sector. Coordinates and elastic speeds in SI."""
import numpy as np
from pathlib import Path
import json
ROOT=Path(__file__).resolve().parents[1]
# unit, vp0, vs0, density kg/m^3, epsilon, delta, gamma
ROCK=[
 ('Weathered rock',2400,1280,2140,.05,.02,.04),
 ('Marine shale',2750,1410,2290,.18,.07,.16),
 ('Channel sandstone',2590,1380,2200,.04,.01,.04),
 ('Siltstone',3100,1670,2370,.09,.03,.08),
 ('Seal shale',3240,1680,2390,.21,.08,.18),
 ('Reservoir sandstone',2930,1570,2270,.06,.02,.04),
 ('Limestone',4370,2410,2650,.04,.02,.03),
 ('Lower shale',3650,1940,2490,.16,.06,.14),
 ('Crystalline basement',5100,2920,2720,.02,.01,.02),
 ('Rock salt',4500,2530,2160,0.,0.,0.)]
# (salt shape scale, throw, relief, channel width, source x,y,z in 32 m nodes, peak Hz, source type)
cases=[
 (640,160,180,390,34,55,10,1.6,'z'),(800,205,100,310,46,37,12,1.8,'x'),
 (0,245,150,380,54,51,8,1.6,'e'),(550,0,390,530,40,60,15,1.8,'y'),
 (720,215,85,460,60,38,11,1.8,'z'),(0,145,290,310,38,34,13,1.6,'x'),
 (590,180,270,260,36,54,9,1.8,'e'),(0,145,185,550,55,36,10,1.6,'y'),
 (700,95,105,450,42,46,15,1.6,'z'),(0,0,415,350,57,56,8,1.8,'x'),
 (755,185,215,360,60,58,14,1.6,'y'),(0,270,165,470,38,38,10,1.8,'e'),
 (615,150,240,570,36,58,13,1.6,'z'),(695,210,90,330,48,40,11,1.8,'x'),
 (0,180,310,430,61,52,12,1.8,'e'),
 (840,140,200,320,62,46,13,1.6,'z'),(0,0,480,280,34,40,10,1.8,'y'),
 (0,300,115,530,50,32,12,1.8,'e')]
SHOTS={f'{tag}{i+1}':v for tag,rows in [('T',cases[:12]),('V',cases[12:15]),('N',cases[15:])] for i,v in enumerate(rows)}
for j,(f,src,sx,sy,sz) in enumerate([(1.6,'z',32,58,12),(1.8,'x',48,42,10),(1.8,'e',48,48,12)]):
 for i,geom in enumerate([(760,180,220,460),(0,285,130,620),(0,0,460,345)]):
  SHOTS['R'+str(1+3*j+i)]=(*geom,sx,sy,sz,f,src)

def earth(args,r=1,patch=False):
    width,throw,relief,channel=args[:4]
    def smooth(q):
        t=np.clip(q,0,1)
        return t*t*(3-2*t)
    n=(48 if patch else 96)*r
    y,x=np.mgrid[:n,:n]/(96*r*(4 if patch else 1))
    if patch:
        x+=864/3072
        y+=2144/3072
    a=np.empty((80*r,n,n),np.uint8)
    sin,cos,exp=np.sin,np.cos,np.exp
    warp=.011*sin(x*6+y*3)+.013*cos(7*y-2*x)+.019*(x-.5)
    fold=relief/2560*(.92*exp(-((x-.39-.14*sin(4*y-1))/.255)**2)-.24*cos(7*x+2*y))
    dome=.62*width/3072*exp(-((x-.57)/.295)**2-((y-.44)/.255)**2)
    bed=.19+.016*sin(7*x+2*y)+.022*(x-.5)
    mid=.669+.133*sin(8*x-.82)+.045*cos(16*x-.34)
    bank=((y-mid)/(channel/6144*(1+.24*cos(8*x+1.5))))**2
    shoal=.76*exp(-((x-.38)/.51)**2-((y-.32-.15*sin(6*x))/.36)**2)+.77*exp(-((y-.77)/.27)**2-((x-.72)/.35)**2)
    top=.479+.027*sin(y*7+x*2)
    thick=np.maximum(0,.172*shoal-.020)
    for k in range(len(a)):
        z=k/(len(a)*(4 if patch else 1))
        fa=x-(.20+.325*z+.078*sin(5*y-.9)-.050*z*z)
        fb=y-(.72-.24*z+.125*(x-.5)+.047*sin(6*x+.6))
        off=smooth((z-.185)/.30)*throw/2560*((np.where(fa>0,.72,-.28))*(.7+.3*cos(4*(y-.45)))-.54*np.where(fb>0,.64,-.36)*(.68+.32*sin(4*x)))
        t=z-warp+smooth((z-.1)/.34)*(fold+dome+.017*sin(14*x-8*y)+.085*throw/2560*np.tanh(31*fa)*exp(-np.abs(9*fa)))-off
        m=np.select([t<.105,t<.278,t<.361,t<top,t<top+thick,t<.61,t<.69,t<.781,t<.826],[0,1,3,4,5,1,6,7,3],7)
        m[(bank<1)&(z>bed-.032)&(z<bed+.028-.060*bank)]=2
        if width and z>.245:
            cx=.554+.051*sin(7.3*z-.85)+.018*z+.037*sin(12*z-2.5)
            cy=.456+.043*cos(8*z+.35)+.031*sin(z*15)
            rad=width/3072*(.50+.29*exp(-((z-.385)/.115)**2)+.56*smooth((z-.715)/.4))*np.sqrt(np.clip(1-(max(0,.375-z)/.13)**2,0,1))
            u,v=x-cx,y-cy
            f=((.915*u+.404*v)/rad)**2+((.915*v-.404*u)/(.86*rad))**2
            lobe=(x-.55-.57*width/3072-.32*(z-.46))**2+1.44*(y-.478+.29*width/3072)**2+1.72*(z-.47+.29*(x-.70))**2
            m[(f<1)|(lobe<.44*(width/3072)**2)]=9
        m[(t>.932)&(m!=9)]=8
        a[k]=m
    return a

def prepare(folder,key,r=1):
    args=SHOTS[key]
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=True)
    a=earth(args,r)
    a.tofile(folder/'rock.bin')
    (folder/'case.txt').write_text(' '.join(map(str,[r,*args[4:]]))+'\n'+'\n'.join(' '.join(map(str,t[1:])) for t in ROCK)+'\n')
    return a

def export_model(key,spacing):
    """Export the physical volume without the absorbing extension, in Z,Y,X order."""
    lookup=np.asarray([unit[1:] for unit in ROCK],dtype=np.float32)
    ids=earth(SHOTS[key],32//spacing)
    payload={name:lookup[ids,i] for i,name in enumerate(
        ['vp0_ms','vs0_ms','density_kgm3','epsilon','delta','gamma'])}
    payload.update({axis+'_m':np.arange(n)*spacing for axis,n in zip('zyx',ids.shape)})
    path=ROOT.parent/'.runs'/f'{key}-{spacing}m.npz'
    path.parent.mkdir(exist_ok=True)
    np.savez_compressed(path,lithology=ids,names=[r[0] for r in ROCK],**payload)
    print(path,ids.shape,'(z, y, x)')

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser(description=export_model.__doc__)
    p.add_argument('key',choices=list(SHOTS),nargs='?',default='R1')
    p.add_argument('--spacing',choices=[32,16],type=int,default=32)
    args=p.parse_args()
    export_model(args.key,args.spacing)
