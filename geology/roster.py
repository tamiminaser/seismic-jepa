"""Layered geological benchmark. All inputs precede the reference solutions."""
from pathlib import Path
import sys
import numpy as np
from dataclasses import replace
ROOT=Path(__file__).resolve().parents[1]
WORK=ROOT/'.runs/layers'
sys.path[:0]=[str(ROOT/'geology'),str(ROOT)]
import cases3d as c
import earth,bank,replica,blind,karst,channel
from reflections import design

BASE=[k.replace('R','B') for k in earth.SHOTS]+c.TEST
EXTRA=['D1','D2','D3',*channel.DESIGN,*blind.KEYS,*karst.KEYS,*bank.KEYS,*replica.KEYS]
AUX=[s+t for s in ('X01','X05','X09') for t in ('-lens','-aux1','-aux2')]
ALL=BASE+EXTRA+AUX+list(design.KEYS)
def keys():
    return ALL+[k+'i' for k in ALL]

def role(k):
    if k.endswith("i") and k[0] in "TDZ":return "paired"
    k=k.removesuffix('i')
    if k[0] in 'TDZ':return 'train'
    if k[0]=='V':return 'validation'
    if k[0]=='P' or '-' in k:return 'probe'
    return 'test'

def family(k):
    k=k.removesuffix('i')
    if k[0]=='B':return ('Salt','Faulted','Folded')[(int(k[1:])-1)%3]
    if k[0]=='P':return 'Limestone '+str(1456 if k=='P1' else 2096)+' m'
    if k[0]=='X':return ('Rift','Salt canopy','Thrust wedge')[(int(k[1:3])-1)//4]+(' + lens' if 'lens' in k else '')
    if k[0]=='Y':return 'Channels'
    for mod in (bank,replica,blind,karst):
        if k in mod.KEYS:return mod.family(k).title()
    return 'Basin'

def original(k):
    if k in design.KEYS:return design.shot(k)
    for mod in (bank,replica,blind,karst):
        if k in mod.KEYS:return mod.shot(k)
    if k in channel.DESIGN:
        a=channel.sample(k)
        return c.InputShot(k,a['ids'],a['materials'],tuple(map(int,a['xyz_m'])),float(a['hz']),a['f'],a['M'])
    if k in c.TEST:
        s=c.spec(k)
        return c.InputShot(k,c.grid(k),c.materials(k),tuple(s['xyz_m']),s['hz'],*c.force(k))
    if k in AUX:
        a=original(k[:3])
        if 'lens' in k:
            x0,y0,z0=a.xyz_m
            z,y,x=np.ogrid[:80,:96,:96]
            z,y,x=z*32,y*32,x*32
            a.ids[(((x-x0)/992)**2+((y-y0)/832)**2+((z-z0-672)/160)**2<=1)&(x>=128)&(x<=2912)&(y>=128)&(y<=2912)]=9
        else:
            u=np.cross(a.f,[0.,0.,1.]);u/=np.linalg.norm(u)
            a=replace(a,f=u if k.endswith('1') else np.cross(a.f,u))
        return a
    if k[0]=='D':
        i=int(k[1])-1
        a=original(('T1','T2','T4')[i])
        return replace(a,xyz_m=(*a.xyz_m[:2],(768,1184,1440)[i]))
    args=earth.SHOTS[k.replace('B','R')]
    x,y,z,hz,tag=args[4:]
    f,m=(np.zeros(3),np.eye(3)) if tag=='e' else (np.eye(3)['xyz'.index(tag)],np.zeros((3,3)))
    return c.InputShot(k,earth.earth(args),c.materials('T1'),(32*x,32*y,32*z),hz,f,m)

def shot(k):
    if k not in keys():raise KeyError(k)
    q=original(k.removesuffix('i'))
    q=replace(q,name=k)
    if k.endswith('i'):q.table[:,3:]=0
    if not np.any(np.diff(q.ids,axis=0)) or len(np.unique(q.table[np.unique(q.ids),:3],axis=0))<2:
        raise ValueError('Layered heterogeneous material required')
    return q
