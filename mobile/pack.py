"""Convert the offline bank to decoder features. Never reads evaluation data."""
import sys,json,time
from features import *
from bank import design, WORK
from radial import fit

def pack(i,d,table):
    p=WORK/d['key']
    v=np.memmap(p/'train.vol','<f4','r',shape=(80,39*56*56,3))
    line=np.fromfile(p/'train.line','<f4').reshape(160,2,96,2)
    src=np.array(d['xyz'])*32
    y=v-local(table,points(True),src,d['f'])
    # Analyze the volume and the two interleaved line channels on the same clock.
    y=fft.rfft(y*WINDOW[:,None,None],axis=0)[:K].reshape(K,39,56,56,3)
    line=fft.rfft(line.reshape(N,2,2,96,2)*WINDOW[:,None,None,None,None],axis=0)[:K]
    data=dict(line=line)
    for k in range(K):
        arr=np.ascontiguousarray(compress(y[k],k))
        data[str(k)]=arr.view('f').astype('f2')
    np.savez(WORK/(d['key']+'-v2.npz'),**data)
    print(time.strftime('%T'),i,flush=True)

if __name__=='__main__':
    for a,b in [(0,28),(28,40),(40,52)]:
        if len(sys.argv)>1 and int(sys.argv[1])<=a:break
        if not (WORK/f'B{b-1:02d}'/'ready').exists():
            raise FileNotFoundError('Run python mobile/bank.py 52 before packing')
        table=np.array(fit(range(a,b)),dtype='f')
        np.save(WORK/f'radial{a}.npy',table)
        for i in range(a,b):
            pack(i,list(design())[i],table)
