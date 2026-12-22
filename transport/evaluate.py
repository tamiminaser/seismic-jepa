"""Full, independent free rollouts with frozen weights. No fitting."""
from operator3d import OUT, WORK, SHAPE, VALID, forecast, Path, tempfile, json, np
from score import metrics, block
import shutil, time

SHOTS=['W'+str(i) for i in range(1,7)]
LENSES=['X01','X05','X09']

def run():
    data={}
    models=json.loads((OUT/'frozen.json').read_text())
    for key in SHOTS+VALID+[l+tail for l in LENSES for tail in ('','-lens')]:
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)
            for name in ['case.txt','rock.bin','force.txt']:
                shutil.copyfile(WORK/key/name,path/name)
            test=key.startswith('X')
            sy=round(int((path/'case.txt').read_text().split()[2])/2)
            prefix=key+'_'
            ref='out' if key.endswith('-lens') else 'fine'
            data[prefix+'ref']=np.fromfile(WORK/key/(ref+'.line'),'<f4').reshape(140,96)
            if not test:
                v=np.memmap(WORK/key/'fine.vol','<f4','r',shape=SHAPE)
                data[prefix+'slice']=v[39,:,sy,:,2].copy()
            for m,row in models.items():
                if test and m not in ('B','D'):continue
                tag=prefix+m+'_'
                u,b,init,duration,_=forecast(path,row['weights'])
                data[tag+'line']=b
                data[tag+'time']=np.array([init,duration])
                if not test:
                    data[tag+'e']=block(v,u)
                    if m in ('initial','A','B','D'):data[tag+'slice']=u[39,:,sy,:,2].copy()
                print(time.strftime('%T'),key,m,flush=True)
    np.savez_compressed(OUT/'observations.npz',**data)

if __name__=='__main__':run()
