"""Derive all tables and manuscript macros from archived measurements."""
import json
import numpy as np
from cases3d import OUT, TEST
from score import replay, pairs, EXAMPLES
from capacity import ORIENTATIONS

def read(name):
    return json.loads((OUT/(name+'.json')).read_text())

def table(name, header, rows):
    if any(len(r)!=len(header) for r in rows): raise ValueError(name)
    lines=[' & '.join(r)+r'\\' for r in [[r'\hd{'+h+'}' for h in header]]+rows]
    lines.insert(1,r'\midrule')
    (OUT/(name+'.tex')).write_text('\n'.join(lines)+'\n')

def fmt(n):
    return f'{100*n:.3f}' if n<0.1 else f'{100*n:.2f}'

def make():
    rec=replay()
    stats=read('summary')
    med=stats['medians']
    caps=read('capacity')
    lens=read('reflector')
    tags={'fixed':'Fixed FD','base':'Tuned FD','field':'Spatial, field','pod':'Spatial, POD',
          'metric':'Spatial, mean metric','future':'Spatial, direct future','no_memory':'Spatial, zero memory',
          'jepa':'Spatial, EMA','fno':'Tuned FD + FNO','modal_field':'Modal, field',
          'modal_jepa':'Modal, CCA','modal_future':'Modal, direct future','modal_ema':'Modal, EMA'}
    def label(m):
        if m in ('jepa','modal_ema'):return r'\rowcolor{mist}\hd{'+tags[m]+'}'
        return tags[m]
    def value(m,field='volume'):
        return fmt(med[m][field]) if field in med[m] else '---'
    def array(m,field='volume'):
        return np.array([r[field] for r in rec if r['method']==m])
    vals=dict(modalErr=value('modal_ema'),gridErr=value('jepa'),modalCtrl=value('modal_field'),
              gridCtrl=value('field'),fnoErr=value('fno'),baseErr=value('base'))
    rows=[]
    for m in tags:
        rows.append([label(m),*[value(m,f) for f in ['volume','late','line','line_late']],
                     f"{med[m]['phase_deg']:.2f}" if 'phase_deg' in med[m] else '---',
                     f"{med[m]['rms_ratio']:.4f}"])
    table('accuracy',['Predictor','Volume','Late','Line','Late line','Phase','Gain'],rows)
    rows=[]
    for n,a,b in [('Spatial / field','jepa','field'),('Modal / field','modal_ema','modal_field'),
                  ('Spatial / future','jepa','future'),('Modal / future','modal_ema','modal_future')]:
        x=pairs(rec,a,b)
        lo,hi=x['conditional_interval']
        rows.append([n,str(x['win']),f"{x['median']:+.2f}",*[f'{p:+.2f}' for p in x['families']],
                      f'[{lo:+.2f}, {hi:+.2f}]'])
    table('pairs',['EMA vs control','Wins','Median','Rift','Canopy','Wedge','Interval'],rows)
    rows=[]
    for s,sl in [('Oblique forces',slice(0,None,2)),('Double couples',slice(1,None,2))]:
        rows.append([s]+[fmt(np.median(array(m,f)[sl])) for m in ('modal_ema','jepa','fno')
                         for f in ('volume','late')])
    table('sources',['Source','Modal','Late','Spatial','Late','FNO','Late'],rows)
    e=np.array([caps[k] for k in TEST])
    vals['timeFloor']=fmt(np.median(np.sqrt(1-e[:,1]/e.sum(1))))
    vals['highFloor']=fmt(np.median(np.sqrt(e[:,2]/e.sum(1))))
    rows=[]
    for k in ORIENTATIONS:
        a=np.array(caps[k+'_joint'])
        a=a/a.sum()
        rows.append([k,*map(fmt,[np.sqrt(a[:,[0,2]].sum()),np.sqrt(a[1,1]),np.sqrt(1-a[0,1]),
                                   caps[k+'_modal_field']['pooled'],caps[k+'_modal_ema']['pooled'],
                                   caps[k+'_modal_ema']['excess']])])
    table('tensor',['Site','Time','Channels','Joint floor','Field','EMA','Excess'],rows)
    rows=[]
    for k in ORIENTATIONS:
        rows.append([k,f"{lens[k]['changed']:,}"]+[fmt(lens[k][name]['floor']) for name in
                                                  ('upper','upper_late','line','line_late')])
    table('lens',['Pair','Cells changed','Upper','Upper late','Line','Line late'],rows)
    rows=[]
    controls=['modal_field','modal_ema','modal_future']
    def seed(s,t,v):
        x,y,z=(v[m] for m in controls)
        return [str(s),str(t),*map(fmt,(np.median(x),np.median(y),np.median(z))),
                f'{np.median(100*(1-y/x)):+.2f}',str(int((y<x).sum()))]
    rows=[seed(753,29,{m:array(m) for m in controls})]
    for q in read('replicates')['runs']:
        rows.append(seed(q['seed'],q['teacher_seed'],{m:np.array([q[m]['test'][k]['volume'] for k in TEST])
                                                         for m in controls}))
    table('seeds',['Predictor','Teacher','Field','EMA','Future','Paired gain','Wins'],rows)
    rows=[]
    for i,k in enumerate(TEST):
        rows.append([k,('Force' if i%2==0 else 'Couple'),f"{rec[i*len(tags)]['hz']:.2f}",
                     *[fmt(array(m)[i]) for m in ('base','field','jepa','fno','modal_field','modal_ema')],
                     fmt(np.sqrt(1-e[i,1]/e[i].sum()))])
    table('shots',['Case','Source','Hz','Tuned','Field','EMA','FNO','M-field','M-EMA','Floor'],rows)
    with np.load(OUT/'gram.npz') as g:
        vals['probeTime']=f"{sum(np.sum(g[k]) for k in g.files if k.endswith('_seconds')):.0f}"
    bench=read('bench')
    vals['trainingTime']=f"{sum(d['fine'] for d in bench['offline_seconds'].values()):.0f}"
    def times(m):
        return np.array([np.median(bench['cases'][k][m]) for k in EXAMPLES])
    rows=[]
    for m in ['fine','fixed','base','field','jepa','fno','modal_field','modal_ema','modal_future']:
        sec=times(m)
        rows.append(['Reference FD' if m=='fine' else label(m),
                     *[f'{t:.3f}' for t in sec],f'{np.median(sec):.3f}',
                     f'{np.median(times("fine")/sec):.2f}'])
    table('timing',['Method',*EXAMPLES,'Median','Speedup'],rows)
    (OUT/'values.tex').write_text(''.join(r'\newcommand{\%s}{%s}'%(k,v)+'\n' for k,v in vals.items()))

if __name__=='__main__':make()
