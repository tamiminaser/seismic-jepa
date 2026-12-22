"""Build article tables directly from the complete numerical replays."""
from pathlib import Path
import csv
import numpy as np
from benchmark.score import HERE, NAMES, ROSTER
OUT=HERE.parent/'paper'
SPEC=('full_3d_pct','late_3d_pct','full_line_pct','late_line_pct')
ARMS={'jepa':'JEPA','direct':'Direct','frozen':'Frozen','isolated':'Isolated',
      'mute':'Edges muted','local-rock':'Gates removed'}
KIND=('VTI','ISO')
def read(name):
    with (HERE/name).open() as fh:return list(csv.DictReader(fh))
def med(data,key):return np.median([float(x[key]) for x in data])
def dec(x,d=2):return f'{float(x):.{d}f}'
def pct(x):return dec(x)+r'\%'
def column(row):
    return [dec(row[k]) for k in NAMES]+[dec(row['seed17_s'],3)]
def table(name,header,rows,sep=()):
    s=[' & '.join(r'\hd{'+x+'}' for x in header)+r'\\\midrule']
    for i,row in enumerate(rows):
        assert len(row)==len(header)
        if i in sep:s.append(r'\midrule')
        s.append(' & '.join(row)+r'\\')
    (OUT/(name+'.tex')).write_text('\n'.join(s)+'\n')
def main():
    values={}
    g={(r['medium'],r['group'],r['arm']):r for r in read('groups.csv')}
    h=['3D','Late 3D','Line','Late line','Time (s)']
    main=[g[m,'all','jepa'] for m in KIND]
    assert all(x['n']=='49' for x in main)
    table('headline',['JEPA test group']+h,[[m+' (49 shots)',*column(x)] for m,x in zip(KIND,main)])
    table('overall',['Medium','Fit or intervention']+h,
        [[m,label,*column(g[m,'all',a])] for m in KIND for a,label in ARMS.items()],(6,))
    for name,row in zip(('vtiRange','isoRange'),main):values[name]=pct(row['q25'])+'--'+pct(row['q75'])
    contrasts={(r['medium'],r['against'],r['metric']):r for r in read('paired.csv')}
    for m in KIND:
        values['isolation'+m[0]]=pct(contrasts[m,'isolated','volume']['median_pct'])
    gain=[]
    for m in KIND:
        for key,window in [('volume','Full'),('late_volume','Late')]:
            x=contrasts[m,'direct',key]
            gain.append([m,window,x['wins']+'/49',dec(x['median_pct']),dec(x['map_pct']),
                         '$['+dec(x['low'])+', '+dec(x['high'])+']$'])
    table('gains',['Medium','Window','Wins','Shot gain','Map gain','Map interval'],gain,(2,))
    values['pairI']=pct(gain[2][4]);values['lateI']=pct(gain[3][4])
    d=read('diagnostic.csv')
    rows=[]
    for m in KIND:
        for path,label in [('projection','Projection'),('one_step','One step'),('rollout','Free rollout')]:
            sub=[s for s in d if s['medium']==m and s['path']==path]
            assert len(sub)==49
            rows.append([m,label]+[dec(med(sub,k)) for k in NAMES])
    table('diagnostics',['Medium','Path']+h[:-1],rows,(3,))
    drift=next(r for r in read('drift.csv') if r['medium']=='VTI' and r['arm']=='jepa' and r['end_ms']=='2000')
    values['lastRatio']=dec(drift['norm_ratio']);values['lastCos']=dec(drift['cosine'])
    c=read('contrast.csv')
    lens={(r['before'],r['product']):r for r in c if r['arm']=='jepa' and r['change']=='lens'}
    comp={r['base']:r for r in read('../conventional/lens.csv')}
    assert len(comp)==6 and len(lens)==12
    rows=[]
    for k in sorted(comp,key=lambda k:(k.endswith('i'),k)):
        u,l=lens[k,'upper'],lens[k,'line']
        rows.append([k,dec(u['err_pct'],3),dec(100*float(u['ratio']),4),dec(comp[k]['upper_pct']),
                     dec(l['err_pct'],3),dec(comp[k]['line_pct'])])
    table('lens',['Base','JEPA 3D','$r$ (\\%)','Coarse 3D','JEPA line','Coarse line'],rows,(3,))
    for k,prod in [('anisV','volume'),('anisL','line')]:
        sub=[x for x in c if (x['arm'],x['change'],x['product'])==('jepa','anisotropy',prod)]
        assert len(sub)==49
        values[k]=pct(med(sub,'err_pct'))
        if k=='anisV':values['anisR']=dec(med(sub,'ratio'))
    d=read('../controls/scores.csv')
    rows=[]
    for m in KIND:
        for arm in ('jepa','direct'):
            sub=[x for x in d if x['medium']==m.lower() and x['split']=='test' and x['packet']=='outside-fit' and x['arm']==arm]
            assert len(sub)==31*3
            e=np.median([np.mean([[float(x[metric]) for metric in SPEC] for x in sub if x['case']==k],0)
                        for k in sorted(set(x['case'] for x in sub))],0)
            dt=med([x for x in sub if x['seed']=='17'],'seconds')
            rows.append([m,'Packet '+ARMS[arm]]+[dec(v) for v in e]+[dec(dt,3)])
        for arm in ('jepa','direct'):
            rows.append([m,'Recurrent '+ARMS[arm],*column(g[m,'common',arm])])
    table('common',['Medium','Operator']+h,rows,(4,))
    mixed=read('../controls/mixed/scores.csv')
    rows=[]
    for m in KIND:
        for method,label in [('primary_jepa','VTI / JEPA'),('mixed_jepa','Mixed / JEPA'),
                             ('primary_direct','VTI / direct'),('mixed_direct','Mixed / direct')]:
            sub=[r for r in mixed if r['medium']==m.lower() and r['role']=='test' and r['method']==method]
            assert len(sub)==49
            rows.append([m,label]+[dec(med(sub,k)) for k in SPEC])
    table('mix',['Test','Training / objective']+h[:-1],rows,(4,))
    values['mixedConclusion']='The shift to mixed training changes median JEPA volume error by '+\
        f'{float(rows[1][2])-float(rows[0][2]):+.2f} percentage points in VTI and '+\
        f'{float(rows[5][2])-float(rows[4][2]):+.2f} points in isotropic media. This single-seed sensitivity is exploratory.'
    hist=read('../reflections/histories.csv')
    rows=[]
    for lag in ['0','1','2','4','8','16','free']:
        row=['Free' if lag=='free' else f'{40*int(lag)} ms']
        for medname in KIND:
            for arm,key,scale in [('jepa','err_pct',1),('jepa','ratio',100),('direct','err_pct',1)]:
                data=[float(x[key]) for x in hist if x['arm']==arm and x['medium']==medname and x['steps']==lag]
                assert len(data)==3
                row.append(dec(np.mean(data)*scale))
        rows.append(row)
    table('history',['Lead','VTI JEPA','Norm','Direct','ISO JEPA','Norm','Direct'],rows,(1,6))
    eff=read('effects.csv')
    rows=[]
    for r in eff:
        label={'volume':'Volume','line':'Line','late_volume':'Late volume','late_line':'Late line'}[r['metric']]
        rows.append([label,ARMS[r['against']],dec(r['jepa']),dec(r['comparator']),
                     r['wins']+'/49',dec(r['gain_pct']),'$['+dec(r['low'])+', '+dec(r['high'])+']$'])
    assert len(rows)==8
    table('effects',['Product','Control','JEPA','Control error','Wins','Gain','Map interval'],rows,(2,4,6))
    times=read('timing.csv')
    table('time',['Shot','FD (s)','JEPA (s)','Direct (s)','JEPA 3D','Late 3D'],
        [[r['case'],dec(r['fd_s'])]+[dec(np.median([float(r[arm+'_s'+str(i)]) for i in (1,2,3)]),3)
        for arm in ('jepa','direct')]+[dec(r['jepa_vol']),dec(r['jepa_vol_late'])] for r in times])
    (OUT/'findings.tex').write_text(''.join('\\newcommand{\\'+k+'}{'+v+'}\n' for k,v in values.items()))

if __name__=='__main__':main()
