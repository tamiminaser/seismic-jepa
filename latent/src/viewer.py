"""Rebuild the portable viewer entirely from archived numeric panels."""
import json,base64
import numpy as np
from cases import ROOT,OUT,SHOTS,TEST

def main():
    scores=json.loads((OUT/'scores.json').read_text())
    cases={}
    with np.load(OUT/'measurements.npz') as lines,np.load(OUT/'sections.npz') as images:
        for key in sorted(TEST,key=lambda k:(k[0]!='R',k[1])):
            x,y,z,hz,kind=SHOTS[key][4:]
            rec=scores['records'][key]['latent']
            # Round-trip the native float32 values, including small residuals.
            cases[key]=dict(xyz=[x*32,y*32,z*32],hz=hz,source=kind,y_m=round(y/2)*64,
                            rank=scores['rank'],volume_error=rec['volume'],line_error=rec['line'],
                            line=[lines[key+'_'+name].tolist() for name in ('truth','latent')],
                            slice=[base64.b64encode(images[key+'_'+name].astype('<f4').tobytes()).decode('ascii')
                                   for name in ('reference','prediction')])
    data=dict(cases=cases,names={'x':'X force','y':'Y force','z':'Vertical force','e':'Radial source'})
    template=(ROOT/'latent/ui/template.html').read_text()
    target=ROOT/'latent/Latent-Wavefield.html'
    payload=json.dumps(data,separators=(',',':'),allow_nan=False)
    target.write_text(template.replace('/*PAYLOAD*/',payload))
    print('Viewer bytes',target.stat().st_size)
if __name__=='__main__':main()
