"""Create the supplementary transfer figure and rows from the two archived studies."""
import csv, json
import numpy as np
from reportlab.pdfgen.canvas import Canvas
from reportlab.lib.colors import HexColor
from cases3d import spec, OUT, TEST

def figure(primary,follow):
    W,H=462,164
    c=Canvas(str(OUT/'depth'/'depth.pdf'), pagesize=(W,H),invariant=1)
    ink,grey,red,blue,grid='#122e44','#435d70','#b14d28','#007665','#c4d2d7'
    def label(x,y,s,col=ink,align='left',b=False,size=8):
        c.setFont('Helvetica-Bold' if b else 'Helvetica',size)
        c.setFillColor(HexColor(col))
        {'left':c.drawString,'right':c.drawRightString,'mid':c.drawCentredString}[align](x,y,str(s))
    def line(x,y,x1,y1,col=grid,w=.5):
        c.setStrokeColor(HexColor(col))
        c.setLineWidth(w)
        c.line(x,y,x1,y1)
    def dot(x,y,color):
        c.setFillColor(HexColor(color))
        c.circle(x,y,2.8,stroke=0,fill=1)
    by_depth=sorted(TEST,key=lambda k:spec(k)['xyz_m'][2])
    val=lambda k:100*follow['run']['modal_ema']['test'][k]['volume']
    old=lambda k:100*primary['modal_ema',k]
    limit=max(350,50*np.ceil(max(val(k) for k in TEST)/50))
    y=lambda v:29+107*v/limit
    label(1,152,'Relative volume error (%)',ink,b=True,size=9)
    for i,(desc,color) in enumerate([('Six training shots',red),('Nine training shots',blue)]):
        dot(240+114*i,155,color)
        label(247+114*i,152,desc,color,b=True)
    c.setFillColor(HexColor('#edf4f6'))
    c.rect(25,29,4*36,107,fill=1,stroke=0)
    for v in range(0,int(limit+1),50):
        line(25,y(v),457,y(v),grey if v==100 else grid,.85 if v==100 else .4)
        label(20,y(v)-2.7,v,grey,align='right')
    for i,k in enumerate(by_depth):
        x=43+36*i
        line(x,y(old(k)),x,y(val(k)),'#839daa',1.45)
        dot(x,y(old(k)),red)
        dot(x,y(val(k)),blue)
        label(x,17,k,align='mid',b=True)
        label(x,5,spec(k)['xyz_m'][2],grey,align='mid')
    label(19,5,'m',grey,align='right',b=True)
    c.save()

def rows(name,cols,rows):
    arr=[' & '.join(r'\hd{%s}'%h for h in cols)+r'\\',r'\midrule']
    arr+=[' & '.join(map(str,row))+r'\\' for row in rows]
    (OUT/(name+'.tex')).write_text('\n'.join(arr)+'\n')

def generate():
    follow=json.loads((OUT/'depth'/'study.json').read_text())
    with (OUT/'scores.csv').open() as f:
        primary={(r['method'],r['case']):float(r['volume']) for r in csv.DictReader(f)}
    figure(primary,follow)
    methods=['modal_field','modal_ema','modal_future']
    rows('expanded',['Test group','Shots','Field','EMA','Direct future','Gain vs field'],
         [[n,len(follow['comparison'][k]['cases']),
           *[f"{v[m]['expanded']*100:.2f}" for m in methods],
           f"{v['ema_vs_modal_field']['paired_pct']:+.2f}"]
          for k,n in [('all','All X shots'),('within_depth_range','256--480 m'),('deeper','Deeper than 480 m')]
          for v in [follow['comparison'][k]['volume']]])
    fresh=json.loads((OUT/'depth'/'fresh.json').read_text())
    newrows=[]
    for k,v in fresh.items():
        hz=v['shot']['hz']
        newrows.append([k,v['shot']['xyz_m'][2],f'{hz:.2f}']+
             [f"{100*v[m]['volume']:.2f}" for m in ('modal_ema','deep_modal_ema','deep_modal_field',
                                                'deep_modal_future','field','jepa','fno')])
    rows('fresh',['Shot','Depth','Hz','EMA-6','EMA-9','Field-9','Future-9','Spatial','S-EMA','FNO'],newrows)
if __name__=='__main__':
    generate()
