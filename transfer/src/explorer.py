"""Build the self-contained primary transfer explorer using only the compact archive."""
import base64
import csv
import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results'
STATIONS = sorted([*range(0,96,5),48])
METHODS = {
    'modal_ema':'Modal · JEPA (EMA)', 'modal_field':'Modal · waveform',
    'modal_future':'Modal · future samples', 'modal_jepa':'Modal · linear CCA',
    'jepa':'Spatial · JEPA (EMA)', 'field':'Spatial · waveform',
    'pod':'Spatial · packet POD', 'future':'Spatial · future samples',
    'metric':'Spatial · mean metric', 'no_memory':'Spatial · no memory',
    'fixed':'Fixed FD', 'base':'Tuned FD', 'fno':'Tuned FD + FNO',
}


def pack(a):
    if not np.isfinite(a).all():
        raise ValueError('Nonfinite data')
    return base64.b64encode(np.asarray(a, '<f4').tobytes()).decode('ascii')


def traces(u):
    assert u.shape == (140,96)
    return pack(u[:,STATIONS].T)


def build():
    with (OUT/'scores.csv').open() as f:
        rows = list(csv.DictReader(f))
    cases = {q['key']: q for q in json.loads((OUT/'cases.json').read_text()) if q['split']=='test'}
    assert len(cases)==12 and len(rows)==156
    with np.load(OUT/'observations.npz', allow_pickle=False) as d:
        for k,q in cases.items():
            ref = d[k+'_ref']
            q['ref'] = traces(ref)
            q['methods'] = {}
            for row in rows:
                if row['case'] != k:
                    continue
                m = row['method']
                tag = k+'_'+m
                e = d[tag+'_e']
                assert e.shape == (3,70,3)
                # Three-component RMS is over all sites and all components.
                values = np.sqrt(e / (39*48*48))
                if 'refRMS' not in q:
                    q['refRMS'] = pack(values[0])
                assert np.allclose(np.sqrt(e[2].sum()/e[0].sum()),float(row['volume']))
                station = None
                if m != 'fno':
                    pred = d[tag+'_line']
                    station = traces(pred)
                    assert np.isclose(np.linalg.norm(ref.astype(float)-pred)/np.linalg.norm(ref.astype(float)),
                                      float(row['line']))
                q['methods'][m] = dict(line=station,rms=pack(values[1:]),
                                        scores=[float(row[n]) if row[n] else None
                                                for n in ('volume','late','line','line_late')])
            assert set(q['methods']) == set(METHODS)
    return json.dumps(dict(cases=cases,labels=METHODS,stations=STATIONS),separators=(',',':'),allow_nan=False)


HTML = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Wavefield transfer · Seismic JEPA</title>
<style>
:root{--navy:#102d42;--muted:#516779;--rule:#d5dfdf;--a:#1d5077;--p:#008373;--e:#c45320;--mist:#e8f5f2}
*{box-sizing:border-box}
body{margin:0;background:#f1f5f4;color:var(--navy);font:14px/1.45 -apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif;font-variant-numeric:tabular-nums}
main,header>div{max-width:1290px;margin:auto;padding:0 26px}
header{background:var(--navy);color:white}
header>div,.row,.title,.legend,nav,.controls,.brand{display:flex;align-items:center;gap:12px}
header>div,.title,.row{justify-content:space-between}
header>div{min-height:58px}
.brand{font-weight:700;letter-spacing:.05em}
nav{gap:19px}
a{color:var(--p);text-underline-offset:4px}
nav a{color:#d8efec;text-decoration:none;font-size:13px}
a:hover{text-decoration:underline}
h1,h2,p{margin:0}
h1{font-size:clamp(25px,3vw,34px);letter-spacing:-.045em;line-height:1.2}
h2{font-size:17px;letter-spacing:-.025em}
p,small,.muted{color:var(--muted);font-size:13px}
.title{margin:24px 0 17px;flex-wrap:wrap}
.title p{margin-top:4px}
select,button{font:inherit;color:inherit;cursor:pointer}
select{background:white;border:1px solid #b4c8cc;border-radius:7px;font-size:14px;padding:8px;max-width:100%}
label,.tag,th{font-size:11px;font-weight:650;letter-spacing:.065em;text-transform:uppercase;color:var(--muted)}
label select{display:block;margin-top:4px;font-weight:550}
:focus-visible{outline:3px solid #e69245;outline-offset:2px}
.controls{flex-wrap:wrap}
#source{color:var(--muted);font-size:13px}
.summary{background:white;border:1px solid var(--rule);border-radius:12px;padding:14px 20px 17px}
.summary .row{border-bottom:1px solid var(--rule);padding-bottom:12px;flex-wrap:wrap}
.metrics{display:grid;grid-template-columns:repeat(4,1fr);margin-top:14px;gap:16px}
.metric:not(:first-child){border-left:1px solid var(--rule);padding-left:21px}
.metric b{display:block;font-size:clamp(22px,2.1vw,28px);letter-spacing:-.035em;color:var(--p);line-height:1.4}
.metric small{font-size:12px}
.content{margin-top:16px;display:grid;grid-template-columns:minmax(0,1fr) 345px;gap:16px;align-items:start}
.panel{background:white;border:1px solid var(--rule);border-radius:12px;padding:18px 20px}
.plots{display:grid;gap:15px;min-width:0}
.plots .panel{min-width:0}
.panel .row{flex-wrap:wrap;gap:7px}
.legend{font-size:12px;color:var(--muted);margin-top:9px;flex-wrap:wrap;gap:15px}
.legend span:before{content:"";display:inline-block;width:18px;vertical-align:middle;margin-right:5px;border-top:2px solid var(--a)}
.legend .p:before{border-color:var(--p);border-top-style:dashed}
.legend .e:before{border-color:var(--e)}
canvas{width:100%;height:190px;display:block;touch-action:pan-y;cursor:crosshair}
.read{display:flex;gap:12px;flex-wrap:wrap;justify-content:center;font-size:12px;background:#f4f7f8;padding:6px 8px;border-radius:5px}
.read b{font-weight:650}
#missing{background:#fff3e9;border-radius:5px;padding:9px 12px;color:#864521;margin-top:10px}
table{border-collapse:collapse;width:100%;margin:10px 0;font-size:12.5px}
th,td{text-align:right;padding:7px 4px;border-bottom:1px solid #e6eded}
th:first-child,td:first-child{text-align:left}
tr.selected{background:var(--mist);color:#006759;font-weight:700}
tbody tr:hover{background:#edf4f5}
td button{padding:0;background:none;text-align:left;border:0;width:100%}
aside p+ p{margin-top:9px}
.details{margin-top:18px;padding-top:14px;border-top:1px solid var(--rule)}
.details h2{margin-bottom:5px}
footer{padding:18px 0 32px}
@media(max-width:975px){.content{grid-template-columns:1fr}.metric:not(:first-child){padding-left:14px}}
@media(max-width:640px){main,header>div{padding:0 13px}.panel,.summary{padding:14px}.metrics{grid-template-columns:1fr 1fr}.metric:nth-child(odd){padding-left:0;border:0}.controls,.controls label,.controls select{width:100%}.brand{font-size:12px}nav{gap:10px}nav a{font-size:12px}.title{margin-top:17px}canvas{height:168px}}
</style></head>
<body><header><div><div class="brand"><svg width="34" height="26" viewBox="0 0 36 26" aria-hidden="true"><path d="M0 13H6L9 8L12 18L16 2L20 24L24 6L27 17L29 13H36" stroke="#59d8bb" stroke-width="2.2" fill="none"/></svg>SEISMIC JEPA</div><nav><a href="Transfer-Study.pdf">Paper ↗</a><a href="results/scores.csv">Scores ↗</a></nav></div></header>
<main>
<div class="title"><div><h1>Wavefield transfer</h1><p>12 held-out shots · 13 predictors · Synthetic 3D elastic VTI media</p></div>
<div class="controls"><label>Test shot<select id="shot"></select></label><label>Predictor<select id="method"></select></label></div></div>
<section class="summary"><div class="row"><h2 id="selected"></h2><div id="source"></div></div>
<div class="metrics" id="metrics"></div></section>
<div class="content">
<div class="plots">
<section class="panel"><div class="row"><div><h2>Vertical displacement</h2><p>Single receiver · Y = 1,536 m · Depth 160 m</p></div>
<select id="receiver" aria-label="Receiver X coordinate"></select></div>
<div id="missing" hidden>This FNO corrects the volume only. The receiver plot shows the reference alone.</div>
<div class="legend" id="lineKey"></div><canvas id="trace" tabindex="0" aria-label="Receiver trace by time in seconds"></canvas><div class="read" id="traceRead"></div></section>
<section class="panel"><div class="row"><div><h2>Volume RMS amplitude</h2><p>89,856 sites · Residual is prediction minus reference</p></div>
<select id="component" aria-label="Volume displacement component"><option value="-1">All components</option><option value="0">X only</option><option value="1">Y only</option><option value="2">Z only</option></select></div>
<div class="legend" id="volKey"></div><canvas id="volume" tabindex="0" aria-label="Root mean square by time in seconds"></canvas><div class="read" id="volumeRead"></div></section>
</div>
<aside class="panel"><div class="row"><h2>Compare predictors</h2><span class="tag" id="caseTag"></span></div>
<p>Choose a row to view its waveforms.</p>
<table><thead><tr><th>Predictor</th><th>Volume</th><th>Line</th></tr></thead><tbody id="rows"></tbody></table>
<p>Errors are relative L2 norms for the full record against the 32 m finite-difference reference.</p>
<div class="details"><h2>Reading the plots</h2>
<p>Point, tap or use the arrow keys on either plot to read the closest sample. Time is in seconds relative to the source peak. The shaded region marks the late interval (0.8, 2.0] s.</p>
<p>Amplitudes use simulation units at a common scale within each plot. The volume plot shows RMS over sites and selected components. The summaries always use all three components and all 96 receivers where available.</p>
<p>The display includes every fifth receiver and the central station at X = 1,536 m. Volume frames are 40 ms apart. Receiver samples are 20 ms apart.</p></div></aside></div>
<footer><p>Primary experiment · Frozen forecasts · Open this page in the transfer directory to use the local paper and score links. <a href="https://github.com/tamiminaser/seismic-jepa/tree/main/transfer">Study repository ↗</a></p></footer>
</main>
<script>
const {cases,labels,stations}=__ARCHIVE__;
const $=id=>document.getElementById(id), keys=Object.keys(labels), colors=['#1d5077','#008373','#c45320'];
const pct=x=>x==null?'—':(x*100).toFixed(x<.1?3:2)+'%';
const fmt=x=>x===0?'0':Math.abs(x)<.001?x.toExponential(2):Number(x.toPrecision(4)).toString();
const decode=s=>new Float32Array(Uint8Array.from(atob(s),c=>c.charCodeAt(0)).buffer);
const shot=$('shot'),method=$('method'),receiver=$('receiver'),comp=$('component');
const families={rift:'Extensional rift',canopy:'Salt canopy',wedge:'Imbricate wedge'};
for(const k in cases)shot.add(new Option(k+' · '+families[cases[k].family],k));
for(const k of keys)method.add(new Option(labels[k],k));
stations.forEach((x,i)=>receiver.add(new Option('X = '+(x*32).toLocaleString('en-US')+' m',i)));
receiver.value=stations.indexOf(48);
let series={},cursor=.8;
function legend(id,names){
  $(id).innerHTML=names.map((s,i)=>'<span class="'+['a','p','e'][i]+'">'+s+'</span>').join('');
}
function update(){
 const q=cases[shot.value],m=method.value,r=q.methods[m],ix=+receiver.value;
 $('selected').textContent=labels[m];
 $('source').textContent=(q.mechanism==='rotated_force'?'Oblique force':'Double couple')+' · '+q.hz.toFixed(2)+' Hz · Source (X, Y, Z) = ('+q.xyz_m.join(', ')+') m';
 const control=m.startsWith('modal_')?'modal_field':m==='fno'?'base':'field';
 $('metrics').innerHTML=['Volume','Late volume','Receiver line','Late line'].map((title,i)=>'<div class="metric"><span class="tag">'+title+' error</span><b>'+pct(r.scores[i])+'</b><small>'+(r.scores[i]===null?'No output':control===m?'Comparison baseline':(control==='base'?'Tuned FD':control==='modal_field'?'Modal waveform':'Spatial waveform')+' &nbsp;'+pct(q.methods[control].scores[i]))+'</small></div>').join('');
 $('caseTag').textContent=shot.value;
 $('rows').innerHTML=keys.map(k=>'<tr class="'+(k===m?'selected':'')+'"><td><button type="button" data-id="'+k+'" aria-pressed="'+(k===m)+'">'+labels[k]+'</button></td>'+[0,2].map(j=>'<td>'+pct(q.methods[k].scores[j])+'</td>').join('')+'</tr>').join('');
 const line=s=>decode(s).slice(ix*140,ix*140+140),a=line(q.ref),b=r.line?line(r.line):null;
 $('missing').hidden=!!b;
 series.trace=b?[a,b,b.map((v,i)=>v-a[i])]:[a];
 const f=new Float32Array([...decode(q.refRMS),...decode(r.rms)]),component=+comp.value;
 series.volume=[0,1,2].map(j=>Array.from({length:70},(_,i)=>{
   const k=3*(j*70+i);return component<0?Math.hypot(f[k],f[k+1],f[k+2])/Math.sqrt(3):f[k+component];
 }));
 legend('lineKey',['FD reference','Prediction','Residual'].slice(0,series.trace.length));
 legend('volKey',['FD reference','Prediction','Residual']);
 render();
}
function draw(id){
 const el=$(id),ctx=el.getContext('2d'),w=el.clientWidth,h=el.clientHeight,dpr=window.devicePixelRatio||1;
 el.width=Math.round(w*dpr);el.height=Math.round(h*dpr);ctx.scale(dpr,dpr);
 const signed=id==='trace',data=series[id],n=data[0].length,dt=2.8/n;
 const left=57,right=w-13,top=16,bottom=h-34,peak=Math.max(1e-15,...data.map(row=>Math.max(...row.map(Math.abs))))*1.06;
 const x=t=>left+(right-left)*(t+.8)/2.8,y=v=>bottom-(bottom-top)*(signed?(.5+.5*v/peak):v/peak);
 const line=(a,b,c,d,color)=>{ctx.strokeStyle=color;ctx.beginPath();ctx.moveTo(a,b);ctx.lineTo(c,d);ctx.stroke()};
 ctx.font='11px system-ui';ctx.fillStyle='#f0f6f5';ctx.fillRect(x(.8),top,right-x(.8),bottom-top);
 ctx.textAlign='right';
 for(let i=0;i<=4;i++){
   const v=peak*(signed?i/2-1:i/4);
   line(left,y(v),right,y(v),i===2&&signed?'#90a5ae':'#dbe5e8');
   ctx.fillStyle='#516779';ctx.fillText(fmt(v),left-7,y(v)+4,49);
 }
 ctx.textAlign='center';
 for(const t of (w<470?[-.8,0,.8,1.6,2]:[-.8,-.4,0,.4,.8,1.2,1.6,2])){
   line(x(t),top,x(t),bottom,t===0?'#99b3bd':'#dce6e7');
   ctx.fillStyle='#516779';ctx.fillText(t.toFixed(1),x(t),bottom+15);
 }
 ctx.fillText('Time (s)',(left+right)/2,h-3);
 const j=Math.min(n-1,Math.max(0,Math.round((cursor+.8)/dt)-1)),time=(j+1)*dt-.8;
 line(x(time),top,x(time),bottom,'#8da3ae');
 data.forEach((row,i)=>{
   ctx.lineWidth=i===0?2.3:1.8;ctx.strokeStyle=colors[i];ctx.setLineDash(i===1?[5,3]:[]);
   ctx.beginPath();row.forEach((v,k)=>ctx.lineTo(x((k+1)*dt-.8),y(v)));ctx.stroke();ctx.setLineDash([]);
   ctx.beginPath();ctx.arc(x(time),y(row[j]),3,0,2*Math.PI);ctx.fillStyle=colors[i];ctx.fill();
 });
 $(id+'Read').innerHTML='<b>'+time.toFixed(2)+' s</b>'+data.map((row,i)=>'<span style="color:'+colors[i]+'">'+['FD','Pred.','Residual'][i]+' <b>'+fmt(row[j])+'</b></span>').join('');
}
function render(){draw('trace');draw('volume')}
$('rows').onclick=e=>{
 const id=e.target.closest('tr')?.querySelector('button').dataset.id;
 if(id){method.value=id;update();$('rows').querySelector('[aria-pressed="true"]').focus({preventScroll:true})}
};
for(const el of [shot,method,receiver,comp])el.onchange=update;
for(const id of ['trace','volume']){
 const el=$(id);
 const clip=t=>Math.min(2,Math.max(-.78,t));
 el.onpointermove=el.onpointerdown=e=>{cursor=clip((e.clientX-el.getBoundingClientRect().left-57)/(el.clientWidth-70)*2.8-.8);render()};
 el.onkeydown=e=>{
   if(e.key==='ArrowRight'||e.key==='ArrowLeft'){
     e.preventDefault();const dt=id==='trace' ? .02 : .04;
     cursor=clip((Math.round((cursor+.8)/dt)+(e.key==='ArrowRight'?1:-1))*dt-.8);render();
   }
 };
}
window.addEventListener('resize',render);
update();
</script></body></html>"""


if __name__ == '__main__':
    path = ROOT/'Transfer-Explorer.html'
    path.write_text(HTML.replace('__ARCHIVE__',build()),encoding='utf-8')
    print(path,path.stat().st_size)
