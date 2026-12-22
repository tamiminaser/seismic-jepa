"""Build an offline, multi-seed explorer for the 1D and 1E forecasts on the R series."""
import base64
import json
from pathlib import Path

import numpy as np
from cases_multi import TEST, shot

HERE = Path(__file__).resolve().parent
RESULTS = HERE / 'results'
ARMS = ('jepa', 'direct', 'frozen', 'free', 'state', 'plain', 'fixed')
SEEDS = (17, 43, 83)


def ratio(e, a=0, b=100):
    ref, _, err = e[:, a:b].sum(axis=1)
    if ref <= 0:
        raise ValueError('No reference motion in this interval')
    return float(100*np.sqrt(err / ref))


def summary(e):
    if e.shape != (3, 100) or not np.isfinite(e).all() or (e < 0).any():
        raise ValueError('Bad energy record')
    return dict(full=ratio(e), tail=ratio(e, 80),
                curve=[ratio(e, a, a+4) for a in range(40, 100, 4)])


def binary(x, shape):
    if x.shape != shape or not np.isfinite(x).all():
        raise ValueError(f'Expected finite data with shape {shape}')
    return base64.b64encode(x.astype('<f4', copy=False).tobytes()).decode('ascii')


def samples(section, gather):
    if gather.shape != (200, 96):
        raise ValueError('Expected the entire 200-sample receiver line')
    return dict(section=binary(section, (39, 48)), gather=binary(gather[160:], (40, 96)))


def collect(data, old):
    records = {}
    for key in TEST:
        q = shot(key)
        vp, vs, rho = q.table[0, :3]
        ref = data[key+'_reference']
        d = dict(xyz=list(map(int, q.xyz_m)), vp=int(vp), vs=int(vs), rho=int(rho), hz=float(q.hz),
                 ref=samples(data[key+'_section'], ref), runs={})
        ref_tail = ref[160:].astype(float)
        norm = np.linalg.norm(ref_tail)
        if not norm > 0:
            raise ValueError(f'Missing late reference on {key}')
        for seed in SEEDS:
            b = old[f'{key}_jepa_{seed}_vol'].astype(float)
            run = d['runs'][str(seed)] = dict(old=summary(b))
            for arm in ARMS:
                tag = f'{key}_{arm}_{seed}'
                e = data[tag+'_vol'].astype(float)
                np.testing.assert_allclose(b[0], e[0], rtol=1.e-8, atol=1.e-14)
                v = data[tag+'_gather']
                line = np.linalg.norm(v[160:].astype(float) - ref_tail)/norm
                run[arm] = dict(**summary(e), **samples(data[tag+'_section'], v),
                                line=float(100*line))
        records[key] = d
    return records


HTML = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Multiscale forecasts · Seismic JEPA</title>
<style>
*{box-sizing:border-box} :root{--ink:#123343;--text:#344f5e;--sub:#53707e;--rule:#cbd8dc;--new:#007967;--old:#9a542e;--mist:#eff5f5;--paper:#fff;--axis:#54717c}
body{margin:0;color:var(--ink);background:#edf3f3;font:15px/1.5 -apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif;font-variant-numeric:tabular-nums}
main,header>div,footer{width:min(1190px,94%);margin:auto}header{background:#102f40;color:white}
header>div{padding:24px 0 25px;display:flex;justify-content:space-between;align-items:end;flex-wrap:wrap;gap:22px}
h1,h2,h3,p{margin:0}h1{font-size:clamp(26px,3vw,38px);letter-spacing:-1.1px;line-height:1.1;margin:8px 0 7px;font-weight:650}
h2{font-size:21px;font-weight:650;letter-spacing:-.4px}h3{font-weight:600;font-size:15px}
header p{font-size:14px;color:#cedfe3}.over,label small{font-size:11px;display:block;text-transform:uppercase;font-weight:650;letter-spacing:1.6px;color:#a0d9d2}
.over:before{content:"";display:inline-block;width:21px;height:3px;vertical-align:middle;background:#64d4bc;margin-right:10px}
.controls,.actions,.legend,.legend>span,.bar,.pick{display:flex;align-items:center;flex-wrap:wrap;gap:10px}
.bar{justify-content:space-between;row-gap:7px}.controls small{margin-bottom:5px}select,button{color:var(--ink);padding:7px 12px;background:white;border:1px solid #c1d2d6;border-radius:6px;font-size:14px;font-family:inherit;font-weight:550;cursor:pointer}
header select{font-size:16px;padding:9px 13px}button:hover{background:#e4f1ef}select:focus-visible,button:focus-visible,input:focus-visible,canvas:focus-visible{outline:3px solid #e3a035;outline-offset:3px}
#meta{display:flex;justify-content:space-between;gap:6px 15px;flex-wrap:wrap;font-size:13px;padding:13px 2px;color:var(--text)}#meta b{color:var(--ink)}
.card{padding:22px 26px;background:white;border:1px solid #d4e0e3;border-radius:11px;margin-bottom:15px}
.cards{display:grid;grid-template-columns:repeat(4,1fr);padding:18px 5px}
.stat{padding:0 19px;border-right:1px solid var(--rule)}.stat:last-child{border:none}
.stat span{display:block;color:var(--sub);font-size:13px}.stat b{font-size:clamp(22px,2.5vw,32px);font-weight:600;letter-spacing:-.6px}.focus b{color:var(--new)}
.note,.fieldcap{font-size:13px;color:var(--sub)}.note{margin-top:5px}.legend{font-size:13px;gap:17px;color:var(--text)}.legend span{gap:6px}
.key{display:inline-block;height:3px;width:19px;background:var(--new)}.old{background:var(--old)}.fd{background:#304b84}.tail{height:12px;background:#fae9d8;border:1px solid #edd5bc}
.chart{display:block;width:100%;height:213px;margin-top:9px}.grid{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:24px;margin:14px 0 0}
.plate{width:100%;position:relative;overflow:hidden;line-height:0;border:1px solid var(--rule);border-radius:4px}
.plate canvas{width:100%;height:auto;image-rendering:auto}.selector{cursor:crosshair;touch-action:pan-y}
.cursor{position:absolute;top:0;bottom:0;width:1px;background:#101f2e;box-shadow:0 0 0 1px #fff9;pointer-events:none}
.cursor:before{content:"";position:absolute;left:-4px;top:0;width:0;height:0;border:5px solid transparent;border-top-color:#101f2e}
.figure h3{margin:0 0 6px}.ticks{font-size:11px;display:flex;justify-content:space-between;padding-top:3px;color:var(--axis)}
.rule{height:1px;background:var(--rule);margin:17px 0}
.scale{display:inline-flex;align-items:center;gap:7px;font-size:12px;color:var(--text)}
.swatch{width:103px;height:9px;border-radius:4px;background:linear-gradient(90deg,#155490,#f9fbfb,#bf461e)}
.actions{font-size:13px}.actions select{padding:5px 9px}.pick input{width:min(34vw,325px);accent-color:var(--new)}.pick output{font-weight:600;font-size:15px}
#trace{height:176px}details{font-size:14px;color:var(--text)}details p{margin-top:10px}
summary{font-size:15px;font-weight:600;color:var(--ink);cursor:pointer}footer{padding:4px 0 25px;color:var(--sub);font-size:12px}
#errors{cursor:crosshair;touch-action:pan-y}
.chartfoot{margin-top:9px;background:var(--mist);border-radius:6px;padding:9px 13px;font-size:13px;font-weight:550}
.chartfoot input{accent-color:var(--new);cursor:pointer}
.chartfoot .zoom{display:flex;align-items:center;gap:5px}
.chartfoot #window{width:clamp(130px,22vw,250px)}
#inspect{font-variant-numeric:tabular-nums}
.residual{background:#984568}#residual{height:110px;margin-top:1px}
.scroll{overflow-x:auto;margin-top:15px}
table{border-collapse:collapse;width:100%;text-align:right;font-size:14px;white-space:nowrap}
th,td{border-bottom:1px solid #e6eeee;padding:6px 10px}
th:first-child{text-align:left;position:sticky;left:0;background:white}
thead th{font-size:12.5px;color:var(--text);padding-bottom:11px}
tbody tr.selected,tbody tr.selected th{background:#edf5f5}
tbody td:nth-child(2){color:#88421b}
td button{background:transparent;border:none;margin:0;padding:5px 0;font-weight:500;min-width:78px;text-align:right;border-radius:4px;font-variant-numeric:tabular-nums}
td button:hover{background:transparent;text-decoration:underline}
td button[aria-pressed=true]{color:var(--new);font-weight:750;text-decoration:underline;text-underline-offset:4px}
tfoot tr,tfoot th:first-child{background:#13394b;color:white}
tfoot th,tfoot td{padding-block:10px;font-weight:650}
@media(max-width:830px){.grid{gap:12px}.card{padding:15px}.cards{padding:14px 0}.stat{padding:0 11px}.legend{gap:10px}.stat span{font-size:12px}.stat b{font-size:23px}}
@media(max-width:650px){.grid{grid-template-columns:1fr;gap:17px}.cards{grid-template-columns:repeat(2,1fr);row-gap:14px}.stat:nth-child(2){border:none}.stat b{font-size:25px}.pick{width:100%}.pick input{flex:1}.chart{height:191px}.bar{align-items:start}header>div{padding:19px 0}header select{padding:8px;font-size:15px}.swatch{width:86px}.chartfoot #window{width:100%}.chartfoot #inspect{width:100%}.controls{gap:8px}#residual{height:94px}h2{font-size:19px}}
</style></head><body>
<header><div>
<section><div class="over">Seismic JEPA &nbsp; / &nbsp; Milestone 1E</div><h1>Multiscale wave propagation</h1>
<p>3D elastic displacement &nbsp;·&nbsp; 80, 160, 320 and 640 ms prediction horizons</p></section>
<div class="controls">
<label><small>Shot</small><select id="shot"></select></label>
<label><small>1E model</small><select id="arm">
<option value="jepa">JEPA</option><option value="direct">Direct prediction</option>
<option value="frozen">Frozen targets</option><option value="free">No consistency</option>
<option value="state">State only</option><option value="plain">Unprojected</option>
<option value="fixed">POD messages</option></select></label>
<label><small>Seed</small><select id="seed"><option>17</option><option>43</option><option>83</option></select></label></div>
</div></header>
<main id="view">
<div id="meta"></div>
<section class="card cards" aria-label="Relative L2 errors" aria-live="polite">
<div class="stat"><span>Full 3D error</span><b id="full"></b><span>−0.76 to +3.20 s</span></div>
<div class="stat focus"><span>Late 3D error</span><b id="vLate"></b><span id="delta"></span></div>
<div class="stat"><span>1D JEPA</span><b id="oldLate"></b><span>Late 3D · Same seed</span></div>
<div class="stat"><span>Late receiver error</span><b id="lLate"></b><span>Vertical · 96 receivers</span></div>
</section>
<section class="card">
<div class="bar"><h2>Wavefield error over time</h2>
<div class="legend"><span><i class="key"></i><span class="choice"></span></span><span><i class="key old"></i>1D JEPA</span><span><i class="key tail"></i>After +2.40 s</span></div></div>
<p class="note">Relative L₂ error across all three components and 89,856 sites in each 160 ms window. The shaded interval covers the final 0.80 s.</p>
<canvas class="chart" id="errors" role="img" aria-label="Relative 3D error over time"></canvas>
<div class="bar chartfoot">
<label class="zoom"><input type="checkbox" id="zoom"> Late interval only</label>
<output id="inspect" for="window"></output>
<input type="range" min="0" max="14" step="1" value="12" id="window" aria-label="Inspect a 160 ms window">
</div>
<p class="note" id="handoff"></p>
</section>
<section class="card">
<div class="bar"><h2>Vertical motion at +2.80 s</h2><div class="actions">
<span class="scale">Negative <i class="swatch"></i> Positive</span>
<label>Residual gain <select id="gain"><option value="1">1×</option><option value="2">2×</option><option value="5">5×</option></select></label>
</div></div>
<p class="note">An x–z section at y = 1,536 m. Depth increases downward from 64 to 2,496 m. Horizontal distance is in metres.</p>
<div class="grid" id="sections"></div>
<div class="rule"></div>
<h2>Late receiver gathers</h2>
<p class="note">Time increases downward from +2.42 to +3.20 s. Select a receiver in any panel to inspect its trace.</p>
<div class="grid" id="gathers"></div>
<p class="note">Each row of panels shares the FD peak as its color limit. Residuals are predictions minus FD. Display gain affects the residual images only. Values beyond the color limits saturate.</p>
<div class="rule"></div>
<div class="bar"><div class="pick"><output for="receiver" id="station"></output>
<input type="range" min="0" max="95" value="48" id="receiver" aria-label="Receiver index">
<button type="button" id="peak">Strongest trace</button></div>
<div class="legend"><span><i class="key fd"></i>FD</span><span><i class="key"></i><span class="choice"></span></span>
<span><i class="key residual"></i>Residual</span></div></div>
<canvas class="chart" id="trace" role="img" aria-label="Signed vertical receiver traces"></canvas>
<canvas class="chart" id="residual" role="img" aria-label="Trace residual on the same time and amplitude scales"></canvas>
<p class="note" id="traceNote"></p>
</section>
<section class="card">
<div class="bar"><h2>Which methods preserve late motion?</h2>
<span class="note">3D error · Lower is better</span></div>
<p class="note">Cells show mean errors across the three seeds for each shot after +2.40 s. Select a 1E value to inspect that shot and method above. The seed selector applies to the plots.</p>
<div class="scroll"><table id="comparison">
<thead><tr><th scope="col">Shot</th><th scope="col">1D JEPA</th><th scope="col">1E JEPA</th>
<th scope="col">Direct prediction</th><th scope="col">Frozen targets</th>
<th scope="col">No consistency</th><th scope="col">State only</th>
<th scope="col">Unprojected</th><th scope="col">POD messages</th></tr></thead>
<tbody id="scores"></tbody>
<tfoot id="medians"></tfoot>
</table></div>
<p class="note">Each column ends with the median of eight shot means. The late accuracy goal is 3% or less for both the volume and the vertical line on every shot. This table shows volume errors only.</p>
</section>
<details class="card"><summary>How to read this comparison</summary>
<p>The 1E experiment asks whether learning at multiple time scales helps preserve weak arrivals. Compare JEPA with No consistency to test the contribution of matching predictions over different intervals. Compare JEPA with Frozen targets to examine the effect of updating the teacher. State only omits the auxiliary predictions. Unprojected uses all 32 motion coordinates in the auxiliary loss. POD messages uses fixed proper orthogonal decomposition coefficients for neighbor exchange. The orange curve shows the previous 1D JEPA model on the same test input.</p>
<p>All eight shots are held out. They share the same measurement geometry. A 32 m finite-difference (FD) simulation in a homogeneous isotropic solid provides the reference. The sampled 3D volume contains 39 × 48 × 48 sites and three displacement components at 40 ms intervals. The gather contains 96 vertical traces at 20 ms intervals, at y = 1,536 m and depth 160 m.</p>
<p>The change from 1D is shown in percentage points (pp). Each percentage divides the L₂ norm of the signed residual by the corresponding reference norm. A silent prediction scores 100%. Early arrivals have greater amplitude, so errors over the full record can obscure weak late motion. The full time plot begins after +0.80 s. Each point combines four frames and sits at the mean of their sample times. Trace overlays use recorded physical time without fitting an amplitude or delay.</p>
<p>The +2.40 s marker is a common physical-time cutoff. The training clock scales with shear speed. Every late sample displayed here falls beyond training for this shot. The four summary values and all plots use the selected shot and seed. The table summarizes all 24 shot and seed combinations for each model.</p></details>
</main>
<footer>Seismic forward modeling &nbsp;·&nbsp; Offline experiment viewer &nbsp;·&nbsp; Milestone 1E</footer>
<script>
'use strict';
const DATA=__RECORDS__, $=s=>document.getElementById(s);
const pct=v=>v.toFixed(2)+'%', fmt=v=>v.toLocaleString('en-US'), green='#007967', rust='#9a542e', blue='#304b84';
function decode(s){
 const raw=atob(s), buff=new ArrayBuffer(raw.length), view=new DataView(buff);
 for(let i=0;i<raw.length;i++)view.setUint8(i,raw.charCodeAt(i));
 return Float32Array.from({length:raw.length/4},(_,i)=>view.getFloat32(4*i,true));
}
function row(id,limit){
 for(let i=0;i<3;i++){
  const fig=document.createElement('div');fig.className='figure';
  fig.innerHTML='<h3></h3><div class="plate"><canvas role="img"></canvas></div><div class="ticks"><span>0</span><span>'+fmt(limit/2)+' m</span><span>'+fmt(limit)+' m</span></div>';
  $(id).append(fig);
 }
}
row('sections',3008);row('gathers',3040);
for(const key of Object.keys(DATA))$('shot').add(new Option(key,key));
function paint(canvas,values,w,h,peak,gain){
 canvas.width=w;canvas.height=h;
 const ctx=canvas.getContext('2d'),im=ctx.createImageData(w,h);
 values.forEach((v,i)=>{
   const t=Math.min(Math.abs(v)*gain/peak,1), col=v<0?[21,84,144]:[191,70,30];
   for(let c=0;c<3;c++)im.data[i*4+c]=Math.round((c?251:249)*(1-t)+col[c]*t);
   im.data[i*4+3]=255;
 });
 ctx.putImageData(im,0,0);
}
function maximum(a){return a.reduce((s,v)=>Math.max(s,Math.abs(v)),1e-30)}
let record,pred,prior,truth,guess;
function field(id,key,w,h){
 const gain=+$('gain').value, val=decode(record.ref[key]), model=decode(pred[key]);
 const slices=[val,model,model.map((v,i)=>v-val[i])],peak=maximum(val);
 const labels=['Finite difference','Prediction','Residual · '+gain+'×'];
 Array.from($(id).children).forEach((fig,i)=>{
   const c=fig.querySelector('canvas');
   fig.querySelector('h3').textContent=labels[i];
   c.setAttribute('aria-label',labels[i]+' '+key);
   paint(c,slices[i],w,h,peak,i===2?gain:1);
 });
 if(key==='gather'){truth=val;guess=model}
}
for(const c of $('gathers').querySelectorAll('canvas')){
 c.className='selector';const marker=document.createElement('i');marker.className='cursor';c.parentElement.append(marker);
 const pick=e=>{
  const rect=c.getBoundingClientRect();$('receiver').value=Math.max(0,Math.min(95,Math.floor(96*(e.clientX-rect.left)/rect.width)));trace();
 };
 c.addEventListener('pointerdown',pick);
 c.addEventListener('pointermove',e=>{if(e.buttons===1)pick(e)});
}
function chart(id,lines,xrange,yrange,xticks,yticks,formatY){
 const c=$(id),w=c.clientWidth,h=c.clientHeight,dpr=window.devicePixelRatio||1;
 if(!w||!h)return;
 c.width=Math.round(w*dpr);c.height=Math.round(h*dpr);
 const ctx=c.getContext('2d');ctx.scale(dpr,dpr);
 const left=49,right=w-24,top=15,bottom=h-28;
 const x=v=>left+(right-left)*(v-xrange[0])/(xrange[1]-xrange[0]);
 const y=v=>bottom-(bottom-top)*(v-yrange[0])/(yrange[1]-yrange[0]);
 ctx.font='12px -apple-system,BlinkMacSystemFont,Arial,sans-serif';ctx.lineWidth=1;
 if(id==='errors'){
   ctx.fillStyle='#fff0e3';ctx.fillRect(x(2.4),top,right-x(2.4),bottom-top);
   ctx.strokeStyle='#adbac0';ctx.setLineDash([4,4]);ctx.beginPath();
   const a=x(1.6*1700/record.vs);if(a>=left&&a<=right){ctx.moveTo(a,top);ctx.lineTo(a,bottom);ctx.stroke()}ctx.setLineDash([]);
   const mark=x(.9+.16*(+$('window').value));
   ctx.strokeStyle='#435c67';ctx.beginPath();ctx.moveTo(mark,top);ctx.lineTo(mark,bottom);ctx.stroke();
 }
 ctx.textAlign='right';ctx.textBaseline='middle';
 for(const tick of yticks){
   ctx.strokeStyle=tick===0?'#98adb5':'#d6e1e4';ctx.beginPath();ctx.moveTo(left,y(tick));ctx.lineTo(right,y(tick));ctx.stroke();
   ctx.fillStyle='#476373';ctx.fillText(formatY(tick),left-7,y(tick));
 }
 ctx.textAlign='center';ctx.textBaseline='top';
 xticks.forEach((tick,i)=>{
   if(w<430&&i%2&&i!==xticks.length-1)return;
   ctx.fillText(tick.toFixed(1)+' s',x(tick),bottom+9);
 });
 for(const [points,color] of lines){
   ctx.beginPath();ctx.lineWidth=2.2;ctx.strokeStyle=color;ctx.fillStyle=color;ctx.lineJoin='round';
   points.forEach(([a,b],i)=>{if(i)ctx.lineTo(x(a),y(b));else ctx.moveTo(x(a),y(b))});ctx.stroke();
   if(id==='errors')for(const [a,b] of points){ctx.beginPath();ctx.arc(x(a),y(b),2.85,0,Math.PI*2);ctx.fill()}
 }
}
function errors(){
 const late=$('zoom').checked,start=late?10:0;
 $('window').min=start;
 const curves=[prior.curve,pred.curve].map(values=>values.slice(start));
 const cap=Math.max(5,Math.ceil(Math.max(...curves.flat())/5)*5);
 const line=values=>values.map((v,i)=>[.9+.16*(i+start),v]);
 chart('errors',[[line(curves[0]),rust],[line(curves[1]),green]],late?[2.4,3.2]:[.8,3.2],[0,cap],
       late?[2.4,2.6,2.8,3,3.2]:[.8,1.2,1.6,2,2.4,2.8,3.2],[0,cap/4,cap/2,cap*.75,cap],t=>t+'%');
 $('errors').setAttribute('aria-label','3D error in 160 ms windows. 1D JEPA '+curves[0].map(pct).join(', ')+'. Selected method '+curves[1].map(pct).join(', '));
 const i=+$('window').value,t=.8+.16*i;
 $('inspect').textContent='(+'+t.toFixed(2)+', +'+(t+.16).toFixed(2)+'] s   ·   1D JEPA '+pct(prior.curve[i])+'   ·   1E '+pct(pred.curve[i]);
}
function pickWindow(e){
 const rect=$('errors').getBoundingClientRect(), late=$('zoom').checked;
 const t=(late?2.4:.8)+(e.clientX-rect.left-49)/(rect.width-73)*(late ? .8 : 2.4);
 $('window').value=Math.max(late?10:0,Math.min(14,Math.round((t-.9)/.16)));
 errors();
}
$('errors').addEventListener('pointerdown',pickWindow);
$('errors').addEventListener('pointermove',e=>{if(e.buttons===1)pickWindow(e)});
$('window').addEventListener('input',errors);
$('zoom').onchange=()=>{if($('zoom').checked&&+$('window').value<10)$('window').value=10;errors()};
function trace(){
 const r=+$('receiver').value;
 $('station').textContent='Receiver '+(r+1)+'  ·  x = '+fmt(32*r)+' m';
 $('gathers').querySelectorAll('.cursor').forEach(m=>m.style.left=((r+.5)/96*100)+'%');
 const samples=s=>Array.from({length:40},(_,i)=>s[96*i+r]),a=samples(truth),b=samples(guess);
 const diff=b.map((v,i)=>v-a[i]);
 const norm=Math.max(maximum(a),maximum(b),maximum(diff));
 const points=s=>s.map((v,i)=>[2.42+i*.02,v/norm]);
 chart('trace',[[points(a),blue],[points(b),green]],[2.4,3.2],[-1.08,1.08],
    [2.4,2.6,2.8,3,3.2],[-1,-.5,0,.5,1],v=>v.toFixed(1));
 chart('residual',[[points(diff),'#984568']],[2.4,3.2],[-1.08,1.08],
    [2.4,2.6,2.8,3,3.2],[-1,0,1],v=>v.toFixed(1));
 const ref2=a.reduce((m,v)=>m+v*v,0),res2=b.reduce((m,v,i)=>m+(v-a[i])**2,0);
 $('traceNote').textContent='Trace error '+(ref2?pct(100*Math.sqrt(res2/ref2)):'undefined')+' · The upper plot overlays FD and predicted traces. The lower plot shows their signed residual. All three share one peak normalization and the same time axis relative to the source peak.';
}
function strongest(){
 let high=-1,idx=0;
 for(let r=0;r<96;r++){
   let sum=0;for(let i=0;i<40;i++)sum+=truth[i*96+r]**2;
   if(sum>high){idx=r;high=sum}
 }
 $('receiver').value=idx;trace();
}
function update(reset){
 record=DATA[$('shot').value];const run=record.runs[$('seed').value];pred=run[$('arm').value];prior=run.old;
 const diff=pred.tail-prior.tail;
 $('delta').textContent=(diff>0?'+':'')+diff.toFixed(2)+' pp vs 1D JEPA';
 document.querySelectorAll('#scores tr').forEach(row=>row.classList.toggle('selected',row.dataset.shot===$('shot').value));
 document.querySelectorAll('#scores button').forEach(b=>b.setAttribute('aria-pressed',String(b.dataset.shot===$('shot').value&&b.dataset.arm===$('arm').value)));
 const label=$('arm').selectedOptions[0].textContent;
 document.querySelectorAll('.choice').forEach(s=>s.textContent=label);
 $('meta').innerHTML='<span><b>Source</b> ('+record.xyz.map(fmt).join(', ')+') m</span><span><b>Vp</b> '+fmt(record.vp)+' m/s</span><span><b>Vs</b> '+fmt(record.vs)+' m/s</span><span><b>Density</b> '+fmt(record.rho)+' kg/m³</span><span><b>Peak</b> '+record.hz.toFixed(2)+' Hz</span>';
 $('full').textContent=pct(pred.full);$('vLate').textContent=pct(pred.tail);$('oldLate').textContent=pct(prior.tail);$('lLate').textContent=pct(pred.line);
 $('handoff').textContent='The source model hands off to local prediction at +'+(1.6*1700/record.vs).toFixed(3)+' s (dashed line on the full plot). The last training time maps to +'+(2.4*1700/record.vs).toFixed(3)+' s at this shear speed.';
 field('sections','section',48,39);field('gathers','gather',96,40);errors();
 if(reset)strongest();else trace();
}
$('receiver').addEventListener('input',trace);$('peak').onclick=strongest;
function compare(){
 const arms=['old','jepa','direct','frozen','free','state','plain','fixed'];
 const values=arms.map(()=>[]);
 for(const [shot,entry] of Object.entries(DATA)){
  const tr=document.createElement('tr');tr.dataset.shot=shot;
  const title=document.createElement('th');title.scope='row';title.textContent=shot;tr.append(title);
  const runs=Object.values(entry.runs);
  arms.forEach((arm,i)=>{
   const mean=runs.reduce((s,a)=>s+a[arm].tail,0)/runs.length;
   values[i].push(mean);
   const td=document.createElement('td');
   if(arm==='old'){td.textContent=pct(mean)}
   else{
    const b=document.createElement('button');b.dataset.shot=shot;b.dataset.arm=arm;
    b.textContent=pct(mean);b.setAttribute('aria-label',shot+' '+$('arm').options[i-1].textContent+' '+pct(mean));
    b.onclick=()=>{$('shot').value=shot;$('arm').value=arm;update(true);$('shot').focus()};
    td.append(b);
   }
   tr.append(td);
  });
  $('scores').append(tr);
 }
 const summary=document.createElement('tr');summary.innerHTML='<th scope="row">Median</th>';
 for(const v of values){
   v.sort((x,y)=>x-y);
   const td=document.createElement('td');td.textContent=pct((v[Math.floor((v.length-1)/2)]+v[Math.floor(v.length/2)])/2);summary.append(td);
 }
 $('medians').append(summary);
}
compare();
$('seed').onchange=()=>update(false);
$('shot').onchange=()=>update(true);$('arm').onchange=()=>update(false);$('gain').onchange=()=>update(false);
window.addEventListener('resize',()=>{errors();trace()});
update(true);
</script></body></html>"""


def render(records):
    return HTML.replace('__RECORDS__', json.dumps(records, allow_nan=False, separators=(',', ':')))


if __name__ == '__main__':
    with np.load(RESULTS / 'observations.npz') as data, np.load(RESULTS / 'prior.npz') as old:
        body = render(collect(data, old))
    path = HERE / 'Multiscale-Explorer.html'
    path.write_text(body, encoding='utf-8')
    print('Wrote', path.name, len(body.encode('utf-8')), 'bytes')
