'use strict';
const $ = id => document.getElementById(id);
const pct = x => (100*x).toFixed(3)+'%';
const clamp = (v,a,b) => Math.min(b,Math.max(a,v));
const timeAt = i => ((840+40*i)/1000).toFixed(2);
const amp = x => x.toPrecision(4);
const minSpeed = data.minSpeed || 1280;
const colors = ['#bccabf','#5f97b5','#51ccba','#cead7c','#386a91','#f49253','#b7adcb','#627095','#344b64','#f4f8fd'];
const src = {x:'X force',y:'Y force',z:'Vertical force',e:'Radial source'};
const names = {N1:'Reserved salt',N2:'Reserved fold',N3:'Reserved faults',Custom:'Custom sector'};
const layouts = ['Salt basin','Faulted basin','Folded layers'];
const methods = {learned_detail:'Fitted + detail', fixed_detail:'Fixed + detail', learned:'Fitted', fixed:'Fixed', zero:'No correction'};
let run, images, rock, active, sequence=0, timer, limits, buttons=[], comparisons;

function title(k) {
  const a=data.shots[k].params;
  const geology=names[k] || layouts[(Number(k.slice(1))-1)%3];
  return k+' · '+geology+' · '+a[7]+' Hz';
}
function options(records) {
  return Object.entries(records).map(([id,label])=>'<option value="'+id+'">'+label+'</option>').join('');
}
function rangeLabel(id,desc) {
  $(id).setAttribute('aria-valuetext',desc);
}
async function unpack(raw,A,n) {
  const blob=new Blob([Uint8Array.from(atob(raw),c=>c.charCodeAt(0))]);
  const stream=blob.stream().pipeThrough(new DecompressionStream('gzip'));
  const data=new A(await new Response(stream).arrayBuffer());
  if(data.length!==n) throw Error('Unexpected field dimensions.');
  return data;
}

function pixel(a,b,t) {
  return a.map((v,i)=>Math.round(v+(b[i]-v)*t));
}
const mid=[249,248,243], red=[183,47,18], blue=[16,70,124];
function heat(id,arr,n,m,peak,time=-1,rx=-1) {
  const canvas=$(id),ctx=canvas.getContext('2d'),pic=document.createElement('canvas');
  pic.width=n;
  pic.height=m;
  const c=pic.getContext('2d'),im=c.createImageData(n,m);
  for(let i=0;i<n*m;i++) {
    const val=arr[i]/peak,t=Math.min(1,Math.abs(val)),tone=val<0?blue:red;
    for(let j=0;j<3;j++) im.data[i*4+j]=mid[j]+(tone[j]-mid[j])*t;
    im.data[i*4+3]=255;
  }
  c.putImageData(im,0,0);
  ctx.imageSmoothingEnabled=false;
  ctx.drawImage(pic,0,0,canvas.width,canvas.height);
  if(time>=0) {
    const x=(rx+.5)*canvas.width/n, y=(time+.5)*canvas.height/m;
    ctx.fillStyle='#142b4299';
    ctx.fillRect(0,y-1,canvas.width,2);
    ctx.fillRect(x-1,0,2,canvas.height);
    ctx.strokeStyle='white';ctx.lineWidth=2;ctx.strokeRect(x-4,y-4,8,8);
  }
}

function cube() {
  if(!rock) return;
  const ctx=$('cube').getContext('2d'), z0=+$('depth').value, deg=+$('az').value, prop=+$('layer').value;
  rangeLabel('depth',z0*32+' m');
  rangeLabel('az',deg+'°');
  $('depthLabel').textContent=(z0*32)+' m';
  $('angleLabel').textContent=deg+'°';
  ctx.clearRect(0,0,860,690);
  const a=deg*Math.PI/180,c=Math.cos(a),s=Math.sin(a);
  const point=(x,y,z)=>[430+5.55*((x-48)*c-(y-48)*s),345+2.52*((x-48)*s+(y-48)*c)+4.10*(z-40)];
  const value=k=>data.rocks[k][prop],v=data.rocks.map((_,k)=>+value(k)),lo=Math.min(...v),hi=Math.max(...v);
  const palette=colors.map((color,k)=>prop===0?color:'rgb('+pixel([52,116,160],[252,194,93],(v[k]-lo)/(hi-lo))+')');
  const rockId=(x,y,z)=>rock[x+96*(y+96*z)];
  function face(origin,endU,endV,h,getter,shade) {
    const pic=document.createElement('canvas');
    pic.width=96;pic.height=h;
    const pen=pic.getContext('2d');
    for(let j=0;j<h;j++) for(let i=0;i<96;i++) {
      pen.fillStyle=palette[getter(i,j)]; pen.fillRect(i,j,1,1);
    }
    const [x,y]=origin;
    ctx.save();
    ctx.transform((endU[0]-x)/96,(endU[1]-y)/96,(endV[0]-x)/h,(endV[1]-y)/h,x,y);
    ctx.imageSmoothingEnabled=false;ctx.drawImage(pic,0,0);
    ctx.fillStyle='rgba(5,28,51,'+shade+')';ctx.fillRect(0,0,96,h);
    ctx.strokeStyle='#ffffff77';ctx.lineWidth=.28;ctx.strokeRect(0,0,96,h);ctx.restore();
  }
  const X=s>0?96:0,Y=c>0?96:0;
  face(point(0,Y,z0),point(96,Y,z0),point(0,Y,80),80-z0,(x,k)=>rockId(x,Y?95:0,k+z0),.06);
  face(point(X,0,z0),point(X,96,z0),point(X,0,80),80-z0,(y,k)=>rockId(X?95:0,y,k+z0),.26);
  face(point(0,0,z0),point(96,0,z0),point(0,96,z0),96,(x,y)=>rockId(x,y,z0),0);
  const [sx,sy]=run.params.slice(4,6);
  const line=(y,dash,stroke)=>{
    ctx.strokeStyle=stroke;ctx.lineWidth=3;ctx.setLineDash(dash);
    ctx.beginPath();ctx.moveTo(...point(.5,y+.5,z0));ctx.lineTo(...point(95.5,y+.5,z0));ctx.stroke();ctx.setLineDash([]);
  };
  line(48,[],'#21edce');
  line(sy,[8,5],'#172d40');
  const [rx,ry]=point(+$('rx').value+.5,48.5,z0);
  ctx.strokeStyle='#13293c'; ctx.fillStyle='#21edce';
  ctx.fillRect(rx-10,ry-10,20,20);ctx.strokeRect(rx-10,ry-10,20,20);
  ctx.beginPath();ctx.arc(...point(sx+.5,sy+.5,z0),7,0,Math.PI*2);
  ctx.fillStyle='#ffbc36';ctx.fill();ctx.stroke();
  ctx.font='bold 23px system-ui';ctx.fillStyle='white';ctx.textAlign='center';
  ctx.fillText('X',...point(48,Y?104:-8,80));ctx.fillText('Y',...point(X?104:-8,48,80));
  $('key').innerHTML=palette.map((v,i)=>'<span><i style="background:'+v+'"></i>'+data.rocks[i][0]+(prop?' '+value(i):'')+'</span>').join('');
  $('unit').textContent=['','Vertical P speed in m/s','Vertical S speed in m/s','Density in kg/m³','ε · dimensionless','δ · dimensionless','γ · dimensionless'][prop];
}

function maxabs(arr) {
  let p=0;
  for(const v of arr) p=Math.max(p,Math.abs(v));
  return p;
}
function relative(a,b) {
  let diff=0, norm=0;
  for(let i=0;i<b.length;i++) {
    diff+=(a[i]-b[i])**2; norm+=b[i]**2;
  }
  return norm?diff**.5/norm**.5:NaN;
}
// Images store quantized vertical section residuals but full receiver gathers.
// Keep the two scales independent of the selected method and frame by default.
function sharedLimits(ims) {
  const result={};
  for(const field of ['line','plane']) {
    const ref=ims.reference[field];
    let peak=maxabs(ref), error=0;
    for(const [name,im] of Object.entries(ims)) if(name!=='reference') {
      const v=im[field];
      for(let i=0;i<v.length;i++) {
        const est=field==='line'?v[i]:ref[i]+v[i];
        peak=Math.max(peak,Math.abs(est));
        error=Math.max(error,Math.abs(est-ref[i]));
      }
    }
    result[field]={peak,error};
  }
  return result;
}
function drawTrace(frame,rx,ref,est) {
  const ctx=$('trace').getContext('2d');ctx.clearRect(0,0,1150,248);
  const xx=k=>55+1040*k/29;
  const pair=[ref,est].map(r=>Array.from({length:30},(_,k)=>r.line[96*k+rx]));
  const [a,b]=pair, M=maxabs(pair.flat())||1;
  ctx.fillStyle='#c8d5dc';ctx.fillRect(55,108,1040,2);
  ctx.fillStyle='#9db8bf';ctx.fillRect(xx(frame),5,2,210);
  ctx.textAlign='center';ctx.font='22px system-ui';ctx.fillStyle='#4b6379';
  for(const t of [0,4,9,14,19,24,29]) ctx.fillText(timeAt(t)+' s',xx(t),242);
  pair.forEach((arr,k)=>{
    ctx.beginPath();ctx.strokeStyle=k?'#d86529':'#154e82';ctx.lineWidth=k?3.3:5;
    ctx.setLineDash(k?[10,8]:[]);
    arr.forEach((v,i)=>ctx.lineTo(xx(i),109-v/M*100));ctx.stroke();
  });
  const err=relative(b,a);
  $('samples').textContent=timeAt(frame)+' s · FD '+amp(a[frame])+' · prediction '+amp(b[frame])+
    ' · residual '+amp(b[frame]-a[frame])+' a.u. · Trace error '+(Number.isFinite(err)?pct(err):'undefined (silent reference)');
  $('trace').setAttribute('aria-label','Vertical traces at X '+rx*32+' m. '+$('samples').textContent);
}

function show() {
  if(!images) return;
  const frame=+$('time').value,rx=+$('rx').value,key=$('method').value,sc=run.metrics[key];
  const line=$('field').value==='line',n=96,m=line?30:79,ref=images.reference,est=images[key];
  const a=line?ref.line:ref.plane.subarray(frame*n*m,(frame+1)*n*m);
  const diff=line?est.line.map((v,i)=>v-a[i]):est.plane.subarray(frame*n*m,(frame+1)*n*m);
  const b=line?est.line:a.map((v,i)=>v+diff[i]);
  const mode=$('scaling').value, pos=line?frame:-1;
  const shared=limits[line?'line':'plane'];
  const peak=(mode==='auto'?Math.max(maxabs(a),maxabs(b)):shared.peak)||1;
  const err=(mode==='raw'?peak:mode==='auto'?maxabs(diff):shared.error)||peak;
  $('fields').className='panels'+(line?' gather':'');
  heat('reference',a,n,m,peak,pos,rx);heat('forecast',b,n,m,peak,pos,rx);heat('diff',diff,n,m,err,pos,rx);
  $('err').textContent=pct(sc.volume);$('lineErr').textContent=pct(sc.line);$('ferr').textContent=pct(sc.curve[frame]);
  $('timeText').textContent=timeAt(frame)+' s';
  $('scale').textContent='X → 0–3.04 km · '+(line?'Time ↓ 0.84–2.00 s':'Depth ↓ 32–2,528 m')+' · ±'+amp(peak)+' a.u.';
  $('gain').textContent='Residual ±'+amp(err)+' a.u. · ×'+(peak/err).toFixed(1);
  $('rxLabel').textContent=rx*32+' m';
  rangeLabel('rx',rx*32+' m');rangeLabel('time',timeAt(frame)+' s');
  drawTrace(frame,rx,ref,est);
  for(const button of buttons) button.setAttribute('aria-pressed',String(button.dataset.id===key));
}

// Keep the controls in the DOM during playback so that keyboard focus survives.
function matrix() {
  const button=k=>'<td><button data-id="'+k+'" aria-label="'+methods[k]+' volume error '+pct(run.metrics[k].volume)+'">'+pct(run.metrics[k].volume)+'</button></td>';
  $('matrix').innerHTML='<table aria-label="Relative 3D displacement error"><tr><th scope="col">Reconstruction</th><th scope="col">None</th><th scope="col">Fixed weights</th><th scope="col">Fitted weights</th></tr>'+
    '<tr><th scope="row">Linear</th>'+button('zero')+button('fixed')+button('learned')+'</tr>'+
    '<tr><th scope="row">With detail</th><td>—</td>'+button('fixed_detail')+button('learned_detail')+'</tr></table>';
  buttons=$('matrix').querySelectorAll('button');
}
async function load() {
  stop();
  const k=$('shot').value,sel=data.shots[k],stamp=++sequence;
  $('name').textContent='Loading '+k+'…';
  $('how').disabled=$('csv').disabled=true;
  try {
    const r=await unpack(sel.rock,Uint8Array,96*96*80),ims={};
    await Promise.all(Object.entries(sel.images).map(async ([key,[s,u,v]])=>{
      const b=await unpack(u,Int16Array,30*79*96);
      ims[key]={plane:Float32Array.from(b,x=>x*s),line:await unpack(v,Float32Array,30*96)};
    }));
    if(stamp!==sequence) return;
    run=sel;active=k;rock=r;images=ims;limits=sharedLimits(images);
    const a=run.params;
    $('name').textContent=title(k);
    $('info').textContent=src[a[8]]+' · Source (X, Y, Z) = ('+a.slice(4,7).map(x=>x*32).join(', ')+') m';
    $('sampling').textContent=(minSpeed/(32*2.78*a[7])).toFixed(2)+' cells per shortest bulk S wavelength at '+(2.78*a[7]).toFixed(2)+' Hz';
    $('source').value=a[8];$('hz').value=String(a[7]);
    $('how').disabled=$('csv').disabled=false;
    matrix();cube();show();
  } catch(error) {
    if(stamp!==sequence) return;
    $('name').textContent='Could not load '+k;
    $('info').textContent='Open the complete file in a browser with gzip stream support. '+error.message;
    throw error;
  }
}

// These are recorded control runs. They always refer to R1, even in a custom viewer.
function comparisonList() {
  const views=[];
  if(data.grid && data.gridLine) {
    const [base,fine,fitted,half]=data.gridLine;
    const add=(id,title,a,b,label1,label2,field,design)=>{
      views.push({id,title:'R1 · '+title,a,b,label1,label2,field,design});
    };
    add('0','Refine space and time',base,fine,'32 m · 2.50 ms','16 m · 1.25 ms','base_fine','Both spacing and time step change.');
    add('-1','Halve time step',base,half,'2.50 ms','1.25 ms','base_halfdt','Both direct simulations use 32 m cells.');
    add('-2','Halve cell size',half,fine,'32 m','16 m','halfdt_fine','Both direct simulations use a 1.25 ms time step.');
    add('-3','Forecast vs 32 m',fitted,base,'Fitted + detail','Direct · 32 m','learned_base','The forecast and reference use 32 m cells. The comparison uses a subset of the full grid.');
    if(data.domainLines) {
      const [sponge,wideSponge,oneWay,wideOneWay]=data.domainLines;
      const extension='The boundary moves outward by 1.536 km on each side and at the base. Both runs use 32 m cells. This measures sensitivity to domain size, not an absolute reflection coefficient.';
      add('-5','Extend domain · one-way',oneWay,wideOneWay,'One-way · standard','One-way · extended','outgoing_extension',extension);
      add('-6','Extend domain · old sponge',sponge,wideSponge,'Sponge · standard','Sponge · extended','sponge_extension',extension);
    }
    add('-4','Forecast vs 16 m',fitted,fine,'Fitted + detail · 32 m','Direct · 16 m','learned_fine','This comparison includes the change of numerical grid and the prediction error.');
  }
  if(data.local) for(const f of [12,16]) {
    const cells=h=>(minSpeed/(2.78*f*h)).toFixed(2);
    views.push({id:String(f),title:'Local · '+f+' Hz',a:data.local['coarse'+f],b:data.local['fine'+f],
      label1:'8 m · 0.625 ms',label2:'4 m · 0.3125 ms',
      design:'Direct simulations only. At '+(2.78*f).toFixed(2)+' Hz, the 8 m control has '+cells(8)+' cells per shortest bulk S wavelength and the 4 m target has '+cells(4)+'.'});
  }
  return views;
}
function grid() {
  const v=comparisons.find(v=>v.id===$('freq').value);
  if(!v) return;
  const a=v.a.flat(),b=v.b.flat(),e=a.map((x,i)=>x-b[i]);
  const peak=Math.max(maxabs(a),maxabs(b))||1, residual=maxabs(e)||peak;
  const n=v.a[0].length,m=v.a.length;
  heat('gridA',a,n,m,peak);heat('gridB',b,n,m,peak);heat('gridC',e,n,m,residual);
  $('c1').textContent=v.label1;$('c2').textContent=v.label2;
  $('gridDesign').textContent=v.design;
  const where=v.field?'R1 salt shot at 1.6 Hz. ':'Separate shallow 384 × 384 × 640 m window through the channel margin. ';
  const extra=v.field?' The three-component difference on a common 64 m lattice is '+pct(data.grid.volume[v.field])+'.':'';
  $('gridText').textContent=where+'The vertical receiver gathers differ by '+pct(relative(a,b))+' relative to the second run.'+extra;
  $('gridCap').textContent=(v.field?'96 receivers · X 0–3,040 m · 0.84–2.00 s':'48 receivers · X 0–376 m · 0–300 ms')+
    ' · X increases to the right, time downward · Difference ×'+(peak/residual).toFixed(1);
}
function command() {
  const [w,t,f,c,x,y,z]=run.params;
  $('cmd').textContent='sh scale/build.sh\npython3 scale/src/custom.py --width '+w+' --throw '+t+' --fold '+f+' --channel '+c+
    ' --x '+32*x+' --y '+32*y+' --z '+32*z+' --source '+$('source').value+' --hz '+$('hz').value;
}
function csvText() {
  const method=$('method').value,rows=['time_s,x_m,y_m,z_m,reference_uz,forecast_uz,residual_uz'];
  images.reference.line.forEach((v,i)=>{
    const a=images[method].line[i];
    rows.push([timeAt(Math.floor(i/96)),32*(i%96),1536,160,v,a,a-v].join(','));
  });
  return rows.join('\n');
}
function stop() {
  clearInterval(timer);timer=null;$('play').textContent='▶ Play';
}
function step() {
  $('time').value=String((+$('time').value+1)%30);show();
}
function inspect(e) {
  if(!images||$('field').value!=='line') return;
  stop();
  const rect=e.currentTarget.getBoundingClientRect();
  $('rx').value=String(clamp(Math.floor((e.clientX-rect.left)*96/rect.width),0,95));
  $('time').value=String(clamp(Math.floor((e.clientY-rect.top)*30/rect.height),0,29));
  cube();show();
}
$('how').onclick=()=>{if(!run)return;stop();command();$('dialog').showModal()};
$('close').onclick=()=>$('dialog').close();
$('source').onchange=$('hz').onchange=command;
$('play').onclick=()=>{if(timer)return stop();timer=setInterval(step,230);$('play').textContent='Pause'};
$('step').onclick=()=>{stop();step()};
$('matrix').onclick=e=>{if(e.target.dataset.id){$('method').value=e.target.dataset.id;show()}};
for(const key of ['reference','forecast','diff']) $(key).onclick=inspect;
$('trace').onclick=e=>{
  stop();
  const b=$('trace').getBoundingClientRect();
  $('time').value=String(clamp(Math.round(((e.clientX-b.left)*1150/b.width-55)/1040*29),0,29));
  show();
};
$('csv').onclick=()=>{
  const el=document.createElement('a');
  el.href=URL.createObjectURL(new Blob([csvText()],{type:'text/csv'}));
  el.download=active+'-'+$('method').value+'.csv';el.click();
  setTimeout(()=>URL.revokeObjectURL(el.href),3000);
};
$('shot').innerHTML=options(Object.fromEntries(Object.keys(data.shots).map(k=>[k,title(k)])));
$('method').innerHTML=options(methods);
$('shot').onchange=()=>load().catch(()=>{});
$('time').oninput=()=>{stop();show()};
$('rx').oninput=()=>{cube();show()};
$('method').onchange=$('field').onchange=$('scaling').onchange=show;
$('az').oninput=$('depth').oninput=$('layer').onchange=cube;
let origin;
$('cube').onpointerdown=e=>{origin=[e.clientX,+$('az').value];$('cube').setPointerCapture(e.pointerId)};
$('cube').onpointermove=e=>{if(origin){$('az').value=((origin[1]+e.clientX-origin[0]+1260)%360)-180;cube()}};
$('cube').onlostpointercapture=()=>origin=null;
$('rocks').innerHTML='<table><tr><th>Unit</th><th>Vp₀ m/s</th><th>Vs₀ m/s</th><th>kg/m³</th><th>ε</th><th>δ</th><th>γ</th></tr>'+
  data.rocks.map(row=>'<tr>'+row.map(c=>'<td>'+c+'</td>').join('')+'</tr>').join('')+'</table>';
comparisons=comparisonList();
if(comparisons.length) {
  $('checks').hidden=false;
  $('freq').innerHTML=comparisons.map(v=>'<option value="'+v.id+'">'+v.title+'</option>').join('');
  $('freq').onchange=grid;
  grid();
}
const ready=load();
ready.catch(()=>{});
