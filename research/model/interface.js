const $=id=>document.getElementById(id);
const maps=[$('fd'),$('pred'),$('diff')],planes=['xz','yz','xy'];
let result,config,rx=30,ry=20,rz=15,playing=false,frame=17,stamp=0,anim,delay,job,revision=0;
let receiverGrid=40,azimuth=.68,elevation=.42,drag=null,active='default',memo=null;
const pct=x=>x==null?'—':x<1e-10?'< 10⁻⁸%':(100*x).toFixed(x<.001?6:x<.01?3:2)+'%';
const fmt=x=>x.toLocaleString('en-US');
const fill=s=>s.style.setProperty('--pct',100*(s.value-s.min)/(s.max-s.min)+'%');
const ix=()=>rx+(config.n+1)*(ry+(config.n+1)*rz);
const position=(x,y,z)=>[x,y,z].map(k=>Math.round(k*config.dx)).join(', ')+' m';
const isCube=()=>['cut','volume'].includes($('view').value);
const setCamera=()=>{azimuth=.68;elevation=.42;$('zoom').value=100;fill($('zoom'))};
const knobs=['speed','vs','eps','delta','gamma','other','vsB','epsB','deltaB','gammaB','freq'];
const experiments=['default','ps','null','sh','sh0'];
const labels={uz:'Z displacement',ux:'X displacement',uy:'Y displacement',div:'Divergence',curl:'Curl Y',mag:'Magnitude'};
function params(){
  const n=+$('size').value,dx=640/n;
  const [sx,sy,sz]=({default:[.5,.5,.375],center:[.5,.5,.5],shallow:[.5,.5,.25],side:[.25,.625,.375],ps:[.5,.5,.3125]})[$('shot').value].map(x=>Math.round(x*n));
  const p={n,dx,sx,sy,sz,depth:$('kind').value==='flat'?.625:.675,sigma:22,kind:$('kind').value,model:$('model').value,source:$('source').value};
  for(const id of knobs){
    const anis=/^(eps|delta|gamma)/.test(id);
    p[id]=+$(id).value/(anis?100:1);
    $(id+'Val').textContent=anis?p[id].toFixed(2):fmt(p[id])+(id==='freq'?' Hz':' m/s');
    fill($(id));
  }
  return p;
}
const guide={
 default:'Rotate the cube, then compare vertical displacement with divergence and curl.',
 ps:'An explosive source above a flat contrast. Inspect Curl Y at 240 ms, then select No interface.',
 null:'Same explosion and receiver in uniform rock. Check the much smaller curl amplitude on the trace.',
 sh:'Y force, 240 m along X. The transverse peak occurs at 176 ms. Compare with γ = 0.',
 sh0:'Same shot, γ = 0. The transverse peak occurs at 216 ms.',
 custom:'Changes trigger a new simulation. A and B use the same density. Speeds are in m/s.'
};
function loadCase(id){
  const p=preset(id),ps=id==='ps'||id==='null',sh=id==='sh'||id==='sh0';
  active=id;setCamera();
  for(const k of knobs)$(k).value=Math.round(p[k]*(/^(eps|delta|gamma)/.test(k)?100:1));
  const defaults={size:p.n,kind:p.kind,shot:ps?'ps':sh?'center':'default',source:p.source,view:ps?'xz':sh?'xy':'cut',model:'new',
     component:ps?'curl':sh?'uy':'uz',sliceMode:'ref',mode:'auto',rate:1,angle:45};
  for(const [k,v] of Object.entries(defaults))$(k).value=v;
  [rx,ry,rz,frame]=ps?[36,24,22,30]:sh?[35,20,20,id==='sh'?22:27]:[30,20,15,17];
  receiverGrid=p.n;config=null;result=null;memo=null;compute();
}
function compute(){
  pause();clearTimeout(delay);
  const token=++revision;
  if(job){job.terminate();job=null}
  const c=params(),law=c.model==='exact'?null:c.model==='old'?priorWeights:weights;
  for(const id of experiments)$(id).setAttribute('aria-pressed',String(active===id));
  $('guide').textContent=guide[active];$('regionB').hidden=c.kind==='uniform';
  $('notice').textContent='';$('download').disabled=true;document.body.classList.add('busy');
  function fail(e){
    if(token!==revision)return;
    document.body.classList.remove('busy');$('display').hidden=true;
    $('notice').textContent=e.message||String(e);
  }
  try{materials(c)}catch(e){fail(e);return}
  function accept(run){
    if(token!==revision)return;
    if(receiverGrid!==c.n)[rx,ry,rz]=[rx,ry,rz].map(x=>Math.min(c.n-1,Math.max(1,Math.round(x*c.n/receiverGrid))));
    receiverGrid=c.n;config=c;result=run;memo=null;$('display').hidden=false;document.body.classList.remove('busy');
    for(const id of ['x','y','z'])$(id).max=c.n-1;
    $('total').textContent=pct(run.overall);
    $('componentErrors').innerHTML=run.errors.map((x,k)=>'<div class="row split"><span>'+['X','Y','Z'][k]+' displacement</span><b>'+pct(x)+'</b></div>').join('');
    $('predictTitle').textContent=c.model==='exact'?'Exact rotation':'JEPA prediction';
    $('legendPred').textContent=c.model==='exact'?'Exact':'JEPA';
    $('compression').textContent=(c.n+1)+'³';
    $('fdMs').textContent=run.fdMs.toFixed(1)+' ms';$('predMs').textContent=run.predMs.toFixed(1)+' ms';
    $('mem').textContent=(run.archive/1048576).toFixed(1)+' MiB';
    $('material').textContent=c.kind==='uniform'?'Uniform':'B · Vₚ₀ '+fmt(c.other)+' m/s';
    $('sourceLabel').textContent='Source (X, Y, Z) · '+position(c.sx,c.sy,c.sz);
    $('window').textContent='Shading marks input through '+run.start+' ms. Click the trace to seek.';
    $('handoff').textContent='The source stops at '+run.start+' ms. The prediction uses three displacement components at '+(run.start-1)+' and '+run.start+' ms and the supplied VTI model. It advances without later observations in 8 ms jumps.';
    document.querySelector('.track').style.setProperty('--start','calc(7px + (100% - 14px) * '+run.start/320+')');
    const ppw=Math.min(c.vs,c.kind==='uniform'?c.vs:c.vsB)/(c.dx*c.freq);
    if(ppw<5)$('notice').textContent='Only '+ppw.toFixed(1)+' grid intervals per vertical S wavelength at the peak frequency. Expect numerical dispersion. Try a lower frequency or finer grid.';
    $('download').disabled=false;phaseTable();show(frame);
  }
  function local(){try{accept(simulate(c,law))}catch(e){fail(e);console.error(e)}}
  delay=setTimeout(()=>{
    if(typeof Worker==='undefined'){local();return}
    let url;
    try{
      const code=$('solverCode').textContent+'\nself.onmessage=e=>{const r=simulate(e.data.c,e.data.law);const bufs=new Set([r.mask.buffer]);for(const f of r.frames){bufs.add(f.ref.buffer);bufs.add(f.hat.buffer)}self.postMessage(r,Array.from(bufs))}';
      url=URL.createObjectURL(new Blob([code],{type:'text/javascript'}));
      const worker=new Worker(url);job=worker;
      worker.onmessage=e=>{worker.terminate();if(token!==revision)return;job=null;accept(e.data)};
      worker.onerror=()=>{worker.terminate();if(token!==revision)return;job=null;local()};
      worker.postMessage({c,law});
    }catch(e){if(job)job.terminate();job=null;local()}
    finally{if(url)URL.revokeObjectURL(url)}
  },130);
}
function scalar(){
  const key=$('component').value;
  if(memo&&memo.key===key&&memo.index===frame)return memo;
  const raw=result.frames[frame],ref=field(raw.ref,config,key),hat=raw.rel===null?ref:field(raw.hat,config,key);
  let max=0,emax=0;
  for(let i=0;i<ref.length;i++){max=Math.max(max,Math.abs(ref[i]));emax=Math.max(emax,Math.abs(hat[i]-ref[i]))}
  memo={key,index:frame,t:raw.t,rel:raw.rel,ref,hat,max,emax};return memo;
}
function trio(){
  const [g,w,h]=canvas2d($('trio')),i=ix(),xs=t=>34+(w-44)*t/320;
  const lines=['ux','uy','uz'].map(key=>result.frames.map(f=>sample(f.ref,i,config.n,config.dx,key)));
  const max=Math.max(1e-15,...lines.flat().map(Math.abs));
  g.clearRect(0,0,w,h);
  for(let j=0;j<3;j++){
    const y=(j+.5)*h/3;
    g.fillStyle='#506577';g.font='12px Arial';g.fillText(['X','Y','Z'][j],7,y+4);
    g.strokeStyle='#e0e6ed';g.lineWidth=1;g.beginPath();g.moveTo(33,y);g.lineTo(w-10,y);g.stroke();
    g.strokeStyle=['#3579c8','#9a52bf','#0b8170'][j];g.lineWidth=1.8;g.beginPath();
    lines[j].forEach((v,k)=>g.lineTo(xs(k*8),y-v/max*h*.145));g.stroke();
  }
  g.strokeStyle='#137a66';g.lineWidth=1;g.beginPath();g.moveTo(xs(frame*8),1);g.lineTo(xs(frame*8),h-1);g.stroke();
}
for(const id of knobs)$(id).oninput=()=>{active='custom';compute()};
for(const id of ['kind','size','model','shot','source'])$(id).onchange=()=>{active='custom';compute()};
for(const id of experiments)$(id).onclick=()=>loadCase(id);
$('iso').onclick=()=>{for(const k of ['eps','delta','gamma','epsB','deltaB','gammaB'])$(k).value=0;active='custom';compute()};
$('component').onchange=()=>show(frame);
$('view').onchange=$('mode').onchange=redraw;
$('zoom').oninput=()=>{fill($('zoom'));redraw()};$('camera').onclick=()=>{setCamera();redraw()};
$('sliceMode').onchange=()=>show(frame);
for(const id of ['x','y','z'])$(id).oninput=()=>{rx=+$('x').value;ry=+$('y').value;rz=+$('z').value;show(frame)};
function pick(e,plane,el){
  if(!result)return;
  const box=el.getBoundingClientRect(),idx=v=>Math.max(1,Math.min(config.n-1,Math.round(config.n*v)));
  const a=idx((e.clientX-box.left)/box.width),b=idx((e.clientY-box.top)/box.height);
  if(plane==='xz'){rx=a;rz=b}else if(plane==='xy'){rx=a;ry=b}else{ry=a;rz=b}
  show(frame);
}
for(const id of planes)$(id).onclick=e=>pick(e,id,$(id));
for(const el of maps){
  el.onpointerdown=e=>{
    if(!isCube()){pick(e,$('view').value,el);return}
    drag={id:e.pointerId,x:e.clientX,y:e.clientY,a:azimuth,b:elevation};
    el.setPointerCapture(e.pointerId);
  };
  el.onpointermove=e=>{
    if(!drag||drag.id!==e.pointerId)return;
    azimuth=drag.a+(e.clientX-drag.x)*.012;
    elevation=Math.max(-1.4,Math.min(1.4,drag.b+(e.clientY-drag.y)*.012));
    redraw();
  };
  el.onpointerup=el.onpointercancel=el.onlostpointercapture=()=>{if(drag){drag=null;redraw()}};
}
for(const [id,x,y,z] of [['side',.25,0,0],['below',0,0,.375],['oblique',.1875,.1875,.25]]){
  $(id).onclick=()=>{
    const c=config;if(!c)return;
    rx=Math.round(c.sx+x*c.n);ry=Math.round(c.sy+y*c.n);rz=Math.round(c.sz+z*c.n);show(frame);
  };
}
$('reset').onclick=()=>loadCase('default');
$('method').onclick=$('info').onclick=()=>{pause();$('about').showModal()};$('close').onclick=()=>$('about').close();
$('trace').onclick=e=>{const box=$('trace').getBoundingClientRect();seek(Math.round((e.clientX-box.left-46)/(box.width-61)*40))};
document.addEventListener('keydown',e=>{
  if($('about').open||['INPUT','BUTTON','SELECT'].includes(e.target.tagName))return;
  if(e.code==='Space'){e.preventDefault();toggle()}
  if(e.key==='ArrowLeft'||e.key==='ArrowRight'){e.preventDefault();seek(frame+(e.key==='ArrowRight'?1:-1))}
});
window.addEventListener('resize',()=>show(frame));
function phaseTable(){
  if(!config)return;
  const c=config,t=+$('angle').value;fill($('angle'));$('angleVal').textContent=t+'°';
  const mats=[c];if(c.kind!=='uniform')mats.push({speed:c.other,vs:c.vsB,eps:c.epsB,delta:c.deltaB,gamma:c.gammaB});
  $('table').innerHTML='<table><tr><th>Material</th><th>qP</th><th>qSV</th><th>SH</th></tr>'+mats.map((m,i)=>'<tr><td>'+(i?'B':'A')+'</td>'+phase(m,t*Math.PI/180).map(v=>'<td>'+fmt(Math.round(v))+' m/s</td>').join('')+'</tr>').join('')+'</table>';
}
$('angle').oninput=phaseTable;
$('download').onclick=()=>{
  if(!config||!result)return;
  const c=config,i=ix(),key=$('component').value;
  const fields=['ux','uy','uz','div','curl','mag'],keys=Object.keys(c);
  const headers=['time_ms','stage',...fields.flatMap(k=>[k+'_ref',k+'_forecast']),'vector_frame_l2','selected_field','rx_m','ry_m','rz_m','start_ms','total_vector_l2',...keys];
  const rows=[headers.join(',')];
  for(const f of result.frames){
    const probes=fields.flatMap(k=>[sample(f.ref,i,c.n,c.dx,k),sample(f.hat,i,c.n,c.dx,k)]);
    rows.push([f.t,f.rel===null?'input':'forecast',...probes,f.rel,key,rx*c.dx,ry*c.dx,rz*c.dx,result.start,result.overall,...keys.map(k=>c[k])].join(','));
  }
  const link=document.createElement('a');link.href=URL.createObjectURL(new Blob([rows.join('\r\n')+'\r\n'],{type:'text/csv'}));
  link.download='stage5-'+c.kind+'-'+c.source+'-'+(c.n+1)+'.csv';document.body.append(link);link.click();link.remove();
  setTimeout(()=>URL.revokeObjectURL(link.href),1500);
};
function report(){
  let html='<table><tr><th>Saved shot</th><th>Signal</th><th>Ray estimate</th><th>FD peak</th><th>Forecast peak</th><th>FD RMS</th></tr>';
  const titles={ps:'P → S',null:'No interface',sh:'SH · γ = 0.24',sh0:'SH · γ = 0'};
  for(const [k,r] of Object.entries(checks.measurements)){
    html+='<tr><td>'+titles[k]+'</td><td>'+labels[r.key]+'</td><td>'+(k==='null'?'—':r.ms.toFixed(1)+' ms')+'</td>'+(k==='null'?'<td>—</td><td>—</td>':'<td>'+r.peakFD+' ms</td><td>'+r.peakPred+' ms</td>')+'<td>'+r.rmsFD.toPrecision(4)+'</td></tr>';
  }
  $('checks').innerHTML=html+'</table>';
  $('checkText').textContent='The interface increased the RMS of Curl Y by '+checks.ratio.toFixed(1)+'× in a ±32 ms window around the estimated conversion. The control uses that same window. Compare amplitudes only within each pair.';
}
function redraw(){
  if(!result)return;
  const f=scalar(),mode=$('mode').value,vol=isCube();
  $('third').textContent=mode==='velocity'?'Model':'Residual';
  $('zoom').disabled=$('camera').disabled=!vol;
  $('explanation').textContent=vol?'Drag any cube to rotate all three. Markers show projected positions.':'Click a section to move the receiver. Depth increases downward.';
  $('gainText').textContent=mode==='velocity'?'A · blue   /   B · turquoise':f.rel===null?'Shared input':
    'Residual '+(mode==='fixed'?'×1':f.emax>1e-10*f.max?'×'+fmt(Math.round(f.max/f.emax)):'≈ 0')+' · peak '+f.emax.toExponential(2);
  maps.forEach(m=>m.style.cursor=vol?'grab':'crosshair');
  if(vol)cube(f);
  else maps.forEach((m,i)=>section(m,$('view').value,f,i===0?'ref':i===1?'hat':mode==='auto'?'diff':mode));
}
function show(k){
  if(!result)return;
  frame=Math.min(40,Math.max(0,k));
  const f=scalar();$('quantity').textContent=labels[f.key];
  $('time').value=frame;fill($('time'));$('time').setAttribute('aria-valuetext',f.t+' ms');
  $('clock').textContent=f.t+' ms';
  $('stage').textContent=f.rel===null?'Shared input':'Forecast +'+(f.t-result.start)+' ms';
  $('stage').dataset.warm=String(f.rel===null);
  $('current').textContent='Frame at '+f.t+' ms';$('frameError').textContent=f.rel===null?'Input':pct(f.rel);
  redraw();
  for(const [plane,axis,i] of [['xz','y',ry],['yz','x',rx],['xy','z',rz]]){
    $(axis).value=i;fill($(axis));$(plane+'Val').textContent=axis.toUpperCase()+' = '+Math.round(i*config.dx)+' m';
    section($(plane),plane,f,$('sliceMode').value);
  }
  drawTrace();
}
function drawTrace(){
  const [g,w,h]=canvas2d($('trace')),fs=result.frames,i=ix(),f=fs[frame],mid=(h-14)/2;
  const read=(v,k)=>sample(v[k],i,config.n,config.dx,$('component').value);
  const peak=Math.max(1e-14,...fs.flatMap(v=>[Math.abs(read(v,'ref')),Math.abs(read(v,'hat'))]));
  const X=t=>46+(w-61)*t/320,Y=a=>mid-a/peak*(mid-14);
  g.clearRect(0,0,w,h);g.fillStyle='#edf2f6';g.fillRect(46,10,X(result.start)-46,h-34);
  const line=(a,b,c,d,col)=>{g.strokeStyle=col;g.lineWidth=1;g.beginPath();g.moveTo(a,b);g.lineTo(c,d);g.stroke()};
  g.font='11px Arial';g.fillStyle='#536780';g.textAlign='right';
  for(const v of [peak,0,-peak]){
    line(46,Y(v),X(320),Y(v),'#dce3e9');
    g.fillText(v===0?'0':peak<.001?v.toExponential(0):v.toFixed(peak<.1?3:2),40,Y(v)+4);
  }
  for(let t=0;t<=320;t+=w<430?80:40){
    line(X(t),10,X(t),h-24,'#dce3e9');g.textAlign=t===320?'right':'center';g.fillText(t===320?'320 ms':String(t),X(t),h-6);
  }
  for(const [key,color,dash] of [['ref','#2464ce',[]],['hat','#9046c6',[6,5]]]){
    g.setLineDash(dash);g.lineWidth=key==='ref'?2.8:2;g.strokeStyle=color;g.beginPath();
    fs.forEach(t=>g.lineTo(X(t.t),Y(read(t,key))));g.stroke();g.setLineDash([]);
  }
  line(X(f.t),8,X(f.t),h-24,'#087969');g.fillStyle='#087969';g.beginPath();g.arc(X(f.t),Y(read(f,'ref')),4,0,2*Math.PI);g.fill();
  $('receiver').textContent='X, Y, Z = '+position(rx,ry,rz)+'  ·  '+f.t+' ms  ·  '+read(f,'ref').toPrecision(3)+' / '+read(f,'hat').toPrecision(3)+' a.u.';
  trio();
  $('path').textContent=Math.round(config.dx*Math.hypot(rx-config.sx,ry-config.sy,rz-config.sz))+' m offset';
}
function pause(){
  playing=false;cancelAnimationFrame(anim);$('play').setAttribute('aria-label','Play');
  $('play').innerHTML='<svg viewBox="0 0 24 24"><path d="M6 3 21 12 6 21Z"/></svg>';
}
function toggle(){
  if(playing){pause();redraw();return}
  if(!result)return;
  if(frame===40)show(0);
  playing=true;stamp=performance.now();$('play').setAttribute('aria-label','Pause');
  $('play').innerHTML='<svg viewBox="0 0 24 24"><path d="M6 4h4v16H6zM14 4h4v16h-4z"/></svg>';
  function tick(now){
    if(!playing)return;
    const dt=100/+$('rate').value;
    if(now-stamp>=dt){
      const jump=Math.floor((now-stamp)/dt);stamp+=jump*dt;show(frame+jump);
      if(frame===40){pause();redraw();return}
    }
    anim=requestAnimationFrame(tick);
  }
  anim=requestAnimationFrame(tick);
}
function seek(k){pause();show(k)}
$('play').onclick=toggle;$('replay').onclick=()=>{seek(0);toggle()};
$('time').oninput=e=>seek(+e.target.value);$('next').onclick=()=>seek(frame+1);$('back').onclick=()=>seek(frame-1);

report();loadCase('default');
