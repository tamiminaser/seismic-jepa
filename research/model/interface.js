const $=id=>document.getElementById(id);
const maps=[$('fd'),$('pred'),$('diff')],planes=['xz','yz','xy'];
let result,config,rx=46,ry=32,rz=24,playing=false,frame=18,stamp=0,anim,delay;
let azimuth=.68,elevation=.42,drag=null;
const pct=x=>x==null?'—':x<1e-10?'< 10⁻⁸%':(100*x).toFixed(x<.001?5:x<.01?3:2)+'%';
const fmt=x=>x.toLocaleString('en-US');
const fill=s=>s.style.setProperty('--pct',100*(s.value-s.min)/(s.max-s.min)+'%');
const ix=()=>rx+(config.n+1)*(ry+(config.n+1)*rz);
const position=(x,y,z)=>[x,y,z].map(k=>Math.round(k*config.dx)).join(', ')+' m';
const isCube=()=>['cut','volume'].includes($('view').value);
const setCamera=()=>{azimuth=.68;elevation=.42;$('zoom').value=100;fill($('zoom'))};
function params(){
  const n=+$('size').value,dx=640/n;
  const [sx,sy,sz]=({default:[4,4,3],center:[4,4,4],shallow:[4,4,2],side:[2,5,3]})[$('shot').value].map(x=>x*n/8);
  return {n,dx,sx,sy,sz,depth:.67,sigma:$('source').value==='point'?0:15,kind:$('kind').value,grid:$('grid').value,model:$('model').value,
    speed:+$('speed').value,other:+$('other').value,freq:+$('freq').value};
}
function compute(){
  pause();clearTimeout(delay);
  for(const id of ['speed','other','freq']){
    $(id+'Val').textContent=fmt(+$(id).value)+(id==='freq'?' Hz':' m/s');fill($(id));
  }
  $('other').disabled=$('kind').value==='uniform';
  $('notice').textContent='';$('download').disabled=true;document.body.classList.add('busy');
  delay=setTimeout(()=>{
    try{
      const c=params(),run=simulate(c,c.model==='exact'?null:c.model==='old'?priorWeights:weights);
      if(config&&config.n!==c.n){
        [rx,ry,rz]=[rx,ry,rz].map(x=>Math.min(c.n-1,Math.max(1,Math.round(x*c.n/config.n))));
      }
      config=c;result=run;
      for(const id of ['x','y','z'])$(id).max=c.n-1;
      $('total').textContent=pct(run.overall);
      $('predictTitle').textContent=c.model==='exact'?'Exact rotation':'JEPA prediction';
      $('legendPred').textContent=c.model==='exact'?'Exact':'JEPA';
      $('compression').textContent=(c.grid==='full'?c.n+1:c.n/2+1)+'³';
      $('fdMs').textContent=run.fdMs.toFixed(1)+' ms';$('predMs').textContent=run.predMs.toFixed(1)+' ms';
      $('mem').textContent=(run.archive/1048576).toFixed(1)+' MiB';
      $('material').textContent=c.kind==='uniform'?'Single medium':'B · '+fmt(c.other)+' m/s';
      $('sourceLabel').textContent='Source (X, Y, Z) · '+position(c.sx,c.sy,c.sz);
      $('window').textContent='Shading marks the shared input through '+run.start+' ms. Click the trace to seek.';
      $('handoff').textContent='The source stops at '+run.start+' ms. Only the pressure volumes at '+(run.start-1)+' and '+run.start+' ms and the known speed model initialize the forecast. The predictor advances freely in 8 ms jumps.';
      document.querySelector('.track').style.setProperty('--start','calc(7px + (100% - 14px) * '+run.start/240+')');
      if(run.overall>.15)$('notice').textContent='High error ('+pct(run.overall)+'). The coarse grid loses short wavelengths. Try the corrected stencil or full resolution.';
      $('download').disabled=false;show(frame);
    }catch(e){$('notice').textContent='Simulation error: '+e.message;console.error(e)}
    finally{document.body.classList.remove('busy')}
  },120);
}
function redraw(){
  if(!result)return;
  const f=result.frames[frame],mode=$('mode').value,vol=isCube();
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
  frame=Math.min(30,Math.max(0,k));
  const f=result.frames[frame];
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
  const peak=Math.max(1e-14,...fs.flatMap(v=>[Math.abs(v.ref[i]),Math.abs(v.hat[i])]));
  const X=t=>46+(w-61)*t/240,Y=a=>mid-a/peak*(mid-14);
  g.clearRect(0,0,w,h);g.fillStyle='#edf2f6';g.fillRect(46,10,X(result.start)-46,h-34);
  const line=(a,b,c,d,col)=>{g.strokeStyle=col;g.lineWidth=1;g.beginPath();g.moveTo(a,b);g.lineTo(c,d);g.stroke()};
  g.font='11px Arial';g.fillStyle='#536780';g.textAlign='right';
  for(const v of [peak,0,-peak]){
    line(46,Y(v),X(240),Y(v),'#dce3e9');
    g.fillText(v===0?'0':peak<.001?v.toExponential(0):v.toFixed(peak<.1?3:2),40,Y(v)+4);
  }
  for(let t=0;t<=240;t+=w<430?80:40){
    line(X(t),10,X(t),h-24,'#dce3e9');g.textAlign=t===240?'right':'center';g.fillText(t===240?'240 ms':String(t),X(t),h-6);
  }
  for(const [key,color,dash] of [['ref','#2464ce',[]],['hat','#9046c6',[6,5]]]){
    g.setLineDash(dash);g.lineWidth=key==='ref'?2.8:2;g.strokeStyle=color;g.beginPath();
    fs.forEach(t=>g.lineTo(X(t.t),Y(t[key][i])));g.stroke();g.setLineDash([]);
  }
  line(X(f.t),8,X(f.t),h-24,'#087969');g.fillStyle='#087969';g.beginPath();g.arc(X(f.t),Y(f.ref[i]),4,0,2*Math.PI);g.fill();
  $('receiver').textContent='X, Y, Z = '+position(rx,ry,rz)+'  ·  '+f.t+' ms  ·  '+f.ref[i].toPrecision(3)+' / '+f.hat[i].toPrecision(3)+' a.u.';
  $('path').textContent=Math.round(config.dx*Math.hypot(rx-config.sx,ry-config.sy,rz-config.sz))+' m offset';
}
function pause(){
  playing=false;cancelAnimationFrame(anim);$('play').setAttribute('aria-label','Play');
  $('play').innerHTML='<svg viewBox="0 0 24 24"><path d="M6 3 21 12 6 21Z"/></svg>';
}
function toggle(){
  if(playing){pause();redraw();return}
  if(!result)return;
  if(frame===30)show(0);
  playing=true;stamp=performance.now();$('play').setAttribute('aria-label','Pause');
  $('play').innerHTML='<svg viewBox="0 0 24 24"><path d="M6 4h4v16H6zM14 4h4v16h-4z"/></svg>';
  function tick(now){
    if(!playing)return;
    const dt=100/+$('rate').value;
    if(now-stamp>=dt){
      const jump=Math.floor((now-stamp)/dt);stamp+=jump*dt;show(frame+jump);
      if(frame===30){pause();redraw();return}
    }
    anim=requestAnimationFrame(tick);
  }
  anim=requestAnimationFrame(tick);
}
function seek(k){pause();show(k)}
$('play').onclick=toggle;$('replay').onclick=()=>{seek(0);toggle()};
$('time').oninput=e=>seek(+e.target.value);$('next').onclick=()=>seek(frame+1);$('back').onclick=()=>seek(frame-1);
for(const id of ['speed','other','freq'])$(id).oninput=compute;
for(const id of ['kind','size','grid','model','shot','source'])$(id).onchange=compute;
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
    rx=c.sx+x*c.n;ry=c.sy+y*c.n;rz=c.sz+z*c.n;show(frame);
  };
}
$('reset').onclick=()=>{
  const defaults={speed:1800,other:2600,freq:18,size:64,kind:'dome',shot:'default',source:'smooth',view:'cut',model:'new',grid:'full',sliceMode:'ref',mode:'auto',rate:1};
  for(const [id,v] of Object.entries(defaults))$(id).value=v;
  rx=46;ry=32;rz=24;frame=18;config=null;result=null;setCamera();compute();
};
$('method').onclick=$('info').onclick=()=>{pause();$('about').showModal()};$('close').onclick=()=>$('about').close();
$('trace').onclick=e=>{const box=$('trace').getBoundingClientRect();seek(Math.round((e.clientX-box.left-46)/(box.width-61)*30))};
document.addEventListener('keydown',e=>{
  if($('about').open||['INPUT','BUTTON','SELECT'].includes(e.target.tagName))return;
  if(e.code==='Space'){e.preventDefault();toggle()}
  if(e.key==='ArrowLeft'||e.key==='ArrowRight'){e.preventDefault();seek(frame+(e.key==='ArrowRight'?1:-1))}
});
window.addEventListener('resize',()=>show(frame));
$('download').onclick=()=>{
  if(!result)return;
  const {n,kind,speed,other,freq,dx,sx,sy,sz,sigma,model,grid,depth}=config,i=ix();
  let csv='time_ms,stage,reference_au,prediction_au,residual_au,frame_relative_l2,nodes_per_axis,grid_m,kind,depth_parameter_m,velocity_A_m_s,velocity_B_m_s,peak_Hz,sigma_m,source_x_m,source_y_m,source_z_m,receiver_x_m,receiver_y_m,receiver_z_m,model,grid,handoff_ms,forecast_relative_l2\r\n';
  for(const f of result.frames){
    const a=f.ref[i],b=f.hat[i];
    csv+=[f.t,f.rel===null?'input':'forecast',a,b,b-a,f.rel,n+1,dx,kind,depth*640,speed,other,freq,sigma,sx*dx,sy*dx,sz*dx,rx*dx,ry*dx,rz*dx,model,grid,result.start,result.overall].join(',')+'\r\n';
  }
  const link=document.createElement('a');link.href=URL.createObjectURL(new Blob([csv],{type:'text/csv'}));
  link.download='stage4-'+kind+'-'+(n+1)+'-'+grid+'.csv';document.body.append(link);link.click();link.remove();
  setTimeout(()=>URL.revokeObjectURL(link.href),1500);
};
function table(id){
  const ids=['timing','memory','error'],col=2+ids.indexOf(id);
  for(const v of ids)$(v).setAttribute('aria-pressed',String(v===id));
  let html='<table><thead><tr><th>Reference grid</th><th>Finite difference</th><th>Full forecast</th><th>Half · basic</th><th>Half · corrected</th></tr></thead><tbody>';
  for(const n of [49,65,81]){
    html+='<tr><td>'+n+'³</td>';
    for(const row of benchmarks.filter(v=>v[0]===n)){
      const val=row[col];
      html+='<td>'+(col===4?(val==null?'Reference':pct(val)):val.toFixed(1)+(col===2?' ms':' MiB'))+'</td>';
    }
    html+='</tr>';
  }
  $('table').innerHTML=html+'</tbody></table>';
  $('benchText').textContent=['Median CPU execution time on Node 24, Apple silicon. All methods output 19 full volumes after the handoff.','Peak resident memory of the entire isolated process, including runtime and input. Playback volumes excluded.','Relative L₂ over the volume and forecast times. Each row uses its own finite-difference reference.'][col-2];
}
for(const id of ['timing','memory','error'])$(id).onclick=()=>table(id);
table('timing');setCamera();compute();
