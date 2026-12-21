'use strict';
const $=id=>document.getElementById(id);
const maps=[$('fd'),$('pred'),$('diff')];
let result,config,sx=96,sz=96,rx=156,rz=96,playing=false,frame=38,stamp=0,anim,delay,job=0;
const pct=x=>!Number.isFinite(x)?'—':x<1e-10?(x===0?'0%':'< 10⁻⁸%'):(x*100).toFixed(x<.001?4:x<.01?3:2)+'%';
const pos=(x,z)=>'x = '+x*5+' m, z = '+z*5+' m';
const fmt=x=>x.toLocaleString('en-US');
const fill=slider=>slider.style.setProperty('--pct',100*(slider.value-slider.min)/(slider.max-slider.min)+'%');
function controls(){
  const uniform=$('kind').value==='uniform';
  document.querySelectorAll('.extra').forEach(el=>el.hidden=uniform);
  $('fast').disabled=!uniform;
  if(!uniform&&$('source').value==='qp')$('source').value='smooth';
  $('directionPanel').hidden=!uniform;$('rays').disabled=!uniform;
  for(const [e,d] of [['eps','delA'],['epsB','delB']]){
    $(d).max=$(e).value;
    $(d).value=Math.min(+$(e).value,+$(d).value);
    for(const id of [e,d]){
      $(id+'Val').textContent=(+$(id).value/100).toFixed(2);fill($(id));
      $(id).setAttribute('aria-valuetext',$(id+'Val').textContent);
    }
  }
  $('speedVal').textContent=fmt(+$('speed').value)+' m/s';
  $('freqVal').textContent=$('freq').value+' Hz';
  $('otherVal').textContent=fmt(+$('other').value)+' m/s';
  $('depthVal').textContent=fmt(5*$('depth').value)+' m';
  $('depthTitle').textContent=$('kind').value==='lens'?'Lens center':'Depth';
  for(const id of ['speed','freq','other','depth'])fill($(id));
}
function params(){
  return {eps:+$('eps').value/100,delA:+$('delA').value/100,epsB:+$('epsB').value/100,delB:+$('delB').value/100,source:$('source').value,speed:+$('speed').value,other:+$('other').value,depth:+$('depth').value,
    freq:+$('freq').value,sx,sz,kind:$('kind').value,model:$('model').value,stride:$('grid').value==='full'?1:2,correct:$('grid').value==='matched'};
}
function compute(){
  controls();pause();clearTimeout(delay);const local=++job;
  document.body.classList.add('busy');$('notice').textContent='';
  $('download').disabled=true;
  // Yield before each run, and coalesce rapid slider movements.
  delay=setTimeout(()=>{
    try {
      const values=params(),run=simulate(values,values.model==="new"?weights:values.model==="old"?priorWeights:null);
      if(local!==job)return;
      result=run;config=values;
      const exact=values.model==='exact';
      $('predictTitle').textContent=exact?'Analytic control':'JEPA prediction';
      $('legendPred').textContent=exact?'Analytic':'JEPA';
      $('compression').textContent=values.stride===1?'193 × 193':'97 × 97';
      $('material').textContent=config.kind==='uniform'?'Horizontal speed '+fmt(Math.round(config.speed*Math.sqrt(1+2*config.eps)))+' m/s':'Shaded B · V₀ '+fmt(config.other)+' m/s';
      $('sourceLabel').textContent='Source at '+pos(sx,sz);
      $('window').textContent='Shading marks the shared input through '+result.start+' ms. Click the trace to seek.';
      $('handoff').textContent='Both stress fields at '+(result.start-1)+' and '+result.start+' ms initialize the forecast. The source is then off. The model receives the velocity and anisotropy maps, with no later reference data.';
      $('total').textContent=pct(result.overall);$('cut').textContent=pct(result.horizontal);
      $('dyn').textContent=pct(result.iso);
      $('notice').textContent=run.overall>.15?'High forecast error ('+pct(run.overall)+'). Try the 5 m grid or smooth the source. The 10 m grid can miss short wavelengths.':'';
      directions();
      document.querySelector('.track').style.setProperty('--start','calc(7px + (100% - 14px) * '+result.start/360+')');
      $('download').disabled=false;
      show(frame);
    }catch(e){$('notice').textContent='Simulation error: '+e.message;console.error(e)}
    finally{document.body.classList.remove('busy')}
  },90);
}
const palette=[[169,250,250],[38,197,236],[24,92,177],[9,21,41],[140,49,63],[251,115,64],[255,229,161]];
const lut=new Uint8ClampedArray(2049*4);
for(let i=0;i<=2048;i++){
  const v=i/1024-1, a=3+3*Math.sign(v)*Math.pow(Math.abs(v),.82);
  const j=Math.min(5,Math.floor(a));
  for(let col=0;col<3;col++)lut[4*i+col]=palette[j][col]*(1-a+j)+palette[j+1][col]*(a-j);
  lut[4*i+3]=255;
}
const temp=document.createElement('canvas');
temp.width=temp.height=193;
const work=temp.getContext('2d'),im=work.createImageData(193,193);
function canvas2d(el){
  const rect=el.getBoundingClientRect(), dpr=Math.min(window.devicePixelRatio||1,2);
  const w=Math.round(rect.width*dpr),h=Math.round(rect.height*dpr);
  if(el.width!==w||el.height!==h){el.width=w;el.height=h;}
  const ctx=el.getContext('2d');ctx.setTransform(dpr,0,0,dpr,0,0);
  return [ctx,rect.width,rect.height];
}
const value=(f,key,i)=>f[key][i];
function probe(which){
  const dx=sx<=96?1:-1,dz=sz<=96?1:-1;
  return [sx+dx*(which===0?60:which===1?48:0),sz+dz*(which===0?0:which===1?36:60)];
}
function directions(){
  if(config.kind!=='uniform')return;
  let html='<table><thead><tr><th>Receiver</th><th>Group speed</th><th>Ray time</th><th>VTI peak</th><th>Forecast peak</th><th>Isotropic peak</th></tr></thead><tbody>';
  ['Horizontal','Oblique','Vertical'].forEach((name,k)=>{
    const [x,z]=probe(k),a=arrival(config,x,z),i=z*193+x;
    const peak=(key,t)=>result.frames.filter(f=>Math.abs(f.t-t)<=28).reduce((f,g)=>Math.abs(f[key][i])>Math.abs(g[key][i])?f:g).t;
    html+='<tr><td>'+name+' · '+a.angle.toFixed(1)+'°</td><td>'+fmt(Math.round(a.v))+' m/s</td><td>'+a.ms.toFixed(1)+' ms</td><td>'+peak('ref',a.ms)+' ms</td><td>'+peak('hat',a.ms)+' ms</td><td>'+peak('base',300000/config.speed)+' ms</td></tr>';
  });
  $('dataTable').innerHTML=html+'</tbody></table>';
}
function paint(el,f,type){
  const [g,w,h]=canvas2d(el),data=im.data;
  const mode=$('view').value,peak=f.max||1;
  const resid=mode==='res'||mode==='raw';
  const gain=mode==='res'&&f.emax>1e-10*peak?peak/f.emax:1;
  if(type===2){
    $('third').textContent=mode==='iso'?'Control':resid?'Residual':'Difference';
    $('gainText').textContent=resid?(f.t<=result.start?'Input window':'Residual ×'+(gain>=100?fmt(Math.round(gain)):gain.toPrecision(3))+' · peak |Δp| '+f.emax.toExponential(2)):
      mode==='iso'?'ε = δ = 0 · same vertical speeds':'VTI reference − isotropic control';
  }
  const scale=1024*(type===2?gain:1)/peak;
  for(let i=0;i<193*193;i++) {
    const at=4*i,val=type===0?f.ref[i]:type===1?f.hat[i]:resid?f.residual[i]:mode==='iso'?f.base[i]:f.ref[i]-f.base[i];
    const a=4*Math.max(0,Math.min(2048,Math.round(1024+scale*val)));
    data[at]=lut[a];data[at+1]=lut[a+1];data[at+2]=lut[a+2];data[at+3]=255;
    if(result.mask[i]){
      const tint=Math.max(0,1-Math.abs(val*scale)/740);
      data[at]+=11*tint;data[at+1]+=30*tint;data[at+2]+=32*tint;
    }
  }
  work.putImageData(im,0,0);
  g.imageSmoothingEnabled=true;g.imageSmoothingQuality='high';
  g.drawImage(temp,.5,.5,192,192,0,0,w,h);
  g.strokeStyle='rgba(172,201,236,.14)';g.lineWidth=1;g.beginPath();
  for(let j=1;j<4;j++){
    const x=j*w/4,y=j*h/4;
    g.moveTo(x,0);g.lineTo(x,h);g.moveTo(0,y);g.lineTo(w,y);
  }
  g.stroke();
  if(config.kind!=='uniform'){
  g.lineWidth=1.2;g.strokeStyle='rgba(152,226,221,.78)';g.setLineDash([5,4]);g.beginPath();
  const depth=config.depth;
  if(config.kind==='lens')g.ellipse(.52*w,depth*h/192,.25*w,.108*h,0,0,Math.PI*2);
  else for(let x=0;x<=192;x++){
    const z=config.kind==='flat'?depth-.5:config.kind==='dip'?depth+.32*(x-96):depth-.105*192*Math.cos(2*Math.PI*(x-96)/(.84*192));
    g.lineTo(w*x/192,h*z/192);
  }
  g.stroke();g.setLineDash([]);
  }else if($('rays').checked && (type!==2||mode==='iso')){
    g.strokeStyle='#ffdb81';g.lineWidth=1.3;g.setLineDash([3,4]);g.beginPath();
    for(let j=0;j<=360;j++){
      const q=group(config.speed,type===2?0:config.eps,type===2?0:config.delA,j*Math.PI/180);
      g.lineTo(w*(config.sx+f.t*q.x/5000)/192,h*(config.sz+f.t*q.z/5000)/192);
    }
    g.stroke();g.setLineDash([]);
  }
  const a=config.sx*w/192,b=config.sz*h/192, radius=w<230?5:7;
  g.beginPath();
  for(let i=0;i<8;i++){g.moveTo(a,b);g.lineTo(a+radius*Math.cos(i*Math.PI/4),b+radius*Math.sin(i*Math.PI/4))}
  g.lineCap='round';g.lineWidth=3.5;g.strokeStyle='#07162d';g.stroke();g.lineWidth=1.7;g.strokeStyle='white';g.stroke();
  const x=rx*w/192,y=rz*h/192;
  g.fillStyle='#ffc74e';g.strokeStyle='#151f33';g.lineWidth=1.3;
  g.beginPath();g.moveTo(x-radius,y-radius*.6);g.lineTo(x+radius,y-radius*.6);g.lineTo(x,y+radius);g.closePath();g.fill();g.stroke();
}
const ix=()=>193*rz+rx;
function drawTrace() {
  const [g,w,h]=canvas2d($('trace')),i=ix(),fs=result.frames;
  const left=46,right=w-13,top=12,bottom=h-26,span=bottom-top,mid=(top+bottom)/2;
  const peak=Math.max(1e-12,...fs.flatMap(f=>[Math.abs(value(f,'ref',i)),Math.abs(value(f,'hat',i)),Math.abs(f.base[i])]));
  const x=ms=>left+(right-left)*ms/360, y=v=>mid-v/peak*span*.47;
  const line=(a,b,c,d,color,width=1)=>{g.lineWidth=width;g.beginPath();g.strokeStyle=color;g.moveTo(a,b);g.lineTo(c,d);g.stroke()};
  g.clearRect(0,0,w,h);
  g.fillStyle='#eef2f6';g.fillRect(left,top,x(result.start)-left,span);
  g.font='11px -apple-system,Arial';g.textAlign='right';g.fillStyle='#627486';
  for(let j=-1;j<=1;j++){
    const Y=mid+j*span*.47;
    line(left,Y,right,Y,j?'#e2e8ee':'#cbd6df');
    const v=-j*peak;
    g.fillText(j?(peak<.001?v.toExponential(0):v.toFixed(peak<.1?3:2)):'0',left-7,Y+4);
  }
  for(let ms=0;ms<=360;ms+=(w<430?120:60)){
    line(x(ms),top,x(ms),bottom,'#e1e7ee');
    g.textAlign=ms===360?'right':'center';
    g.fillText(ms===360?'360 ms':String(ms),x(ms),h-6);
  }
  line(x(result.start),top,x(result.start),bottom,'#aabbcc');
  const now=fs[frame],rp=arrival(config,rx,rz);
  $('path').textContent=rp?'qP ray ≈ '+rp.ms.toFixed(1)+' ms · '+rp.angle.toFixed(1)+'° from vertical':config.kind==='uniform'?'At source':'qP overlay available in Uniform VTI';
  $('uniform').textContent=Math.round(Math.hypot(rx-config.sx,rz-config.sz)*5)+' m';
  if(rp&&rp.ms<=360&&$('rays').checked){g.setLineDash([4,3]);line(x(rp.ms),top,x(rp.ms),bottom,'#c17a03',1.6);g.setLineDash([])}
  $('explanation').textContent='Click a map to move the '+$('place').value+'. '+(config.kind==='uniform'?($('rays').checked?'Gold dots show the qP front.':'Try the qP wavefront overlay.'):'Dashed line marks the interface.');
  for(const [key,color,dash] of [['base','#ce7d29',[]],['ref','#2464ce',[]],['hat','#9046c6',[6,5]]]){
    g.setLineDash(dash);g.strokeStyle=color;g.lineWidth=key==='ref'?2.7:2;g.beginPath();
    for(const f of fs)g.lineTo(x(f.t),y(value(f,key,i)));
    g.stroke();g.setLineDash([]);
  }
  line(x(now.t),top-4,x(now.t),bottom,'#087969',1.5);
  g.beginPath();g.arc(x(now.t),y(value(now,'ref',i)),4,0,2*Math.PI);g.fillStyle='#087969';g.fill();g.strokeStyle='white';g.stroke();
  $('receiver').textContent=pos(rx,rz)+'  ·  '+Math.round(Math.hypot(rx-config.sx,rz-config.sz)*5)+' m offset  ·  '+fs[frame].t+' ms: '+value(now,'ref',i).toPrecision(3)+' / '+value(now,'hat',i).toPrecision(3)+' a.u.';
}
function show(index) {
  if(!result)return;
  frame=Math.max(0,Math.min(90,index));const f=result.frames[frame];
  $('time').value=frame;fill($('time'));$('clock').textContent=f.t+' ms';
  $('time').setAttribute('aria-valuetext',f.t+' milliseconds');
  $('stage').textContent=f.t<=result.start?'Shared input':'Forecast +'+(f.t-result.start)+' ms';
  $('stage').dataset.warm=String(f.t<=result.start);
  $('current').textContent='Frame at '+f.t+' ms';$('frameError').textContent=f.rel==null?'Input':pct(f.rel);
  maps.forEach((el,j)=>paint(el,f,j));drawTrace();
}
function pause(){
  playing=false;cancelAnimationFrame(anim);$('play').setAttribute('aria-label','Play');
  $('play').innerHTML='<svg viewBox="0 0 24 24"><path d="M6 3 21 12 6 21Z"/></svg>';
}
function toggle(){
  if(playing){pause();return}
  if(!result)return;
  if(frame===90)show(0);
  playing=true;stamp=performance.now();
  $('play').setAttribute('aria-label','Pause');
  $('play').innerHTML='<svg viewBox="0 0 24 24"><path d="M6 4h4v16H6zM14 4h4v16h-4z"/></svg>';
  function tick(now) {
    if(!playing)return;
    const dt=80/+$('rate').value;
    if(now-stamp>=dt){
      const jump=Math.max(1,Math.floor((now-stamp)/dt));stamp+=jump*dt;show(frame+jump);
      if(frame===90){pause();return}
    }
    anim=requestAnimationFrame(tick);
  }
  anim=requestAnimationFrame(tick);
}
function seek(index){pause();show(index)}
$('play').onclick=toggle;
$('replay').onclick=()=>{seek(0);toggle()};
$('time').oninput=e=>seek(+e.target.value);$('next').onclick=()=>seek(frame+1);$('back').onclick=()=>seek(frame-1);
$('place').onchange=$('view').onchange=$('rays').onchange=()=>show(frame);
for(const id of ['speed','other','freq','depth','eps','epsB','delA','delB'])$(id).oninput=compute;
$('kind').onchange=$('grid').onchange=$('model').onchange=$('source').onchange=compute;
['east','diagonal','down'].forEach((id,i)=>$(id).onclick=()=>{[rx,rz]=probe(i);show(frame)});
$('isotropic').onclick=()=>{for(const id of ['eps','epsB','delA','delB'])$(id).value=0;compute()};
$('elliptic').onclick=()=>{$('delA').value=$('eps').value;$('delB').value=$('epsB').value;compute()};
$('reset').onclick=()=>{
  $('delA').max=32;$('delB').max=32;
  const defaults={speed:2000,other:2600,depth:116,freq:22,kind:'uniform',eps:28,delA:6,epsB:8,delB:2,source:'smooth',rate:1,place:'receiver',view:'iso',model:'new',grid:'full'};
  for(const [id,v] of Object.entries(defaults))$(id).value=v;
  $('rays').checked=false;sx=96;sz=96;rx=156;rz=96;frame=38;compute();
};
$('method').onclick=$('info').onclick=()=>{pause();$('about').showModal()};
$('close').onclick=()=>$('about').close();
for(const el of maps)el.onclick=e=>{
  const rect=el.getBoundingClientRect(),grid=v=>Math.max(1,Math.min(191,Math.round(192*v)));
  const x=grid((e.clientX-rect.left)/rect.width),z=grid((e.clientY-rect.top)/rect.height);
  if($('place').value==='source'){sx=x;sz=z;compute()}else{rx=x;rz=z;show(frame)}
};
$('trace').onclick=e=>{
  const r=$('trace').getBoundingClientRect();
  seek(Math.round((e.clientX-r.left-46)/(r.width-59)*90));
};
document.addEventListener('keydown',e=>{
  if($('about').open||['INPUT','SELECT','BUTTON'].includes(e.target.tagName))return;
  if(e.code==='Space'){e.preventDefault();toggle()}
  if(e.key==='ArrowLeft'||e.key==='ArrowRight'){e.preventDefault();seek(frame+(e.key==='ArrowLeft'?-1:1))}
});
window.addEventListener('resize',()=>show(frame));
$('download').onclick=()=>{
  if(!result)return;
  const {speed,other,freq,sx,sz,kind,depth,model}=config,i=ix();
  let csv='time_ms,stage,vertical_ref_au,vertical_prediction_au,residual_au,isotropic_au,frame_relative_l2,iso_frame_l2,v0_A_m_s,v0_B_m_s,eps_A,delta_A,eps_B,delta_B,peak_Hz,source,source_x_m,source_z_m,receiver_x_m,receiver_z_m,kind,depth_parameter_m,model,forecast_dx_m,corrected,handoff_ms,forecast_relative_l2,iso_relative_l2\r\n';
  for(const f of result.frames){
    csv+=[f.t,f.rel==null?'input':'forecast',f.ref[i],f.hat[i],f.residual[i],f.base[i],f.rel,f.iso,speed,other,config.eps,config.delA,config.epsB,config.delB,freq,config.source,sx*5,sz*5,rx*5,rz*5,kind,depth*5,model,config.stride*5,+config.correct,result.start,result.overall,result.iso].join(',')+'\r\n';
  }
  const link=document.createElement('a');link.href=URL.createObjectURL(new Blob([csv],{type:'text/csv'}));
  link.download='stage3-'+kind+'-'+model+'-'+$('grid').value+'-'+speed+'-'+other+'-'+freq+'Hz.csv';document.body.append(link);link.click();
  link.remove();setTimeout(()=>URL.revokeObjectURL(link.href),1500);
};
compute();
