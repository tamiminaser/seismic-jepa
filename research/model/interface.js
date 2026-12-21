'use strict';
const $=id=>document.getElementById(id);
const maps=[$('fd'),$('pred'),$('diff')];
let result,config,rx=144,rz=96,playing=false,frame=40,stamp=0,anim,delay,job=0;
const pct=x=>x==null?'—':(x*100).toFixed(x<.001?4:x<.01?3:2)+'%';
const pos=(x,z)=>'x = '+x*5+' m, z = '+z*5+' m';
const fmt=x=>x.toLocaleString('en-US');
const fill=slider=>slider.style.setProperty('--pct',100*(slider.value-slider.min)/(slider.max-slider.min)+'%');
function controls(){
  $('speedVal').textContent=fmt(+$('speed').value)+' m/s';
  $('freqVal').textContent=$('freq').value+' Hz';
  fill($('speed'));fill($('freq'));
}
function params(){
  const [sx,sz]=$('source').value.split(',').map(Number);
  return {speed:+$('speed').value,freq:+$('freq').value,sx,sz,k:+$('modes').value};
}
function compute(){
  controls();pause();clearTimeout(delay);const local=++job;
  document.body.classList.add('busy');$('notice').textContent='';
  $('download').disabled=true;
  // Yield before each run, and coalesce rapid slider movements.
  delay=setTimeout(()=>{
    try {
      const values=params(),run=simulate(values,weights);
      if(local!==job)return;
      result=run;config=values;
      const {sx,sz,k}=config;
      $('compression').textContent=(191*191/k/k).toFixed(1)+'× compression';
      $('sourceLabel').textContent='Source at '+pos(sx,sz);
      $('window').textContent='Shading marks the shared input through '+result.start+' ms. Click the trace to seek.';
      $('handoff').textContent='For this shot, the source stops at '+result.start+' ms. The forecast uses only the fields at '+(result.start-1)+' and '+result.start+' ms, plus wave speed and forecast horizon. Earlier frames display the same reference in both maps. No later corrections are applied.';
      $('total').textContent=pct(result.overall);$('cut').textContent=pct(result.cutoff);
      $('dyn').textContent=pct(result.dynamics);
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
function paint(el,f,type){
  const [g,w,h]=canvas2d(el),data=im.data;
  const scale=1024*(type===2?+$('gain').value:1)/(f.max||1);
  for(let y=0;y<193;y++)for(let x=0;x<193;x++) {
    const i=(y-1)*191+x-1, at=4*(y*193+x);
    const val=(y===0||x===0||x===192||y===192)?0:
        type===0?f.ref[i]:type===1?f.hat[i]:f.hat[i]-f.ref[i];
    const a=4*Math.max(0,Math.min(2048,Math.round(1024+scale*val)));
    data[at]=lut[a];data[at+1]=lut[a+1];data[at+2]=lut[a+2];data[at+3]=255;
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
  const a=config.sx*w/192,b=config.sz*h/192, radius=w<230?5:7;
  g.beginPath();
  for(let i=0;i<8;i++){g.moveTo(a,b);g.lineTo(a+radius*Math.cos(i*Math.PI/4),b+radius*Math.sin(i*Math.PI/4))}
  g.lineCap='round';g.lineWidth=3.5;g.strokeStyle='#07162d';g.stroke();g.lineWidth=1.7;g.strokeStyle='white';g.stroke();
  const x=rx*w/192,y=rz*h/192;
  g.fillStyle='#ffc74e';g.strokeStyle='#151f33';g.lineWidth=1.3;
  g.beginPath();g.moveTo(x-radius,y-radius*.6);g.lineTo(x+radius,y-radius*.6);g.lineTo(x,y+radius);g.closePath();g.fill();g.stroke();
}
const ix=()=>191*(rz-1)+rx-1;
function drawTrace() {
  const [g,w,h]=canvas2d($('trace')),i=ix(),fs=result.frames;
  const left=46,right=w-13,top=12,bottom=h-26,span=bottom-top,mid=(top+bottom)/2;
  const peak=Math.max(1e-12,...fs.flatMap(f=>[Math.abs(f.ref[i]),Math.abs(f.hat[i])]));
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
  const now=fs[frame];
  for(const [key,color,dash] of [['ref','#2464ce',[]],['hat','#9046c6',[6,5]]]){
    g.setLineDash(dash);g.strokeStyle=color;g.lineWidth=key==='ref'?2.7:2;g.beginPath();
    for(const f of fs)g.lineTo(x(f.t),y(f[key][i]));
    g.stroke();g.setLineDash([]);
  }
  line(x(now.t),top-4,x(now.t),bottom,'#087969',1.5);
  g.beginPath();g.arc(x(now.t),y(now.ref[i]),4,0,2*Math.PI);g.fillStyle='#087969';g.fill();g.strokeStyle='white';g.stroke();
  $('receiver').textContent=pos(rx,rz)+'  ·  '+Math.round(Math.hypot(rx-config.sx,rz-config.sz)*5)+' m offset  ·  '+fs[frame].t+' ms: '+fs[frame].ref[i].toPrecision(3)+' / '+fs[frame].hat[i].toPrecision(3)+' a.u.';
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
$('gain').onchange=()=>show(frame);
$('speed').oninput=$('freq').oninput=$('source').onchange=$('modes').onchange=compute;
$('reset').onclick=()=>{
  $('speed').value=2000;$('freq').value=24;$('source').selectedIndex=0;$('modes').selectedIndex=0;
  $('gain').value=20;$('rate').value=1;rx=144;rz=96;frame=40;compute();
};
$('method').onclick=$('info').onclick=()=>{pause();$('about').showModal()};
$('close').onclick=()=>$('about').close();
for(const el of maps)el.onclick=e=>{
  const rect=el.getBoundingClientRect(),grid=v=>Math.max(1,Math.min(191,Math.round(192*v)));
  rx=grid((e.clientX-rect.left)/rect.width);rz=grid((e.clientY-rect.top)/rect.height);show(frame);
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
  const {speed,freq,sx,sz,k}=config,i=ix();
  let csv='time_ms,stage,reference_au,prediction_au,residual_au,frame_relative_l2,frame_compression_relative_l2,frame_latent_relative_l2,speed_m_s,peak_Hz,source_x_m,source_z_m,receiver_x_m,receiver_z_m,modes_per_axis,handoff_ms,forecast_relative_l2\r\n';
  for(const f of result.frames){
    const a=f.ref[i],b=f.hat[i],cut=f.rel==null?null:Math.sqrt(Math.max(0,f.rel**2-f.motion**2));
    csv+=[f.t,f.rel==null?'input':'forecast',a,b,b-a,f.rel,cut,f.motion,speed,freq,sx*5,sz*5,rx*5,rz*5,k,result.start,result.overall].join(',')+'\r\n';
  }
  const link=document.createElement('a');link.href=URL.createObjectURL(new Blob([csv],{type:'text/csv'}));
  link.download='wavefield-'+speed+'mps-'+freq+'Hz-'+k+'modes.csv';document.body.append(link);link.click();
  link.remove();setTimeout(()=>URL.revokeObjectURL(link.href),1500);
};
compute();
