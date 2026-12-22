'use strict';
const $=id=>document.getElementById(id), all=q=>[...document.querySelectorAll(q)];
const data=JSON.parse($('experiment').textContent);
$('experiment').remove();
const ink='#142f3e', sub='#4f6575', teal='#007962', rust='#b34620', rule='#d4dfe2';
const chroma=['#007962','#3869a0','#bf6629'], cNames=['Face','Edge','Corner'];
const fixed=(x,n=2)=>x.toFixed(n), pct=(x,n=2)=>fixed(x,n)+'%', clamp=(x,a,b)=>Math.max(a,Math.min(b,x));
const fmt=x=>Math.abs(x)<1e-5&&x!==0?x.toExponential(2):String(Number(x.toPrecision(4)));
const sign=x=>(x>=0?'+':'−')+fixed(Math.abs(x));
const peak=a=>a.reduce((v,x)=>Math.max(v,Math.abs(x)),0);
const bin=(value,Class)=>{const s=atob(value),u=new Uint8Array(s.length);for(let i=0;i<u.length;i++)u[i]=s.charCodeAt(i);return new Class(u.buffer)};
const time=()=> (frame-19)*.04, ratio=()=>shot.vs/1700, timeIndex=t=>Math.round(25*t+19);
const layout=new Map();
let shot,key,field,rec,hs,ms,active,playing=null,frame=89,mode='section',x=24,z=17,receiver=48;
let selectedBin=8,rot=0,gstep=4,node=[3,4,4],fullFieldPeak,fullLinePeak;
const tabKeys=all('[data-tab]').map(b=>b.dataset.tab);
const titleForms={jepa:'JEPA · moving targets',free:'No agreement loss',frozen:'Frozen teacher',plain:'Unprojected motion',state:'State loss only',direct:'Direct supervision',fixed:'Fixed POD messages'};

function stage(id) {
  const c=$(id), {width:w,height:h}=c.getBoundingClientRect(),d=Math.min(3,window.devicePixelRatio||1);
  c.width=Math.round(w*d); c.height=Math.round(h*d);
  const g=c.getContext('2d'); g.scale(d,d);
  g.font='12px -apple-system,BlinkMacSystemFont,Arial,sans-serif';g.textBaseline='middle';
  return {g,w,h};
}
function label(g,str,x,y,align='left',color=sub,size=12,bold=false){
  g.font=(bold?'600 ':'')+size+'px -apple-system,BlinkMacSystemFont,Arial,sans-serif';
  g.fillStyle=color;g.textAlign=align;g.fillText(str,x,y);
}
function line(g,x1,y1,x2,y2,color=rule,width=1,dash=[]){
  g.beginPath();g.setLineDash(dash);g.moveTo(x1,y1);g.lineTo(x2,y2);g.strokeStyle=color;g.lineWidth=width;g.stroke();g.setLineDash([]);
}
function circle(g,x,y,r,fill,stroke='#fff'){
  g.beginPath();g.arc(x,y,r,0,2*Math.PI);g.fillStyle=fill;g.fill();g.strokeStyle=stroke;g.lineWidth=1.4;g.stroke();
}
function curve(g,a,x,y,col,dash=[],width=2){
  g.strokeStyle=col;g.lineWidth=width;g.setLineDash(dash);g.beginPath();
  a.forEach((v,i)=>i?g.lineTo(x(i),y(v)):g.moveTo(x(i),y(v)));g.stroke();g.setLineDash([]);
}
function point(e){
  const c=e.currentTarget,{left,top}=c.getBoundingClientRect();
  const [x,y,w,h]=layout.get(c.id);
  return [clamp((e.clientX-left-x)/w,0,1),clamp((e.clientY-top-y)/h,0,1)];
}
function loadShot(){
  key=$('shot').value;shot=data.shots[key];stop();
  field=bin(shot.field,Float32Array);rec=bin(shot.line,Float32Array);
  hs=bin(shot.hs,Uint16Array);ms=bin(shot.ms,Uint16Array);
  fullFieldPeak=peak(field.subarray(0,187200));fullLinePeak=peak(rec.subarray(0,19200));
  $('gtime').max=shot.count-1;gstep=clamp(gstep,0,shot.count-1);
  $('stats').innerHTML=[
    [key+' · Seed 17',shot.hz.toFixed(2)+' Hz <i>body force</i>'],
    ['Full 3D error',pct(shot.full)],['Late 3D error',pct(shot.late)+' <i>last 0.8 s</i>'],
    ['Forecast CPU',fixed(shot.wall,3)+' s'],['FD CPU',fixed(shot.fd,2)+' s']
  ].map(([k,v],i)=>'<div class="'+(i===2?'drift':'')+'"><small>'+k+'</small><b>'+v+'</b></div>').join('');
  render();
}
function stop(){
  if(playing!==null){clearInterval(playing);playing=null}
  $('play').textContent='▶ Play';$('play').ariaLabel='Play frames';$('gplay').textContent='▶ Play steps';
}
function show(id){
  stop();active=tabKeys.includes(id)?id:'wavefield';
  all('.panel').forEach(s=>s.hidden=s.id!==active);
  all('[data-tab]').forEach(b=>{if(b.dataset.tab===active)b.setAttribute('aria-current','page');else b.removeAttribute('aria-current')});
  if(active==='graph')gstep=clamp(Math.round((time()*ratio()-1.6)/.08),0,shot.count-1);
  if(active==='error')selectedBin=Math.floor(frame/10);
  render();
}
function nav(id){
  if(location.hash!=='#'+id)location.hash=id;
  show(id);
  if(document.querySelector('nav').getBoundingClientRect().top<0)document.querySelector('nav').scrollIntoView();
}
function render(){
  if(!shot||!active)return;
  ({wavefield:wave,graph:graph,source:source,error:errors})[active]();
}

// Read physical samples verbatim. Only the pixel interpolation and the selected
// residual display gain affect the rendering, never the probe or an error.
function mapImage(arr, nx, nz, max){
  const canvas=document.createElement('canvas');canvas.width=nx;canvas.height=nz;
  const ctx=canvas.getContext('2d'),im=ctx.createImageData(nx,nz);
  const rgb=[[23,79,145],[249,248,244],[172,53,29]];
  for(let i=0;i<arr.length;i++){
    const a=clamp(arr[i]/max,-1,1),t=Math.abs(a),end=rgb[a<0?0:2];
    for(let j=0;j<3;j++)im.data[4*i+j]=rgb[1][j]*(1-t)+end[j]*t;
    im.data[4*i+3]=255;
  }
  ctx.putImageData(im,0,0);return canvas;
}
function plane(id,arr,nx,nz,max){
  const {g,w,h}=stage(id), left=w<260?32:39, top=9, W=w-left-12, H=h-top-31;
  const X=k=>left+W*k/(nx-1),Y=k=>top+H*k/(nz-1),cut=mode==='section';
  layout.set(id,[left,top,W,H]);
  const im=mapImage(arr,nx,nz,max);
  g.imageSmoothingEnabled=true;g.imageSmoothingQuality='high';
  g.drawImage(im,.5,.5,nx-1,nz-1,left,top,W,H);
  g.strokeStyle='#b9c8ce';g.strokeRect(left,top,W,H);
  const xticks=w<240?[0,1.5,3]:[0,1,2,3];
  for(const km of xticks)label(g,String(km),X(km*1000/(cut?64:32)),top+H+10,'center',sub,11);
  label(g,'x (km)',left+W/2,top+H+24,'center',sub,11);
  const yTicks=cut?[.5,1,1.5,2]:[-.5,0,1,2,3];
  for(const v of yTicks)label(g,v.toFixed(1),left-6,Y(cut?(v*1000-64)/64:v*50+39),'right',sub,11);
  if(w>240){
    g.save();g.translate(6,top+H/2);g.rotate(-Math.PI/2);
    label(g,cut?'Depth (km)':'Time (s)',0,0,'center',sub,11);g.restore();
  }
  const px=X(cut?x:receiver),py=Y(cut?z:2*frame+1);
  line(g,px,top,px,top+H,'#17313c99',.9,[3,3]);
  line(g,left,py,left+W,py,'#17313c99',.9,[3,3]);circle(g,px,py,3.1,ink);
}
function wave(){
  const cut=mode==='section', local=$('scale').value==='local',gain=Number($('gain').value);
  $('section').setAttribute('aria-pressed',cut);$('gather').setAttribute('aria-pressed',!cut);
  if(!cut && !$('scale').disabled){
    $('scale').dataset.previous=$('scale').value;
    $('scale').value='global';
  }else if(cut && $('scale').disabled){
    $('scale').value=$('scale').dataset.previous||'local';
  }
  $('scale').disabled=!cut;
  const T=cut?field:rec,nx=cut?48:96,nz=cut?39:200,n=nx*nz,off=cut?frame*n:0,half=T.length/2;
  const a=T.subarray(off,off+n),b=T.subarray(half+off,half+off+n);
  const s=(cut?(local?peak(a):fullFieldPeak):fullLinePeak)||1;
  const r=new Float32Array(n);for(let i=0;i<n;i++)r[i]=b[i]-a[i];
  [a,b,r].forEach((u,i)=>plane('view'+i,u,nx,nz,i===2?s/gain:s));
  $('resText').textContent=gain+'× (model − FD)';
  $('plotLabel').textContent='Vertical displacement · y = 1,536 m · '+(cut?'section':'depth 160 m')+' · simulation units';
  $('palette').innerHTML='−'+fmt(s)+'<i></i>+'+fmt(s);
  $('clock').textContent=sign(time())+' s';$('time').value=frame;
  const prefix=time()<=1.60/ratio(),late=time()>2.40;
  $('phase').textContent=(frame+1)+' / 100  ·  '+(prefix?'DMDc prefix':'Latent graph')+(late?'  ·  Late window':'')+'  ·  Handoff at '+sign(1.60/ratio())+' s';
  $('phase').style.color=late?rust:sub;
  trace();
}
function trace(){
  const cut=mode==='section',N=cut?100:200,buffer=cut?field:rec,offset=cut?(z*48+x):receiver,stride=cut?1872:96;
  const a=Array.from({length:N},(_,i)=>buffer[i*stride+offset]);
  const b=a.map((_,i)=>buffer[(N+i)*stride+offset]),d=a.map((u,i)=>b[i]-u);
  const {g,w,h}=stage('trace'),left=57,W=w-left-15,H=h-40,top=14;
  const M=Math.max(peak(a),peak(b),peak(d),1e-15)*1.04;
  const X=t=>left+(t+.80)/4*W, Y=v=>top+H*(.5-.5*v/M), T=i=>X((i+1)*(cut?.04:.02)-.80);
  layout.set('trace',[left,top,W,H]);g.fillStyle='#f6e5d8';g.fillRect(X(2.40),top,X(3.20)-X(2.40),H);
  line(g,X(1.6/ratio()),top,X(1.6/ratio()),top+H,'#719292',1,[4,3]);
  for(const v of [-M,0,M]){line(g,left,Y(v),left+W,Y(v));label(g,v?String(Number(v.toPrecision(2))):'0',left-6,Y(v),'right',sub,11)}
  for(const t of [-.80,0,.80,1.60,2.40,3.20])label(g,t.toFixed(1),X(t),top+H+16,'center',sub,11);
  if(w>460){
    label(g,'Time (s)',X(1.2),top+H+16,'center',sub,11);
    label(g,'Handoff',X(1.6/ratio()),6,'center',sub,11);
    label(g,'Late interval',X(2.8),6,'center',rust,11);
  }
  curve(g,a,T,Y,ink);curve(g,b,T,Y,teal,[6,4]);curve(g,d,T,Y,rust,[2,3],1.6);
  const i=cut?frame:frame*2+1;line(g,T(i),top,T(i),top+H,ink,.9);circle(g,T(i),Y(b[i]),3.7,teal);
  $('traceLoc').textContent='x = '+(cut?x*64:receiver*32)+' m  ·  depth = '+(cut?(z+1)*64:160)+' m  ·  time in seconds';
  $('values').innerHTML=[a[i],b[i],d[i]].map((v,j)=>'<span style="color:'+[ink,teal,rust][j]+'">'+['FD','Model','Δ'][j]+' '+fmt(v)+'</span>').join('');
}
function setFrame(i){frame=clamp(i,0,99);wave()}
function setMode(m){mode=m;stop();wave()}
$('section').onclick=()=>setMode('section');$('gather').onclick=()=>setMode('gather');
$('scale').onchange=$('gain').onchange=wave;
$('time').oninput=e=>{stop();setFrame(Number(e.target.value))};
$('prev').onclick=()=>{stop();setFrame(frame-1)};$('next').onclick=()=>{stop();setFrame(frame+1)};
$('launch').onclick=()=>{stop();setFrame(19)};
$('tail').onclick=()=>{stop();setFrame(89)};
$('handoff').onclick=()=>{stop();setFrame(timeIndex(1.6/ratio()))};
$('play').onclick=()=>{
  if(playing!==null){stop();return}
  if(frame===99)setFrame(0);
  $('play').textContent='Ⅱ Pause';$('play').ariaLabel='Pause frames';
  playing=setInterval(()=>{setFrame(frame+1);if(frame===99)stop()},150);
};
$('trace').onclick=e=>{stop();setFrame(timeIndex(-.8+4*point(e)[0]))};
all('#plots canvas').forEach(c=>{
  c.onclick=e=>{
    stop();const [u,v]=point(e);
    if(mode==='section'){x=Math.round(u*47);z=Math.round(v*38)}
    else{receiver=Math.round(u*95);frame=clamp(Math.round((v*199-1)/2),0,99)}
    wave();
  };
  c.onkeydown=e=>{
    if(!e.key.startsWith('Arrow'))return;
    e.preventDefault();stop();
    const dx=Number(e.key==='ArrowRight')-Number(e.key==='ArrowLeft'),dy=Number(e.key==='ArrowDown')-Number(e.key==='ArrowUp');
    if(mode==='section'){x=clamp(x+dx,0,47);z=clamp(z+dy,0,38)}
    else{receiver=clamp(receiver+dx,0,95);frame=clamp(frame+dy,0,99)}
    wave();
  };
});

// Scaled axonometric view of the nominal numerical block. All three geometry
// objects share the same mapping from metres to screen coordinates.
function source(){
  $('sourceIntro').textContent=key+' · All grid points use one material. There are no internal reflectors.';
  const coords=shot.xyz;
  $('rock').innerHTML='<h3>Material and source inputs</h3><dl>'+[
    ['P velocity',shot.vp+' m/s'],['S velocity',shot.vs+' m/s'],['Density',shot.rho+' kg/m³'],
    ['Source x, y, depth',coords.join(', ')+' m'],['Unit force x, y, z',shot.force.map(v=>fixed(v,3)).join(', ')],
    ['Gaussian width','72 m']
  ].map(([a,b])=>'<dt>'+a+'</dt><dd>'+b+'</dd>').join('')+
    '</dl><h3>Ricker pulse · '+fixed(shot.hz)+' Hz</h3><canvas id="pulse" aria-label="Normalized Ricker wavelet, with unit peak at zero seconds"></canvas><small>Time from the pulse peak (s) · relative force</small>';
  const {g,w,h}=stage('domain');
  const X=3072,Y=3072,Z=2560;
  const p=(x,y,z)=>{
    for(let i=0;i<rot;i++) [x,y]=[Y-y,x];
    return [w*.5+(x-y)/X*w*.38,h*.116+(x+y)/X*h*.141+z/Z*h*.435];
  };
  const l=(a,b,c='#81a1ad',width=1,dash=[])=>line(g,...p(...a),...p(...b),c,width,dash);
  function face(v,color,c='#7ca3ad'){
    g.beginPath();v.forEach((a,i)=>i?g.lineTo(...p(...a)):g.moveTo(...p(...a)));
    g.closePath();g.fillStyle=color;g.fill();g.lineWidth=1;g.strokeStyle=c;g.stroke();
  }
  face([[0,0,Z],[X,0,Z],[X,Y,Z],[0,Y,Z]],'#b3d5dd7f');
  for(const i of [0,X])for(const j of [0,Y])l([i,j,0],[i,j,Z]);
  for(let k=1;k<8;k++){
    l([0,0,k*320],[0,Y,k*320],'#a1bac150');l([0,0,k*320],[X,0,k*320],'#a1bac150');
  }
  face([[0,0,0],[X,0,0],[X,Y,0],[0,Y,0]],'#b7dbd999');
  face([[0,1536,0],[X,1536,0],[X,1536,Z],[0,1536,Z]],'#448ac33d','#5384ad');
  l([0,1536,160],[3040,1536,160],teal,2);
  for(let i=0;i<96;i+=5)circle(g,...p(32*i,1536,160),1.5,teal,teal);
  const [sx,sy]=p(...coords);l(coords,[coords[0],coords[1],0],rust,1.3,[3,3]);
  circle(g,sx,sy,7,'#c7551d');
  const [fx,fy]=p(...coords.map((u,i)=>u+670*shot.force[i]));
  const t=Math.atan2(fy-sy,fx-sx);
  line(g,sx,sy,fx,fy,rust,2.5);
  for(const a of [-.6,.6])line(g,fx,fy,fx-9*Math.cos(t+a),fy-9*Math.sin(t+a),rust,2.5);
  label(g,'Traction-free surface',w/2,h*.058,'center',sub,12,true);
  label(g,'Outgoing sides and base',w/2,h*.941,'center',sub,12,true);
  for(const [names,xyz] of [['x',[X,0,0]],['y',[0,Y,0]],['z',[0,0,Z]],['0',[0,0,0]]]){
    const [dx,dy]=p(...xyz);
    label(g,names,dx+(dx>w*.6?12:dx<w*.4?-12:0),dy+(Math.abs(dx-w*.5)<5?11:0),'center',ink,12,true);
  }
  const chart=stage('pulse'),c=chart.g,W=chart.w-40,H=chart.h;
  const u=i=>20+W*i/200,v=a=>10+(1-a)*(H-36)/1.5;
  line(c,u(0),v(0),u(200),v(0));line(c,u(100),v(1),u(100),v(-.5),rule,1,[3,4]);
  const samples=Array.from({length:201},(_,j)=>{const a=(Math.PI*shot.hz*(j-100)/100)**2;return (1-2*a)*Math.exp(-a)});
  curve(c,samples,u,v,rust,[],2.5);
  for(let j=0;j<=200;j+=50)label(c,fixed((j-100)/100,1),u(j),H-11,'center',sub,11);
}
$('rotate').onclick=()=>{rot=(rot+1)%4;source()};

// Node IDs are z*64+y*8+x. A direction is the sender offset from the receiver.
const flat=([z,y,x])=>z*64+y*8+x;
const pos=([z,y,x])=>'('+[x,y,z].join(', ')+')';
const state=i=>shot.hp*(hs[gstep*512+i]/65535)**2;
function graph(){
  const tau=1.6+.08*gstep, [depth,vy,vx]=node,idx=flat(node);
  $('handoffInfo').textContent='At '+sign(1.6/ratio())+' s physical time, recent global predictions form 8 × 8 × 8 local states. Each receives up to 26 messages.';
  $('gtime').value=gstep;
  $('gt').textContent='Step '+(gstep+1)+' / '+shot.count+' · '+fixed(tau,2)+' s canonical · '+fixed(tau/ratio(),3)+' s physical';
  $('depth').value=depth;
  $('clockInfo').textContent='Canonical time equals physical time × Vs / 1,700 m/s. Here the factor is '+fixed(ratio(),5)+'. A canonical 80 ms step takes '+fixed(80/ratio(),2)+' ms of physical time. Four delayed states supply 96, 96, 80 and 64 coordinates. The inspector shows graph inputs for complete steps that end by +3.20 s. Offline resampling also uses extra outputs beyond that point.';
  for(let i=0;i<64;i++){
    const j=depth*64+i,b=$('atlas').children[i],w=hs[gstep*512+j]/65535;
    b.style.backgroundColor='rgb('+[238-238*w,248-150*w,246-150*w].map(Math.round).join(',')+')';
    b.title='x, y, z '+pos([depth,i>>3,i%8])+' · RMS '+fmt(state(j));
    b.setAttribute('aria-label',b.title);b.setAttribute('aria-pressed',idx===j);
  }
  $('smax').textContent='Peak '+fmt(shot.hp);
  $('nodeLabel').textContent='Block '+pos(node)+' · RMS '+fmt(state(idx));
  const zone=['Interior','Top','Bottom'][depth===0?1:depth===7?2:0];
  $('nodePlace').textContent=zone+([0,7].includes(vy)||[0,7].includes(vx)?' with lateral contact':' without lateral contact')+
    ' · x '+vx*384+'–'+(vx*384+320)+' m, y '+vy*384+'–'+(vy*384+320)+' m, depth '+(depth*320+64)+'–'+Math.min(2496,depth*320+320)+' m';
  const counts=[0,0,0], links=[];let html='';
  for(const dz of [-1,0,1]){
    html+='<div><small>'+['Above','Same depth','Below'][dz+1]+'</small><div class="patch">';
    for(const dy of [-1,0,1])for(const dx of [-1,0,1]){
      const neighbor=[depth+dz,vy+dy,vx+dx],k=Math.abs(dx)+Math.abs(dy)+Math.abs(dz)-1;
      if(k<0){html+='<span class="self">In</span>';continue}
      if(neighbor.some(n=>n<0||n>7)){html+='<span class="missing">·</span>';continue}
      const index=data.directions.findIndex(([z,y,x])=>z===dz&&y===dy&&x===dx);
      const rms=shot.mp*(ms[(gstep*512+idx)*26+index]/65535)**2;
      const text=cNames[k]+' neighbor '+pos(neighbor)+' sends '+(k===0?112:24)+' values · RMS '+fmt(rms);
      html+='<button class="'+cNames[k].toLowerCase()+'" data-detail="'+text+'" aria-label="'+text+'">'+(k===0?'112':'24')+'</button>';
      counts[k]++;links.push({rms,text});
    }
    html+='</div></div>';
  }
  $('net').innerHTML=html;
  $('neighborInfo').textContent='Largest incoming RMS · '+links.sort((a,b)=>b.rms-a.rms)[0].text;
  all('#net button').forEach(b=>{b.onfocus=b.onmouseenter=b.onclick=()=>{$('neighborInfo').textContent=b.dataset.detail}});
  $('incoming').textContent=links.length+' incoming messages · '+counts[0]+' face, '+counts[1]+' edge, '+counts[2]+' corner · '+(counts[0]*112+(counts[1]+counts[2])*24)+' values before padding';
  $('corner').textContent=idx===0?'Inspect center':'Inspect a corner';
}
for(let i=0;i<8;i++)$('depth').add(new Option(String(i),String(i)));
for(let i=0;i<64;i++){
  const b=document.createElement('button');
  b.onclick=()=>{stop();node=[node[0],i>>3,i%8];graph()};
  b.onkeydown=e=>{
    const next={ArrowUp:i-8,ArrowDown:i+8,ArrowLeft:i-1,ArrowRight:i+1}[e.key];
    if(next===undefined)return;e.preventDefault();
    const nb=$('atlas').children[clamp(next,0,63)];nb.focus();nb.click();
  };
  $('atlas').append(b);
}
$('depth').onchange=e=>{stop();node[0]=Number(e.target.value);graph()};
$('corner').onclick=()=>{stop();node=flat(node)===0?[3,4,4]:[0,0,0];graph()};
$('gtime').oninput=e=>{stop();gstep=Number(e.target.value);graph()};
$('gplay').onclick=()=>{
  if(playing!==null){stop();return}
  if(gstep===shot.count-1){gstep=0;graph()}
  $('gplay').textContent='Ⅱ Pause';
  playing=setInterval(()=>{gstep++;graph();if(gstep>=shot.count-1)stop()},380);
};
$('decode').onclick=()=>{mode='section';frame=clamp(timeIndex((1.6+(gstep+1)*.08)/ratio()),0,99);x=node[2]*6+2;z=Math.min(38,node[0]*5+2);nav('wavefield')};

function errors(){
  $('errTitle').textContent=key+' · Seed 17 · 3D displacement in ten non-overlapping 0.4 s intervals';
  const {g,w,h}=stage('drift'),left=w<520?36:58,top=34,W=w-left-7,H=h-66;
  layout.set('drift',[left,top,W,H]);
  const X=i=>left+(i+.5)*W/10;
  g.fillStyle='#fff1e9';g.fillRect(X(7.5),top,W*.2,H);
  g.fillStyle='#d4ebe5aa';g.fillRect(X(selectedBin-.5),top,W/10,H);
  for(let j=0;j<2;j++){
    const m=j?shot.shares:shot.bins;
    const M=Math.ceil(Math.max(...m)/10)*10, Y=v=>top+H*(.41+j*.575-.405*v/M);
    const col=j?ink:rust;
    label(g,j?'FD squared displacement share':'Relative 3D error',left,Y(M)-13,'left',col,12,true);
    for(const v of [0,M/2,M]){
      line(g,left,Y(v),left+W,Y(v),rule);
      label(g,v+'%',left-5,Y(v),'right',sub,11);
    }
    m.forEach((v,i)=>{
      const barWidth=W/16;g.fillStyle=i===selectedBin?teal:col;
      g.fillRect(X(i)-barWidth/2,Y(v),barWidth,Y(0)-Y(v));
      if(w>680)label(g,pct(v,1),X(i),v<M*.21?Y(v)-9:Y(v)+11,'center',v<M*.21?sub:'#fff',11,true);
      if(j)label(g,fixed((i-1)*.4,1),X(i),Y(0)+12,'center',sub,w<370?9:11);
    });
  }
  label(g,'Interval end (s)',left+W/2,h-5,'center',sub,11);
  const i=selectedBin;
  $('bin').textContent='('+sign((i-2)*.4)+', '+sign((i-1)*.4)+'] s  ·  '+pct(shot.bins[i])+' 3D error  ·  '+pct(shot.shares[i],3)+' of FD squared displacement';
  $('lateNote').textContent='The final 0.8 s (shaded) contain '+pct(shot.shares[8]+shot.shares[9],3)+' of reference squared displacement but '+pct(shot.efrac)+' of total squared error. Late vertical gather error reaches '+pct(shot.lateLine)+'.';
  const t=data.timings;
  $('speed').textContent='For '+key+', the trained model took '+fixed(shot.wall,3)+' s versus '+fixed(shot.fd,2)+' s for FD. The estimate uses three warm runs and one FD run per shot on one Apple silicon CPU host. Setup and output sampling are included. Fitting, loading and file writes are excluded. The timings do not establish parity at equal accuracy.';
  $('results').innerHTML=Object.entries(data.results).map(([id,row])=>'<tr><td>'+titleForms[id]+'</td>'+row.map(v=>'<td>'+pct(v,3)+'</td>').join('')+'</tr>').join('');
  $('summary').textContent='No JEPA forecast met the 3% late volume tolerance after averaging fits within each shot. The gain from moving targets remains unproven. Median CPU times were '+fixed(t.jepa.median.seconds,3)+' s with JEPA, '+fixed(t.direct.median.seconds,3)+' s with direct supervision and '+fixed(t.fd_seconds,2)+' s with FD. Timing uses seed 17.';
}
$('drift').onclick=e=>{selectedBin=clamp(Math.floor(point(e)[0]*10),0,9);errors()};
$('drift').onkeydown=e=>{
  if(!['ArrowLeft','ArrowRight'].includes(e.key))return;
  e.preventDefault();selectedBin=clamp(selectedBin+(e.key==='ArrowRight'?1:-1),0,9);errors();
};
$('inspect').onclick=()=>{frame=selectedBin*10+4;mode='section';nav('wavefield')};
for(const [k,s] of Object.entries(data.shots))$('shot').add(new Option(k+'  ·  '+s.hz.toFixed(2)+' Hz',k));
$('shot').onchange=loadShot;
all('[data-tab]').forEach(b=>b.onclick=()=>nav(b.dataset.tab));
all('[data-go]').forEach(b=>b.onclick=()=>nav(b.dataset.go));
window.onhashchange=()=>{if(location.hash.slice(1)!==active)show(location.hash.slice(1))};
window.onresize=()=>{requestAnimationFrame(render)};
document.addEventListener('visibilitychange',()=>{if(document.hidden)stop()});
loadShot();show(location.hash.slice(1));
