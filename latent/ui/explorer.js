const $=id=>document.getElementById(id);
const text=(id,v)=>{$(id).textContent=v;};
const show=(id,v)=>{$(id).hidden=!v;};
const val=id=>Number($(id).value);
const limits=(v,n)=>clamp(Math.round(v),0,n-1);
const sourceKinds={x:'X force',y:'Y force',z:'Vertical force',e:'Radial source'};
let mode='volume',plane='xz',point=[16,29,5],shot,geology,signals,pair,component=2;
let lastRequest=0,request=null,problem='',busy=false,frames=[],fixed=null;
let az=Math.PI/5,el=26*Math.PI/180,reverse=false,playing=false,timer,queued=0;
let preview=false;
function timeline(short){
  const t=nowS();
  preview=short;
  if(mode!=='gather'){
    $('time').max=short?10:69;
    $('time').value=short?limits(t*5,11):limits((t+.76)/.04,T);
    text('start',short?'0.00 s':'−0.76 s');
  }
}
function unpackPreview(){
  const raw=atob($('previewBytes').textContent),bytes=new Uint8Array(raw.length);
  for(let i=0;i<raw.length;i++)bytes[i]=raw.charCodeAt(i);
  const samples=new Float32Array(bytes.buffer);
  if(samples.length!==2*11*N*3)throw Error('Incomplete offline preview');
  return [samples.subarray(0,11*N*3),samples.subarray(11*N*3)];
}
const frameTime=k=>preview?k/5:(4*k-76)/100,receiverTime=k=>(2*k-78)/100;
const nowS=()=>mode==='gather'?receiverTime(val('time')):frameTime(val('time'));
const formats=['volume','section','gather'],planes=Object.keys(planeAxes);
const axes=()=>planeAxes[plane];
const nearSource=()=>shot.xyz.map((v,i)=>limits(v/64-(i===2?1:0),dim[i]));
function blank(){frames=[];fixed=null;}
function get(k){return frames[k]||(frames[k]=frame(pair,k,component));}
function fullScale(){
  if(!fixed){
    let max=0,err=0;
    for(let k=0;k<(preview?11:T);k++){const f=get(k);max=Math.max(max,f.max);err=Math.max(err,f.err);}
    fixed={max,err};
  }
  return fixed;
}
function selectShot(){
  pause();shot=archive.cases[$('shot').value];
  text('source',sourceKinds[shot.source]+' · '+shot.hz+' Hz');
  text('position',shot.xyz.join(', ')+' m');
  text('err',percent(shot.err));text('lineErr',percent(shot.lineErr));
  signals=makeGroup(...shot.line);
  geology=Uint8Array.from(atob(shot.rock),q=>q.charCodeAt(0));
  const key=$('lith');key.replaceChildren();
  archive.rocks.forEach((name,i)=>{
    if(!geology.includes(i))return;
    const s=document.createElement('span'),swatch=document.createElement('i');
    swatch.style.background=rocks[i];s.append(swatch,name);key.append(s);
  });
  point=nearSource();syncPlane();blank();
  timeline(false);lastRequest++;request?.abort();pair=null;busy=false;problem='';
  if(mode==='gather')render();else load();
}
async function load(file=null){
  const id=++lastRequest,key=$('shot').value;
  pause();request?.abort();request=new AbortController();busy=true;problem='';render();
  try{
    let buf;
    if(file){
      if(file.name!==key+'.bin')throw Error('Select '+key+'.bin for this shot, or change the shot first.');
      buf=await file.arrayBuffer();
    }else if(key==='R1'&&location.protocol==='file:'){
      pair=unpackPreview();
      timeline(true);blank();busy=false;render();return;
    }else{
      if(location.protocol==='file:')throw Error('Run python3 latent/src/explore.py from the repository root, or load '+key+'.bin from an offline export. Receivers are already available.');
      const resp=await fetch('/volume/'+key+'.bin',{signal:request.signal});
      if(resp.status===404&&key==='R1'&&id===lastRequest){
        pair=unpackPreview();timeline(true);blank();busy=false;render();return;
      }
      if(!resp.ok)throw Error(resp.status===500?await resp.text():'Use the local viewer started by python3 latent/src/explore.py or open '+key+'.bin.');
      buf=await resp.arrayBuffer();
    }
    if(id!==lastRequest)return;
    const next=splitPair(buf);
    if(file){
      const error=normError(...next);
      if(!Number.isFinite(error)||Math.abs(error-shot.err)>.02*shot.err)throw Error('This pair does not match the archived '+key+' error.');
    }
    timeline(false);pair=next;blank();
  }catch(error){
    if(id!==lastRequest)return;
    problem=error.message;timeline(false);pair=null;
  }
  if(id===lastRequest){busy=false;render();}
}
function syncPlane(){
  const [,,f]=axes();
  $('cut').max=dim[f]-1;$('cut').value=point[f];text('cutName',axisName[f]);
  text('planeM',metres(f,point[f])+' m');
  document.body.dataset.plane=plane;
  for(const key of planes)$(key).setAttribute('aria-pressed',String(key===plane));
}
function switchMode(which){
  pause();
  const t=nowS();mode=which;document.body.dataset.view=which;
  const gather=mode==='gather',section=mode==='section';
  for(const key of formats)$(key).setAttribute('aria-pressed',String(key===which));
  $('time').max=gather?139:preview?10:69;$('time').value=limits(gather?(t+.78)/.02:preview?t*5:(t+.76)/.04,gather?140:preview?11:70);
  text('start',gather?'−0.78 s':preview?'0.00 s':'−0.76 s');
  show('components',!gather);show('exportLine',gather);show('sections',section);
  show('volTools',mode==='volume');show('rockTools',!gather);show('markers',!gather);
  show('lith',!gather&&$('rockKey').getAttribute('aria-expanded')==='true');
  show('frameLabel',!gather);show('inspector',mode!=='volume');
  $('rx').parentElement.hidden=!gather;
  if(!gather&&!pair&&!busy&&!problem)load();else render();
}
function queue(){
  if(!queued)queued=requestAnimationFrame(()=>{queued=0;render();});
}
function sizeCanvas(canvas,w,h){
  if(canvas.width!==w||canvas.height!==h){canvas.width=w;canvas.height=h;}
  const ctx=canvas.getContext('2d');ctx.clearRect(0,0,w,h);return ctx;
}
function settings(){
  const lo=[0,0,0],hi=dim.slice(),clip=val('clip');
  if(clip>=0){
    if(reverse)lo[clip]=val('edge');else hi[clip]=val('edge')+1;
    text('edgeM',(reverse?'≥ ':'≤ ')+metres(clip,val('edge'))+' m');
  }
  for(const key of ['zoom','threshold','opacity'])text(key==='opacity'?'rockOut':key+'Out',val(key)+'%');
  return {iso:$('surface').checked,rock:geology,geo:val('opacity')/100,cut:val('threshold')/100,lo,hi};
}
function render(){
  if(!shot)return;
  const volume=mode==='volume',gather=mode==='gather',ready=gather||!!pair,k=val('time');
  show('offline',!gather&&preview);show('load',!ready);show('view',ready);text('clock',nowS().toFixed(2)+' s');
  $('play').disabled=!ready;$('time').setAttribute('aria-valuetext',nowS().toFixed(2)+' seconds');
  if(!ready){
    $('load').classList.toggle('busy',busy);
    text('status',busy?'Loading '+$('shot').value+' · 70 volumes':'Open 3D wavefield data');
    text('detail',busy?'Preparing the 3D reference and prediction. A first visit may run the elastic solver and take a few minutes. You can inspect receivers while it runs.':problem);
    show('retry',!busy&&location.protocol!=='file:');show('loadFile',!busy);
    text('reading','');return;
  }
  const cfg=settings(),active=gather?signals:get(k);
  const range=gather||$('auto').checked?active:fullScale();
  const lim=range.max,diff=$('gain').checked&&range.err?range.err:lim,gain=diff?lim/diff:1;
  const positive=!gather&&isPositive(component);
  text('lim0',(positive?'0 … ':'±')+fmt(lim));text('lim1',$('lim0').textContent);
  text('lim2','×'+fmt(gain)+'  ·  ±'+fmt(diff));
  text('units',(gather?'Uz':names[component])+' · '+(!gather&&component>=4?'a.u./m':'a.u.'));
  text('negative',positive?'0':'−');
  $('ramp').style.background=positive?'linear-gradient(90deg,#0a1624,#23aba8,#ffda7d)':'';
  const visible=[0,1,2].filter(j=>$('axes'+j).parentElement.getBoundingClientRect().width>0);
  if(!visible.length)return;
  const box=$('axes'+visible[0]).parentElement.getBoundingClientRect();
  const w=Math.max(460,Math.round(box.width*1.85)),h=Math.round(w*box.height/box.width)||410;
  const cam=camera(w,h,az,el,val('zoom')/100);
  for(const j of visible){
    const ctx=sizeCanvas($('img'+j),w,h),axis=sizeCanvas($('axes'+j),w,h);
    cfg.lim=j===2?diff:lim;cfg.pos=j!==2&&positive;
    if(volume){
      drawVolume(ctx,active.data[j],cfg,cam);
      boxAxes(axis,cam,cfg,shot.xyz,$('showSites').checked);
    }else drawPlane(ctx,axis,active.data[j],cfg,gather);
  }
  show('markers',!gather&&$('showSites').checked);
  if(!volume)inspect(gather);
  text('interaction',volume?'Drag to orbit · Shift + scroll to zoom':'Click a sample to inspect its trace');
  const qualifier=component>=4?' Centered differences use interior samples only. Divergence and curl indicate motion patterns, not pure P or S modes.':'';
  const base=gather?'Vertical displacement at Y = 1,536 m and depth 160 m. Pick any receiver and time in the gathers. The 20 ms cursor snaps to the nearest volume frame when changing views.':
    (volume?'Depth increases downward. The threshold hides weak amplitudes. Geology colors the boundaries and salt contacts. Use 2D sections to read amplitudes.':
     'Planes intersect at your pick. The source appears within half a cell of the section. The receivers are projected within the same tolerance. Set geology to zero to isolate the field.')+qualifier;
  text('reading',base+' Residual = latent − direct'+(positive?' in the selected magnitude. The residual uses signed colors.':'.'));
}
function chartBox(w,h,gather){
  const x=w*.135,y=h*.05,nx=gather?96:48,ny=gather?140:dim[axes()[1]];
  const width=gather?w*.82:Math.min(w*.82,h*.79*nx/ny);
  const height=gather?h*.78:width*ny/nx;
  return {x:x+(w*.82-width)/2,y:y+(h*.79-height)/2,width,height,nx,ny};
}
function drawPlane(ctx,axis,data,cfg,gather){
  const {width:w,height:h}=ctx.canvas,{x,y,width,height,nx,ny}=chartBox(w,h,gather),[a,b,c]=axes();
  const canvas=document.createElement('canvas');canvas.width=nx;canvas.height=ny;
  const g=canvas.getContext('2d'),img=g.createImageData(nx,ny),pix=img.data;
  const u=i=>x+width*(i+.5)/nx,v=i=>y+height*(i+.5)/ny;
  for(let j=0;j<ny;j++)for(let i=0;i<nx;i++){
    const idx=gather?j*nx+i:planeIndex(plane,point[c],i,j),q=clamp(data[idx]/(cfg.lim||1),-1,1);
    if(!Number.isFinite(q))continue;
    const color=colors[+cfg.pos][Math.round((cfg.pos?q:(q+1)*.5)*512)];
    const opacity=gather?0:cfg.geo*(1-Math.abs(q)*.88);
    const material=rgb[cfg.rock[idx]],p=(j*nx+i)*4;
    for(let d=0;d<3;d++)pix[p+d]=gather?color[d]:color[d]*(1-opacity)+material[d]*opacity;
    pix[p+3]=255;
  }
  g.putImageData(img,0,0);ctx.imageSmoothingEnabled=false;ctx.drawImage(canvas,x,y,width,height);
  const r=w/414;
  axis.lineWidth=r;axis.strokeStyle='#55708b';axis.strokeRect(x,y,width,height);
  axis.font=12*r+'px sans-serif';axis.fillStyle='#afc6d9';axis.textBaseline='middle';axis.textAlign='right';
  for(const j of (gather?[0,39,64,89,114,139]:ny===39?[0,9,19,29,38]:[0,12,24,36,47]))
    axis.fillText(gather?receiverTime(j).toFixed(2):metres(b,j),x-7*r,v(j));
  axis.textAlign='center';
  for(const i of [0,nx/4,nx/2,3*nx/4,nx-1])axis.fillText(i*(gather?32:64),u(i),y+height+15*r);
  axis.fillText(gather?'X (m)   ·   Time (s) ↓':axisName[a]+' (m)   ·   '+axisName[b]+' (m) ↓',x+width/2,y+height+36*r);
  const xi=gather?val('rx'):point[a],yi=gather?val('time'):point[b];
  axis.setLineDash([3*r,4*r]);
  pathLine(axis,[u(xi),y],[u(xi),y+height],'#f2f8ff98',r);
  pathLine(axis,[x,v(yi)],[x+width,v(yi)],'#f2f8ff98',r);axis.setLineDash([]);
  if(!gather&&$('showSites').checked){
    const loc=shot.xyz.map((m,d)=>m/64-(d===2?1:0));
    if(Math.abs(loc[c]-point[c])<=.5)diamond(axis,u(loc[a]),v(loc[b]),4*r);
    axis.fillStyle='#7dffe4';
    for(let i=0;i<96;i++){
      const q=[i/2,24,1.5];
      if(Math.abs(q[c]-point[c])<=.5){axis.beginPath();axis.arc(u(q[a]),v(q[b]),1.6*r,0,Math.PI*2);axis.fill();}
    }
  }
  axis.beginPath();axis.arc(u(xi),v(yi),6.7*r,0,Math.PI*2);axis.strokeStyle='white';axis.lineWidth=1.5*r;axis.stroke();
}
let rmsCache={};
function sectionScore(){
  const [a,b,c]=axes(),fixed=point[c];
  const cacheKey=[preview,$('shot').value,component,plane,fixed].join('.');
  if(rmsCache[cacheKey])return rmsCache[cacheKey];
  let err=0,power=0,n=0;
  for(let k=0;k<(preview?11:T);k++)for(let j=0;j<dim[b];j++)for(let i=0;i<dim[a];i++){
    const v=planeIndex(plane,fixed,i,j);
    const a0=nodeValue(pair[0],v,k,component),a1=nodeValue(pair[1],v,k,component);
    if(!Number.isFinite(a0))continue;
    n++;err+=(a1-a0)**2;power+=a0*a0;
  }
  return rmsCache[cacheKey]={rms:n?Math.sqrt(power/n):NaN,error:power?Math.sqrt(err/power):NaN};
}
function historyAtPick(){
  if(mode!=='gather')return fieldTrace(pair,point,component);
  return signals.data.slice(0,2).map(line=>Float64Array.from({length:140},(_,i)=>line[i*96+val('rx')]));
}
function inspect(gather){
  const [a,b]=historyAtPick(),k=val('time');
  const coords=gather?[val('rx')*32,1536,160]:point.map((v,d)=>metres(d,v));
  text('loc',(gather?'Receiver':'Sample')+' · X '+coords[0]+'   Y '+coords[1]+'   Z '+coords[2]+' m');
  text('selectedRock',gather?'Vertical displacement':archive.rocks[geology[at(...point)]]);
  text('probeA','Direct  '+fmt(a[k]));text('probeB','Latent  '+fmt(b[k]));text('probeR','Residual  '+fmt(b[k]-a[k]));
  text('probeE','Trace error  '+percent(normError(a,b)));
  const valid=Number.isFinite(a[k]);
  $('saveTrace').disabled=!valid;
  let caption='Vertical displacement · 20 ms';
  show('sectionStats',!gather);
  if(!gather){
    const s=sectionScore();
    const [i,j,c]=axes();let power=0,err=0;
    const group=get(k);
    for(let row=0;row<dim[j];row++)for(let col=0;col<dim[i];col++){
      const id=planeIndex(plane,point[c],col,row);
      if(Number.isFinite(group.data[0][id])){
        power+=group.data[0][id]**2;err+=group.data[2][id]**2;
      }
    }
    text('sectionStats',names[component]+' section error · Frame '+percent(power?Math.sqrt(err/power):NaN)+(preview?' · Preview ':' · Full record ')+percent(s.error)+' · Direct RMS '+fmt(s.rms));
    if(!preview&&component<3){
      text('sectionStats',$('sectionStats').textContent+' ('+percent(s.rms/shot.componentRms[component])+
        ' of volume RMS) · '+names[component]+' volume error '+percent(shot.componentErr[component]));
    }
    caption=names[component]+(preview?' · Preview every 200 ms':' · 40 ms');
  }
  text('traceCaption',valid?caption:'Derivatives require an interior sample. Choose a point away from the outer grid.');
  const canvas=$('trace'),w=Math.max(540,Math.round(canvas.clientWidth*2)),h=w<1200?292:252;
  const ctx=sizeCanvas(canvas,w,h);
  if(!valid)return;
  const zero=h*.44,left=104,right=w-50,peak=Math.max(...a,...b,-Math.min(...a,...b))||1;
  const x=i=>left+i*(right-left)/(a.length-1),y=v=>zero-(zero-20)*v/peak;
  ctx.fillStyle='#a9c0d3';ctx.font='22px sans-serif';ctx.textAlign='right';ctx.textBaseline='middle';
  for(const r of [-peak,0,peak]){
    pathLine(ctx,[left,y(r)],[right,y(r)],'#314457',1.7);ctx.fillText(fmt(r),left-10,y(r),88);
  }
  ctx.textAlign='center';
  const delta=gather?.02:preview?.2:.04,t0=gather?-.78:preview?0:-.76;
  for(const t of new Set(w<1100?[t0,0,1,2]:[t0,0,.4,.8,1.2,1.6,2])){
    const px=x((t-t0)/delta);
    pathLine(ctx,[px,20],[px,y(-peak)],'#25394b',1.6);ctx.fillText(t.toFixed(2)+' s',px,h-20);
  }
  pathLine(ctx,[x(k),10],[x(k),h-42],'#ffcd7e',2);
  for(const [arr,color,dash] of [[a,'#56bcff',[]],[b,'#60e1ce',[15,10]]]){
    ctx.strokeStyle=color;ctx.lineWidth=dash.length?3:5;ctx.beginPath();ctx.setLineDash(dash);
    arr.forEach((v,i)=>i?ctx.lineTo(x(i),y(v)):ctx.moveTo(x(i),y(v)));
    ctx.stroke();ctx.setLineDash([]);ctx.fillStyle=color;ctx.beginPath();ctx.arc(x(k),y(arr[k]),6,0,Math.PI*2);ctx.fill();
  }
}
function start(){
  if(playing)return;
  playing=true;text('play','Ⅱ  Pause');
  const step=()=>{
    if(!playing)return;
    $('time').value=(val('time')+1)%(+$('time').max+1);render();
    timer=setTimeout(step,val('rate')*(mode==='gather'?55:preview?380:110));
  };
  timer=setTimeout(step,50);
}
function pause(){clearTimeout(timer);playing=false;text('play','▶  Play');}
function seek(i){pause();$('time').value=limits(i,+$('time').max+1);queue();}
function stepBy(delta){
  const n=+$('time').max+1;
  seek((val('time')+n+delta)%n);
}
function resetView(){
  az=Math.PI/5;el=26*Math.PI/180;reverse=false;$('zoom').value=100;$('threshold').value=10;
  $('surface').checked=false;$('opacity').value=24;$('clip').value=-1;syncClip();
}
function syncClip(){
  const d=val('clip');show('clipControl',d>=0);show('flip',d>=0);
  if(d>=0){$('edge').min=0;$('edge').max=dim[d]-1;$('edge').value=point[d];}
  queue();
}
function download(suffix,rows){
  const url=URL.createObjectURL(new Blob([rows.map(r=>r.join(',')).join('\n')+'\n'],{type:'text/csv;charset=utf-8'}));
  const a=document.createElement('a');a.href=url;a.download=$('shot').value+'-'+suffix+'.csv';a.click();
  setTimeout(()=>URL.revokeObjectURL(url),2000);
}
const fieldKeys=['ux','uy','uz','magnitude','divergence','curl_magnitude'];
function recordRow(coords,t,c,a,b){
  return [$('shot').value,...coords,t.toFixed(2),fieldKeys[c],...([a,b,b-a].map(v=>Number.isFinite(v)?v:''))];
}
const header=['shot','x_m','y_m','depth_m','time_s','field','direct','latent','latent_minus_direct'];
function lineRows(){
  const rows=[header];
  for(let k=0;k<140;k++)for(let x=0;x<96;x++){
    const i=k*96+x;
    rows.push(recordRow([32*x,1536,160],receiverTime(k),2,signals.data[0][i],signals.data[1][i]));
  }
  return rows;
}
function planeRows(){
  const rows=[header],k=val('time'),[a,b,c]=axes();
  for(let j=0;j<dim[b];j++)for(let i=0;i<dim[a];i++){
    const id=planeIndex(plane,point[c],i,j),pos=xyz(id).map((v,d)=>metres(d,v));
    rows.push(recordRow(pos,frameTime(k),component,...pair.map(u=>nodeValue(u,id,k,component))));
  }
  return rows;
}
function traceRows(){
  const rows=[header],[a,b]=historyAtPick(),gather=mode==='gather';
  const coords=gather?[val('rx')*32,1536,160]:point.map((v,d)=>metres(d,v));
  a.forEach((v,k)=>rows.push(recordRow(coords,gather?receiverTime(k):frameTime(k),gather?2:component,v,b[k])));
  return rows;
}
$('exportLine').onclick=()=>download('receivers',lineRows());
$('exportPlane').onclick=()=>download(plane+'-'+fieldKeys[component]+'-'+nowS().toFixed(2)+'s',planeRows());
$('saveTrace').onclick=()=>download('trace',traceRows());
const focusIds=['directOnly','latentOnly','errorOnly','compare'];
focusIds.forEach((id,i)=>$(id).onclick=()=>{
  $('panels').dataset.focus=i;
  focusIds.forEach((key,j)=>$(key).setAttribute('aria-pressed',String(j===i)));
  render();
});
for(const v of formats)$(v).onclick=()=>switchMode(v);
for(const p of planes)$(p).onclick=()=>{plane=p;syncPlane();render();};
$('shot').onchange=selectShot;
$('field').onchange=()=>{component=val('field');blank();render();};
$('time').oninput=()=>seek(val('time'));
$('play').onclick=()=>playing?pause():start();
$('prev').onclick=()=>stepBy(-1);$('next').onclick=()=>stepBy(1);
$('rx').oninput=queue;
$('cut').oninput=()=>{point[axes()[2]]=val('cut');syncPlane();queue();};
$('center').onclick=()=>{point=nearSource();syncPlane();render();};
for(const id of ['gain','auto','showSites','surface'])$(id).onchange=render;
for(const id of ['opacity','zoom','threshold','edge'])$(id).oninput=queue;
$('clip').onchange=()=>{reverse=false;syncClip();};
$('reset').onclick=resetView;
$('flip').onclick=()=>{reverse=!reverse;render();};
$('rockKey').onclick=()=>{
  const open=$('lith').hidden;show('lith',open);
  $('rockKey').setAttribute('aria-expanded',String(open));text('rockKey',open?'Rock key −':'Rock key +');
};
$('info').onclick=()=>{pause();$('guide').showModal();};
$('close').onclick=()=>$('guide').close();
$('retry').onclick=()=>load();
$('useFile').onclick=()=>$('file').click();
$('file').onchange=()=>{const file=$('file').files[0];$('file').value='';if(file)load(file);};
for(let i=0;i<3;i++){
  const canvas=$('axes'+i);let drag=null;
  function pick(e){
    const r=canvas.getBoundingClientRect(),x=(e.clientX-r.left)*canvas.width/r.width,y=(e.clientY-r.top)*canvas.height/r.height;
    const gather=mode==='gather',box=chartBox(canvas.width,canvas.height,gather);
    const col=limits(Math.floor((x-box.x)/box.width*box.nx),box.nx),row=limits(Math.floor((y-box.y)/box.height*box.ny),box.ny);
    if(gather){$('rx').value=col;seek(row);}
    else{const [a,b]=axes();point[a]=col;point[b]=row;queue();}
  }
  canvas.onpointerdown=e=>{
    canvas.setPointerCapture(e.pointerId);
    drag=[e.clientX,e.clientY,az,el];
    if(mode!=='volume'){pause();pick(e);}
  };
  canvas.onpointermove=e=>{
    if(!drag)return;
    if(mode!=='volume'){pick(e);return;}
    az=drag[2]+(e.clientX-drag[0])*.012;
    el=clamp(drag[3]+(e.clientY-drag[1])*.009,.04,1.50);
    queue();
  };
  canvas.onlostpointercapture=canvas.onpointercancel=canvas.onpointerup=()=>{drag=null;};
  canvas.addEventListener('wheel',e=>{
    if(mode!=='volume'||!e.shiftKey||e.ctrlKey)return;
    e.preventDefault();$('zoom').value=val('zoom')-Math.sign(e.deltaY)*6;queue();
  },{passive:false});
}
$('trace').onclick=e=>{
  const t=$('trace'),r=t.getBoundingClientRect();
  seek(((e.clientX-r.left)*t.width/r.width-104)/(t.width-154)*(+$('time').max));
};
for(const [key,record] of Object.entries(archive.cases)){
  const option=document.createElement('option');option.value=key;option.textContent=key+' · '+record.geology+' · '+record.source.toUpperCase();$('shot').append(option);
}
document.body.dataset.view='volume';window.addEventListener('resize',queue);
document.addEventListener('visibilitychange',()=>{if(document.hidden)pause();});
$('shot').value='R1';selectShot();
