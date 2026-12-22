'use strict';
const $=id=>document.getElementById(id), all=q=>[...document.querySelectorAll(q)];
const data=JSON.parse($('experiment').textContent);
$('experiment').remove();
const ink='#142f3e', sub='#4f6575', teal='#007962', rust='#b34620', rule='#d4dfe2';
const fixed=(x,n=2)=>x.toFixed(n), pct=(x,n=2)=>fixed(x,n)+'%', clamp=(x,a,b)=>Math.max(a,Math.min(b,x));
const fmt=x=>Math.abs(x)<1e-5&&x!==0?x.toExponential(2):String(Number(x.toPrecision(4)));
const sign=x=>(x>=0?'+':'−')+fixed(Math.abs(x));
const peak=a=>a.reduce((v,x)=>Math.max(v,Math.abs(x)),0);
const bin=(value,Class)=>{const s=atob(value),u=new Uint8Array(s.length);for(let i=0;i<u.length;i++)u[i]=s.charCodeAt(i);return new Class(u.buffer)};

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

const shots=data.shots, keys=Object.keys(shots), base=k=>k.endsWith('i')?k.slice(0,-1):k;
const bases=[...new Set(keys.map(base))], physics=k=>k.endsWith('i')?'Isotropic':'VTI';
const variant=(k,suffix)=>shots[k+suffix]?k+suffix:shots[k]?k:k+'i';
const roles={paired:'Train geometry',train:'Training',validation:'Validation',test:'Test',probe:'Probe'};
const seconds=s=>s==null?'—':fixed(s,s>5?2:3)+' s';
const time=()=> (frame-19)*.04, timeIndex=t=>Math.round(25*t+19);
const layout=new Map(), tabKeys=all('[data-tab]').map(b=>b.dataset.tab);
let shot,key,ids,field,rec,cube,hs,active,playing=null,frame=39,mode='volume',x=24,z=12,receiver=48;
const volumeView=new VolumeView();
let fullCubePeak;
let selectedBin=3,gstep=39,node=[3,6,6],fullFieldPeak,fullLinePeak,loading=0;
let probe=[48,48,40],normal=1,azimuth=.98,prop=-1;
const dims=[96,96,80],names=['x','y','depth'];
const lithology=['Shallow rock','Marine shale','Channel sandstone','Siltstone','Seal shale','Reservoir sandstone','Limestone','Lower shale','Fast basal unit','Rock salt'];
const rocks=['#b3cbbf','#5898b5','#31c9ac','#dfb36f','#32618a','#f38a48','#b5a9cb','#637290','#27435d','#f3f4fc'];
const ramp=['#342056','#3d4a90','#1b7e9c','#1aab94','#88cd66','#ffdb5a'];
const ranges=[0,1,2,3,4,5,6].map(i=>{
  const vals=Object.values(shots).flatMap(s=>s.materials.map(r=>i===6?r[0]*r[2]/1e6:r[i]));
  return [Math.min(...vals),Math.max(...vals)];
});
const units=['m/s','m/s','kg/m³','','','','MRayl'];
function color(v,i){
  const [lo,hi]=ranges[i], a=clamp((v-lo)/Math.max(hi-lo,1.e-15),0,1)*(ramp.length-1);
  const k=Math.min(Math.floor(a),ramp.length-2);
  return 'rgb('+[1,3,5].map(j=>{
    const x=parseInt(ramp[k].slice(j,j+2),16), y=parseInt(ramp[k+1].slice(j,j+2),16);
    return Math.round(x+(a-k)*(y-x));
  }).join(',')+')';
}
function restore(q,stride){
  for(let i=stride;i<q.length;i++)q[i]+=q[i-stride];
  return q;
}
function unpack(view,t,n,stride) {
  const p=new Float32Array(view.buffer,view.offset,t); view.offset+=t*4;
  const q=restore(new Int8Array(view.buffer,view.offset,t*n),stride); view.offset+=t*n;
  const a=new Float32Array(t*n);
  for(let i=0;i<a.length;i++) a[i]=q[i]*Math.abs(q[i])/16129*p[Math.floor(i/n)];
  return a;
}
const requested=new Map();
function loadGroup(group){
  if(requested.has(group))return requested.get(group);
  const task=new Promise((resolve,reject)=>{
    const script=document.createElement('script');
    script.src=data.groups[group];
    script.onload=resolve;
    script.onerror=()=>{
      requested.delete(group);
      reject(Error('Keep '+data.groups[group]+' beside Seismic-Explorer.html.'));
    };
    document.head.appendChild(script);
  });
  requested.set(group,task);
  return task;
}
function setSelectors(id){
  $('shot').value=base(id);
  for(const item of $('medium').options)item.disabled=!shots[base(id)+item.value];
  $('medium').value=id===base(id)?'':'i';
}
async function loadShot(){
  const id=$('shot').value+$('medium').value, txn=++loading;stop();
  $('notice').hidden=false;$('notice').textContent='Reading '+id+'…';
  try{
    if(!records[id]&&data.groups.length)await loadGroup(shots[id].group);
    if(txn!==loading)return;
    if(!records[id])throw Error('Keep every traces-*.js file beside Seismic-Explorer.html, then reload.');
    const blob=new Blob([bin(records[id],Uint8Array)]);
    const buffer=await new Response(blob.stream().pipeThrough(new DecompressionStream('gzip'))).arrayBuffer();
    if(txn!==loading)return;
    const n=96*96*80,v={buffer,offset:n};
    const u=unpack(v,140,1872,48),g=unpack(v,2,140*96,96),raw=unpack(v,70,2880,2880);
    if(buffer.byteLength!==v.offset+70*1440)throw Error('Incomplete data for '+id);
    key=id;shot=shots[key];field=u;rec=g;ids=new Uint8Array(buffer,0,n);hs=restore(new Uint8Array(buffer,v.offset),1440);
    cube=new Float32Array(70*2880);
    for(let i=0;i<70;i++)for(let j=0;j<2;j++){
      const lo=(2*i+j)*1440;
      cube.set(raw.subarray(lo,lo+1440),(i+70*j)*1440);
    }
    fullCubePeak=peak(cube.subarray(0,70*1440));
    fullFieldPeak=peak(field.subarray(0,70*1872));fullLinePeak=peak(rec.subarray(0,140*96));
    $('stats').innerHTML=[
      [key+' · '+roles[shot.role]+' · '+physics(key),fixed(shot.hz)+' Hz <i>'+mechanism()+'</i>'],
      ['Full 3D error',pct(shot.full)],['Late 3D error',pct(shot.late)+' <i>last 0.8 s</i>'],
      ['Model time',seconds(shot.wall)],['FD time',seconds(shot.fd)]
    ].map(([k,v],i)=>'<div class="'+(i===2?'drift':'')+'"><small>'+k+'</small><b>'+v+'</b></div>').join('');
    $('seed').textContent='Seed '+shot.seed;
    $('precision').textContent='Signed 8-bit display compression introduces '+pct(shot.cerr)+' relative error on the coarse 3D samples, '+pct(shot.qerr)+' on sections and '+pct(shot.lerr)+' on gathers. The 3D score uses all three components at 89,856 sites before compression.';
    $('notice').hidden=true;
    if($('pair').options.length>1)$('pair').value=$('medium').value;
    if(location.protocol==='http:'||location.protocol==='https:'){
      const url=new URL(location.href);
      url.searchParams.set('shot',key);
      history.replaceState(null,'',url);
    }
    render();
  }catch(err){
    if(txn===loading){
      $('notice').textContent='Cannot load '+id+'. '+err.message+' Use a current browser with gzip decompression support.';
      if(key)setSelectors(key);
    }
  }
}
function select(id,tab){
  setSelectors(id);
  loadShot().then(()=>{if(key===id&&tab)nav(tab)});
}
function stop(){
  if(playing!==null){clearInterval(playing);playing=null}
  $('play').textContent='▶ Play';$('play').ariaLabel='Play frames';$('gplay').textContent='▶ Play steps';
}
function show(id){
  stop();active=tabKeys.includes(id)&&!(id==='reflections'&&$('pTab').hidden)?id:'source';
  all('.panel').forEach(s=>s.hidden=s.id!==active);
  $('stats').hidden=document.querySelector('.shotbar').hidden=active==='reflections';
  all('[data-tab]').forEach(b=>{if(b.dataset.tab===active)b.setAttribute('aria-current','page');else b.removeAttribute('aria-current')});
  if(active==='graph')gstep=frame;
  if(active==='error')selectedBin=Math.floor(frame/10);
  render();
}
function nav(id){
  if(location.hash!=='#'+id)history.replaceState(null,'','#'+id);
  show(id);
  if(document.querySelector('nav').getBoundingClientRect().top<0)document.querySelector('nav').scrollIntoView();
}
function render(){
  if(!shot||!active)return;
  ({wavefield:wave,graph:graph,source:source,error:errors,reflections:reflections})[active]();
}
function gallery(){
  const f=$('family').value,r=$('roster').value,grid=$('gallery');grid.replaceChildren();
  const distinct=$('distinct').checked,seen=new Set();
  for(const k of bases){
    const s=shots[k]||shots[k+'i'];
    if((f&&s.family!==f)||(r&&s.role!==r))continue;
    if(distinct&&seen.has(s.mapHash))continue;
    seen.add(s.mapHash);
    const b=document.createElement('button');
    b.setAttribute('aria-pressed',k===base(key));
    b.innerHTML='<div class="row"><b>'+k+'</b><i>'+roles[s.role]+'</i></div><canvas width="96" height="80"></canvas>'+s.family+'<small>'+fixed(s.hz)+' Hz · z = '+s.xyz[2]+' m</small>';
    const ctx=b.querySelector('canvas').getContext('2d'), raw=bin(s.preview,Uint8Array);
    raw.forEach((v,i)=>{ctx.fillStyle=rocks[v];ctx.fillRect(i%96,Math.floor(i/96),1,1)});
    b.onclick=()=>{$('models').close();select(variant(k,$('medium').value),'source')};
    grid.append(b);
  }
  $('available').textContent=grid.children.length+' shots · '+seen.size+' rock maps';
}
$('browse').onclick=()=>{stop();gallery();$('models').showModal()};
$('dismiss').onclick=()=>$('models').close();
$('family').onchange=$('roster').onchange=$('distinct').onchange=gallery;
function mechanism(){
  if(shot.force.some(v=>v!==0))return 'Vector force';
  const m=shot.M;
  if(m.every((row,i)=>row.every((v,j)=>v===(i===j?m[0][0]:0))))return 'Isotropic moment';
  return Math.abs(m[0][0]+m[1][1]+m[2][2])<1e-6&&Math.abs(m[0][0]*(m[1][1]*m[2][2]-m[1][2]*m[2][1])-m[0][1]*(m[1][0]*m[2][2]-m[1][2]*m[2][0])+m[0][2]*(m[1][0]*m[2][1]-m[1][1]*m[2][0]))<1e-6?'Double couple':'Moment tensor';
}
const material=([x,y,z])=>ids[(z*96+y)*96+x];
const sliceAxes=n=>[[1,2],[0,2],[0,1]][n];
const sourceGrid=()=>shot.xyz.map(a=>Math.round(a/32));
function texture(axis,index,colors){
  const [a,b]=sliceAxes(axis), w=dims[a],h=dims[b],q=[0,0,0];
  const c=document.createElement('canvas');c.width=w;c.height=h;const g=c.getContext('2d');
  q[axis]=index;
  for(let j=0;j<h;j++)for(let i=0;i<w;i++){
    q[a]=i;q[b]=j;
    g.fillStyle=colors[material(q)];g.fillRect(i,j,1,1);
  }
  return c;
}
function source(){
  const {xyz,force,M}=shot;
  const colors=prop===-1?rocks:shot.materials.map(r=>color(prop===6?r[0]*r[2]/1.e6:r[prop],prop));
  $('geoName').textContent=shot.family+'  /  '+key;
  $('sourceIntro').textContent=(physics(key)==='VTI'?'Vertical transverse isotropy':'Isotropic layers')+' · '+roles[shot.role]+' case · '+mechanism();
  $('rock').innerHTML='<dl>'+[
    ['Source x, y, depth',xyz.join(', ')+' m'],
    ...(force.some(v=>v!==0)?[['Force x, y, z',force.map(v=>fixed(v,3)).join(', ')]]:[]),
    ...(M.flat().some(v=>v!==0)?[['Moment tensor',M.map(row=>row.map(v=>fixed(v,3)).join('  ')).join('<br>')]]:[]),
    ['Gaussian width','72 m']
  ].map(([a,b])=>'<dt>'+a+'</dt><dd>'+b+'</dd>').join('')+'</dl>';
  $('pulseTitle').textContent='Ricker pulse  /  '+fixed(shot.hz)+' Hz';
  const chart=stage('pulse'),c=chart.g,W=chart.w-40,H=chart.h;
  const u=i=>20+W*i/200,v=a=>10+(1-a)*(H-36)/1.5;
  line(c,u(0),v(0),u(200),v(0));line(c,u(100),v(1),u(100),v(-.5),rule,1,[3,4]);
  const samples=Array.from({length:201},(_,j)=>{const a=(Math.PI*shot.hz*(j-100)/100)**2;return (1-2*a)*Math.exp(-a)});
  curve(c,samples,u,v,rust,[],2.5);
  for(let j=0;j<=200;j+=50)label(c,fixed((j-100)/100,1),u(j),H-11,'center',sub,11);
  $('position').max=dims[normal]-1;$('position').value=probe[normal];
  $('planeAt').textContent=names[normal]+' = '+probe[normal]*32+' m';
  all('[data-normal]').forEach(b=>b.setAttribute('aria-pressed',Number(b.dataset.normal)===normal));
  if(prop===-1){
    $('rocks').innerHTML=lithology.map((name,i)=>ids.includes(i)?'<span><i style="background:'+rocks[i]+'"></i>'+name+'</span>':'').join('');
  }else{
    const [lo,hi]=ranges[prop],d=prop<3?0:3;
    $('rocks').innerHTML='<span>Study scale</span><span>'+fixed(lo,d)+'</span><i class="ramp" style="background:linear-gradient(90deg,'+ramp.join(',')+')"></i><span>'+fixed(hi,d)+' '+units[prop]+'</span>';
  }
  const unit=material(probe),r=shot.materials[unit];
  $('probe').innerHTML=[
    [probe.map(x=>x*32).join(', ')+' m · x, y, depth',lithology[unit]],
    ['Vp₀ · m/s',fixed(r[0],0)],['Vs₀ · m/s',fixed(r[1],0)],['ρ · kg/m³',fixed(r[2],0)],
    ['P impedance · MRayl',fixed(r[0]*r[2]/1.e6,2)],['ε',fixed(r[3],3)],['δ',fixed(r[4],3)],['γ',fixed(r[5],3)]
  ].map(([a,b])=>'<div><span>'+a+'</span><b>'+b+'</b></div>').join('');
  const distance=shot.xyz[normal]-32*probe[normal];
  $('projection').textContent='Select a site to read its properties. The source '+(distance?'projects from '+Math.abs(distance)+' m off this slice.':'lies in this slice.')+' Markers on the block show positions through the rock.';
  const t=texture(normal,probe[normal],colors);
  drawBlock(colors,t);drawSlice(t);
}


function drawBlock(colors,t) {
  const {w,h,g}=stage('domain'), s=Math.sin(azimuth), c=Math.cos(azimuth), e=.32;
  const scale=Math.min((w-54)/136,(h-54)/(136*Math.sin(e)+80*Math.cos(e)));
  const project=q=>{
    const [x,y,z]=q.map((v,i)=>v-(dims[i]-1)/2);
    return [w/2+scale*(c*x-s*y),h/2+scale*(Math.sin(e)*(s*x+c*y)+Math.cos(e)*z)];
  };
  const toward=[s>0,c>0,false],lo=[-.5,-.5,-.5],hi=dims.map(n=>n-.5);
  const box=(a,b,color,dash)=>{
    for(let i=0;i<3;i++){
      const [j,k]=sliceAxes(i);
      for(const u of [a[j],b[j]])for(const v of [a[k],b[k]]){
        const q=[0,0,0];q[j]=u;q[k]=v;q[i]=a[i];const p=project(q);q[i]=b[i];
        line(g,...p,...project(q),color,.85,dash);
      }
    }
  };
  box(lo,hi,'#97b5c8',[3,4]);
  const uncut=$('uncut').checked;
  if(!uncut)(toward[normal]?hi:lo)[normal]=probe[normal]+(toward[normal]?.5:-.5);
  for(let n of [0,1,2]){
    const [a,b]=sliceAxes(n), q=[...lo]; q[n]=toward[n]?hi[n]:lo[n];
    const index=clamp(Math.round(q[n]-(toward[n]?.5:-.5)),0,dims[n]-1);
    const tex=(normal===n&&!uncut)?t:texture(n,index,colors);
    const o=project(q);q[a]++;const u=project(q);q[a]--;q[b]++;const v=project(q);
    const X=hi[a]-lo[a],Y=hi[b]-lo[b];
    g.save();g.transform(u[0]-o[0],u[1]-o[1],v[0]-o[0],v[1]-o[1],...o);
    g.imageSmoothingEnabled=false;g.drawImage(tex,lo[a]+.5,lo[b]+.5,X,Y,0,0,X,Y);
    if(n!==normal||uncut){
      g.fillStyle=['#00193338','#00193318','#ffffff1f'][n];g.fillRect(0,0,X,Y);
    }
    g.restore();
  }
  box(lo,hi,'#12324144',[]);
  const [a,b]=sliceAxes(normal),q=[...lo];q[normal]=probe[normal];
  const pts=[[lo[a],lo[b]],[hi[a],lo[b]],[hi[a],hi[b]],[lo[a],hi[b]]].map(([i,j])=>{
    q[a]=i;q[b]=j;return project(q);
  });
  pts.forEach((pt,i)=>line(g,...pt,...pts[(i+1)%4],ink,1.5,uncut?[3,3]:[]));
  const r1=project([0,48,5]), r2=project([95,48,5]);
  line(g,...r1,...r2,'#ffffff',4);line(g,...r1,...r2,teal,1.8);
  for(let i=0;i<96;i+=5)circle(g,...project([i,48,5]),1.5,teal,teal);
  const src=sourceGrid(),p=project(src);
  line(g,...project([...src.slice(0,2),0]),...p,'#a54a24',1.7,[3,3]);
  if(shot.force.some(v=>v!==0)){
    const [fx,fy]=project(src.map((v,i)=>v+16*shot.force[i]));
    const angle=Math.atan2(fy-p[1],fx-p[0]);
    line(g,...p,fx,fy,'#fff',4);line(g,...p,fx,fy,rust,2.5);
    for(const d of [-.55,.55])line(g,fx,fy,fx-8*Math.cos(angle+d),fy-8*Math.sin(angle+d),rust,2.5);
  }
  const mark=project(probe);
  circle(g,...mark,4,ink);circle(g,...p,6,'#d14c24');
  const m=Math.min(w/7,43),cx=w-39,cy=31;
  for(const [i,j,name] of [[c,s,'X'],[-s,c,'Y']]){
    const dx=i*m*.58,dy=j*m*.40;
    line(g,cx,cy,cx+dx,cy+dy,ink,1.4);label(g,name,cx+dx*1.34,cy+dy*1.34,'center',ink,11,true);
  }
  label(g,'Drag to rotate',12,15,'left',sub,11);
  label(g,'3.072 × 3.072 × 2.560 km',w/2,h-13,'center',sub,12,true);
}
function drawSlice(t){
  const {g,w,h}=stage('slice'), [a,b]=sliceAxes(normal);
  const scale=Math.min((w-56)/t.width,(h-40)/t.height), W=t.width*scale,H=t.height*scale;
  const left=(w-W+30)/2,top=8;
  layout.set('slice',[left,top,W,H]);
  const X=i=>left+(i+.5)*scale,Y=j=>top+(j+.5)*scale;
  g.imageSmoothingEnabled=false;g.drawImage(t,left,top,W,H);
  for(const v of [0,1,2,3]){
    label(g,String(v),X(v*1000/32),top+H+12,'center',sub,11);
    if(v*1000/32<t.height)label(g,String(v),left-9,Y(v*1000/32),'right',sub,11);
  }
  label(g,names[a]+' (km)',left+W/2,top+H+26,'center',sub,12);
  g.save();g.translate(left-28,top+H/2);g.rotate(-Math.PI/2);
  label(g,names[b]+' (km)',0,0,'center',sub,12);g.restore();
  const sx=sourceGrid(),px=X(probe[a]),py=Y(probe[b]);
  if(normal===1&&probe[1]===48||normal===2&&probe[2]===5){
    const yy=Y(normal===1?5:48);
    line(g,X(0),yy,X(95),yy,'white',3);line(g,X(0),yy,X(95),yy,teal,1.8,[6,2]);
  }else if(normal===0)circle(g,X(48),Y(5),4,teal);
  line(g,left,py,left+W,py,ink,1,[3,3]);line(g,px,top,px,top+H,ink,1,[3,3]);
  circle(g,X(sx[a]),Y(sx[b]),6,probe[normal]===sx[normal]?'#d14c24':'#fff9','#d14c24');
  circle(g,px,py,3.6,ink);
}
$('attribute').onchange=()=>{prop=Number($('attribute').value);source()};
$('position').oninput=()=>{probe[normal]=Number($('position').value);source()};
$('centerShot').onclick=()=>{probe=sourceGrid();source()};
$('centerRec').onclick=()=>{probe=[48,48,5];normal=1;source()};
$('uncut').onchange=source;
$('rotate').onclick=()=>{azimuth+=Math.PI/2;source()};
let drag=null;
$('domain').onpointerdown=e=>{drag=[e.clientX,azimuth];$('domain').setPointerCapture(e.pointerId)};
$('domain').onpointermove=e=>{
  if(!drag)return;
  azimuth=drag[1]+(e.clientX-drag[0])*.013;
  const colors=prop===-1?rocks:shot.materials.map(r=>color(prop===6?r[0]*r[2]/1.e6:r[prop],prop));
  drawBlock(colors,texture(normal,probe[normal],colors));
};
$('domain').onlostpointercapture=()=>{drag=null};
all('[data-normal]').forEach(b=>b.onclick=()=>{normal=Number(b.dataset.normal);source()});
$('slice').onclick=e=>{
  const uv=point(e);sliceAxes(normal).forEach((a,i)=>probe[a]=Math.min(dims[a]-1,Math.floor(uv[i]*dims[a])));
  source();
};
$('slice').onkeydown=e=>{
  if(!e.key.startsWith('Arrow'))return;
  e.preventDefault();const [a,b]=sliceAxes(normal);
  probe[a]=clamp(probe[a]+Number(e.key==='ArrowRight')-Number(e.key==='ArrowLeft'),0,dims[a]-1);
  probe[b]=clamp(probe[b]+Number(e.key==='ArrowDown')-Number(e.key==='ArrowUp'),0,dims[b]-1);
  source();
};
$('toField').onclick=()=>{x=clamp(Math.round(probe[0]/2),0,47);z=clamp(Math.round(probe[2]/2)-1,0,38);mode='section';nav('wavefield')};
$('to3d').onclick=()=>{
  volumeView.site=probe.map((v,i)=>clamp(Math.round((v-(i===2?2:0))/8),0,i===2?9:11));
  mode='volume';nav('wavefield');
};
$('toGeo').onclick=()=>{
  normal=1;
  probe=mode==='volume'?volumeView.grid():mode==='section'?[2*x,48,2*(z+1)]:[receiver,48,5];
  nav('source');
};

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
  const yTicks=cut?[.5,1,1.5,2]:[-.5,0,.5,1,1.5,2];
  for(const v of yTicks)label(g,v.toFixed(1),left-6,Y(cut?(v*1000-64)/64:v*50+39),'right',sub,11);
  if(w>240){
    g.save();g.translate(6,top+H/2);g.rotate(-Math.PI/2);
    label(g,cut?'Depth (km)':'Time (s)',0,0,'center',sub,11);g.restore();
  }
  if(cut&&$('horizons').checked){
    g.save();g.beginPath();g.rect(left,top,W,H);g.clip();g.beginPath();
    for(let iz=2;iz<=78;iz++)for(let ix=0;ix<=94;ix++){
      const i=(iz*96+48)*96+ix;
      const x0=(ix-.5)/2,x1=(ix+.5)/2,z0=(iz-2.5)/2,z1=(iz-1.5)/2;
      if(ids[i]!==ids[i-9216]){g.moveTo(X(x0),Y(z0));g.lineTo(X(x1),Y(z0))}
      if(ix&&ids[i]!==ids[i-1]){g.moveTo(X(x0),Y(z0));g.lineTo(X(x0),Y(z1))}
    }
    g.strokeStyle='#10272780';g.lineWidth=.85;g.stroke();g.restore();
  }
  const px=X(cut?x:receiver),py=Y(cut?z:2*frame+1);
  line(g,px,top,px,top+H,'#17313c99',.9,[3,3]);
  line(g,left,py,left+W,py,'#17313c99',.9,[3,3]);circle(g,px,py,3.1,ink);
}
function wave(){
  if(!shot)return;
  const cut=mode==='section',volume=mode==='volume',gather=mode==='gather';
  const gain=Number($('gain').value);
  for(const id of ['section','volume','gather'])$(id).setAttribute('aria-pressed',mode===id);
  $('horizonLabel').hidden=!cut;
  $('cubeTools').hidden=$('volumeLabel').hidden=$('probe3d').hidden=!volume;
  $('plots').classList.toggle('volume',volume);
  if(gather && !$('scale').disabled){
    $('scale').dataset.previous=$('scale').value;
    $('scale').value='global';
  }else if(!gather && $('scale').disabled){
    $('scale').value=$('scale').dataset.previous||'local';
  }
  $('scale').disabled=gather;
  const local=$('scale').value==='local';
  const T=volume?cube:cut?field:rec,nx=cut?48:96,nz=cut?39:140,n=volume?1440:nx*nz,off=gather?0:frame*n,half=T.length/2;
  const a=T.subarray(off,off+n),b=T.subarray(half+off,half+off+n);
  const s=(local?peak(a):volume?fullCubePeak:cut?fullFieldPeak:fullLinePeak)||1;
  if(volume){
    volumeView.draw(a,b,s,gain);
    $('plotLabel').textContent='Vertical displacement · 256 m sampling · simulation units · coarse 3D preview';
  }else{
    const r=new Float32Array(n);for(let i=0;i<n;i++)r[i]=b[i]-a[i];
    [a,b,r].forEach((u,i)=>plane('view'+i,u,nx,nz,i===2?s/gain:s));
    $('plotLabel').textContent='Vertical displacement · y = 1,536 m · '+(cut?'section':'depth 160 m')+' · simulation units';
    $('pickHint').textContent='Pick a sample on any map. Select time on the trace.';
  }
  $('resText').textContent=gain+'× (model − FD)';
  $('palette').innerHTML='−'+fmt(s)+'<i></i>+'+fmt(s);
  $('clock').textContent=sign(time())+' s';$('time').value=frame;
  const late=frame>=50;
  $('phase').textContent=(frame+1)+' / 70  ·  '+key+' · '+physics(key)+(late?'  ·  Late window':'');
  $('horizons').disabled=!cut;
  $('phase').style.color=late?rust:sub;
  trace();
}
function trace(){
  const cut=mode==='section',volume=mode==='volume',N=mode==='gather'?140:70;
  const buffer=volume?cube:cut?field:rec,offset=volume?volumeView.offset():cut?(z*48+x):receiver,stride=volume?1440:cut?1872:96;
  const a=Array.from({length:N},(_,i)=>buffer[i*stride+offset]);
  const b=a.map((_,i)=>buffer[(N+i)*stride+offset]),d=a.map((u,i)=>b[i]-u);
  const {g,w,h}=stage('trace'),left=57,W=w-left-15,H=h-40,top=14;
  const M=Math.max(peak(a),peak(b),peak(d),1e-15)*1.04;
  const X=t=>left+(t+.80)/2.8*W, Y=v=>top+H*(.5-.5*v/M), T=i=>X((i+1)*(N===70?.04:.02)-.80);
  layout.set('trace',[left,top,W,H]);g.fillStyle='#f6e5d8';g.fillRect(X(1.20),top,X(2)-X(1.20),H);
  line(g,X(0),top,X(0),top+H,'#719292',1,[4,3]);
  for(const v of [-M,0,M]){line(g,left,Y(v),left+W,Y(v));label(g,v?String(Number(v.toPrecision(2))):'0',left-6,Y(v),'right',sub,11)}
  for(const t of [-.80,0,.80,1.20,1.60,2])label(g,t.toFixed(1),X(t),top+H+16,'center',sub,11);
  if(w>460){
    label(g,'Time (s)',X(.4),top+H+16,'center',sub,11);
    label(g,'Source peak',X(0),6,'center',sub,11);
    label(g,'Late interval',X(1.6),6,'center',rust,11);
  }
  curve(g,a,T,Y,ink);curve(g,b,T,Y,teal,[6,4]);curve(g,d,T,Y,rust,[2,3],1.6);
  const i=N===70?frame:frame*2+1;line(g,T(i),top,T(i),top+H,ink,.9);circle(g,T(i),Y(b[i]),3.7,teal);
  const site=volume?volumeView.grid().map(v=>v*32):[cut?x*64:receiver*32,1536,cut?(z+1)*64:160];
  $('traceLoc').textContent='x, y, depth = '+site.join(', ')+' m  ·  time in seconds';
  $('values').innerHTML=[a[i],b[i],d[i]].map((v,j)=>'<span style="color:'+[ink,teal,rust][j]+'">'+['FD ≈','Model ≈','Δ ≈'][j]+' '+fmt(v)+'</span>').join('');
}
function setFrame(i){frame=clamp(i,0,69);wave()}
function setMode(m){
  if(mode==='volume'&&m==='section'){x=volumeView.site[0]*4;z=volumeView.site[2]*4}
  if(mode==='section'&&m==='volume'){
    volumeView.site=[Math.min(11,Math.round(x/4)),6,Math.min(9,Math.round(z/4))];
  }
  mode=m;stop();wave();
}
for(const view of ['section','gather','volume'])$(view).onclick=()=>setMode(view);
$('horizons').onchange=$('scale').onchange=$('gain').onchange=wave;
$('time').oninput=e=>{stop();setFrame(Number(e.target.value))};
$('prev').onclick=()=>{stop();setFrame(frame-1)};$('next').onclick=()=>{stop();setFrame(frame+1)};
$('launch').onclick=()=>{stop();setFrame(19)};
$('tail').onclick=()=>{stop();setFrame(59)};
$('mid').onclick=()=>{stop();setFrame(39)};
$('play').onclick=()=>{
  if(playing!==null){stop();return}
  if(frame===69)setFrame(0);
  $('play').textContent='Ⅱ Pause';$('play').ariaLabel='Pause frames';
  playing=setInterval(()=>{setFrame(frame+1);if(frame===69)stop()},150);
};
$('trace').onclick=e=>{stop();setFrame(timeIndex(-.8+2.8*point(e)[0]))};
all('#plots canvas').forEach(c=>{
  c.onclick=e=>{
    if(mode==='volume')return;
    stop();const [u,v]=point(e);
    if(mode==='section'){x=Math.round(u*47);z=Math.round(v*38)}
    else{receiver=Math.round(u*95);frame=clamp(Math.round((v*139-1)/2),0,69)}
    wave();
  };
  c.onkeydown=e=>{
    if(!e.key.startsWith('Arrow')&&!(mode==='volume'&&['PageDown','PageUp'].includes(e.key)))return;
    e.preventDefault();stop();
    const dx=Number(e.key==='ArrowRight')-Number(e.key==='ArrowLeft'),dy=Number(e.key==='ArrowDown')-Number(e.key==='ArrowUp');
    if(mode==='volume')volumeView.move(dx,dy,Number(e.key==='PageDown')-Number(e.key==='PageUp'));
    else if(mode==='section'){x=clamp(x+dx,0,47);z=clamp(z+dy,0,38)}
    else{receiver=clamp(receiver+dx,0,95);frame=clamp(frame+dy,0,69)}
    wave();
  };
});


// Volumes use z, y, x order. Labels use x, y, z, with depth positive downward.
const flat=([z,y,x])=>z*144+y*12+x;
const pos=([z,y,x])=>'('+[x,y,z].join(', ')+')';
const state=(j,t=gstep)=>t<0?0:shot.hp*(hs[1440*t+j]/255)**2;
function graph(){
  const [d,y,x]=node,idx=flat(node);
  $('gtime').value=gstep;$('depth').value=d;
  $('gt').textContent='Frame '+(gstep+1)+' / 70  ·  '+sign((gstep-19)*.04)+' s';
  for(let i=0;i<144;i++){
    const j=d*144+i,b=$('atlas').children[i],w=hs[gstep*1440+j]/255;
    b.style.backgroundColor='rgb('+[238-238*w,248-150*w,246-150*w].map(Math.round).join(',')+')';
    b.title='x, y, z '+pos([d,Math.floor(i/12),i%12])+' · RMS '+fmt(state(j));
    b.setAttribute('aria-label',b.title);b.setAttribute('aria-pressed',idx===j);
  }
  $('smax').textContent='Peak '+fmt(shot.hp);
  $('nodeLabel').textContent='Block '+pos(node)+' · RMS '+fmt(state(idx));
  $('nodePlace').textContent='Decoded sites in metres · x '+x*256+'–'+(x*256+192)+', y '+y*256+'–'+(y*256+192)+', depth '+(d*256+64)+'–'+Math.min(2496,d*256+256);
  const links=[];let html='';
  for(const dz of [-1,0,1]){
    html+='<div><small>'+['Above','Same depth','Below'][dz+1]+'</small><div class="patch">';
    for(const dy of [-1,0,1])for(const dx of [-1,0,1]){
      const neighbor=[d+dz,y+dy,x+dx],k=Math.abs(dx)+Math.abs(dy)+Math.abs(dz);
      if(k===0){html+='<span class="self">In</span>';continue}
      if(k>1){html+='<span class="missing">·</span>';continue}
      if(neighbor.some((v,i)=>v<0||v>=[10,12,12][i])){html+='<span class="missing">–</span>';continue}
      const rms=state(flat(neighbor),gstep-1);
      const text='From '+pos(neighbor)+' · 12 projected values · previous sender RMS '+fmt(rms);
      html+='<button class="face" data-detail="'+text+'" aria-label="'+text+'">12</button>';
      links.push({rms,text});
    }
    html+='</div></div>';
  }
  $('net').innerHTML=html;
  $('neighborInfo').textContent='Largest prior state · '+links.sort((a,b)=>b.rms-a.rms)[0].text;
  all('#net button').forEach(b=>{b.onfocus=b.onmouseenter=b.onclick=()=>{$('neighborInfo').textContent=b.dataset.detail}});
  $('incoming').textContent=links.length+' face neighbors · '+(12*links.length)+' message coordinates · '+((6-links.length)*12)+' zeros outside the domain';
  $('corner').textContent=idx===0?'Inspect center':'Inspect a corner';
}
$('flow').innerHTML=[
  ['1 · Drive','The prescribed source and sampled geology set approximate arrival times along straight and surface-mirrored paths. Pulse features drive every block at each 40 ms step.'],
  ['2 · Exchange','Each block uses its last two states and up to six face neighbors. Learned projections send 12 values per link. Local rock properties and contrast modulate the update.'],
  ['3 · Decode','A shared basis maps 48 latent coordinates back to 4 × 4 × 4 sites with three displacement components. A separate readout predicts the receiver line.']
].map(([a,b])=>'<div><b>'+a+'</b><p>'+b+'</p></div>').join('');
$('linknote').textContent='Pick a green link to inspect the sender’s prior state. RMS summarizes its 48 POD coordinates in decoder units, before division by five and projection. It does not measure message strength, elastic energy or causal influence.';
$('training').innerHTML='<p>Joint embedding predictive architecture (JEPA) training asks one block to predict features of a hidden neighbor 40, 80 and 160 ms ahead. A moving teacher supplies targets from the simulated future. Direct training uses future proper orthogonal decomposition (POD) coordinates. The deployed predictor has no teacher and receives no simulated wavefield at a new source.</p>'+
  '<p>The lattice contains 12 × 12 × 10 disjoint blocks. Packing repeats the deepest sample plane, then drops it after decoding. Each block receives a source signal directly. Neighbor communication alone cannot explain a successful forecast.</p>';
for(let i=0;i<10;i++)$('depth').add(new Option(i+' · '+(256*i+64)+' m',i));
for(let i=0;i<144;i++){
  const b=document.createElement('button');
  b.onclick=()=>{stop();node=[node[0],Math.floor(i/12),i%12];graph()};
  b.onkeydown=e=>{
    const next={ArrowUp:i-12,ArrowDown:i+12,ArrowLeft:i-1,ArrowRight:i+1}[e.key];
    if(next===undefined)return;e.preventDefault();
    const nb=$('atlas').children[clamp(next,0,143)];nb.focus();nb.click();
  };
  $('atlas').append(b);
}
$('depth').onchange=e=>{stop();node[0]=Number(e.target.value);graph()};
$('corner').onclick=()=>{stop();node=flat(node)===0?[3,6,6]:[0,0,0];graph()};
$('gtime').oninput=e=>{stop();gstep=Number(e.target.value);graph()};
$('gplay').onclick=()=>{
  if(playing!==null){stop();return}
  if(gstep===69){gstep=0;graph()}
  $('gplay').textContent='Ⅱ Pause';
  playing=setInterval(()=>{gstep++;graph();if(gstep>=69)stop()},220);
};
$('decode').onclick=()=>{mode='volume';frame=gstep;volumeView.site=[node[2],node[1],node[0]];nav('wavefield')};

function reflections(){
  const suffix=$('pair').value, keys=['P1'+suffix,'P2'+suffix], pair=keys.map(k=>shots[k].pair);
  const [a,b]=pair;
  $('paths').textContent='The top of the limestone moves from '+a.boundaries[0]+' to '+b.boundaries[0]+' m. Source depth is '+shots[keys[0]].xyz[2]+' m. The probe lies at '+a.probe+' m on the same vertical line. The nominal reflected P pulse shifts by '+fixed((b.time-a.time)*1000,0)+' ms.';
  for(const [i,p] of pair.entries()){
    const {g,w,h}=stage('ray'+i),Y=z=>10+(h-32)*z/2560;
    const edge=[0,...p.boundaries,2560];
    for(let j=0;j<3;j++){
      g.fillStyle=rocks[[1,6,7][j]];g.fillRect(8,Y(edge[j]),w-16,Y(edge[j+1])-Y(edge[j]));
    }
    const sx=w*.27,sy=Y(shots[keys[i]].xyz[2]),probe=Y(p.probe),yy=Y(p.boundaries[0]);
    for(const [d,y] of [[-1,sy],[1,probe]]){
      const x=sx+d*5;
      line(g,x,y,x,yy,'white',2.2);line(g,x,yy,sx,yy,'white',2.2);
      const mid=(y+yy)/2;
      for(const m of [-1,1])line(g,x,mid,x+m*3,mid+d*5,'white',2);
    }
    circle(g,sx-5,sy,5,'#d14c24');circle(g,sx+5,probe,5,ink);
    label(g,'Source',sx+17,sy,'left','white',12,true);label(g,'Probe',sx+17,probe,'left','white',12,true);
    label(g,p.boundaries[0]+' m',w-15,yy-11,'right','white',11,true);
    label(g,'P–P  '+fixed(p.time,3)+' s',w/2,h-10,'center',ink,12,true);
    $('pair'+i).textContent='Open '+keys[i]+' at the probe →';
    $('pair'+i).onclick=()=>{x=24;z=p.probe/64-1;frame=timeIndex(p.time);mode='section';select(keys[i],'wavefield')};
  }
  const d=a.waves.map((row,j)=>row.map((v,i)=>v-b.waves[j][i]));
  const {g,w,h}=stage('deltas'),left=48,W=w-left-14,H=(h-55)/3;
  const X=t=>left+(t+.8)*W/2.8,T=i=>X((i-19)*.04);
  const max=Math.max(...a.waves.map(peak),...b.waves.map(peak),1.e-15);
  [a.waves,b.waves,d].forEach((waves,j)=>{
    const top=26+j*H, range=j===2?Math.max(...d.map(peak),1.e-15):max;
    const Y=v=>top+H*.5-H*.39*v/range;
    for(const v of [0,-range,range]){
      line(g,left,Y(v),left+W,Y(v),rule);
      label(g,v?String(Number(v.toPrecision(2))):'0',left-5,Y(v),'right',sub,10);
    }
    label(g,j===2?keys.join(' − '):keys[j],left,top,'left',ink,12,true);
    for(const p of pair)line(g,X(p.time),top+4,X(p.time),top+H-10,rust,1,[3,3]);
    curve(g,waves[0],T,Y,ink,[],2);curve(g,waves[1],T,Y,teal,[6,4],2);
  });
  for(const [i,p] of pair.entries())label(g,keys[i],X(p.time),9,'center',rust,11,true);
  for(const t of [-.8,-.4,0,.4,.8,1.2,1.6,2])label(g,fixed(t,1),X(t),h-18,'center',sub,11);
  label(g,'Time from source peak (s)',w/2,h-5,'center',sub,11);
  const norm=v=>Math.hypot(...v);
  const err=norm(d[1].map((v,i)=>v-d[0][i]))/norm(d[0]);
  $('pairRead').innerHTML='<b>Full difference-trace error  '+pct(err*100)+'</b><small>Original samples before display compression. The lower plot uses its own amplitude limits.</small>';
}
$('pair').onchange=reflections;


function errors(){
  $('errTitle').textContent=key+' · Seed '+shot.seed+' · 3D displacement in seven non-overlapping 0.4 s intervals';
  const {g,w,h}=stage('drift'),left=w<520?44:65,top=34,W=w-left-7,H=h-66;
  layout.set('drift',[left,top,W,H]);
  const X=i=>left+(i+.5)*W/7;
  g.fillStyle='#fff1e9';g.fillRect(X(4.5),top,2*W/7,H);
  g.fillStyle='#d4ebe5aa';g.fillRect(X(selectedBin-.5),top,W/7,H);
  for(let j=0;j<2;j++){
    const m=j?shot.shares:shot.bins;
    const M=Math.max(10,Math.ceil(Math.max(...m)/10)*10),Y=v=>top+H*(.41+j*.575-.405*v/M);
    const col=j?ink:rust;
    label(g,j?'FD squared displacement share':'Relative 3D error',left,Y(M)-13,'left',col,12,true);
    for(const v of [0,M/2,M]){
      line(g,left,Y(v),left+W,Y(v),rule);
      label(g,(v>9999?Number(v.toPrecision(2)).toExponential(1):v)+'%',left-5,Y(v),'right',sub,10);
    }
    m.forEach((v,i)=>{
      const barWidth=W/11;g.fillStyle=i===selectedBin?teal:col;
      g.fillRect(X(i)-barWidth/2,Y(v),barWidth,Y(0)-Y(v));
      if(w>590)label(g,v==null?'—':pct(v,1),X(i),v<M*.21?Y(v)-9:Y(v)+11,'center',v<M*.21?sub:'#fff',11,true);
      if(j)label(g,fixed((i-1)*.4,1),X(i),Y(0)+12,'center',sub,11);
    });
  }
  label(g,'Interval end (s)',left+W/2,h-5,'center',sub,11);
  const i=selectedBin;
  $('bin').textContent='('+sign((i-2)*.4)+', '+sign((i-1)*.4)+'] s  ·  '+(shot.bins[i]==null?'No signal':pct(shot.bins[i])+' 3D error')+'  ·  '+pct(shot.shares[i],3)+' of FD squared displacement';
  $('lateNote').textContent='The final 0.8 s hold '+pct(shot.shares[5]+shot.shares[6],3)+' of the squared FD displacement and '+pct(shot.efrac)+' of the total squared residual. The late vertical gather error is '+pct(shot.lateLine)+'.';
  const origin=shot.origin==='fresh'?'new':'archived';
  $('speed').textContent='For '+key+', source features, graph steps and decoding took '+seconds(shot.wall)+'. '+(shot.fd==null?'No FD time is available for this shot.':'The '+origin+' FD run took '+seconds(shot.fd)+'.')+' Single timings exclude training. System load and hardware can differ. The accuracy levels differ too.';
  const controls=shot.controls;
  $('ablation').hidden=!controls.direct;
  if(controls.direct){
    const labels={jepa:'JEPA',direct:'Direct',frozen:'Frozen',isolated:'Isolated',mute:'Muted','local-rock':'No local gates'};
    const delta=i=>{
      const d=controls.jepa[i]-controls.direct[i];
      return Math.abs(d)<.005?'changes by less than 0.005 percentage points':(d>0?'rises':'falls')+' by '+fixed(Math.abs(d))+' percentage points';
    };
    $('effect').textContent='For '+key+', switching from direct targets to JEPA, the full 3D error '+delta(0)+' and the late 3D error '+delta(1)+'. One shot and one training seed cannot establish an overall advantage.';
    $('controls').innerHTML=Object.entries(controls).map(([k,values])=>'<tr class="'+(k==='jepa'?'chosen':'')+'"><td>'+labels[k]+'</td>'+values.map((v,i)=>'<td>'+(i===4?seconds(v):pct(v))+'</td>').join('')+'</tr>').join('');
  }
  comparison();
}
function comparison(){
  const role=$('split').value;
  const shown=keys.filter(k=>!role||shots[k].role===role);
  $('summary').textContent='Seed 17 · '+shown.length+(shown.length===1?' record.':' records.')+' The late interval is (+1.20, +2.00] s. The training set uses VTI. Isotropic versions of its inputs are labeled “Train geometry”.';
  $('results').innerHTML=shown.map(k=>{
    const s=shots[k],vals=[physics(k),roles[s.role],pct(s.full),pct(s.late),pct(s.fullLine),pct(s.lateLine),seconds(s.wall),seconds(s.fd)];
    return '<tr class="'+(k===key?'chosen':'')+'"><td><button data-view="'+k+'">'+k+'</button></td>'+vals.map(v=>'<td>'+v+'</td>').join('')+'</tr>';
  }).join('');
  all('[data-view]').forEach(b=>b.onclick=()=>select(b.dataset.view,'wavefield'));
}
$('split').onchange=comparison;
$('drift').onclick=e=>{selectedBin=clamp(Math.floor(point(e)[0]*7),0,6);errors()};
$('drift').onkeydown=e=>{
  if(!['ArrowLeft','ArrowRight'].includes(e.key))return;
  e.preventDefault();selectedBin=clamp(selectedBin+(e.key==='ArrowLeft'?-1:1),0,6);errors();
};
$('inspect').onclick=()=>{frame=selectedBin*10+4;mode='section';nav('wavefield')};
for(const k of bases)$('shot').add(new Option(k+'  ·  '+(shots[k]||shots[k+'i']).family,k));
for(const suffix of ['','i']){
  if(bases.some(k=>shots[k+suffix]))$('medium').add(new Option(physics('P1'+suffix),suffix));
  if(shots['P1'+suffix]?.pair&&shots['P2'+suffix]?.pair)$('pair').add(new Option(physics('P1'+suffix),suffix));
}
$('pTab').hidden=!$('pair').options.length;
$('family').add(new Option('Every family',''));
for(const name of [...new Set(keys.map(k=>shots[k].family))].sort())$('family').add(new Option(name,name));
for(const id of ['roster','split']){
  $(id).add(new Option('All roles',''));
  const list=id==='split'?keys:bases.map(k=>variant(k,''));
  for(const [v,title] of Object.entries(roles))if(list.some(k=>shots[k].role===v))$(id).add(new Option(title,v));
}
$('galleryNote').textContent='Center sections at y = 1,536 m · '+bases.length+' source and geology configurations · '+keys.length+' forecasts. Map counts use the full 3D rock IDs. For pairs, roles refer to VTI inputs.';
$('shot').onchange=()=>select(variant($('shot').value,$('medium').value));
$('medium').onchange=loadShot;
all('[data-tab]').forEach(b=>b.onclick=()=>nav(b.dataset.tab));
all('[data-go]').forEach(b=>b.onclick=()=>nav(b.dataset.go));
window.onhashchange=()=>{if(location.hash.slice(1)!==active)show(location.hash.slice(1))};
window.onresize=()=>{requestAnimationFrame(render)};
document.addEventListener('visibilitychange',()=>{if(document.hidden)stop()});
const initial=new URLSearchParams(location.search).get('shot');
const start=initial&&Object.hasOwn(shots,initial)?initial:shots.X05?'X05':keys[0];
setSelectors(start);
show(location.hash.slice(1));loadShot();
