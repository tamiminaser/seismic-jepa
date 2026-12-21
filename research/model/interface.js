
// Orthographic, front-to-back volume integration on CPU. X,Y horizontal, Z down.
const bg=[9,21,41], palette=[[174,250,255],[43,205,246],[26,98,192],bg,[165,54,65],[255,118,58],[255,231,163]];
const lut=new Uint8ClampedArray(2049*4);
for(let i=0;i<=2048;i++){
  const v=i/1024-1,a=3+3*Math.sign(v)*Math.pow(Math.abs(v),.82),j=Math.min(5,Math.floor(a));
  for(let c=0;c<3;c++)lut[4*i+c]=palette[j][c]*(1-a+j)+palette[j+1][c]*(a-j);
  lut[4*i+3]=255;
}
const temp=document.createElement('canvas');
function canvas2d(el){
  const rect=el.getBoundingClientRect(),dpr=Math.min(window.devicePixelRatio||1,2);
  const w=Math.round(rect.width*dpr),h=Math.round(rect.height*dpr);
  if(el.width!==w||el.height!==h){el.width=w;el.height=h}
  const ctx=el.getContext('2d');ctx.setTransform(dpr,0,0,dpr,0,0);
  return [ctx,rect.width,rect.height];
}
function blit(el,img,grid=false){
  const [g,w,h]=canvas2d(el);
  if(temp.width!==img.width)temp.width=temp.height=img.width;
  temp.getContext('2d').putImageData(img,0,0);
  g.imageSmoothingEnabled=true;g.imageSmoothingQuality='high';
  const start=grid?.5:0;
  g.drawImage(temp,start,start,img.width-2*start,img.height-2*start,0,0,w,h);
  return [g,w,h];
}
function mark(g,x,y,source,r){
  g.beginPath();
  if(source){
    for(let i=0;i<8;i++){g.moveTo(x,y);g.lineTo(x+r*Math.cos(i*Math.PI/4),y+r*Math.sin(i*Math.PI/4))}
    g.strokeStyle='#091529';g.lineWidth=3.6;g.stroke();g.strokeStyle='white';g.lineWidth=1.7;g.stroke();
  }else{
    g.moveTo(x-r,y-r*.66);g.lineTo(x+r,y-r*.66);g.lineTo(x,y+r);g.closePath();
    g.fillStyle='#ffc850';g.strokeStyle='#10182b';g.lineWidth=1.4;g.fill();g.stroke();
  }
}
function section(el,plane,f,mode){
  const {n,sx,sy,sz}=config,w=n+1,d=w*w;
  const im=temp.getContext('2d').createImageData(w,w),p=im.data;
  const [off,a,b,x,y,z0,src1,src2,src3]=plane==='xz'?[ry*w,1,d,rx,rz,ry,sx,sz,sy]:
     plane==='yz'?[rx,w,d,ry,rz,rx,sy,sz,sx]:[rz*d,1,w,rx,ry,rz,sx,sy,sz];
  const col=config.rocks?Earth.colors(config,'rock'):null;
  const mag=1024/((mode==='diff'?f.emax:f.max)||1);
  for(let v=0;v<w;v++)for(let u=0;u<w;u++){
    const i=off+a*u+b*v,k=4*(v*w+u),B=result.mask[i];
    if(mode==='velocity'){
      if(col){for(let q=0;q<3;q++)p[k+q]=col[B][q]}
      else {p[k]=B?36:18;p[k+1]=B?167:53;p[k+2]=B?165:86;}
    }else{
      const val=mode==='diff'||mode==='fixed'?f.hat[i]-f.ref[i]:f[mode][i];
      const c=4*Math.min(2048,Math.max(0,Math.round(1024+mag*val)));
      const tint=(col?0:B)*Math.max(0,1-Math.abs(mag*val)/600);
      p[k]=lut[c]+10*tint;p[k+1]=lut[c+1]+28*tint;p[k+2]=lut[c+2]+29*tint;
      if(col){
        const opacity=.27*Math.max(0,1-Math.abs(mag*val)/500);
        for(let q=0;q<3;q++)p[k+q]+=opacity*(col[B][q]-p[k+q]);
      }
      if((u&&B!==result.mask[i-a])||(v&&B!==result.mask[i-b])){
        p[k]+=(129-p[k])*.48;p[k+1]+=(211-p[k+1])*.48;p[k+2]+=(205-p[k+2])*.48;
      }
    }
    p[k+3]=255;
  }
  const [g,W,H]=blit(el,im,true),X=W*x/n,Y=H*y/n;
  g.setLineDash([4,4]);g.strokeStyle='#dceaf38a';g.lineWidth=1;g.beginPath();
  g.moveTo(X,0);g.lineTo(X,H);g.moveTo(0,Y);g.lineTo(W,Y);g.stroke();g.setLineDash([]);
  if(z0===src3)mark(g,W*src1/n,H*src2/n,true,7);
  mark(g,X,Y,false,6);
}
function trilinear(p,i,w,d,x,y,z){
  const a=p[i]+(p[i+1]-p[i])*x;
  const b=p[i+w]+(p[i+w+1]-p[i+w])*x;
  i+=d;
  const c=p[i]+(p[i+1]-p[i])*x;
  const e=p[i+w]+(p[i+w+1]-p[i+w])*x;
  return (a+(b-a)*y)*(1-z)+(c+(e-c)*y)*z;
}
function cube(f){
  const n=config.n,w=n+1,d=w*w,cut=$('view').value==='cut',mode=$('mode').value;
  const size=playing||drag?150:306,zoom=+$('zoom').value/100;
  const ratio=.57*zoom,ca=Math.cos(azimuth),sa=Math.sin(azimuth),ce=Math.cos(elevation),se=Math.sin(elevation);
  const nx=sa*ce,ny=-ca*ce,nz=-se,ux=ca,uy=sa,vx=sa*se,vy=-ca*se,vz=ce;
  const surface=temp.getContext('2d'),ims=maps.map(()=>surface.createImageData(size,size));
  const pixels=ims.map(i=>i.data);
  const p=f.ref,q=f.hat;
  const inv=1/(f.max||1),gain=mode==='auto'&&f.emax>1e-10*f.max?1/f.emax:inv;
  const step=playing||drag?1.0:.59,vel=mode==='velocity';
  const geoColors=vel&&config.rocks?Earth.colors(config,'rock'):null;
  const ch=new Float64Array(12);
  const sx=config.sx,sy=config.sy;
  for(let j=0;j<size;j++)for(let i=0;i<size;i++){
    const index=(j*size+i)*4;
    const X=((i+.5)/size-.5)*n/ratio,Y=((j+.5)/size-.5)*n/ratio;
    const ox=n*.5+ux*X+vx*Y,oy=n*.5+uy*X+vy*Y,oz=n*.5+vz*Y;
    const dx=nx||1e-12,dy=ny||1e-12,dz=nz||1e-12;
    const x0=-ox/dx,x1=(n-ox)/dx,y0=-oy/dy,y1=(n-oy)/dy,z0=-oz/dz,z1=(n-oz)/dz;
    const start=Math.min(Math.max(x0,x1),Math.max(y0,y1),Math.max(z0,z1));
    const end=Math.max(Math.min(x0,x1),Math.min(y0,y1),Math.min(z0,z1));
    ch.fill(0);
    for(let t=start-step*.35;t>end;t-=step){
      const x=ox+t*nx,y=oy+t*ny,z=oz+t*nz;
      if(cut&&x>=sx&&y<=sy)continue;
      const xx=Math.min(n-1,x|0),yy=Math.min(n-1,y|0),zz=Math.min(n-1,z|0),idx=xx+w*yy+d*zz;
      const a=trilinear(p,idx,w,d,x-xx,y-yy,z-zz),b=trilinear(q,idx,w,d,x-xx,y-yy,z-zz);
      const vals0=a*inv,vals1=b*inv,vals2=(b-a)*gain;
      if(vel&&ch[11]<.99){
        const B=result.mask[Math.round(x)+w*Math.round(y)+d*Math.round(z)];
        const opa=(1-ch[11])*(geoColors?.44:B?.36:.004)*step;
        if(geoColors){for(let q=0;q<3;q++)ch[8+q]+=opa*geoColors[B][q]}
        else{ch[8]+=opa*(B?29:43);ch[9]+=opa*(B?177:102);ch[10]+=opa*(B?176:163)}
        ch[11]+=opa;
      }
      for(let k=0;k<(vel?2:3);k++){
        const v=k===0?vals0:k===1?vals1:vals2,l=k*4,abs=Math.min(1,Math.abs(v));
        if(abs<.037||ch[l+3]>.993)continue;
        const opacity=(1-ch[l+3])*Math.min(.96,step*1.2*abs*abs);
        const color=4*Math.round(1024+Math.sign(v)*1024*Math.min(1,.12+abs*1.26));
        ch[l]+=opacity*lut[color];ch[l+1]+=opacity*lut[color+1];ch[l+2]+=opacity*lut[color+2];ch[l+3]+=opacity;
      }
    }
    for(let k=0;k<3;k++){
      const dst=pixels[k],l=4*k;
      for(let c=0;c<3;c++)dst[index+c]=ch[l+c]+(1-ch[l+3])*bg[c];
      dst[index+3]=255;
    }
  }
  maps.forEach((el,k)=>{
    const [g,W,H]=blit(el,ims[k]);
    const project=(x,y,z)=>[W*(.5+ratio*(ux*(x-.5)+uy*(y-.5))),H*(.5+ratio*(vx*(x-.5)+vy*(y-.5)+vz*(z-.5)))];
    g.strokeStyle='#8eaac458';g.lineWidth=1;g.beginPath();
    for(let axis=0;axis<3;axis++)for(let x=0;x<2;x++)for(let y=0;y<2;y++){
      const a=[x,y];a.splice(axis,0,0);g.moveTo(...project(...a));a[axis]=1;g.lineTo(...project(...a));
    }
    g.stroke();
    mark(g,...project(sx/n,sy/n,config.sz/n),true,6);
    mark(g,...project(rx/n,ry/n,rz/n),false,5.5);
    const L=Math.min(17,W/15),X=L*2,Y=H-L*2;
    g.font='bold 10px Arial';g.textBaseline='middle';g.textAlign='center';
    for(const [x,y,c,label] of [[ux,vx,'#ffac87','X'],[uy,vy,'#7ce6d6','Y'],[0,vz,'#a4bef8','Z']]){
      g.strokeStyle=c;g.fillStyle=c;g.lineWidth=1.3;g.beginPath();g.moveTo(X,Y);g.lineTo(X+x*L,Y+y*L);g.stroke();
      g.fillText(label,X+x*(L+8),Y+y*(L+8));
    }
  });
}

const $=id=>document.getElementById(id);
const maps=[$('fd'),$('pred'),$('diff')],planes=['xz','yz','xy'];
let result,config,rx=30,ry=20,rz=15,playing=false,frame=17,stamp=0,anim,delay,job,revision=0;
let savedPoint=[.25,.625,.375];
let receiverGrid=40,azimuth=.68,elevation=.42,drag=null,active='default',memo=null;
const pct=x=>x==null?'—':x<1e-10?'< 10⁻⁸%':(100*x).toFixed(x<.001?6:x<.01?3:2)+'%';
const fmt=x=>x.toLocaleString('en-US');
const fill=s=>s.style.setProperty('--pct',100*(s.value-s.min)/(s.max-s.min)+'%');
const ix=()=>rx+(config.n+1)*(ry+(config.n+1)*rz);
const position=(x,y,z)=>[x,y,z].map(k=>Math.round(k*config.dx)).join(', ')+' m';
const isCube=()=>['cut','volume'].includes($('view').value);
const setCamera=()=>{azimuth=.68;elevation=.42;$('zoom').value=100;fill($('zoom'))};
const knobs=['speed','vs','eps','delta','gamma','other','vsB','epsB','deltaB','gammaB','freq'];
const experiments=['basin','rift','arch','default','channel','ps','null','sh','sh0'];
const labels={uz:'Z displacement',ux:'X displacement',uy:'Y displacement',div:'Divergence',curl:'Curl Y',mag:'Magnitude'};
function params(){
  const n=+$('size').value,dx=640/n;
  const [sx,sy,sz]=({saved:savedPoint,default:[.5,.5,.375],center:[.5,.5,.5],shallow:[.5,.5,.25],side:[.25,.625,.375],ps:[.5,.5,.3125]})[$('shot').value].map(x=>Math.round(x*n));
  const p={n,dx,sx,sy,sz,depth:$('kind').value==='flat'?.625:.675,sigma:22,kind:$('kind').value,model:$('model').value,source:$('source').value};
  for(const id of knobs){
    const anis=/^(eps|delta|gamma)/.test(id);
    p[id]=+$(id).value/(anis?100:1);
    $(id+'Val').textContent=anis?p[id].toFixed(2):fmt(p[id])+(id==='freq'?' Hz':' m/s');
    fill($(id));
  }
  if(p.kind==='basin'){
    Object.assign(p,layout);
    p.rocks=layout.rocks.map(r=>({...r}));
  }
  return p;
}
const guide={
 basin:'Ten rock types, two curved faults and a salt intrusion. Use the full Stage 5 forecast to check the compressed result.',
 rift:'Fault-dominated basin with a broad channel. This preset removes the salt body.',
 arch:'Folded reservoir and seal without salt or fault displacement.',
 channel:'The curved channel is absent from training. Try the fixed sine basis at the same rank.',
 default:'Compare 16³, 20³ and 24³ under Forecast method. Drag any cube to rotate all three.',
 ps:'An explosive source above a flat contrast. Inspect Curl Y at 240 ms, then select No interface.',
 null:'The reference curl is small in uniform rock. Check how much rotation the compressed forecast adds.',
 sh:'Y force, 240 m along X. The transverse peak occurs at 176 ms. Compare with γ = 0.',
 sh0:'Same shot, γ = 0. The transverse peak occurs at 216 ms.',
 custom:'Changes trigger a new simulation. A and B use the same density. Speeds are in m/s.'
};
function loadCase(id,method,example){
  const p=preset(id),ps=id==='ps'||id==='null',sh=id==='sh'||id==='sh0';
  if(!method)method=p.kind==='basin'?'guided':'pod20';
  const study=example&&example.id&&example.id.startsWith('blind');
  $('savedPosition').hidden=!study;
  if(example)Object.assign(p,{freq:example.freq,source:example.source});
  active=id;setCamera();if(p.kind==='basin')resetEarth(id);
  if(study){
    savedPoint=[example.sx,example.sy,example.sz].map(x=>x/48);
    for(const k of geomKnobs){layout[k]=example[k];$(k).value=layout[k];geoOutput(k)}
    active='custom';
  }
  if(p.kind==='basin'){
    const index=study?checks.guided.findIndex(x=>x.id===example.id):3+['basin','rift','arch'].indexOf(id)+(example?.shot==='shallow'?3:example?.shot==='center'?6:0);
    $('caseList').value=index;studyReport();
  }
  for(const k of knobs)$(k).value=Math.round(p[k]*(/^(eps|delta|gamma)/.test(k)?100:1));
  const defaults={size:p.n,kind:p.kind,shot:id==='channel'||p.kind==='basin'?'side':ps?'ps':sh?'center':'default',source:p.source,view:ps?'xz':sh?'xy':'cut',model:method,
     component:id==='channel'?'ux':ps?'curl':sh?'uy':'uz',sliceMode:'ref',mode:'auto',rate:1,angle:45};
  if(example)defaults.shot=study?'saved':({offset:'side',shallow:'shallow',center:'default'})[example.shot];
  for(const [k,v] of Object.entries(defaults))$(k).value=v;
  [rx,ry,rz,frame]=p.kind==='basin'?[28,24,19,22]:id==='channel'?[30,27,24,22]:ps?[36,24,22,30]:sh?[35,20,20,id==='sh'?22:27]:[30,20,15,17];
  receiverGrid=p.n;config=null;result=null;memo=null;compute();
}
function compute(){
  pause();clearTimeout(delay);
  const token=++revision;
  if(job){job.terminate();job=null}
  solverSwitch();
  const c=params(),law=c.model;
  for(const id of experiments)$(id).setAttribute('aria-pressed',String(active===id));
  $('guide').textContent=guide[active];studio(c);
  $('notice').textContent='';$('download').disabled=true;document.body.classList.add('busy');
  function fail(e){
    if(token!==revision)return;
    document.body.classList.remove('busy');$('display').hidden=true;
    $('notice').textContent=e.message||String(e);
  }
  try{materials(c)}catch(e){fail(e);return}
  function accept(run){
    if(token!==revision)return;
    geoPending=false;
    if(receiverGrid!==c.n)[rx,ry,rz]=[rx,ry,rz].map(x=>Math.min(c.n-1,Math.max(1,Math.round(x*c.n/receiverGrid))));
    receiverGrid=c.n;config=c;result=run;memo=null;$('display').hidden=false;document.body.classList.remove('busy');
    for(const id of ['x','y','z'])$(id).max=c.n-1;
    $('total').textContent=pct(run.overall);
    $('atContact').textContent=contactScore(run,c.n);
    $('componentErrors').innerHTML=run.errors.map((x,k)=>'<div class="row split"><span>'+['X','Y','Z'][k]+' displacement</span><b>'+pct(x)+'</b></div>').join('');
    const method=names6[c.model];
    $('predictTitle').textContent=method;
    $('legendPred').textContent=method;
    $('compression').textContent=run.rank+'³';
    $('dims').textContent=(c.n+1)+'³ → '+run.rank+'³';
    $('ratio').textContent=run.compression.toFixed(2)+'×';
    $('headline').textContent=pct(run.overall);
    $('speedup').textContent=run.predMs?(run.fdMs/run.predMs).toFixed(2)+'×':'—';
    $('cost').textContent=run.predMs.toFixed(1)+' ms';
    $('proj').textContent=pct(run.floor);
    $('dyn').textContent=pct(run.dynamic);
    $('summaryText').textContent=c.model==='guided'?'The original decoder misses '+pct(run.projection)+' of the reference in relative L₂. The detail output leaves '+pct(run.floor)+' outside the basis.':run.compression>1?'The '+run.rank+'³ basis retains '+(100*(1-run.floor**2)).toFixed(2)+'% of the squared reference displacement over the forecast.':'The selected method uses every spatial sample.';
    for(const [id,v] of [['init',run.setup],['advance',run.step],['decode',run.decode]])$(id).textContent=v.toFixed(1)+' ms';
    $('fdMs').textContent=run.fdMs.toFixed(1)+' ms';$('predMs').textContent=run.predMs.toFixed(1)+' ms';
    $('mem').textContent=(run.archive/1048576).toFixed(1)+' MiB';
    $('material').textContent=c.rocks?'Basin · '+new Set(run.mask).size+' rocks':c.kind==='uniform'?'Uniform':'B · Vₚ₀ '+fmt(c.other)+' m/s';
    $('sourceLabel').textContent='Source (X, Y, Z) · '+position(c.sx,c.sy,c.sz);
    $('window').textContent='Shading marks input through '+run.start+' ms. Click the trace to seek.';
    $('handoff').textContent='The source stops at '+run.start+' ms. The prediction uses three displacement components at '+(run.start-1)+' and '+run.start+' ms and the supplied VTI model. It receives no further observations. Outputs are saved every 8 ms.';
    document.querySelector('.track').style.setProperty('--start','calc(7px + (100% - 14px) * '+run.start/320+')');
    const ppw=(c.rocks?Math.min(...c.rocks.map(r=>r.vs)):Math.min(c.vs,c.kind==='uniform'?c.vs:c.vsB))/(c.dx*c.freq);
    if(ppw<5)$('notice').textContent='Only '+ppw.toFixed(1)+' grid intervals per vertical S wavelength at the peak frequency. Expect numerical dispersion. Try a lower frequency or finer grid.';
    if(c.rocks&&c.model!=='guided'&&run.floor>.05)$('notice').textContent+=' This basis alone loses '+pct(run.floor)+' of the reference in relative L₂. For lower error, increase the rank or choose Full P6.';
    if(['guided','learned','physics','zero'].includes(c.model)&&(!c.rocks||c.n!==48||JSON.stringify(c.rocks)!==JSON.stringify(basinSetup().rocks)))$('notice').textContent+=' This grid or material model differs from training. Treat the result as exploratory.';
    if(c.rocks&&run.overall>.15)$('notice').textContent+=' The compressed forecast has '+pct(run.overall)+' vector error. Use the 1 ms reference for interpretation.';
    if(c.source==='explosion'&&run.compression>1)$('notice').textContent+=' Compression can create spurious curl. Compare with the full Stage 5 model before interpreting conversion amplitudes.';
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
$('reset').onclick=()=>loadCase('basin');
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
  const mats=c.rocks||[c];if(!c.rocks&&c.kind!=='uniform')mats.push({speed:c.other,vs:c.vsB,eps:c.epsB,delta:c.deltaB,gamma:c.gammaB});
  $('table').innerHTML='<table><tr><th>Material</th><th>qP</th><th>qSV</th><th>SH</th></tr>'+mats.map((m,i)=>'<tr><td>'+(m.name||(i?'B':'A'))+'</td>'+phase(m,t*Math.PI/180).map(v=>'<td>'+fmt(Math.round(v))+' m/s</td>').join('')+'</tr>').join('')+'</table>';
}
$('angle').oninput=phaseTable;
$('download').onclick=()=>{
  if(!config||!result)return;
  const c=config,i=ix(),key=$('component').value;
  const fields=['ux','uy','uz','div','curl','mag'],metadata={...c};
  if(c.rocks){
    delete metadata.rocks;
    for(const q of ['speed','vs','eps','delta','gamma','other','vsB','epsB','deltaB','gammaB','depth'])delete metadata[q];
    metadata.receiver_rock_id=result.mask[i];
    c.rocks.forEach((r,j)=>rockValues.forEach(k=>metadata['rock'+j+'_'+k]=r[k]));
  }
  const keys=Object.keys(metadata);
  const headers=['time_ms','stage',...fields.flatMap(k=>[k+'_ref',k+'_forecast']),'vector_frame_l2','selected_field','rx_m','ry_m','rz_m','start_ms','total_vector_l2','projection_l2','outside_basis_l2','inside_basis_l2','state_ratio','forecast_ms','reference_ms',...keys];
  const rows=[headers.join(',')];
  for(const f of result.frames){
    const probes=fields.flatMap(k=>[sample(f.ref,i,c.n,c.dx,k),sample(f.hat,i,c.n,c.dx,k)]);
    rows.push([f.t,f.rel===null?'input':'forecast',...probes,f.rel,key,rx*c.dx,ry*c.dx,rz*c.dx,result.start,result.overall,f.projection,f.floor,f.dynamic,result.compression,result.predMs,result.fdMs,...keys.map(k=>metadata[k])].join(','));
  }
  const link=document.createElement('a');link.href=URL.createObjectURL(new Blob([rows.join('\r\n')+'\r\n'],{type:'text/csv'}));
  link.download='BasinTrace-'+c.kind+'-'+c.source+'-'+(c.n+1)+'.csv';document.body.append(link);link.click();link.remove();
  setTimeout(()=>URL.revokeObjectURL(link.href),1500);
};
function redraw(){
  if(!result)return;
  const f=scalar(),mode=$('mode').value,vol=isCube();
  $('third').textContent=mode==='velocity'?'Model':'Residual';
  $('zoom').disabled=$('camera').disabled=!vol;
  $('explanation').textContent=vol?'Drag any cube to rotate all three. Markers show projected positions.':'Click a section to move the receiver. Depth increases downward.';
  $('gainText').textContent=mode==='velocity'?(config.rocks?'Rock colors · see basin legend':'A · blue   /   B · turquoise'):f.rel===null?'Shared input':
    'Residual '+(mode==='fixed'?'×1':f.emax>1e-10*f.max?'×'+fmt(f.max/f.emax>10?Math.round(f.max/f.emax):+(f.max/f.emax).toPrecision(2)):'≈ 0')+' · peak '+f.emax.toExponential(2);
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
  trio();curve6();gather();earthPlanes();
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



const names6={guided:'JEPA + detail',learned:'JEPA · linear',zero:'No correction',physics:'Fixed physics',gal20:'Galerkin 20³',gal24:'Galerkin 24³',gal28:'Galerkin 28³',gal32:'Galerkin 32³',gal36:'Galerkin 36³',poly6:'Full P6',step20:'20³ · 1 ms',pod16:'Original 16³',pod20:'Original 20³',pod24:'Original 24³',sin16:'Sine 16³',sin20:'Sine 20³',sin24:'Sine 24³',fast:'FD · 2 ms',full:'Stage 5',exact:'Exact rotation',fd:'FD · 1 ms'};
function curve6(){
  const [g,w,h]=canvas2d($('errorsOverTime')),rows=result.frames.filter(f=>f.rel!=null);
  const span=320-result.start,lo=w<500?64:76,scale=Math.max(1e-10,...rows.map(r=>r.rel))*1.08;
  const X=t=>lo+(w-lo-17)*(t-result.start)/span,Y=v=>h-24-(h-37)*v/scale;
  g.clearRect(0,0,w,h);g.font='11px Arial';g.fillStyle='#51677d';
  for(let j=0;j<=3;j++){
    const y=Y(j*scale/3);g.strokeStyle='#dce5ec';g.beginPath();g.moveTo(lo,y);g.lineTo(w-17,y);g.stroke();
    g.textAlign='right';g.fillText(j===0?'0':scale<1e-7?'< 10⁻⁵%':(100*j*scale/3).toFixed(scale<.001?5:2)+'%',lo-6,y+4);
  }
  const count=w<520?3:5;
  for(let j=0;j<=count;j++){
    const t=result.start+8*Math.round(span*j/(8*count));
    g.textAlign=j===count?'right':'center';g.fillText(t+(j===count?' ms':''),X(t),h-6);
  }
  for(const [key,color,dash] of [['rel','#2464ce',[]],['floor','#c76b26',[]],['dynamic','#9046c6',[5,4]]]){
    g.setLineDash(dash);g.strokeStyle=color;g.lineWidth=key==='rel'?2.7:1.8;g.beginPath();
    for(const r of rows)g.lineTo(X(r.t),Y(r[key]));
    g.stroke();
  }
  g.setLineDash([]);const f=result.frames[frame];
  if(f.rel!=null){
    g.fillStyle='#087969';g.fillRect(X(f.t)-.7,8,1.4,h-31);g.beginPath();g.arc(X(f.t),Y(f.rel),4,0,Math.PI*2);g.fill();
  }
}
$('errorsOverTime').onclick=e=>{
  if(!result)return;
  const box=$('errorsOverTime').getBoundingClientRect(),lo=box.width<500?64:76;
  seek(Math.max(1+result.start/8,Math.round((result.start+(320-result.start)*(e.clientX-box.left-lo)/(box.width-lo-17))/8)));
};
function report(){
  const M=checks.modes,titles={ps:'P → S',null:'No interface',sh:'SH · γ = 0.24',sh0:'SH · γ = 0'};
  let html='<table><tr><th>Shot</th><th>Signal</th><th>FD peak</th><th>Forecast peak</th><th>FD RMS</th><th>Forecast RMS</th><th>Vector error</th></tr>';
  for(const [k,r] of Object.entries(M)){
    html+='<tr><td>'+titles[k]+'</td><td>'+labels[r.key]+'</td>'+(k==='null'?'<td>—</td><td>—</td>':'<td>'+r.peakFD+' ms</td><td>'+r.peakPred+' ms</td>')+'<td>'+r.rmsFD.toPrecision(4)+'</td><td>'+r.rmsPred.toPrecision(4)+'</td><td>'+pct(checks.shots[k].methods.pod20.error)+'</td></tr>';
  }
  $('checks').innerHTML=html+'</table>';
  $('checkText').textContent='The 20³ forecast reproduces the SH peak shift. For P → S, the reference interface-to-control RMS ratio is '+(M.ps.rmsFD/M.null.rmsFD).toFixed(1)+'×. The forecast gives '+(M.ps.rmsPred/M.null.rmsPred).toFixed(2)+'×. Spurious rotation in the control makes this forecast unreliable for conversion amplitudes.';
}
function comparison(){
  const shot=$('benchmark').value,models=checks.shots[shot].methods,solvers=checks.times[shot];
  const max=Math.max(...Object.values(solvers).map(s=>s.ms));
  let t='<table><tr><th>Method</th><th>State ratio</th><th>Relative L₂</th><th>Median time</th><th>Speed vs 1 ms FD</th></tr>';
  for(const id of ['fd','fast','full','sin20','pod16','pod20','pod24']){
    const m=models[id],b=solvers[id];
    t+='<tr class="'+(id==='pod20'?'best':'')+'"><td>'+(m?'<button data-pick="'+id+'">'+names6[id]+'</button>':'FD · 1 ms')+'</td><td>'+(m?m.compression.toFixed(2):'1.00')+'×</td><td>'+(m?pct(m.error):'Reference')+'</td><td><i class="bar6" style="width:'+Math.round(124*b.ms/max)+'px"></i>'+b.ms.toFixed(1)+' ms</td><td>'+b.speedup.toFixed(2)+'×</td></tr>';
  }
  $('results').innerHTML=t+'</table>';
  $('finding').textContent='The 20³ learned basis has '+pct(models.pod20.error)+' error. The same-size fixed sine basis has '+pct(models.sin20.error)+'. These single-machine measurements include full reconstruction and exclude the shared input and scoring.';
  document.querySelectorAll('[data-pick]').forEach(btn=>btn.onclick=()=>{
    loadCase(shot,btn.dataset.pick);$('model').scrollIntoView({block:'center',behavior:'smooth'});
  });
}
$('benchmark').onchange=comparison;
/*STUDIO*/
$('benchmark').value='default';$('exportSize').value='current';report();comparison();basinReport();accuracyReport();initStudies();loadCase('basin');
