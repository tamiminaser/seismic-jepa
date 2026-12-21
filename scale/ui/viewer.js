'use strict';
const $=id=>document.getElementById(id),pct=x=>(100*x).toFixed(3)+'%',clamp=(v,a,b)=>Math.min(b,Math.max(a,v));
const colors=['#bccabf','#5f97b5','#51ccba','#cead7c','#386a91','#f49253','#b7adcb','#627095','#344b64','#f4f8fd'];
let run,images,rock,active,sequence=0,timer;
const src={x:'X force',y:'Y force',z:'Vertical force',e:'Explosion'};
const names={R1:'Salt basin',R2:'Faulted basin',R3:'Folded trap',R7:'Salt basin',N1:'Reserved salt',N2:'Reserved fold',N3:'Reserved faults',Custom:'Custom sector'};
function title(k){const a=data.shots[k].params;return k+' · '+(names[k]||'Sector')+' · '+a[7]+' Hz'}
async function unpack(raw,A){
 const blob=new Blob([Uint8Array.from(atob(raw),c=>c.charCodeAt(0))]);
 const stream=blob.stream().pipeThrough(new DecompressionStream('gzip'));
 return new A(await new Response(stream).arrayBuffer());
}
function pixel(a,b,t){return a.map((v,i)=>Math.round(v+(b[i]-v)*t))}
const mid=[249,248,243],red=[183,47,18],blue=[16,70,124];
function heat(id,arr,n,m,gain,cursor=-1){
 const canvas=$(id),ctx=canvas.getContext('2d'),pic=document.createElement('canvas');pic.width=n;pic.height=m;
 const c=pic.getContext('2d'),im=c.createImageData(n,m);
 for(let i=0;i<n*m;i++){
  const val=arr[i]*gain,t=Math.min(1,Math.abs(val)),tone=val<0?blue:red;
  for(let j=0;j<3;j++)im.data[i*4+j]=mid[j]+(tone[j]-mid[j])*t;
  im.data[i*4+3]=255;
 }
 c.putImageData(im,0,0);ctx.drawImage(pic,0,0,canvas.width,canvas.height);
 if(cursor>=0){ctx.fillStyle='#142b4288';ctx.fillRect(0,(cursor+.5)*canvas.height/m,canvas.width,2)}
}
function cube(){
 if(!rock)return;
 const ctx=$('cube').getContext('2d'),z0=+$('depth').value,deg=+$('az').value,prop=+$('layer').value;
 $('depthLabel').textContent=(z0*32)+' m';$('angleLabel').textContent=deg+'°';
 ctx.clearRect(0,0,860,690);
 const a=deg*Math.PI/180,c=Math.cos(a),s=Math.sin(a);
 const point=(x,y,z)=>[430+5.55*((x-48)*c-(y-48)*s),355+2.65*((x-48)*s+(y-48)*c)+4.20*(z-40)];
 const value=k=>data.rocks[k][prop],v=data.rocks.map((_,k)=>+value(k)),lo=Math.min(...v),hi=Math.max(...v);
 const palette=colors.map((color,k)=>prop===0?color:'rgb('+pixel([52,116,160],[252,194,93],(v[k]-lo)/(hi-lo))+')');
 function face(origin,endU,endV,h,getter,shade){
  const pic=document.createElement('canvas');pic.width=96;pic.height=h;
  const pen=pic.getContext('2d');
  for(let j=0;j<h;j++)for(let i=0;i<96;i++){pen.fillStyle=palette[getter(i,j)];pen.fillRect(i,j,1,1)}
  const [x,y]=origin;
  ctx.save();ctx.transform((endU[0]-x)/96,(endU[1]-y)/96,(endV[0]-x)/h,(endV[1]-y)/h,x,y);
  ctx.imageSmoothingEnabled=false;ctx.drawImage(pic,0,0);ctx.fillStyle='rgba(5,28,51,'+shade+')';ctx.fillRect(0,0,96,h);
  ctx.strokeStyle='#ffffff77';ctx.lineWidth=.28;ctx.strokeRect(0,0,96,h);ctx.restore();
 }
 const X=s>0?96:0,Y=c>0?96:0;
 const id=(x,y,z)=>rock[x+96*(y+96*z)];
 face(point(0,Y,z0),point(96,Y,z0),point(0,Y,80),80-z0,(x,k)=>id(x,Y?95:0,k+z0),.06);
 face(point(X,0,z0),point(X,96,z0),point(X,0,80),80-z0,(y,k)=>id(X?95:0,y,k+z0),.26);
 face(point(0,0,z0),point(96,0,z0),point(0,96,z0),96,(x,y)=>id(x,y,z0),0);
 const j=run.params[5],u=point(0,j,z0),t=point(96,j,z0);
 ctx.strokeStyle='#172d40';ctx.lineWidth=3;ctx.setLineDash([8,5]);ctx.beginPath();ctx.moveTo(...u);ctx.lineTo(...t);ctx.stroke();ctx.setLineDash([]);
 ctx.font='bold 23px system-ui';ctx.fillStyle='white';ctx.textAlign='center';
 ctx.fillText('X',...point(48,Y?104:-8,80));ctx.fillText('Y',...point(X?104:-8,48,80));
 $('key').innerHTML=palette.map((v,i)=>'<span><i style="background:'+v+'"></i>'+data.rocks[i][0]+(prop?' '+value(i):'')+'</span>').join('')+(prop?'<span>'+(prop===3?'kg/m³':'m/s')+'</span>':'<span>– – Section line</span>');
}
function maxabs(arr){let p=1e-24;for(const v of arr)p=Math.max(p,Math.abs(v));return p}
function show(){
 if(!images)return;
 const frame=+$('time').value,rx=+$('rx').value,key=$('method').value,sc=run.metrics[key];
 const line=$('field').value==='line',n=96,m=line?30:79,ref=images.reference,est=images[key];
 const a=line?ref.line:ref.plane.subarray(frame*n*m,(frame+1)*n*m);
 const diff=line?est.line.map((v,i)=>v-a[i]):est.plane.subarray(frame*n*m,(frame+1)*n*m);
 const b=line?est.line:a.map((v,i)=>v+diff[i]);
 const peak=Math.max(maxabs(a),maxabs(b)),err=maxabs(diff),pos=line?frame:-1;
 heat('reference',a,n,m,1/peak,pos);heat('forecast',b,n,m,1/peak,pos);heat('diff',diff,n,m,1/err,pos);
 $('err').textContent=pct(sc.volume);$('lineErr').textContent=pct(sc.line);$('ferr').textContent=pct(sc.curve[frame]);
 $('timeText').textContent=(.84+.04*frame).toFixed(2)+' s';
 $('scale').textContent='X → 0–3.04 km · '+(line?'Time ↓ 0.84–2.00 s':'Depth ↓ 32–2,528 m')+' · ±'+peak.toPrecision(3)+' a.u.';
 $('gain').textContent='Residual ×'+(peak/err).toFixed(1);
 $('rxLabel').textContent=rx*32+' m';
 const ctx=$('trace').getContext('2d');ctx.clearRect(0,0,1150,248);
 const xx=k=>43+1064*k/29,T=[ref,est].map(r=>Array.from({length:30},(_,k)=>r.line[96*k+rx])),M=maxabs(T.flat());
 ctx.fillStyle='#e9eff4';ctx.fillRect(40,108,1070,2);ctx.fillStyle='#9db8bf';ctx.fillRect(xx(frame),5,2,210);
 ctx.textAlign='center';ctx.font='22px system-ui';ctx.fillStyle='#4b6379';
 for(const t of [0,4,9,14,19,24,29])ctx.fillText((.84+.04*t).toFixed(2)+' s',xx(t),242);
 T.forEach((arr,k)=>{ctx.beginPath();ctx.strokeStyle=k?'#e16732':'#154e82';ctx.lineWidth=k?3.3:5;
 ctx.setLineDash(k?[10,8]:[]);arr.forEach((v,i)=>ctx.lineTo(xx(i),109-v/M*100));ctx.stroke()});
 const button=id=>'<td><button data-id="'+id+'" class="'+(key===id?'chosen':'')+'">'+pct(run.metrics[id].volume)+'</button></td>';
 $('matrix').innerHTML='<table><tr><th>Reconstruction</th><th>None</th><th>Fixed weights</th><th>Fitted weights</th></tr><tr><td>Linear</td>'+button('zero')+button('fixed')+button('learned')+'</tr><tr><td>With detail</td><td>—</td>'+button('fixed_detail')+button('learned_detail')+'</tr></table>';
}
async function load(){
 stop();
 const k=$('shot').value,sel=data.shots[k],stamp=++sequence;
 $('name').textContent='Loading '+k+'…';
 const r=await unpack(sel.rock,Uint8Array),ims={};
 await Promise.all(Object.entries(sel.images).map(async ([key,[s,u,v]])=>{
  const b=await unpack(u,Int16Array);
  ims[key]={plane:Float32Array.from(b,x=>x*s),line:await unpack(v,Float32Array)};
 }));
 if(stamp!==sequence)return;
 run=sel;active=k;rock=r;images=ims;
 const a=run.params;$('name').textContent=title(k);
 $('info').textContent=src[a[8]]+' · Source (X, Y, Z) = ('+a.slice(4,7).map(x=>x*32).join(', ')+') m';
 $('sampling').textContent=(1280/(32*2.78*a[7])).toFixed(2)+' cells per S wavelength at '+(2.78*a[7]).toFixed(2)+' Hz';
 $('source').value=a[8];$('hz').value=String(a[7]);cube();show()
}
function stop(){clearInterval(timer);timer=null;$('play').textContent='▶ Play'}
function step(){$('time').value=(+$('time').value+1)%30;show()}
function grid(){
 if(!data.local||!data.grid||!data.gridLine)return;
 $('checks').hidden=false;
 const f=+$('freq').value,local=f>0;
 const [base,fine,,half]=data.gridLine;
 const [a1,b1,label1,label2,design]=local?
  [data.local['coarse'+f],data.local['fine'+f],'8 m control','4 m target','Time steps of 0.625 and 0.3125 ms · '+(1280/(2.78*f*4)).toFixed(2)+' cells per shortest design S wavelength on the fine grid']:
  f===-1?[base,half,'2.50 ms','1.25 ms','Both runs use the 32 m mesh']:
  f===-2?[half,fine,'32 m','16 m','Both runs use a 1.25 ms time step']:
  [base,fine,'32 m · 2.50 ms','16 m · 1.25 ms','Both spacing and time step change'];
 const sets=[a1,b1];
 const [a,b]=sets.map(x=>x.flat()),e=a.map((x,i)=>x-b[i]),amp=1/Math.max(maxabs(a),maxabs(b)),dg=1/maxabs(e);
 const norm=x=>Math.sqrt(x.reduce((s,t)=>s+t*t,0));
 const n=local?48:96,m=a.length/n;
 heat('gridA',a,n,m,amp);heat('gridB',b,n,m,amp);heat('gridC',e,n,m,dg);
 $('c1').textContent=label1;$('c2').textContent=label2;$('gridDesign').textContent=design;
 $('gridText').textContent=(local?'Separate shallow 384 × 384 × 640 m window over the channel. ':'Full sector, R1 salt shot at 1.6 Hz. ')+'The vertical receiver lines differ by '+pct(norm(e)/norm(b))+' relative to the finer run.'+(local?' Both are direct simulations.':' The sampled 3D volumes differ by '+pct(data.grid.volume[f===-1?'base_halfdt':f===-2?'halfdt_fine':'base_fine'])+'. Both are direct simulations.');
 $('gridCap').textContent=(local?'48 receivers · 0–300 ms':'96 receivers · 0.84–2.00 s')+' · X increases to the right, time downward · Difference ×'+(dg/amp).toFixed(1);
}
function command(){
 const [w,t,f,c,x,y,z]=run.params;
 $('cmd').textContent='sh scale/build.sh\npython3 scale/src/custom.py --width '+w+' --throw '+t+' --fold '+f+' --channel '+c+' --x '+32*x+' --y '+32*y+' --z '+32*z+' --source '+$('source').value+' --hz '+$('hz').value
}
$('how').onclick=()=>{if(!run)return;command();$('dialog').showModal()};$('close').onclick=()=>$('dialog').close();
$('source').onchange=$('hz').onchange=command;
$('play').onclick=()=>{if(timer)return stop();timer=setInterval(step,230);$('play').textContent='Pause'};
$('step').onclick=()=>{stop();step()};
$('matrix').onclick=e=>{if(e.target.dataset.id){$('method').value=e.target.dataset.id;show()}};
$('trace').onclick=e=>{const b=$('trace').getBoundingClientRect();$('time').value=clamp(Math.round(((e.clientX-b.left)*1150/b.width-43)/1064*29),0,29);show()};
$('csv').onclick=()=>{
 const method=$('method').value,rows=['time_s,x_m,y_m,z_m,reference_uz,forecast_uz,residual_uz'];
 images.reference.line.forEach((v,i)=>{let a=images[method].line[i];rows.push([(.84+.04*Math.floor(i/96)).toFixed(2),32*(i%96),1536,160,v,a,a-v].join(','))});
 const el=document.createElement('a');el.href=URL.createObjectURL(new Blob([rows.join('\n')],{type:'text/csv'}));el.download=active+'-'+method+'.csv';el.click();setTimeout(()=>URL.revokeObjectURL(el.href),3000)
};
$('shot').innerHTML=Object.keys(data.shots).map(k=>'<option value="'+k+'">'+title(k)+'</option>').join('');
$('shot').onchange=load;$('freq').onchange=grid;
$('time').oninput=$('rx').oninput=$('method').onchange=$('field').onchange=show;
$('az').oninput=$('depth').oninput=$('layer').onchange=cube;
let origin;
$('cube').onpointerdown=e=>{origin=[e.clientX,+$('az').value];$('cube').setPointerCapture(e.pointerId)};
$('cube').onpointermove=e=>{if(origin){$('az').value=((origin[1]+e.clientX-origin[0]+1260)%360)-180;cube()}};
$('cube').onlostpointercapture=()=>origin=null;
$('rocks').innerHTML='<table><tr><th>Unit</th><th>Vp₀ m/s</th><th>Vs₀ m/s</th><th>kg/m³</th><th>ε</th><th>δ</th><th>γ</th></tr>'+data.rocks.map(row=>'<tr>'+row.map(c=>'<td>'+c+'</td>').join('')+'</tr>').join('')+'</table>';
grid();load().catch(e=>$('info').textContent='Use a current desktop browser with gzip stream support. '+e.message);
