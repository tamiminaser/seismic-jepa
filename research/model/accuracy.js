// Comparison using the same vertical receiver line and vector scores as the UI.
const {createCanvas}=require('@napi-rs/canvas'),fs=require('node:fs'),L=require('./latent'),C=require('./solver'),cfg=require('./presets')('basin');
const out=createCanvas(2560,1612),g=out.getContext('2d');g.scale(2,2);
const ink='#122a43',gray='#47627c',line='#d7e1e9',teal='#037262',or='#b5542c';
const rect=(x,y,w,h,c)=>{g.fillStyle=c;g.fillRect(x,y,w,h)};
function txt(t,x,y,s,c=ink,b=false,a='left'){g.fillStyle=c;g.font=(b?'bold ':'')+s+'px Arial';g.textAlign=a;g.fillText(t,x,y)}
function path(pts,c,w=1){g.strokeStyle=c;g.lineWidth=w;g.beginPath();for(const [x,y] of pts)g.lineTo(x,y);g.stroke()}
const keys=['pod20','gal20','gal24','gal36'],names=['Original 20³','Galerkin 20³','Galerkin 24³','Galerkin 36³'],colors=[or,'#574699','#077667','#276fba'];
const rows=[],mats=[];
for(const key of keys){
 const r=L.simulate(cfg,key),frames=r.frames.filter(f=>f.rel!=null),ref=[],diff=[];
 let total=0,err=0;
 for(const f of frames)for(let i=1;i<48;i++){
   let j=i+49*(24+49*19),a=C.sample(f.ref,j,48,cfg.dx,'uz'),b=C.sample(f.hat,j,48,cfg.dx,'uz');
   ref.push(a);diff.push(b-a);total+=a*a;err+=(b-a)**2;
 }
 rows.push({overall:r.overall,gather:Math.sqrt(err/total),frames:frames.map(f=>[f.t,f.rel])});
 if(!mats.length)mats.push(ref);mats.push(diff);
}
const pct=x=>(100*x).toFixed(2)+'%';
rect(0,0,1280,806,'#f6f9fb');
txt('WAVEFIELD LAB     /     SYNTHETIC SALT BASIN',39,38,14,teal,true);
txt('Forecast error in the salt basin',38,82,35,ink,true);
txt('49³ elastic grid     ·     12 Hz vertical force     ·     1 ms reference solver',1241,78,16,gray,false,'right');
txt('Vertical displacement along 47 receivers at 253 m depth, after the source stops at 128 ms.',40,116,18,gray);
const max=a=>Math.max(...a.map(Math.abs)),refTop=max(mats[0]),top=Math.max(...mats.slice(1).map(max));
function col(v){v=Math.max(-1,Math.min(1,v));const a=v<0?[25,75,148]:[181,55,31];return a.map(c=>Math.round(250+(c-250)*Math.abs(v)**.69))}
function raster(data,x,y,w,h,peak){
 const s=createCanvas(2*w,2*h),ctx=s.getContext('2d'),img=ctx.createImageData(2*w,2*h);
 for(let j=0;j<2*h;j++)for(let i=0;i<2*w;i++){
   const X=i*46/(2*w-1),Y=j*23/(2*h-1),a=Math.min(45,X|0),b=Math.min(22,Y|0),u=X-a,v=Y-b,q=a+b*47;
   const val=(1-v)*((1-u)*data[q]+u*data[q+1])+v*((1-u)*data[q+47]+u*data[q+48]);
   img.data.set([...col(val/peak),255],4*(i+j*2*w));
 }
 ctx.putImageData(img,0,0);g.drawImage(s,x,y,w,h);
}
const Y=182,H=213,W=218;
for(let k=0;k<5;k++){
 const x=77+k*236;
 txt(k?names[k-1]+' residual':'Reference',x,Y-15,16,k?colors[k-1]:ink,true);
 raster(mats[k],x,Y,W,H,k?top:refTop);
 g.strokeStyle='#b5c7d7';g.lineWidth=.8;g.strokeRect(x,Y,W,H);
 for(const t of [136,184,232,280,320]){
   const y=Y+(t-136)/184*H;
   if(!k)txt(t+' ms',x-9,y+4,13,gray,false,'right');
 }
 txt('13 m',x,Y+H+19,13,gray);txt('320 m',x+W/2,Y+H+19,13,gray,false,'center');txt('627 m',x+W,Y+H+19,13,gray,false,'right');
}
txt('Residual = forecast − reference. All four residuals share one scale. The reference has its own scale.',40,450,15,gray);
for(let i=0;i<130;i++)rect(1039+i,438,1,12,'rgb('+col(i/64.5-1)+')');
txt('−',1030,450,16,gray,false,'right');txt('+',1178,450,16,gray);
rect(38,479,714,267,'white');rect(769,479,472,267,'white');
txt('Vector error by forecast time',57,512,18,ink,true);
const X=t=>102+(t-136)/184*614,Z=v=>701-v*320;
for(let v=0;v<.51;v+=.1){const y=Z(v);txt(Math.round(v*100)+'%',92,y+4,13,gray,false,'right');path([[102,y],[716,y]],line)}
for(const t of [136,160,192,224,256,288,320])txt(t+' ms',X(t),725,13,gray,false,'center');
rows.forEach((r,k)=>path(r.frames.map(([t,v])=>[X(t),Z(v)]),colors[k],2.75));
txt('Pooled relative L2 error',791,512,18,ink,true);
txt('Method',791,551,15,gray);txt('Volume',1088,551,15,gray,false,'right');txt('Receiver line',1217,551,15,gray,false,'right');
rows.forEach((r,k)=>{
 const y=590+42*k;path([[791,y-25],[1217,y-25]],line);rect(791,y-11,14,4,colors[k]);txt(names[k],816,y,16,colors[k],true);
 txt(pct(r.overall),1088,y,17,ink,true,'right');txt(pct(r.gather),1217,y,17,ink,true,'right');
});
txt('Volume scores pool all three components. The receiver line uses Z displacement along X at Y = 320 m. All scores use the same 24 future frames.',39,780,15,gray);
fs.writeFileSync('Basin-Accuracy.png',out.toBuffer('image/png'));
const v=createCanvas(1280,806);v.getContext('2d').drawImage(out,0,0,1280,806);if(process.argv.includes('--preview'))fs.writeFileSync('accuracy-check.png',v.toBuffer('image/png'));
