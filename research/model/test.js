const fs=require('node:fs'),assert=require('node:assert/strict'),preset=require('./presets');
const {simulate,phase,medium,operator,force,sample,field}=require('./solver'),{weights}=require('./model'),old=require('./stage4-weights');
const close=(a,b,tol=1e-6)=>assert(Math.abs(a-b)<=tol,a+' != '+b);
for(const {cfg,modal,probes,rows} of require('./checks')){
  const run=simulate(cfg,weights),n=cfg.n,w=n+1,m=w**3;
  for(const [t,norm,...v] of rows){
    const f=run.frames[t/8];
    close(Math.sqrt(f.ref.reduce((s,x)=>s+x*x,0)),norm,Math.max(2e-6,norm*1e-6));
    probes.forEach(([x,y,z],j)=>{
      for(let k=0;k<3;k++){
        const i=x+w*(y+w*z)+k*m;
        close(f.ref[i],v[3*j+k],2e-5);
        if(modal)close(f.hat[i],v[3*j+k+9],2e-5);
      }
    });
    if(t<=run.start)assert.equal(f.rel,null);
  }
}
const records=[],measurements={};
function compare(name,cfg,all=false){
  const r=simulate(cfg,weights);
  assert(r.overall<.001);
  const row={name,cfg,error:r.overall,components:r.errors,fdMs:r.fdMs,predictMs:r.predMs,archiveBytes:r.archive};
  if(all){
    row.exact=simulate(cfg,null).overall;
    row.transfer=simulate(cfg,old).overall;
    assert(row.exact<1e-8);
  }
  console.log(name,r.overall,row.exact,row.transfer,r.fdMs,r.predMs);
  records.push(row);return r;
}
for(const n of [32,40,48])compare('dome'+(n+1),{...preset('default'),n,dx:640/n,sx:n/2,sy:n/2,sz:3*n/8},true);
for(const kind of ['lens','dip','flat','uniform'])compare(kind,{...preset('default'),kind},kind==='lens');
function convertedTime(cfg){
  const h=(cfg.depth*cfg.n-.5)*cfg.dx,a=h-cfg.sz*cfg.dx,b=h-22*cfg.dx;
  let lo=0,hi=160;
  for(let j=0;j<60;j++){
    const x=(lo+hi)/2;
    if(x/(cfg.speed*Math.hypot(a,x))<(160-x)/(cfg.vs*Math.hypot(b,160-x)))lo=x;else hi=x;
  }
  return 1000*(Math.hypot(a,lo)/cfg.speed+Math.hypot(b,160-lo)/cfg.vs);
}
for(const name of ['ps','null','sh','sh0']){
  const cfg=preset(name),r=compare(name,cfg,name==='ps'),sh=name.startsWith('sh');
  const [x,y,z]=sh?[35,20,20]:[36,24,22],w=cfg.n+1,key=sh?'uy':'curl',i=x+w*(y+w*z);
  const ms=sh?240000/(cfg.vs*Math.sqrt(1+2*cfg.gamma)):convertedTime(cfg);
  const arr=r.frames.map(f=>[f.t,sample(f.ref,i,cfg.n,cfg.dx,key),sample(f.hat,i,cfg.n,cfg.dx,key)]);
  const window=arr.filter(p=>Math.abs(p[0]-ms)<=32);
  const peak=k=>window.reduce((a,b)=>Math.abs(a[k])>Math.abs(b[k])?a:b)[0];
  const norm=k=>Math.sqrt(window.reduce((s,row)=>s+row[k]**2,0)/window.length);
  measurements[name]={xyz:[x,y,z],key,ms,peakFD:peak(1),peakPred:peak(2),rmsFD:norm(1),rmsPred:norm(2),trace:arr};
  if(name!=='null')assert.equal(peak(1),peak(2));
  console.log(name,ms,peak(1),peak(2),norm(1),norm(2));
}
const ratio=measurements.ps.rmsFD/measurements.null.rmsFD;
assert(ratio>10);
assert(measurements.sh.peakFD<measurements.sh0.peakFD);
for(let j=0;j<=90;j++){
  const [p,v,h]=phase(preset('ps'),j*Math.PI/180);
  close(p,2000);close(v,1000);close(h,1000);
}
const g=preset('sh');close(phase(g,Math.PI/2)[2],g.vs*Math.sqrt(1+2*g.gamma));
assert.throws(()=>medium({...g,delta:3}));
const t=preset('default'),K=operator(medium(t)),x=force(t),y=force({...t,source:'x',sx:24,sz:22}),ax=x.slice(),ay=y.slice();
K(x,ax);K(y,ay);const dot=(a,b)=>a.reduce((s,v,i)=>s+v*b[i],0);
close(dot(x,ay),dot(y,ax),1e-10);assert(dot(x,ax)>0);
fs.writeFileSync('results.json',JSON.stringify({records,measurements,ratio},null,2));
