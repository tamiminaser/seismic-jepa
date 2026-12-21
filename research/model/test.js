const core=require('./solver'),E=require('./latent'),B=require('./basis'),preset=require('./presets');
const fs=require('node:fs'),assert=require('node:assert/strict');
const dot=(x,y)=>x.reduce((s,v,i)=>s+v*y[i],0);
const small=(x,y,eps=1e-9)=>assert(Math.abs(x-y)<eps*Math.max(1,Math.abs(y)),x+' ≠ '+y);
const wave=(n,t)=>Float64Array.from({length:n},(_,i)=>Math.sin(i*t));
for(const [n,bank] of Object.entries(B))for(const [key,basis] of Object.entries(bank)){
  const cfg={...preset('sh'),n:+n,dx:640/n},code=E.codec(basis),mat=core.medium(cfg),red=E.reduced(cfg,basis,mat,code);
  const x=wave(3*basis.r**3,1.56),y=wave(x.length,2.042),full=code.decode(x).slice();
  const back=code.encode(full);
  assert(back.reduce((a,v,i)=>Math.max(a,Math.abs(x[i]-v)),0)<1e-10);
  const a=x.slice(),b=y.slice(),fine=new Float64Array(full.length);
  core.operator(mat)(full,fine);
  red.apply(x,a);red.apply(y,b);
  const proj=code.encode(fine);
  assert(proj.reduce((q,v,i)=>Math.max(q,Math.abs(a[i]-v)),0)<1e-10);
  small(dot(x,b),dot(y,a));assert(dot(x,a)>0 && dot(x,a)<red.norm*dot(x,x));
  cfg.kind='dome';const mixed=E.reduced(cfg,basis,core.medium(cfg),code);
  mixed.apply(x,a);mixed.apply(y,b);
  small(dot(x,b),dot(y,a));assert(dot(x,a)>0&&dot(x,a)<mixed.norm*dot(x,x));
}
console.log('All encoders verified. Homogeneous projection and symmetry passed.');
const suite={shots:{},modes:{}};
for(const name of ['default','channel','ps','null','sh','sh0','lens','coarse']){
  let cfg=preset(name);
  if(name==='lens')cfg.kind='lens';
  if(name==='coarse')Object.assign(cfg,{n:32,dx:20,sx:16,sy:16,sz:12});
  const modes=['default','channel'].includes(name)?['pod16','pod20','pod24','sin20','fast','full']:['pod20'];
  const shot=suite.shots[name]={cfg,methods:{}};
  for(const id of modes){
    const run=E.simulate(cfg,id);
    small(run.overall**2,run.floor**2+run.dynamic**2);
    assert(run.frames.length===41&&run.frames.every(f=>f.t<=run.start?f.rel===null:Number.isFinite(f.rel)));
    assert(run.overall<1);
    if(id==='full'&&name==='default')small(run.overall,2.08990155940226e-6,1e-11);
    const vals=shot.methods[id]={error:run.overall,floor:run.floor,dynamic:run.dynamic,components:run.errors,compression:run.compression};
    console.log(name,id,run.overall.toFixed(7),run.floor.toFixed(5));
    if(id!=='pod20')continue;
    const sh=name.startsWith('sh'),ps=['ps','null'].includes(name);
    if(!sh&&!ps)continue;
    const [x,y,z]=sh?[35,20,20]:[36,24,22],w=cfg.n+1,key=sh?'uy':'curl',i=x+w*(y+w*z);
    const ms=sh?240000/(cfg.vs*Math.sqrt(1+2*cfg.gamma)):220.88763368065457;
    const arr=run.frames.map(f=>[f.t,core.sample(f.ref,i,cfg.n,cfg.dx,key),core.sample(f.hat,i,cfg.n,cfg.dx,key)]);
    const window=arr.filter(p=>Math.abs(p[0]-ms)<=32);
    const peak=k=>window.reduce((a,b)=>Math.abs(a[k])>Math.abs(b[k])?a:b)[0];
    const rms=k=>Math.sqrt(window.reduce((s,row)=>s+row[k]**2,0)/window.length);
    suite.modes[name]={xyz:[x,y,z],key,ms,peakFD:peak(1),peakPred:peak(2),rmsFD:rms(1),rmsPred:rms(2),trace:arr};
    console.log(name,'FD / predicted peak',peak(1),peak(2),'RMS',rms(1),rms(2));
  }
}
fs.writeFileSync('results.json',JSON.stringify(suite,null,2));
