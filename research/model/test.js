const fs=require('node:fs'),assert=require('node:assert/strict');
const {simulate,arrival,group}=require('./solver'),base=require('./cases'),{weights}=require('./model');
const prior=require('./stage2-weights'),stage2=require('./stage2-control');
function close(x,y,tol=1e-6){assert(Math.abs(x-y)<=tol,x+' != '+y)}
const records=[],arrivals=[];
function compare(cfg,name,run){
  const s=run||simulate(cfg,weights);
  const err=(p,w)=>simulate(p,w).overall;
  const exact=err(cfg,null),transfer=err(cfg,prior);
  const basic=err({...cfg,stride:2},weights),corr=err({...cfg,stride:2,correct:true},weights);
  const corrExact=err({...cfg,stride:2,correct:true},null);
  assert(exact<1e-9);assert(s.overall<.001);assert(Number.isFinite(corr));
  console.log(name,s.overall,transfer,exact,basic,corr,corrExact);
  records.push({name,cfg,fit:s.overall,horizontal:s.horizontal,stage2:transfer,exact,basic,corrected:corr,correctedExact:corrExact,isotropic:s.iso});
}
function sample(cfg,run){
  for(const [x,z] of [[156,96],[144,132],[96,156]]){
    const ray=arrival(cfg,x,z),i=193*z+x;
    const local=run.frames.filter(f=>Math.abs(f.t-ray.ms)<=28);
    const peak=k=>local.reduce((a,b)=>Math.abs(a[k][i])>Math.abs(b[k][i])?a:b);
    const a=peak('ref'),b=peak('hat');
    assert.equal(a.t,b.t);assert(Math.abs(a.t-ray.ms)<12);
    arrivals.push({eps:cfg.eps,delta:cfg.delA,x:x*5,z:z*5,...ray,fd:a.t,prediction:b.t,fdAmp:a.ref[i],predAmp:b.hat[i]});
  }
}
for(const {cfg,n,probes,modal,rows} of require('./checks')){
  const s=simulate(cfg,weights,n);
  for(const [t,norm,...samples] of rows){
    const f=s.frames[t/4];
    close(Math.sqrt(f.ref.reduce((a,b)=>a+b*b,0)),norm,4e-6);
    probes.forEach(([x,z],j)=>{
      const idx=z*(n+1)+x;
      close(f.ref[idx],samples[j]);
      if(modal)close(f.hat[idx],samples[probes.length+j]);
    });
    if(t<=s.start)assert.equal(f.rel,null);
  }
  if(!modal){
    compare(cfg,cfg.kind,s);
    if(cfg.kind==='uniform')sample(cfg,s);
  }
}
for(let d of [-.06,.28]){
  const cfg={...base,delA:d},run=simulate(cfg,weights);
  sample(cfg,run);
  if(d===.28){
    for(let j=0;j<90;j++){
      const g=group(2000,.28,.28,j*Math.PI/180);
      close((g.x**2/1.56+g.z**2)/2000**2,1,1e-10);
    }
  }
}
for(let [name,cfg] of Object.entries({
  isotropic:{...base,eps:0,delA:0},
  elliptic:{...base,delA:.28},
  point:{...base,source:'point'},
  stress:{...base,kind:'lens',source:'point',speed:1500,other:3000,eps:.32,delA:-.08,epsB:.30,delB:-.04,freq:34,sx:77,sz:58}
}))compare(cfg,name);
const cfg={...base,speed:1800,other:2800,depth:112,sx:96,sz:74,source:'point',kind:'flat',eps:0,delA:0,epsB:0,delB:0};
for(const [stride,correct] of [[1,false],[2,false],[2,true]]){
  const c={...cfg,stride,correct},s=simulate(c,prior),ref=stage2.simulate(c,prior);
  close(s.overall,ref.overall,1e-10);assert(s.iso<1e-10);
  let max=0;
  s.frames.forEach((f,j)=>{for(const k of ['hat','ref'])for(let i=0;i<f.ref.length;i++){
    max=Math.max(max,Math.abs(f[k][i]-ref.frames[j][k][i]));
  }});
  assert(max<1e-6);console.log('Stage 2 limit, maximum absolute display difference',stride,correct,max);
}
assert.throws(()=>simulate({...base,delA:.30},weights));
console.table(arrivals.map(r=>[r.delta,r.angle,r.ms,r.fd,r.prediction]));
fs.writeFileSync('results.json',JSON.stringify({records,arrivals},null,2));
// Check the projected source on a non-central shot. The two components must
// obey the fast eigenvector relation for every sine-mode pair.
{
  const n=24,w=n+1,cfg={...base,sx:7,sz:12,source:'qp'};
  const p=require('./solver').fastSource(cfg,n);
  const A=1+2*cfg.eps,b=Math.sqrt(1+2*cfg.delA);
  let power=0;
  for(let r=1;r<n;r++)for(let s=1;s<n;s++){
    const xx=4*Math.sin(Math.PI*r/(2*n))**2,zz=4*Math.sin(Math.PI*s/(2*n))**2;
    const fast=(A*xx+zz+Math.hypot(A*xx-zz,2*b*Math.sqrt(xx*zz)))/2;
    let h=0,v=0;
    for(let x=1;x<n;x++)for(let z=1;z<n;z++){
      const val=Math.sin(Math.PI*r*x/n)*Math.sin(Math.PI*s*z/n);
      h+=val*p[z*w+x];v+=val*p[w*w+z*w+x];
    }
    close(A*xx*h+b*zz*v,fast*h,1e-10);close(b*xx*h+zz*v,fast*v,1e-10);power+=h*h+v*v;
  }
  assert(power>1);
  const projected=simulate({...base,source:'qp'},weights);
  assert(projected.overall<.001);
  assert.throws(()=>simulate({...base,source:'qp',kind:'flat'},weights));
  console.log('qP source tests passed',projected.overall);
}
