const assert=require('node:assert/strict'),fs=require('node:fs');
const {simulate,ray}=require('./solver'),{weights}=require('./model'),prior=require('./stage1-weights');
const tests=require('./checks');
const records=[],arrivals=[],coarse=[];
function close(a,b,tol=1e-6){assert(Math.abs(a-b)<tol,a+' != '+b)}
function benchmark(config){
  const s=simulate(config,weights),exact=simulate(config,null),transfer=simulate(config,prior);
  assert(exact.overall<1e-10);
  assert(s.overall>exact.overall && s.overall<.002);
  records.push({...config,learned:s.overall,materialA:s.regionA,materialB:s.regionB,
    exact:exact.overall,stage1_law:transfer.overall,uniform:s.uniform});
  const reduced={...config,stride:2};
  const matched={...reduced,correct:true};
  const naive=simulate(reduced,weights),corrected=simulate(matched,weights),
        analytic=simulate(matched,null),transfer2=simulate(matched,prior);
  assert(Number.isFinite(corrected.overall));
  close(naive.frames[60].ref[74*193+121],corrected.frames[60].ref[74*193+121]);
  coarse.push({...config,naive:naive.overall,corrected:corrected.overall,
    analytic:analytic.overall,stage1_law:transfer2.overall});
  return s;
}
for(const {n,config,receivers,rows,modal} of tests){
  const run=modal?simulate(config,weights,n):benchmark(config);
  for(const [t,norm,...samples] of rows){
    const f=run.frames[t/4];
    close(Math.sqrt(f.ref.reduce((a,v)=>a+v*v,0)),norm,3e-6);
    receivers.forEach(([x,z],j)=>{
      const i=z*(n+1)+x;
      close(f.ref[i],samples[j]);
      if(modal)close(f.hat[i],samples[j+receivers.length]);
    });
    if(t<=run.start)assert.equal(f.rel,null);
  }
  if(!modal && config.kind==='flat'){
    for(const [x,z] of receivers){
      const path=ray(config,x,z),i=z*(n+1)+x;
      const ev=run.frames.filter(f=>Math.abs(f.t-path.ms)<=32);
      const val=(f,key)=>f[key][i]-(path.label==='Reflection'?f.base[i]:0);
      const peak=key=>ev.reduce((f,g)=>Math.abs(val(f,key))>Math.abs(val(g,key))?f:g);
      const a=peak('ref'),b=peak('hat');
      assert.equal(a.t,b.t);assert(Math.abs(a.t-path.ms)<12);
      const norm=k=>Math.sqrt(ev.reduce((s,f)=>s+k(f)**2,0));
      arrivals.push({event:path.label,x:x*5,z:z*5,rayMs:path.ms,angle1:path.angle1,angle2:path.angle2,
        refMs:a.t,predMs:b.t,refAmp:val(a,'ref'),predAmp:val(b,'hat'),
        windowL2:norm(f=>f.hat[i]-f.ref[i])/norm(f=>val(f,'ref'))});
    }
  }
}
const basic=tests[4].config;
for(const [kind,speed,other,freq,sx,depth] of [
  ['flat',2800,1600,26,80,116],['fold',2200,3000,34,70,120],
  ['dip',1500,3000,14,122,104],['lens',2600,1500,30,80,115],
  ['lens',1500,3000,34,96,110],['flat',2000,2000,24,96,112]
]){
  const s=benchmark({...basic,kind,speed,other,freq,sx,depth});
  if(speed===other)assert.equal(s.uniform,0);
}
console.table(records.map(r=>[r.kind,r.speed,r.other,r.freq,r.learned,r.stage1_law,r.uniform,r.exact]));
console.table(arrivals);console.table(coarse.map(c=>[c.kind,c.naive,c.corrected,c.analytic,c.stage1_law]));
fs.writeFileSync('results.json',JSON.stringify({records,arrivals,coarse},null,2));
