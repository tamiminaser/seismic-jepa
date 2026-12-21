const {simulate}=require('./solver'),base=require('./default'),{weights}=require('./model'),prior=require('./stage2-weights');
const fs=require('node:fs'),assert=require('node:assert/strict');
function close(x,y,tol=1e-6){assert(Math.abs(x-y)<tol,x+' != '+y)}
for(const {cfg,probes,modal,rows} of require('./checks')){
  const run=simulate(cfg,weights),w=cfg.n+1;
  for(const [t,norm,...values] of rows){
    const f=run.frames[t/8];assert.equal(t,f.t);
    const n=Math.sqrt(f.ref.reduce((a,v)=>a+v*v,0));
    close(n,norm,Math.max(1e-7,norm*1e-6));
    probes.forEach(([x,y,z],j)=>{
      const i=x+w*(y+w*z);close(f.ref[i],values[j]);
      if(modal)close(f.hat[i],values[j+probes.length]);
    });
    if(t<=run.start)assert.equal(f.rel,null);
  }
}
const results=[];
function test(cfg,name){
  const score=(grid,law)=>simulate({...cfg,grid},law).overall;
  const full=score('full',weights),exact=score('full',null),basic=score('coarse',weights),corrected=score('matched',weights);
  const old=score('full',prior),exactReduced=score('matched',null);
  assert(exact<1e-9);assert(full<.001);assert(isFinite(corrected));
  const row={name,cfg,full,exact,basic,corrected,old,exactReduced};
  console.log(name,full,exact,basic,corrected,old,exactReduced);
  results.push(row);
}
for(const n of [64,48,80])test({...base,n,dx:640/n,sx:n/2,sy:n/2,sz:3*n/8},'dome'+(n+1));
for(const kind of ['uniform','flat','dip','lens'])test({...base,kind},kind);
test({...base,sigma:0},'point');
test({...base,kind:'lens',freq:24,speed:1500,other:3000,sigma:0,sx:23,sy:37},'stress');
const shot=simulate({...base,kind:'uniform',sz:32},weights);
for(const f of shot.frames){
  const idx=(x,y,z)=>x+65*(y+65*z);
  for(const key of ['hat','ref']){
    close(f[key][idx(12,32,32)],f[key][idx(32,12,32)],1e-7);
    close(f[key][idx(12,32,32)],f[key][idx(32,32,52)],1e-7);
  }
}
assert.throws(()=>simulate({...base,speed:6000},weights));
fs.writeFileSync('results.json',JSON.stringify(results,null,2));
