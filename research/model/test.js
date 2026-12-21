// node test.js     (no npm packages needed)
const fs=require('node:fs'),assert=require('node:assert/strict');
const {weights,tests}=JSON.parse(fs.readFileSync('model.json','utf8'));
const simulate=new Function(fs.readFileSync('solver.js','utf8')+';return simulate;')();
function close(x,y,tol=1e-8) {assert(Math.abs(x-y)<tol, x+' != '+y)}
for(const t of tests) {
  const res=simulate({...t,k:48},weights);
  const {overall,cutoff,dynamics,frames,start}=res;
  console.log(t.speed,t.freq,overall,cutoff,dynamics);
  [overall,cutoff,dynamics].forEach((x,j)=>close(x,t.relative_l2[j]));
  assert.equal(start,t.forecast_from_ms);
  assert.equal(frames.length,91);
  for(const [ms,total,compression,dynamic,pred,truth] of t.frames) {
    const f=frames[ms/4];
    close(f.rel,total); close(f.motion,dynamic);
    close(f.hat[95*191+143],pred,1e-6); close(f.ref[95*191+143],truth,1e-6);
  }
}
for(const k of [24,36,48]){
  const s=simulate({...tests[0],k},weights);
  console.log('Default shot',k,s.overall,s.frames[40].rel,s.frames[40].max);
  for(const f of s.frames) {
    assert(f.max>0 && isFinite(f.max));
    if(f.t<=s.start){assert.equal(f.rel,null);assert.deepEqual(f.ref,f.hat);}
    else assert(Number.isFinite(f.rel));
  }
}
