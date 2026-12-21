const fs=require('node:fs'),assert=require('node:assert/strict'),C=require('./solver'),L=require('./latent'),preset=require('./presets');
const {extras}=require('./metrics');
const report=[];
for(const row of require('./refined-results.json')){
  const {basin,shot,sx,sy,sz,source,freq}=row,cfg={...preset(basin),sx,sy,sz,source,freq};
  const r=L.simulate(cfg,'poly6'), {overall,dynamic,floor,errors,compression,fdMs,predMs}=r;
  assert(floor===0 && Number.isFinite(overall) && overall<.01);
  const rec={basin,shot,overall,dynamic,floor,errors,compression,fdMs,predMs,...extras(cfg,r)};
  report.push(rec);
  console.log(basin,shot,100*overall,100*rec.contact,100*rec.gather);
}
const high=preset('basin');high.rocks[9].speed=4800;
const mat=C.medium(high);
assert(L.fullBound(high,mat)>1.31);
assert.throws(()=>L.prepare(high,mat,null,'poly6'),/spectral/);
fs.writeFileSync('full-results.json',JSON.stringify(report,null,2));
