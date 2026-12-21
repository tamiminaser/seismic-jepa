// Run the fixed model after the validation-only choice of four terms.
// "learned" and "guided" have exactly the same reduced dynamics. Only the output differs.
const fs=require('node:fs'),assert=require('node:assert/strict'),designs=require('./shots'),L=require('./latent'),preset=require('./presets'),{extras}=require('./metrics');
const old=require('./refined-results.json'),rows=[];
for(const set of ['train','validation','blind'])for(const cfg of designs(set)){
 const id=JSON.stringify([cfg.width,cfg.throwM,cfg.relief,cfg.channelWidth]);assert(!rows.includes(id));rows.push(id)
}
for(const k of ['basin','arch','rift']){
 const cfg=preset(k);assert(!rows.includes(JSON.stringify([cfg.width,cfg.throwM,cfg.relief,cfg.channelWidth])));
}
const shots=[...designs('blind').map((cfg,i)=>({id:'blind'+i,cfg})),
 ...old.map((row,i)=>{const {sx,sy,sz,freq,source,basin}=row;return {id:'legacy'+i,cfg:{...preset(basin),sx,sy,sz,freq,source},row}})];
function stats(cfg,r){
  const {overall,floor,dynamic,projection}=r;
  assert(Number.isFinite(overall)&&Math.abs(overall**2-floor**2-dynamic**2)<1e-10);
  return {overall,floor,dynamic,projection,...extras(cfg,r)};
}
const report=[];
for(const {id,cfg,row} of shots){
 const {width,throwM,relief,channelWidth,sx,sy,sz,freq,source}=cfg;
 const methods={},rec={id,width,throwM,relief,channelWidth,sx,sy,sz,freq,source,methods};
 if(row)methods.gal24={...row.methods.gal24,projection:row.methods.gal24.floor};
 else methods.gal24=stats(cfg,L.simulate(cfg,'gal24'));
 for(const method of ['zero','physics','guided']){
    const run=L.simulate(cfg,method,true);
    methods[method]=stats(cfg,run);
    if(method==='guided'){
      const plain={...run,frames:run.frames.map(f=>f.rel===null?f:{...f,hat:f.plain,rel:f.plainRel}),floor:run.projection,overall:Math.hypot(run.dynamic,run.projection)};
      methods.learned=stats(cfg,plain);
    }
    assert.equal(run.rank,24);
    assert(Math.abs(run.projection-methods.gal24.projection)<1e-10);
 }
 console.log(id,...['gal24','zero','physics','learned','guided'].map(k=>(methods[k].overall*100).toFixed(4)));
 report.push(rec);
 fs.writeFileSync('guided-results.json',JSON.stringify(report,null,2));
}
