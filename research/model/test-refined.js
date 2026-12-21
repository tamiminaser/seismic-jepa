// All errors are relative to source-free continuation from the same two input states.
// Full-state errors use float64 values. Receiver and contact errors use the float32 archive.
const fs=require('node:fs'),assert=require('node:assert/strict'),C=require('./solver'),L=require('./latent'),preset=require('./presets');
const bank=require('./basis.json');
const shots=[
 {key:'offset',name:'Offset · vertical',args:{}},
 {key:'shallow',name:'Shallow · X',args:{sx:24,sy:24,sz:12,source:'x',freq:14}},
 {key:'center',name:'Upper center · explosion',args:{sx:24,sy:24,sz:18,source:'explosion',freq:16}}
];
const {extras}=require('./metrics');
const report=[];
for(const shot of shots)for(const basin of ['basin','rift','arch']){
 const cfg={...preset(basin),...shot.args};
 const row={basin,shot:shot.key,name:shot.name,source:cfg.source,sx:cfg.sx,sy:cfg.sy,sz:cfg.sz,freq:cfg.freq,methods:{}};
 const methods=['pod20','gal20','pod24','gal24','gal36'];
 if(shot.key==='offset'&&basin==='basin')methods.push('step20','gal28','gal32','full');
 for(const method of methods){
   let r=L.simulate(cfg,method);
   const {overall,dynamic,floor,errors,compression,fdMs,predMs}=r;
   assert(r.frames.every(f=>f.t<=r.start?f.rel===null:Number.isFinite(f.rel)));
   assert(overall<2&&Math.abs(overall**2-floor**2-dynamic**2)<1e-10);
   const rec=row.methods[method]={overall,floor,dynamic,errors,compression,fdMs,predMs,...extras(cfg,r)};
   console.log(basin,shot.key,method,...['overall','floor','contact','gather'].map(k=>(100*rec[k]).toFixed(3)),(predMs/fdMs).toFixed(2));
   if(method==='gal20'||method==='gal24')assert(Math.abs(floor-row.methods['pod'+method.slice(3)].floor)<1e-10);
   r=null;
 }
 report.push(row);
}
fs.writeFileSync('refined-results.json',JSON.stringify(report,null,2));
