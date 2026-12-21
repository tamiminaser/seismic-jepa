const C=require('./solver'),L=require('./latent'),designs=require('./shots');
for(const i of [0,1,2]){
  const cfg=designs('validation')[i];
  for(const method of process.argv.slice(2)){
    const r=L.simulate(cfg,method);
    console.log(i,method,[r.overall,r.floor,r.dynamic,r.frames.at(-1).rel].map(v=>(100*v).toFixed(4)).join(' '),r.predMs.toFixed());
  }
}
