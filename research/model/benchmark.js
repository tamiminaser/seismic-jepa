// node benchmark.js  (no packages). Each case gets a fresh process.
const {spawnSync}=require('node:child_process'),fs=require('node:fs'),base=require('./default'),{weights}=require('./model');
const {medium,context,reference,predictor}=require('./solver');
const median=a=>[...a].sort((a,b)=>a-b)[Math.floor(a.length/2)];
if(process.argv[2]){
  const n=+process.argv[2],grid=process.argv[3];
  const cfg={...base,n,dx:640/n,sx:n/2,sy:n/2,sz:3*n/8,grid};
  const {R}=medium(cfg);
  let t0=performance.now();const ctx=context(cfg,R);
  const warmMs=performance.now()-t0,steps=(240-ctx.H)/8;
  let checksum=0;
  function measure(){
    global.gc();
    const memory=process.memoryUsage().arrayBuffers;
    const t=performance.now();
    const advance=grid==='fd'?reference(cfg,R,ctx):predictor(cfg,R,ctx,weights);
    const t1=performance.now();
    let p;
    for(let j=0;j<steps;j++){
      p=advance();
      checksum+=p[n/2+(n+1)*(n/2+(n+1)*n/2)];
    }
    const t2=performance.now();
    return {setup:t1-t,total:t2-t,buffers:process.memoryUsage().arrayBuffers-memory,rssKiB:process.resourceUsage().maxRSS};
  }
  measure();measure();
  const trials=Array.from({length:5},measure);
  process.stdout.write(JSON.stringify({cfg,steps,checksum,warmMs,trials,medianMs:median(trials.map(t=>t.total)),
    medianBuffers:median(trials.map(t=>t.buffers)),peakMiB:Math.max(...trials.map(t=>t.rssKiB))/1024}));
}else{
  const cases=[];
  for(let n of [48,64,80])for(let grid of ['fd','full','coarse','matched']){
    const r=spawnSync(process.execPath,['--expose-gc',__filename,String(n),grid],{encoding:'utf8'});
    if(r.status)throw Error(r.stderr);
    const obj=JSON.parse(r.stdout);cases.push(obj);
    console.log(n+1,grid,obj.medianMs.toFixed(2),obj.peakMiB.toFixed(1),(obj.medianBuffers/1048576).toFixed(2));
  }
  fs.writeFileSync('benchmark.json',JSON.stringify({node:process.version,platform:process.platform,arch:process.arch,cases},null,2));
}
