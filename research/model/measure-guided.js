// Every timed solver returns every full displacement frame. No archiving/scoring.
const core=require('./solver'),{prepare}=require('./latent'),preset=require('./presets'),fs=require('node:fs');
const methods=['fd','zero','guided'];
const stats={platform:process.platform,arch:process.arch,node:process.version,warmups:1,repeats:3,shots:{}};
function clock(cfg,mat,ctx,id){
  const a=performance.now(),model=prepare(cfg,mat,ctx,id),b=performance.now();
  let compute=0,decode=0,check=0;
  for(let k=ctx.H+8;k<=320;k+=8){
    const t=performance.now(),v=model.advance(),u=performance.now(),out=core.crop(mat,model.decode(v));
    decode+=performance.now()-u;compute+=u-t;
    check+=out[(k*4753)%out.length];
  }
  if(!Number.isFinite(check))throw Error(id);
  return {ms:b-a+compute+decode,init:b-a,step:compute,decode,check};
}
function median(rows,k){return rows.map(row=>row[k]).sort((a,b)=>a-b)[Math.floor(rows.length/2)]}
for(const shot of ['basin']){
  const cfg=preset(shot),mat=core.medium(cfg),ctx=core.context(cfg,mat),obj=stats.shots[shot]={cfg,solvers:{}};
  for(const id of methods){console.log('warming',id);clock(cfg,mat,ctx,id);obj.solvers[id]={trials:[]}}
  for(let i=0;i<stats.repeats;i++){
    for(let j=0;j<methods.length;j++){
      const id=methods[(j+5*i)%methods.length];
      obj.solvers[id].trials.push(clock(cfg,mat,ctx,id));
    }
    console.log(shot,'pass',i+1);
  }
  for(const [id,rec] of Object.entries(obj.solvers)){
    for(const k of ['ms','init','step','decode'])rec[k]=median(rec.trials,k);
    rec.speedup=obj.solvers.fd.ms/rec.ms;
    console.log(shot,id,rec.ms.toFixed(2),rec.speedup.toFixed(2));
  }
}
fs.writeFileSync('guided-timings.json',JSON.stringify(stats,null,2));
