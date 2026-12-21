// Same source and free top. Only the distance to the five artificial edges changes.
const C=require('./model/solver'),preset=require('./model/presets'),fs=require('node:fs'),path=require('node:path');
const cfg=process.argv[2]==='basin'?preset('basin'):{...preset('null'),source:process.argv[2]||'explosion',freq:16,speed:2400,vs:1250,sx:24,sy:24,sz:24};
const receivers=[[3,24,24],[45,24,24],[24,3,24],[24,45,24],[24,24,45],[24,24,3],[4,4,30],[44,44,40]];
const out={cfg,receivers,faces:['X−','X+','Y−','Y+','Bottom','Top','Corner A','Corner B']};
for(const pad of [1,16,48]){
  const mat=pad===16?C.medium(cfg):C.extend(cfg,C.physical(cfg),pad,Math.min(16,pad));
  const frames=[],take=(t,v)=>{
    const f=C.crop(mat,v);
    frames.push([t,...receivers.map(([x,y,z])=>['ux','uy','uz'].map(k=>C.sample(f,x+49*(y+z*49),48,cfg.dx,k)))]);
  };
  const ctx=C.context(cfg,mat,take),fd=C.reference(mat,ctx);
  for(let t=ctx.H+8;t<=320;t+=8)take(t,fd());
  out[pad]=frames;
  console.log('finished',cfg.source,pad);
}
fs.writeFileSync(path.join(__dirname,'bounds-'+cfg.source+'.json'),JSON.stringify(out));
for(let j=1;j<=receivers.length;j++){
 let raw=0,res=0,ref=0;
 for(let i=0;i<out[16].length;i++)if(out[16][i][0]>=144){
   for(let k=0;k<3;k++){
    let big=out[48][i][j][k];raw+=(out[1][i][j][k]-big)**2;res+=(out[16][i][j][k]-big)**2;ref+=big**2;
   }
 }
 console.log(out.faces[j-1],(100*Math.sqrt(res/raw)).toFixed(3)+'% of wall residual',(100*Math.sqrt(res/ref)).toFixed(3)+'% of enlarged trace');
}
