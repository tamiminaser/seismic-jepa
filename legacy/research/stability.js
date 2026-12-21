// Select the penalty from autonomous validation shots only.
const C=require('./model/solver'),L=require('./model/latent'),designs=require('./model/shots'),fs=require('fs'),path=require('path');
const i=Number(process.argv[2]),cfg=designs('validation')[i],mat=C.medium(cfg),ctx=C.context(cfg,mat),next=C.reference(mat,ctx);
const heads=require('./model/penalties.json');
const m=heads.map(h=>L.block(cfg,mat,ctx,h,true)),a=heads.map(h=>({reg:h.reg,validation:i,ref:0,loss:0,trace:[]}));
for(let t=ctx.H+8;t<=320;t+=8){
 const ref=C.crop(mat,next());
 for(let j=0;j<m.length;j++){
  const r=a[j],p=m[j],u=C.crop(mat,p.decode(p.advance()));
  let e=0,n=0;
  for(let k=0;k<u.length;k++){e+=(u[k]-ref[k])**2;n+=ref[k]**2}
  r.ref+=n;r.loss+=e;r.trace.push([t,100*Math.sqrt(e/n)]);r.pooled=100*Math.sqrt(r.loss/r.ref);
 }
 if(t%64===0)console.log(i,t,a.map(x=>x.pooled));
}
console.log(i,a.map(x=>[x.reg,x.pooled,x.trace.at(-1)[1]]));
fs.writeFileSync(path.join(__dirname,'validation'+i+'.json'),JSON.stringify(a));
