// Control with the original 1 ms recurrence applied directly to G = E K D.
// Rebuild the Galerkin scores for each configuration without fitted time weights.
const C=require('./model/solver'),L=require('./model/latent'),preset=require('./model/presets'),fs=require('node:fs'),path=require('node:path');
const scores=require('./model/guided-results.json'),bank=require('./model/basis.json');
const table=[];
for(const row of scores){
 const {width,throwM,relief,channelWidth,sx,sy,sz,freq,source,id}=row;
 const cfg={...preset('basin'),width,throwM,relief,channelWidth,sx,sy,sz,source,freq};
 const mat=C.medium(cfg),ctx=C.context(cfg,mat),fd=C.reference(mat,ctx),basis=bank[48].pod24;
 const code=L.codec(basis),G=L.projected(basis,mat,code);
 let a=code.encode(ctx.prev),b=code.encode(ctx.now),c=C.vec(a.length),s=0,e=0;
 for(let j=ctx.H+8;j<=320;j+=8){
   for(let k=0;k<8;k++){
     G.apply(b,c);
     for(let i=0;i<c.length;i++)c[i]=2*b[i]-a[i]-c[i];
     const t=a;a=b;b=c;c=t;
   }
   const u=code.decode(b),v=fd();
   for(let i=0;i<u.length;i++){s+=v[i]*v[i];e+=(v[i]-u[i])**2}
 }
 const rec={id,original:row.methods.gal24.overall,one_ms:Math.sqrt(e/s)};
 rec.delta_points=(rec.one_ms-rec.original)*100;table.push(rec);
 console.log(id,rec.delta_points);
}
fs.writeFileSync(path.join(__dirname,'galerkin-control.json'),JSON.stringify(table,null,1));
