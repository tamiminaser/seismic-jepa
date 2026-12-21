const fs=require('node:fs'),C=require('./solver'),designs=require('./shots');
const args=process.argv.slice(2),dir=args[0]||'cache';
fs.mkdirSync(dir,{recursive:true});
for(const set of ['train','validation'])for(const [i,cfg] of designs(set).entries()){
 const mat=C.medium(cfg),ctx=C.context(cfg,mat);
 // Four nonoverlapping matched context-target pairs per simulation.
 const file=fs.openSync(dir+'/'+set+i+'.bin','w');
 let u=ctx.now,v=ctx.prev;
 const f=C.operator(mat);let tmp=C.vec(u.length);
 for(let t=0;t<20;t++){
   if(t%5===0){
     const a=u.slice(),b=v.slice();
     for(let j=0;j<u.length;j++)b[j]=a[j]-b[j];
     for(const s of [a,b])fs.writeFileSync(file,new Float64Array(s));
   }
   for(let j=0;j<8;j++){
     f(u,tmp);
     for(let k=0;k<u.length;k++)tmp[k]=2*u[k]-v[k]-tmp[k];
     const x=v;v=u;u=tmp;tmp=x;
   }
   if(t%5===0){
     const b=v.slice();for(let k=0;k<u.length;k++)b[k]=u[k]-v[k];
     for(const s of [u,b])fs.writeFileSync(file,s);
   }
 }
 fs.closeSync(file);
 console.log(set,i);
}
