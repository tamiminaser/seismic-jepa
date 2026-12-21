// Check both cropped outputs against independently stored traces.
const C=require('./solver'),L=require('./latent'),assert=require('node:assert/strict');
const data=require('../bounds-vertical.json'),result=L.simulate(data.cfg,'wide');
let diff=0,den=0;
for(const [t,frame] of result.frames.entries())for(const [j,xyz] of data.receivers.entries()){
 const [x,y,z]=xyz,i=x+49*(y+z*49);
 for(const [k,field] of ['ux','uy','uz'].entries())for(const [p,u] of [[16,frame.hat],[48,frame.ref]]){
   const pred=C.sample(u,i,48,data.cfg.dx,field),trueValue=data[p][t][1+j][k];
   diff+=(pred-trueValue)**2;den+=trueValue**2;
 }
}
assert(Math.sqrt(diff/den)<1e-6 && result.overall>0);
console.log('16 vs 48 cell trajectories reproduced on 8 receivers, all components and frames.',result.overall);
// Separate reduced forecast error and truncated-domain error for the same R1 shot.
const fs=require('node:fs'),path=require('node:path');
const mat=C.medium(data.cfg),ctx=C.context(data.cfg,mat),model=L.prepare(data.cfg,mat,ctx,'guided');
let big=0,base=0,bdy=0,modelError=0,both=0,cross=0;
const frames=[];
for(const f of result.frames){
 if(f.rel===null)continue;
 const est=C.crop(mat,model.decode(model.advance()));
 let X=0,Y=0,Z=0,M=0,L=0,inner=0;
 for(let i=0;i<est.length;i++){
   const a=est[i]-f.hat[i],b=f.hat[i]-f.ref[i];
   X+=a*a;Y+=b*b;Z+=(a+b)**2;inner+=a*b;
   M+=f.hat[i]**2;L+=f.ref[i]**2;
 }
 base+=M;big+=L;modelError+=X;bdy+=Y;both+=Z;cross+=inner;
 frames.push({ms:f.t,standardToWide:Math.sqrt(Y/L),estimatedToWide:Math.sqrt(Z/L),estimatedToStandard:Math.sqrt(X/M)});
}
const scores={standardToWide:Math.sqrt(bdy/big),estimatedToWide:Math.sqrt(both/big),estimatedToStandard:Math.sqrt(modelError/base),modelErrorOverWideNorm:Math.sqrt(modelError/big),cosine:cross/Math.sqrt(modelError*bdy)};
assert(Math.abs(scores.standardToWide-result.overall)<1e-6);
assert(Math.abs(both-(bdy+modelError+2*cross))<1e-8*big);
console.log(scores);
fs.writeFileSync(path.join(__dirname,'../wide-check.json'),JSON.stringify({scores,frames},null,1));
