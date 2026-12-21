// Repeat 12 cases using a shared readout protocol for the two correction heads.
// Secondary experiment: source mechanism x frequency, fixed offset in legacy salt.
// Run with Node from any directory. This does not retrain or change the simulator.
const fs=require('node:fs'),p=require('node:path'),assert=require('node:assert/strict');
const C=require('./model/solver'),L=require('./model/latent'),preset=require('./model/presets');
const frozen=require('./model/heads.json')['4'],fixed={u:[1,1,1,1],v:[1,1,1,1]};
const cases=require('./model/guided-results.json');
const report=[],save=()=>fs.writeFileSync(p.join(__dirname,'audit.json'),JSON.stringify(report,null,1));
function evaluate(cfg,id,ms,mode){
 const mat=C.medium(cfg),ctx=C.context(cfg,mat),next=C.reference(mat,ctx),n=cfg.n,w=n+1,m=w**3;
 const learned=mode==='L',model=L.block(cfg,mat,ctx,learned?frozen:fixed,true),nsteps=(ms||320-ctx.H)/8;
 const errors=[],lines=[],samples=0;
 const b0={r:0,z:0,q:0,d:0,lv:0,v:0,gl:0,gd:0,gr:0};
 for(let j=1;j<=nsteps;j++){
   const z=model.advance(),full=model.decode(z),flat=model.plain(z),ref=next();
   let r=0,a=0,d=0,v=0,lv=0;
   for(let k=0;k<ref.length;k++){
     r+=ref[k]**2;a+=(ref[k]-flat[k])**2;d+=(ref[k]-full[k])**2;
     if(k>=2*m){v+=ref[k]**2;lv+=(ref[k]-full[k])**2}
   }
   let y=model.encode(ref),inside=0;
   for(let k=0;k<z.length;k++)inside+=(z[k]-y[k])**2;
   assert(inside<=Math.min(a,d)+1e-10*r);
   Object.entries({r,z:inside,q:a-inside,d,lv,v}).forEach(([k,s])=>b0[k]+=s);
   errors.push([ctx.H+8*j,...[a,d,inside,a-inside,d-inside].map(s=>Math.sqrt(Math.max(0,s)/r))]);
   for(let x=1;x<48;x++){
      const k=x+w*(24+w*19),[u,l,f]=[ref,flat,full].map(arr=>C.sample(arr,k,n,cfg.dx,'uz'));
      b0.gl+=(u-l)**2;b0.gd+=(u-f)**2;b0.gr+=u*u;
      if(id==='legacy0'||id==='legacy6')lines.push([u,l-u,f-u]);
   }
 }
 const {r,z,q,d,lv,v,gl,gd,gr}=b0;
 return {id,mode,source:cfg.source,f:cfg.freq,location:[cfg.sx,cfg.sy,cfg.sz],handoff:ctx.H,nsteps,linear:Math.sqrt((z+q)/r),lift:Math.sqrt(d/r),inside:Math.sqrt(z/r),outside:Math.sqrt((d-z)/r),projection:Math.sqrt(q/r),zError:Math.sqrt(lv/v),gatherLinear:Math.sqrt(gl/gr),gatherLift:Math.sqrt(gd/gr),errors,lines};
}
for(const row of cases){
 const {width,throwM,relief,channelWidth,sx,sy,sz,source,freq,id}=row;
 const cfg={...preset('basin'),width,throwM,relief,channelWidth,sx,sy,sz,source,freq};
 for(const mode of ['F','L']){
   const q=evaluate(cfg,id,0,mode),m=row.methods[mode==='L'?'learned':'physics'];
   assert(Math.abs(q.linear-m.overall)<1e-9);
   if(mode==='L')assert(Math.abs(q.lift-row.methods.guided.overall)<1e-9);
   report.push(q);save();console.log(id,mode,q.linear.toFixed(6),q.lift.toFixed(6));
 }
}
for(const source of ['vertical','explosion'])for(const freq of [12,16]){
 const cfg={...preset('basin'),source,freq};
 const q=evaluate(cfg,'cross-'+source+'-'+freq,192,'L');
 report.push(q);save();console.log(q.id,q.linear.toFixed(6),q.lift.toFixed(6));
}
