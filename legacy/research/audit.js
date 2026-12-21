// Compare trajectories using one common damped reference. All scores exclude the sponge.
const fs=require('node:fs'),path=require('node:path'),assert=require('node:assert/strict');
const C=require('./model/solver'),L=require('./model/latent'),preset=require('./model/presets'),designs=require('./model/shots');
const jobs=designs('blind').map((cfg,i)=>({id:'blind'+i,cfg}));
for(const [shot,source,freq,sx,sy,sz] of [['offset','vertical',12,12,30,18],['shallow','x',14,24,24,12],['center','explosion',16,24,24,18]])
 for(const basin of ['basin','rift','arch'])jobs.push({id:'legacy'+(jobs.length-3),cfg:{...preset(basin),sx,sy,sz,source,freq},shot,basin});
for(const source of ['vertical','explosion'])for(const freq of [12,16])
 jobs.push({id:'cross-'+source+'-'+freq,cfg:{...preset('basin'),source,freq},duration:192});
const dir=path.join(__dirname,'runs');
fs.mkdirSync(dir,{recursive:true});
function solve(job){
 const {cfg,id,duration,shot,basin}=job,{source,freq,sx,sy,sz,width,throwM,relief,channelWidth}=cfg;
 const mat=C.medium(cfg),ctx=C.context(cfg,mat),fd=C.reference(mat,ctx);
 const nsteps=(duration||320-ctx.H)/8,n=cfg.n,w=n+1,m=w**3,cell=mat.mask,contact=[];
 for(let z=1;z<n;z++)for(let y=1;y<n;y++)for(let x=1;x<n;x++){
   const i=x+w*(y+w*z);
   if([1,-1,w,-w,w*w,-w*w].some(a=>cell[i+a]!==cell[i]))contact.push(i);
 }
 const methods={},audit=[],row={id,source,freq,sx,sy,sz,width,throwM,relief,channelWidth,shot,basin,methods};
 const codes=duration?['guided']:['gal24','zero','fixedDetail','guided'];
 const models=codes.map(method=>L.prepare(cfg,mat,ctx,method));
 const sums=codes.map(()=>({lin:0,detail:0,inside:0,gl:0,gd:0,cl:0,cd:0,errors:[],lines:[]}));
 let norm=0,gn=0,cn=0;
 for(let t=1;t<=nsteps;t++){
   const raw=fd(),truth=models[0].encode(raw),ref=C.crop(mat,raw);
   let e=0;for(let i=0;i<ref.length;i++)e+=ref[i]*ref[i];norm+=e;
   for(const i of contact)for(let j=i;j<3*m;j+=m)cn+=ref[j]*ref[j];
   for(let x=1;x<n;x++)gn+=C.sample(ref,x+w*(24+w*19),n,cfg.dx,'uz')**2;
   for(let b=0;b<codes.length;b++){
    const model=models[b],q=sums[b],z=model.advance(),full=C.crop(mat,model.decode(z)),flat=model.readout?C.crop(mat,model.plain(z)):full;
    let a=0,d=0;
    for(let i=0;i<ref.length;i++){a+=(ref[i]-flat[i])**2;d+=(ref[i]-full[i])**2}
    const inside=model.retained(truth,z);
    assert(inside<=Math.min(a,d)+1e-9*e);
    q.lin+=a;q.detail+=d;q.inside+=inside;
    q.errors.push([ctx.H+8*t,...[a,d,inside,a-inside,d-inside].map(s=>Math.sqrt(Math.max(0,s)/e))]);
    for(const i of contact)for(let j=i;j<3*m;j+=m){q.cl+=(flat[j]-ref[j])**2;q.cd+=(full[j]-ref[j])**2}
    for(let x=1;x<n;x++){
      const i=x+w*(24+w*19),[u,l,f]=[ref,flat,full].map(arr=>C.sample(arr,i,n,cfg.dx,'uz'));
      q.gl+=(u-l)**2;q.gd+=(u-f)**2;
      if(id==='legacy0'||id==='legacy6')q.lines.push([u,l-u,f-u]);
    }
   }
   if(t%8===0)console.log(id,t,'of',nsteps);
 }
 codes.forEach((method,j)=>{
  const q=sums[j],mode=method==='guided'?'L':'F',inside=Math.sqrt(q.inside/norm),projection=Math.sqrt((q.lin-q.inside)/norm);
  const result=(d)=>({overall:Math.sqrt((d?q.detail:q.lin)/norm),floor:Math.sqrt(((d?q.detail:q.lin)-q.inside)/norm),dynamic:inside,projection,
      contact:Math.sqrt((d?q.cd:q.cl)/cn),gather:Math.sqrt((d?q.gd:q.gl)/gn),last:q.errors.at(-1)[d?2:1],contactNodes:contact.length});
  if(!models[j].readout){methods[method]=result(false);return}
  const r=result(true),a=result(false);methods[method]=r;methods[mode==='L'?'learned':'physics']=a;
  audit.push({id,mode,source,f:freq,location:[sx,sy,sz],handoff:ctx.H,nsteps,linear:a.overall,lift:r.overall,inside,outside:r.floor,
    projection,gatherLinear:a.gather,gatherLift:r.gather,errors:q.errors,lines:q.lines});
 });
 for(const k in methods)assert(Math.abs(methods[k].projection-methods.guided.projection)<1e-9);
 fs.writeFileSync(path.join(dir,id+'.json'),JSON.stringify({row,audit}));
 console.log('done',id,Object.entries(methods).map(([k,v])=>k+' '+(v.overall*100).toFixed(3)).join(' '));
}
if(process.argv[2]!=='merge'){
 jobs.forEach((job,i)=>{if(i%Number(process.argv[3]||1)===Number(process.argv[2]||0))solve(job)});
}
if(process.argv[2]==='merge'||!process.argv[2]){
 const rows=jobs.map(j=>JSON.parse(fs.readFileSync(path.join(dir,j.id+'.json'))));
 fs.writeFileSync(path.join(__dirname,'model/guided-results.json'),JSON.stringify(rows.slice(0,12).map(r=>r.row),null,1));
 fs.writeFileSync(path.join(__dirname,'audit.json'),JSON.stringify(rows.flatMap(r=>r.audit),null,1));
}
