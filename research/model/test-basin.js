const fs=require('fs'),assert=require('node:assert/strict'),C=require('./solver'),L=require('./latent'),preset=require('./presets');
const report={};
const dot=(a,b)=>a.reduce((v,x,i)=>v+x*b[i],0);
for(const key of ['basin','rift','arch']){
 const cfg=preset(key),geo=C.geology(cfg),mat=C.medium(cfg),n=cfg.n,w=n+1;
 const count=Array(10).fill(0);
 for(let i=0;i<mat.mask.length;i++){
  let id=geo.sample(i%w/n,Math.floor(i/w)%w/n,Math.floor(i/w**2)/n);
  assert.equal(mat.mask[i],id);count[id]++;
  assert(Math.abs(mat.c[i]-(.001/cfg.dx*cfg.rocks[id].speed)**2)<1e-11);
 }
 if(key==='basin')assert(count.every(v=>v>0));else assert.equal(count[9],0);
 const K=C.operator(mat),a=C.force(cfg),b=C.force({...cfg,sx:18,sy:31,source:'x'}),u=a.slice(),v=b.slice();
 K(a,u);K(b,v);assert(Math.abs(dot(a,v)-dot(b,u))<1e-10&&dot(a,u)>0);
 const vtk=C.exportGeometry(cfg,n);
 assert(vtk[1].every((q,i)=>q===mat.mask[i]));
 for(let i=0;i<mat.mask.length;i+=337)assert.equal(new DataView(vtk[3]).getFloat32(4*i,false),cfg.rocks[mat.mask[i]].speed);
 const rec=report[key]={count,methods:{}};
 console.log(key,count);
 for(const id of (key==='basin'?['pod16','pod20','pod24','sin20','full','exact']:['pod20','full'])){
  const r=L.simulate(cfg,id);
  assert(r.frames.every(f=>f.t<=r.start?f.rel===null:Number.isFinite(f.rel)));
  assert(r.overall<1&&Math.abs(r.overall**2-r.floor**2-r.dynamic**2)<1e-10);
  if(id==='full')assert(r.overall<.0001);
  if(id==='exact')assert(r.overall<1e-8);
  rec.methods[id]={overall:r.overall,floor:r.floor,dynamics:r.dynamic,components:r.errors};console.log(id,r.overall);
 }
}
for(const n of [32,40,48]){
 const cf={...preset('basin'),n,dx:640/n,sy:Math.round(n*.625),sx:n/4,sz:3*n/8};
 const r=L.simulate(cf,'pod20');console.log('Grid',n+1,r.overall);assert(r.overall<1);
}
const v=preset('basin');v.rocks[5].vs=3000;assert.throws(()=>C.medium(v));
fs.writeFileSync('basin-results.json',JSON.stringify(report,null,2));
