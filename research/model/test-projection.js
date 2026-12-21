const C=require('./solver'), L=require('./latent'), preset=require('./presets'),bank=require('./basis.json'),assert=require('node:assert/strict');
const dot=(x,y)=>x.reduce((s,v,i)=>s+v*y[i],0);
let seed=664;
const rnd=n=>Float64Array.from({length:n},()=>((seed=(Math.imul(1664525,seed)+1013904223)>>>0)/2**32)-.5);
for(const n of [32,40,48]){
 const cfg={...preset('basin'),n,dx:640/n},mat=C.medium(cfg),K=C.operator(mat);
 for(const r of [20,24,28,32,36].filter(r=>r<n)){
   const basis=bank[n]['pod'+r],code=L.codec(basis),G=L.projected(basis,mat,code);
   const x=rnd(3*r**3),y=rnd(x.length),u=code.decode(x).slice(),f=C.vec(u.length);
   assert(code.encode(u).every((v,i)=>Math.abs(v-x[i])<1e-10));
   const a=x.slice(),b=y.slice();G.apply(x,a);G.apply(y,b);K(u,f);
   assert(Math.abs(dot(x,b)-dot(y,a))<1e-10);
   assert(Math.abs(dot(x,a)-dot(u,f))<1e-9);
   assert(dot(x,a)>0 && dot(x,a)<=G.norm*dot(x,x));
 }
}
const rows=require('./refined-results.json');
assert(rows.length===9);
for(const row of rows){
  const m=row.methods;
  for(const r of [20,24]){
    assert(m['gal'+r].overall<m['pod'+r].overall);
    assert(Math.abs(m['gal'+r].floor-m['pod'+r].floor)<1e-12);
    for(const key of ['contact','gather'])assert(m['gal'+r][key]<m['pod'+r][key]);
  }
}
assert(Math.abs(rows[0].methods.step20.overall-rows[0].methods.pod20.overall)<1e-6);
console.log('Orthonormality, projected stiffness, nine shot comparisons and time-step control passed.');
