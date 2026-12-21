// Guard against reintroducing closed faces or damping the physical domain.
const C=require('./solver'),L=require('./latent'),preset=require('./presets'),assert=require('node:assert/strict');
for(const n of [32,40,48]){
 for(const name of ['basin','rift','arch','default','channel','ps','null','sh','sh0']){
  const cfg={...preset(name),n,dx:640/n},a=C.medium(cfg),p=C.PAD,w=a.w,h=a.h,d=w*w;
  assert.equal(w,n+1+2*p);assert.equal(h,n+1+p);
  for(let z=0;z<h;z++)for(let y=0;y<w;y++)for(let x=0;x<w;x++){
    const i=x+w*y+d*z;
    const core=x>=p&&x<=p+n&&y>=p&&y<=p+n&&z<=n;
    if(core)assert.equal(a.damp[i],1);else assert(a.damp[i]>0 && a.damp[i]<1);
    if(!z){assert.equal(a.c[i],0);assert.equal(a.f[i],0)}
  }
 }
 console.log(n+1,'nodes per physical axis: masks and free surface passed for 9 presets');
}
const cfg=preset('basin'),mat=C.medium(cfg),{m,w}=mat,d=w*w;
const u=C.vec(3*m),v=C.vec(3*m),out=C.vec(3*m),step=C.stepper(mat);
u.fill(1,2*m);C.operator(mat)(u,out);
assert.equal(out[2*m+w*40+40],0);
const code=L.codec(require('./basis.json')[48].pod24);u.fill(0);
u[w*40+10+w*w*12]=1;const z=code.encode(u);assert.equal(code.retained(z),0);
assert(z.some(x=>x!==0));const a=code.decode(z);
assert(C.crop(mat,a).every(x=>x===0));
const i=w*40+10+w*w*12;v.fill(0);out.fill(0);step(u,v,out);
assert(Math.abs(out[i]+mat.damp[i]**2)<1e-15);
assert.throws(()=>L.prepare(cfg,mat,{now:u,prev:v},'poly6'),/Unknown/);
console.log('Free motion, preserved exterior, taper and method gate passed.');
