// Numerical checks independent of the UI and the precomputed score table.
const assert=require('node:assert/strict'),C=require('./solver'),L=require('./latent');
const closure=require('./closure'),head=require('./heads.json')['4'],designs=require('./shots'),bank=require('./basis.json');
const rows=require('./guided-results.json');
const maxAbs=x=>x.reduce((m,v)=>Math.max(m,Math.abs(v)),0);
const tight=(a,b,tol=2e-10)=>{assert.equal(a.length,b.length);assert(maxAbs(a.map((v,k)=>v-b[k]))<=tol*Math.max(1,maxAbs(b)))};
const cfg=designs('validation')[0],mat=C.medium(cfg),ctx=C.context(cfg,mat);
const code=L.codec(bank[cfg.n].pod24),op=closure(C,mat,code,24),N=ctx.now.length,base=C.vec(N);
const z=code.encode(ctx.now),v=code.encode(ctx.now.map((x,i)=>x-ctx.prev[i]));
const a=op.lift(z,head.u,C.vec(N)),b=op.lift(v,head.v,C.vec(N));
tight(code.encode(a),z);tight(code.encode(b),v);
const [y,d]=op.push(a,b);
const u0=code.decode(z).slice(),v0=code.decode(v).slice();
const [y0,d0]=op.push(u0,v0),[dy,dv]=op.push(a.map((u,k)=>u-u0[k]),b.map((w,k)=>w-v0[k]));
tight(y,y0.map((u,k)=>u+dy[k]));tight(d,d0.map((u,k)=>u+dv[k]));
// Confirm the saved Gram matrices produce the measured validation loss on one example.
const obs=require('./statistics.json').validation[0],p=[1,...head.u.map(t=>-t),...head.v.map(t=>-t)];
function quadratic(G){return p.reduce((s,h,i)=>s+h*p.reduce((a,g,j)=>a+g*G[i][j],0),0)}
let now=ctx.now.slice(),prev=ctx.prev.slice(),w=C.vec(N),K=C.operator(mat);
for(let i=0;i<8;i++){
 K(now,w);for(let j=0;j<N;j++)w[j]=2*now[j]-prev[j]-w[j];
 const t=prev;prev=now;now=w;w=t;
}
const truth=code.encode(now),velocity=code.encode(now.map((u,k)=>u-prev[k]));
const error=(p,t)=>p.reduce((s,x,k)=>s+(x-t[k])**2,0)/t.reduce((s,x)=>s+x*x,0);
assert(Math.abs(quadratic(obs.Z)-error(y,truth))<1e-12);
assert(Math.abs(quadratic(obs.V)-error(d,velocity))<1e-12);
// No observations after the initial pair. Output lift must not change the next embedding.
const model=L.prepare(cfg,mat,ctx,'guided'),plain=L.prepare(cfg,mat,ctx,'learned');
ctx.now.fill(NaN);ctx.prev.fill(NaN);
for(let t=0;t<4;t++){
 const u=model.advance(),p=plain.advance();tight(u,p);
 if(!t)tight(u,y);
 tight(code.encode(model.decode(u)),u);
}
assert.equal(rows.length,12);
for(const {methods:m} of rows){
 assert(Math.abs(m.learned.dynamic-m.guided.dynamic)<1e-10);
 for(const r of Object.values(m))assert(Math.abs(r.overall**2-r.floor**2-r.dynamic**2)<1e-10);
}
console.log('Passed projection, additive residual, training loss, autonomous rollout and score checks.');
