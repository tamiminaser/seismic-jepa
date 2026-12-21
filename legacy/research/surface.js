// Normal incidence. Refill the horizontal plane from its central column
// after each 3-D update to suppress lateral contamination. Compare against
// an independent 1-D discrete plane pulse plus its even displacement image.
const C=require('./model/solver'),preset=require('./model/presets'),assert=require('node:assert/strict'),fs=require('node:fs'),path=require('node:path');
const cfg={...preset('null'),n:32,speed:2400,vs:1250,dx:640/48},mat=C.medium(cfg);
const {w,h,m,pad,n}=mat,d=w*w,mid=(w-1)/2*(1+w),step=C.stepper(mat);
const results=[];
for(const l of [2,0,1]){
 const dz=l===2?.5:0,speed=l===2?cfg.speed:cfg.vs,q=(speed*.001/cfg.dx)**2;
 let a=C.vec(3*m),b=C.vec(3*m),c=C.vec(3*m),traces=[];
 const centre=7,rec=3,T=190;
 function signal(x){const t=x*x/(2*1.24**2);return (1-2*t)*Math.exp(-t)}
 const N=2*T+131,o=T+60;
 function propagate(image){
   let x=C.vec(N),y=C.vec(N),z=C.vec(N);
   for(let k=0;k<=n;k++){
     const j=image?o-k-2*dz:o+k;
     if(image&&j===o)continue;
     x[j]=y[j]=signal(k-centre);
   }
   const data=[];
   for(let t=0;t<T;t++){
     data.push(y[o+rec]);
     for(let j=1;j<N-1;j++)z[j]=2*y[j]-x[j]+q*(y[j+1]-2*y[j]+y[j-1]);
     const tmp=x;x=y;y=z;z=tmp;
   }
   return data;
 }
 const direct=propagate(false),mirror=propagate(true);
 for(let z=0;z<=n;z++)a[l*m+z*d+mid]=b[l*m+z*d+mid]=signal(z-centre);
 let delta=0,norm=0;
 for(let t=0;t<T;t++){
   const got=b[l*m+rec*d+mid];
   delta+=(got-direct[t]-mirror[t])**2;norm+=mirror[t]**2;
   traces.push([t,got,direct[t],mirror[t]]);
   for(let z=0;z<h;z++){const j=l*m+z*d;b.fill(b[j+mid],j,j+d)}
   step(a,b,c);
   const tmp=a;a=b;b=c;c=tmp;
   b.fill(0,0,l*m);b.fill(0,(l+1)*m);
 }
 const rel=Math.sqrt(delta/norm);console.log(l,rel);assert(rel<1e-12);
 results.push({component:l,speed,centre,rec,dz,rel,traces});
}
fs.writeFileSync(path.join(__dirname,'surface.json'),JSON.stringify(results));
