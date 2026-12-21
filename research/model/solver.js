// Stage 5. 3D arrays are indexed x + w*(y + w*z), including six zero faces.
const vec=length=>new Float64Array(length);
function material(kind,h,x,y,z){
  if(kind==='uniform')return false;
  if(kind==='flat')return z>=h;
  if(kind==='dip')return z>=h+.30*(x-.5)-.18*(y-.5);
  if(kind==='dome')return z>=h-.14*Math.exp(-((x-.55)**2+(y-.47)**2)/.055);
  if(kind==='lens')return ((x-.55)/.245)**2+((y-.45)/.18)**2+((z-h)/.125)**2<=1;
  throw Error('Unknown geometry');
}
// Density-normalized VTI moduli. Positive square-root branch for C13+C44.
function tensor(vp,vs,eps,delta,gamma,dx){
  const c=(vp*.001/dx)**2,l=(vs*.001/dx)**2,a=c*(1+2*eps),h=l*(1+2*gamma);
  const f=Math.sqrt((c-l)*(c-l+2*delta*c))-l,k=a-2*h;
  if(!(vp>vs&&vs>0&&h>0&&a>h&&(a-h)*c>f*f))
    throw Error('Unstable VTI stiffness. Reduce δ, γ or S speed, or increase ε.');
  // Kelvin form, with shear eigenvalues 2*C44, 2*C66.
  const norm=Math.max(2*h,2*l,(a+k+c+Math.hypot(a+k-c,Math.sqrt(8)*f))/2);
  return {a,c,l,h,f,k,norm};
}
function materials(cfg){
  const A=tensor(cfg.speed,cfg.vs,cfg.eps,cfg.delta,cfg.gamma,cfg.dx);
  const B=cfg.kind==='uniform'?A:tensor(cfg.other,cfg.vsB,cfg.epsB,cfg.deltaB,cfg.gammaB,cfg.dx);
  const bound=12*Math.max(A.norm,B.norm);
  if(!(bound<4))throw Error('Time step too large for the selected speeds. Lower the speeds or use a smaller grid.');
  return {A,B,bound};
}
function medium(cfg){
  const {n,kind,depth}=cfg,w=n+1,d=w*w,m=d*w,{A,B,bound}=materials(cfg);
  const mask=new Uint8Array(m),a=vec(m),c=vec(m),f=vec(m),k=vec(m),xy=vec(m),xz=vec(m),yz=vec(m);
  const edge=(count,u,v)=>4/((4-count)/u+count/v);
  for(let z=0;z<w;z++)for(let y=0;y<w;y++)for(let x=0;x<w;x++){
    const i=x+w*(y+w*z);
    mask[i]=+material(kind,depth,Math.min(n-1,Math.max(1,x))/n,Math.min(n-1,Math.max(1,y))/n,Math.min(n-1,Math.max(1,z))/n);
    const t=mask[i]?B:A;a[i]=t.a;c[i]=t.c;f[i]=t.f;k[i]=t.k;
  }
  for(let z=0;z<w;z++)for(let y=0;y<w;y++)for(let x=0;x<w;x++){
    const i=x+w*y+d*z,X=x<n?1:0,Y=y<n?w:0,Z=z<n?d:0;
    const count=(j,l)=>mask[i]+mask[i+j]+mask[i+l]+mask[i+j+l];
    xy[i]=edge(count(X,Y),A.h,B.h);
    xz[i]=edge(count(X,Z),A.l,B.l);
    yz[i]=edge(count(Y,Z),A.l,B.l);
  }
  return {n,mask,a,c,f,k,xy,xz,yz,bound};
}
// Three displacements at positive half steps, normal stresses at nodes,
// shear stresses at edges. K = strain^T C strain is positive symmetric.
// Fixed outer displacement samples make all cross-row ghost reads zero.
function operator(mat){
  const {n,a,c,f,k,xy,xz,yz}=mat,w=n+1,d=w*w,m=d*w,m2=2*m;
  const P=vec(m),Q=vec(m),R=vec(m),L=vec(m),M=vec(m),N=vec(m);
  return (u,out)=>{
    for(let i=0;i<m;i++){
      const j=i+m,t=i+m2;
      const X=u[i]-(i?u[i-1]:0),Y=u[j]-(i>=w?u[j-w]:0),Z=u[t]-(i>=d?u[t-d]:0);
      P[i]=a[i]*X+k[i]*Y+f[i]*Z;
      Q[i]=a[i]*Y+k[i]*X+f[i]*Z;
      R[i]=c[i]*Z+f[i]*(X+Y);
      L[i]=xy[i]*(u[i+w]-u[i]+u[j+1]-u[j]);
      M[i]=xz[i]*(u[i+d]-u[i]+(i+1<m?u[t+1]:0)-u[t]);
      N[i]=yz[i]*(u[j+d]-u[j]+(i+w<m?u[t+w]:0)-u[t]);
    }
    for(let z=1;z<n;z++)for(let y=1;y<n;y++){
      const j=z*d+y*w;
      for(let i=j+1;i<j+n;i++){
        out[i]=P[i]-P[i+1]+L[i-w]-L[i]+M[i-d]-M[i];
        out[i+m]=Q[i]-Q[i+w]+L[i-1]-L[i]+N[i-d]-N[i];
        out[i+m2]=R[i]-R[i+d]+M[i-1]-M[i]+N[i-w]-N[i];
      }
    }
  };
}
function force(cfg){
  const {sx,sy,sz,sigma,dx,n,source}=cfg,w=n+1,d=w*w,m=d*w;
  const r=vec(3*m),factor=-.5*(dx/sigma)**2;
  const g=(x,y,z)=>Math.exp(factor*(x*x+y*y+z*z));
  for(let z=1;z<n;z++)for(let y=1;y<n;y++)for(let x=1;x<n;x++){
    const i=x+y*w+z*d,X=x-sx,Y=y-sy,Z=z-sz;
    if(source==='explosion'){
      const s=g(X,Y,Z);
      r[i]=s-g(X+1,Y,Z);r[i+m]=s-g(X,Y+1,Z);r[i+2*m]=s-g(X,Y,Z+1);
    }else if(source==='x')r[i]=g(X+.5,Y,Z);
    else if(source==='y')r[i+m]=g(X,Y+.5,Z);
    else r[i+2*m]=g(X,Y,Z+.5);
  }
  const norm=Math.sqrt(r.reduce((s,x)=>s+x*x,0));
  for(let i=0;i<r.length;i++)r[i]/=norm;
  return r;
}
function context(cfg,mat,emit){
  const K=operator(mat),src=force(cfg),len=src.length,H=8*Math.ceil(1500/cfg.freq/8);
  let a=vec(len),b=vec(len),c=vec(len);
  for(let t=-H;t<H;t++){
    if(emit&&t>=0&&t%8===0)emit(t,b);
    K(b,c);
    const arg=(Math.PI*cfg.freq*t*.001)**2,pulse=(1-2*arg)*Math.exp(-arg);
    for(let i=0;i<len;i++)c[i]=2*b[i]-a[i]-c[i]+src[i]*pulse;
    const v=a;a=b;b=c;c=v;
  }
  if(emit)emit(H,b);
  return {prev:a,now:b,H};
}
function reference(mat,ctx){
  const K=operator(mat);
  let a=ctx.prev.slice(),b=ctx.now.slice(),c=vec(b.length);
  return ()=>{
    for(let t=0;t<8;t++){
      K(b,c);
      for(let i=0;i<c.length;i++)c[i]=2*b[i]-a[i]-c[i];
      const v=a;a=b;b=c;c=v;
    }
    return b;
  };
}
function coefficients(weights,bound,degree=18) {
  const count=64, out=[0,1,2].map(()=>new Float64Array(degree+1));
  for(let j=0;j<count;j++){
    const t=Math.PI*(j+.5)/count, q=Math.sqrt(bound)*Math.sin(t/2), a=q*q;
    let cs,A,B;
    if(weights===null){ // exact discrete rotation for numerical controls only
      cs=Math.cos(16*Math.asin(q/2));
      B=Math.sin(16*Math.asin(q/2))/(q*Math.sqrt(1-a/4));
      A=cs-.5*a*B;
    }else{
      const [h,b,d,w0,w1,w2]=weights;
      const phi=8*q*(w0+w1*a+w2*a*a);
      cs=Math.cos(phi);
      B=Math.sin(phi)*(1+b*a+d*a*a)/q;
      A=cs-h*a*B;
    }
    for(let l=0;l<=degree;l++){
      const factor=(l?2:1)*Math.cos(l*t)/count;
      out[0][l]+=factor*A;out[1][l]+=factor*B;out[2][l]+=factor*2*cs;
    }
  }
  return out;
}
// Matrix-free action of the fitted modal law on the entire elastic state.
function predictor(mat,ctx,weights){
  const {bound}=mat,{prev,now}=ctx,len=now.length,K=operator(mat);
  const [A,B,C]=coefficients(weights,bound,20),r=2/bound;
  let a=vec(len),b=vec(len),c=vec(len);
  function apply(coeff,input,out){
    let deg=coeff.length-1;
    while(deg>0&&Math.abs(coeff[deg])<5e-14)deg--;
    a.fill(0);b.fill(0);
    for(let j=deg;j>=0;j--){
      K(b,c);
      const s=j?2:1,q=coeff[j];
      for(let i=0;i<len;i++)c[i]=s*(b[i]-r*c[i])-a[i]+q*input[i];
      const t=a;a=b;b=c;c=t;
    }
    out.set(b);
  }
  let p0=now.slice(),p1=vec(len),p2=vec(len),first=true;
  apply(A,p0,p1);
  for(let i=0;i<len;i++)p2[i]=now[i]-prev[i];
  apply(B,p2,p2);
  for(let i=0;i<len;i++)p1[i]+=p2[i];
  return ()=>{
    if(first){first=false;return p1}
    apply(C,p1,p2);
    for(let i=0;i<len;i++)p2[i]-=p0[i];
    const t=p0;p0=p1;p1=p2;p2=t;return p1;
  };
}
function simulate(cfg,weights,end=320){
  const mat=medium(cfg),frames=[],m=mat.mask.length;
  const ctx=context(cfg,mat,(t,p)=>{
    const ref=new Float32Array(p);frames.push({t,ref,hat:ref,rel:null});
  });
  const start=ctx.H;
  let a=performance.now(),fd=reference(mat,ctx),b=performance.now(),pred=predictor(mat,ctx,weights);
  let fdMs=b-a,predMs=performance.now()-b;
  const ss=[0,0,0],ee=[0,0,0];
  for(let t=start+8;t<=end;t+=8){
    a=performance.now();const ref=fd();b=performance.now();const hat=pred();
    fdMs+=b-a;predMs+=performance.now()-b;
    let sn=0,en=0;
    for(let k=0;k<3;k++){
      let s=0,e=0;
      for(let i=m*k;i<m*(k+1);i++){s+=ref[i]*ref[i];e+=(hat[i]-ref[i])**2}
      ss[k]+=s;ee[k]+=e;sn+=s;en+=e;
    }
    frames.push({t,ref:new Float32Array(ref),hat:new Float32Array(hat),rel:Math.sqrt(en/sn)});
  }
  const archive=mat.mask.byteLength+frames.reduce((v,f)=>v+f.ref.byteLength+(f.rel===null?0:f.hat.byteLength),0);
  const sum=a=>a[0]+a[1]+a[2];
  return {frames,mask:mat.mask,start,overall:Math.sqrt(sum(ee)/sum(ss)),errors:ss.map((s,k)=>s?Math.sqrt(ee[k]/s):null),fdMs,predMs,archive};
}
// Collect displacement at material nodes, divergence, or staggered curl.
// Curl Y is interpolated from the four surrounding XZ edges.
function sample(u,i,n,dx,key){
  const w=n+1,d=w*w,m=w*d,j=i+m,k=j+m;
  if(key==='ux')return .5*(u[i]+u[i-1]);
  if(key==='uy')return .5*(u[j]+u[j-w]);
  if(key==='uz')return .5*(u[k]+u[k-d]);
  if(key==='div')return (u[i]-u[i-1]+u[j]-u[j-w]+u[k]-u[k-d])/dx;
  if(key==='curl')return (u[i+d]+u[i+d-1]-u[i-d]-u[i-d-1]-u[k+1]-u[k+1-d]+u[k-1]+u[k-1-d])/(4*dx);
  return Math.hypot(u[i]+u[i-1],u[j]+u[j-w],u[k]+u[k-d])*.5;
}
function field(u,cfg,key){
  const n=cfg.n,w=n+1,d=w*w,p=new Float32Array(w*d);
  for(let z=1;z<n;z++)for(let y=1;y<n;y++){
    const j=z*d+y*w;
    for(let i=j+1;i<j+n;i++)p[i]=sample(u,i,n,cfg.dx,key);
  }
  return p;
}
function phase(cfg,theta){
  const {a,c,f,l,h}=tensor(cfg.speed,cfg.vs,cfg.eps,cfg.delta,cfg.gamma,.001);
  const s=Math.sin(theta),z=Math.cos(theta),p=a*s*s+l*z*z,r=l*s*s+c*z*z;
  const gap=Math.hypot(p-r,2*(f+l)*s*z);
  return [Math.sqrt((p+r+gap)/2),Math.sqrt((p+r-gap)/2),Math.sqrt(h*s*s+l*z*z)];
}
if(typeof module!=='undefined')module.exports={simulate,materials,medium,operator,force,context,reference,predictor,sample,field,phase};
