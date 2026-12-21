
// 3-D VTI half-space approximation, positive Z down.
const vec=length=>new Float64Array(length);
function material(kind,h,x,y,z){
  if(kind==='channel')return Math.abs(y-.5-.17*Math.sin(7*x))<.16&&Math.abs(z-.62-.08*Math.cos(5*x))<.09;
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
  if(cfg.kind==='basin')return basinMaterials(cfg);
  const A=tensor(cfg.speed,cfg.vs,cfg.eps,cfg.delta,cfg.gamma,cfg.dx);
  const B=cfg.kind==='uniform'?A:tensor(cfg.other,cfg.vsB,cfg.epsB,cfg.deltaB,cfg.gammaB,cfg.dx);
  const bound=12*Math.max(A.norm,B.norm);
  if(!(bound<4))throw Error('Time step too large for the selected speeds. Lower the speeds or use a smaller grid.');
  return {A,B,bound};
}
function physical(cfg){
  if(cfg.kind==='basin')return basinMedium(cfg);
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
// Keep the physical cube intact. Extend edge lithology on 5 faces.
// At the top impose sigma_zz=0 and antisymmetric vertical shears.
const PAD=16;
function medium(cfg){return extend(cfg,physical(cfg),PAD)}
function extend(cfg,base,pad,active=PAD){
  const n=cfg.n,s=n+1,w=s+2*pad,h=s+pad,d=w*w,m=d*h;
  const {A,B,props}=materials(cfg),tbl=props||[A,B];
  const a=vec(m),c=vec(m),k=vec(m),f=vec(m),xy=vec(m),xz=vec(m),yz=vec(m),damp=vec(m),ids=new Uint8Array(m);
  const clamp=q=>Math.max(0,Math.min(n,q));
  const ramp=q=>Math.max(0,1-q/active)**3;
  for(let z=0,i=0;z<h;z++)for(let y=0;y<w;y++)for(let x=0;x<w;x++,i++){
    const id=ids[i]=base.mask[clamp(x-pad)+s*(clamp(y-pad)+s*clamp(z))];
    const t=tbl[id];a[i]=t.a;c[i]=t.c;k[i]=t.k;f[i]=t.f;
    damp[i]=Math.exp(-.16*(ramp(Math.min(x,w-1-x))+ramp(Math.min(y,w-1-y))+ramp(h-1-z)));
  }
  const ih=tbl.map(t=>1/t.h),il=tbl.map(t=>1/t.l);
  const edge=(i,j,l,v)=>4/(v[ids[i]]+v[ids[i+j]]+v[ids[i+l]]+v[ids[i+j+l]]);
  for(let z=0,i=0;z<h;z++)for(let y=0;y<w;y++)for(let x=0;x<w;x++,i++){
    const X=x<w-1?1:0,Y=y<w-1?w:0,Z=z<h-1?d:0;
    xy[i]=edge(i,X,Y,ih);xz[i]=edge(i,X,Z,il);yz[i]=edge(i,Y,Z,il);
    if(!z){const t=f[i]*f[i]/c[i];a[i]-=t;k[i]-=t;f[i]=0;c[i]=0}
  }
  return {n,w,h,m,pad,mask:base.mask,a,c,k,f,xy,xz,yz,damp,bound:base.bound};
}
function crop(mat,v,out=vec(3*(mat.n+1)**3)){
  const {w,m,pad,n}=mat,s=n+1;
  for(let l=0,j=0;l<3;l++)for(let z=0;z<s;z++)for(let y=0;y<s;y++){
    const i=pad+w*(y+pad+w*z)+m*l;
    for(let x=0;x<s;x++)out[j++]=v[i+x];
  }
  return out;
}
function operator(mat){
  const {w,h,m,a,c,f,k,xy,xz,yz}=mat,d=w*w,m2=2*m;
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
    // Zero normal stress at the surface. The horizontal control volumes
    // have half the thickness. Odd shear images double the vertical flux.
    for(let y=1;y<w-1;y++)for(let i=y*w+1;i<(y+1)*w-1;i++){
      out[i]=P[i]-P[i+1]+L[i-w]-L[i]-2*M[i];
      out[i+m]=Q[i]-Q[i+w]+L[i-1]-L[i]-2*N[i];
      out[i+m2]=-R[i+d]+M[i-1]-M[i]+N[i-w]-N[i];
    }
    for(let z=1;z<h-1;z++)for(let y=1;y<w-1;y++){
      const j=z*d+y*w;
      for(let i=j+1;i<j+w-1;i++){
        out[i]=P[i]-P[i+1]+L[i-w]-L[i]+M[i-d]-M[i];
        out[i+m]=Q[i]-Q[i+w]+L[i-1]-L[i]+N[i-d]-N[i];
        out[i+m2]=R[i]-R[i+d]+M[i-1]-M[i]+N[i-w]-N[i];
      }
    }
  };
}
function physicalForce(cfg){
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
// Two-level Cerjan-style damping. The previous displacement is stored
// at its actual time level, so its taper is applied again on read.
function stepper(mat){
  const {damp:g,m}=mat,K=operator(mat);
  return (a,b,c,src,pulse)=>{
    K(b,c);
    for(let l=0;l<3;l++)for(let i=0,j=l*m;i<m;i++,j++)
      c[j]=g[i]*(2*b[j]-g[i]*a[j]-c[j]);
    if(src)for(let j=0;j<c.length;j++)c[j]+=src[j]*pulse;
  };
}
function force(cfg,mat){
  const {w,pad,m}=mat,n=cfg.n,s=n+1,d=w*w,src=physicalForce(cfg),v=vec(3*m);
  for(let l=0,j=0;l<3;l++)for(let z=0;z<s;z++)for(let y=0;y<s;y++){
    let i=pad+w*(pad+y)+z*d+l*m;
    for(let x=0;x<s;x++)v[i++]=src[j++];
  }
  return v;
}
function context(cfg,mat,emit){
  const step=stepper(mat),src=force(cfg,mat),len=src.length,H=8*Math.ceil(1500/cfg.freq/8);
  let a=vec(len),b=vec(len),c=vec(len);
  for(let t=-H;t<H;t++){
    if(emit&&t>=0&&t%8===0)emit(t,b);
    const arg=(Math.PI*cfg.freq*t*.001)**2;
    step(a,b,c,src,(1-2*arg)*Math.exp(-arg));
    const v=a;a=b;b=c;c=v;
  }
  if(emit)emit(H,b);
  return {prev:a,now:b,H};
}
function reference(mat,ctx){
  const step=stepper(mat);
  let a=ctx.prev.slice(),b=ctx.now.slice(),c=vec(b.length);
  return ()=>{
    for(let t=0;t<8;t++){
      step(a,b,c);
      const v=a;a=b;b=c;c=v;
    }
    return b;
  };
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
// Synthetic depositional coordinates. World coordinates are fractions of the 640 m cube.
// Material IDs and velocity values are shared by the physical grid, viewer and VTK file.
const rockTable=[
  ['Overburden',      '#b9c5b2',1850, 900,.06,.02,.05],
  ['Marine shale',    '#5d89a3',2300,1150,.21,.08,.18],
  ['Channel sand',    '#30d4bd',2050,1050,.04,.01,.04],
  ['Siltstone',       '#dbb373',2550,1350,.10,.03,.09],
  ['Seal shale',      '#49627f',2750,1400,.22,.09,.19],
  ['Reservoir sand',  '#fa763d',2350,1250,.06,.02,.04],
  ['Limestone',       '#e7d29a',3450,1850,.05,.02,.04],
  ['Deep shale',      '#826980',3100,1650,.17,.06,.15],
  ['Basement',        '#514c67',3850,2150,.03,.01,.03],
  ['Salt',            '#e1f3fc',4400,2500,0,0,0]
];
function freshRocks(){
  return rockTable.map(([name,color,speed,vs,eps,delta,gamma])=>({name,color,speed,vs,eps,delta,gamma}));
}
function basinSetup(id='basin'){
  const b={throwM:78,relief:70,width:158,channelWidth:96,rocks:freshRocks()};
  if(id==='rift')Object.assign(b,{throwM:126,relief:36,width:0,channelWidth:146});
  if(id==='arch')Object.assign(b,{throwM:0,relief:124,width:0,channelWidth:74});
  return b;
}
function geology(c){
  const diapir=c.width/640,fold=c.relief/640,throwZ=c.throwM/640,river=c.channelWidth/1280;
  const sq=v=>v*v,clamp=x=>x<=0?0:x>=1?1:x;
  const smooth=x=>{const t=clamp(x);return t*t*(3-2*t)};
  // Cache the changing shape of the salt cross-section at fine vertical spacing.
  const layers=4096,cx=vec(layers+1),cy=vec(layers+1),rx=vec(layers+1),ry=vec(layers+1);
  const crest=.245;
  for(let i=0;i<=layers;i++){
    const z=i/layers;
    cx[i]=.554+.051*Math.sin(7.3*z-.85)+.018*z+.037*Math.sin(12*z-2.5);
    cy[i]=.456+.043*Math.cos(8*z+.35)+.031*Math.sin(z*15);
    const r=diapir*(.458+.28*Math.exp(-sq((z-.385)/.115))+.66*smooth((z-.715)/.40))*Math.sqrt(clamp(1-sq(Math.max(0,.375-z)/.13)));
    rx[i]=r*(1+.092*Math.sin(z*18));ry[i]=r*(.83+.085*Math.sin(z*15+1));
  }
  function salt(x,y,z){
    if(!diapir||z<=crest)return -1;
    const i=Math.max(0,Math.min(layers,Math.round(z*layers))),a=x-cx[i],b=y-cy[i];
    const u=.915*a+.404*b+.61*b*b,v=.915*b-.404*a+1.41*a*a-.36*a*b;
    const r=rx[i]*(1+.50*a-.58*b),s=ry[i]*(1-.70*b+.47*a);
    if(r<=0||s<=0)return -1;
    const F=r*s-(u*u*s/(r+1e-12)+v*v*r/(s+1e-12));
    const lobe=.44*diapir*diapir-.99*sq(x-.55-.57*diapir-.32*(z-.46))-1.44*sq(y-.478+.29*diapir)-1.72*sq(z-.47+.29*(x-.70));
    const root=diapir*diapir*.53-.66*sq(x-.49)-1.3*sq(y-.36)-1.2*sq(z-.86-.58*(x-.52));
    const join=Math.max(lobe,root),blend=Math.max(0,.066*diapir-Math.abs(join-F));
    return Math.max(join,F)+blend*blend/(.264*diapir);
  }
  function sample(x,y,z,detail){
    // Two dipping, curved slip surfaces. Displacement tapers out above the seal.
    const a=x-(.20+.325*z+.078*Math.sin(5*y-.9)-.050*z*z);
    const b=y-(.72-.24*z+.125*(x-.5)+.047*Math.sin(6*x+.6));
    const growth=smooth((z-.185)/.30);
    const offset=growth*throwZ*((a>0?.72:-.28)*(.7+.3*Math.cos(4*(y-.45)))-.54*(b>0?.64:-.36)*(.68+.32*Math.sin(4*x)));
    const warp=.011*Math.sin(x*6+y*3)+.013*Math.cos(7*y-2*x)+.019*(x-.5);
    const foldUp=fold*(.92*Math.exp(-sq((x-.39-.14*Math.sin(4*y-1))/.255))-.24*Math.cos(7*x+2*y));
    const drag=(.085*throwZ)*Math.tanh(31*a)*Math.exp(-Math.abs(9*a));
    const dome=.86*diapir*Math.exp(-sq((x-.57)/.295)-sq((y-.44)/.255));
    const t=z-warp+smooth((z-.1)/.34)*(foldUp+dome+.017*Math.sin(14*x-8*y)+drag)-offset;
    const bed=.191+.016*Math.sin(7*x+2*y)+.022*(x-.5);
    const mid=.669+.133*Math.sin(8*x-.82)+.045*Math.cos(16*x-.34);
    const half=river*(1+.24*Math.cos(8*x+1.5));
    const cut=half>0&&Math.abs(y-mid)<half&&z>bed-.052&&z<bed+.051-.093*sq((y-mid)/half);
    const shoal=.76*Math.exp(-sq((x-.38)/.51)-sq((y-.32-.15*Math.sin(6*x))/.36))+
      .77*Math.exp(-sq((y-.77)/.27)-sq((x-.72)/.35));
    const sandTop=.479+.027*Math.sin(y*7+x*2);
    const thick=Math.max(0,.172*shoal-.020);
    let id=t<.105?0:t<.278?1:t<.361?3:t<sandTop?4:t<sandTop+thick?5:
      t<.61?1:t<.69?6:t<.781?7:t<.826?3:t<.914?7:8;
    if(cut)id=2;
    if(salt(x,y,z)>0)id=9;
    if(detail){
      detail.t=t;detail.fault=id===9||!throwZ||z<.235?1:Math.min(Math.abs(a),Math.abs(b));
      detail.id=id;
    }
    return id;
  }
  return {sample,salt};
}
function basinMaterials(c){
  const props=c.rocks.map(r=>tensor(r.speed,r.vs,r.eps,r.delta,r.gamma,c.dx));
  const bound=12*Math.max(...props.map(p=>p.norm));
  if(!(bound<4))throw Error('This rock combination exceeds the 1 ms stability limit. Reduce speeds or select a coarser grid.');
  return {props,A:props[1],B:props[9],bound};
}
function basinMedium(cfg){
  const {n}=cfg,w=n+1,d=w*w,m=w*d,{props,bound}=basinMaterials(cfg);
  const mask=new Uint8Array(m),a=vec(m),c=vec(m),f=vec(m),k=vec(m),xy=vec(m),xz=vec(m),yz=vec(m);
  const model=geology(cfg);
  for(let z=0;z<=n;z++)for(let y=0;y<=n;y++)for(let x=0;x<=n;x++){
    const i=x+w*y+d*z,id=mask[i]=model.sample(x/n,y/n,z/n);
    const t=props[id];a[i]=t.a;c[i]=t.c;f[i]=t.f;k[i]=t.k;
  }
  const invH=props.map(q=>1/q.h),invL=props.map(q=>1/q.l);
  function edge(i,j,l,q){return 4/(q[mask[i]]+q[mask[i+j]]+q[mask[i+l]]+q[mask[i+j+l]])}
  for(let z=0;z<=n;z++)for(let y=0;y<=n;y++)for(let x=0;x<=n;x++){
    const i=x+w*y+d*z,X=x<n?1:0,Y=y<n?w:0,Z=z<n?d:0;
    xy[i]=edge(i,X,Y,invH);xz[i]=edge(i,X,Z,invL);yz[i]=edge(i,Y,Z,invL);
  }
  return {n,mask,a,c,f,k,xy,xz,yz,bound};
}
function exportGeometry(c,n){
  const size=(n+1)**3,geo=geology(c),h=640/n;
  const ids=new Uint8Array(size);
  for(let i=0,z=0;z<=n;z++)for(let y=0;y<=n;y++)for(let x=0;x<=n;x++,i++)ids[i]=geo.sample(x/n,y/n,z/n);
  const parts=['# vtk DataFile Version 3.0\nSynthetic elastic VTI basin, metres, Z positive down\nBINARY\nDATASET STRUCTURED_POINTS\nDIMENSIONS '+[n+1,n+1,n+1].join(' ')+'\nORIGIN 0 0 0\nSPACING '+[h,h,h].join(' ')+'\nPOINT_DATA '+size+'\nSCALARS rock_id unsigned_char 1\nLOOKUP_TABLE default\n',ids];
  for(const [fld,label] of [['speed','Vp0_m_s'],['vs','Vs0_m_s'],['eps','epsilon'],['delta','delta'],['gamma','gamma']]){
    const bytes=new ArrayBuffer(size*4),d=new DataView(bytes);
    for(let i=0;i<size;i++)d.setFloat32(i*4,c.rocks[ids[i]][fld],false);
    parts.push('\nSCALARS '+label+' float 1\nLOOKUP_TABLE default\n',bytes);
  }
  parts.push('\n');return parts;
}

const core={geology,basinSetup,exportGeometry,vec,PAD,materials,medium,physical,extend,operator,force,crop,stepper,context,reference,sample,field,phase};
if(typeof module!=='undefined')module.exports=core;
