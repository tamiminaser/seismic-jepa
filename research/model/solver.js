// Stage 2. Grid arrays include the pressure-release edges. No dependencies.
function material(kind,depth,x,z,n=192) {
  if(kind==='flat')return z>=depth;
  if(kind==='dip')return z>=depth+(x-n/2)*.32;
  if(kind==='fold')return z>=depth-.105*n*Math.cos(2*Math.PI*(x-n/2)/(.84*n));
  if(kind==='lens')return ((x-.52*n)/(.25*n))**2+((z-depth)/(.108*n))**2<=1;
  throw Error('Unknown geometry');
}
function medium(cfg,n=192) {
  const w=n+1, r2=new Float64Array(w*w),mask=new Uint8Array(w*w);
  for(let z=0;z<=n;z++)for(let x=0;x<=n;x++){
    const i=z*w+x;
    mask[i]=+material(cfg.kind,cfg.depth,x,z,n);
    r2[i]=((mask[i]?cfg.other:cfg.speed)/5000)**2;
  }
  return {mask,r2};
}
// Evaluate the latent update without constructing a dense eigenbasis.
// H = -diag(r²) Laplacian, q=sqrt(eigenvalue(H)), X = I - 2H/bound.
// Chebyshev expansions are in X, on [-1,1].
function coefficients(weights,bound,degree=18) {
  const count=64, out=[0,1,2].map(()=>new Float64Array(degree+1));
  for(let j=0;j<count;j++){
    const t=Math.PI*(j+.5)/count, q=Math.sqrt(bound)*Math.sin(t/2), a=q*q;
    let cs,A,B;
    if(weights===null){ // exact discrete rotation for numerical controls only
      cs=Math.cos(8*Math.asin(q/2));
      B=Math.sin(8*Math.asin(q/2))/(q*Math.sqrt(1-a/4));
      A=cs-.5*a*B;
    }else{
      const [h,b,d,w0,w1,w2]=weights;
      const phi=4*q*(w0+w1*a+w2*a*a);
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
function forecast(r2,prev,now,weights,n=192,degree=18,correct=false) {
  const w=n+1,m=w*w,vec=()=>new Float64Array(m);
  let bound=0;
  for(let i=0;i<m;i++)bound=Math.max(bound,8*r2[i]);
  // For stride two, approximate the fine symbol 8(1-sqrt(1-v/4))
  // for each axis, v the nonnegative coarse 1D Laplacian eigenvalue.
  const series=[1,1/16,1/128,5/4096];
  if(correct)bound*=series.reduce((sum,x,j)=>sum+x*4**j,0);
  if(bound>=4 || !(bound>0))throw Error('CFL limit exceeded');
  const [A,B,C]=coefficients(weights,bound,degree);
  const f=r2.map(x=>2*x/bound);
  let a=vec(),b=vec(),c=vec();
  let u=vec(),vwork=vec(),sum=vec();
  function corrected(x){
    sum.fill(0);
    for(const d of [1,w]){
      u.set(x);
      for(const coef of series){
        for(let z=1;z<n;z++)for(let i=z*w+1;i<z*w+n;i++){
          vwork[i]=2*u[i]-u[i-d]-u[i+d];sum[i]+=coef*vwork[i];
        }
        const tmp=u;u=vwork;vwork=tmp;
      }
    }
  }
  // Clenshaw recurrence. The boundary stays zero for each action.
  function apply(coef,v,out){
    a.fill(0);b.fill(0);
    for(let j=degree;j>=0;j--){
      const k=coef[j],mult=j?2:1;
      if(correct)corrected(b);
      for(let z=1;z<n;z++)for(let i=z*w+1;i<z*w+n;i++){
        const x=correct?b[i]-f[i]*sum[i]:b[i]+f[i]*(b[i-w]+b[i+w]+b[i-1]+b[i+1]-4*b[i]);
        c[i]=mult*x-a[i]+k*v[i];
      }
      const tmp=a;a=b;b=c;c=tmp;
    }
    out.set(b);
  }
  // First step from two 1 ms snapshots. Subsequent steps use the rotation
  // identity z(t+4)+z(t-4) = 2 cos(4 theta) z(t), with no further observations.
  let p0=now.slice(),p1=vec(),p2=vec(),first=true;
  const diff=now.map((x,i)=>x-prev[i]);
  apply(A,p0,p1);apply(B,diff,p2);
  for(let i=0;i<m;i++)p1[i]+=p2[i];
  return ()=>{
    if(first){first=false;return p1;}
    apply(C,p1,p2);
    for(let i=0;i<m;i++)p2[i]-=p0[i];
    const tmp=p0;p0=p1;p1=p2;p2=tmp;
    return p1;
  };
}
// Optional reduced spatial state. Restriction uses grid-aligned samples.
// Catmull-Rom interpolation uses odd continuation across zero-pressure walls.
function compressed(r2,old,cur,weights,n,degree,s,correct){
  if(s===1)return forecast(r2,old,cur,weights,n,degree);
  if(n%s!==0)throw Error('Stride must divide the interval count');
  const nc=n/s,w=n+1,m=nc+1;
  const restrict=p=>Float64Array.from({length:m*m},(_,i)=>p[Math.floor(i/m)*s*w+(i%m)*s]);
  const coarse=restrict(r2).map(a=>a/(s*s));
  if(correct){
    if(s!==2)throw Error('Matched operator requires stride two');
    // Cell average of squared slowness. Half weight on each outer fine sample.
    for(let z=1;z<nc;z++)for(let x=1;x<nc;x++){
      let avg=0;
      for(let j=-1;j<=1;j++)for(let i=-1;i<=1;i++)
        avg+=(j?1:2)*(i?1:2)/r2[(2*z+j)*w+2*x+i];
      coarse[z*m+x]=4/avg;
    }
  }
  const advance=forecast(coarse,restrict(old),restrict(cur),weights,nc,degree,correct);
  const indices=[],coefs=[];
  for(let x=0;x<=n;x++){
    const j=Math.floor(x/s),u=x/s-j;
    const a=[-.5*u*(1-u)**2,1-2.5*u*u+1.5*u**3,.5*u+2*u*u-1.5*u**3,-.5*u*u*(1-u)];
    for(let i=0;i<4;i++){
      const p=j+i-1;indices.push(p<0?-p:p>nc?2*nc-p:p);
      coefs.push((p<0||p>nc)?-a[i]:a[i]);
    }
  }
  const temp=new Float64Array(m*w),out=new Float64Array(w*w);
  return ()=>{
    const p=advance();
    for(let z=0;z<m;z++)for(let x=0;x<w;x++){
      let v=0;for(let k=4*x;k<4*x+4;k++)v+=coefs[k]*p[z*m+indices[k]];
      temp[z*w+x]=v;
    }
    for(let z=0;z<w;z++)for(let x=0;x<w;x++){
      let v=0;for(let k=4*z;k<4*z+4;k++)v+=coefs[k]*temp[indices[k]*w+x];
      out[z*w+x]=v;
    }
    return out;
  };
}
function simulate(cfg,weights,n=192,end=360,degree=18) {
  const {speed,freq,sx,sz}=cfg, w=n+1,m=w*w,start=4*Math.ceil(1500/freq/4);
  const {mask,r2}=medium(cfg,n),host=(speed/5000)**2;
  const array=()=>new Float64Array(m);
  let old=array(),cur=array(),next=array(),bo=array(),bc=array(),bn=array();
  let advance,frames=[],power=0,err=0,hostErr=0,aSum=0,aErr=0,bSum=0,bErr=0;
  for(let t=-start;t<=end;t++){
    if(t===start)advance=compressed(r2,old,cur,weights,n,degree,cfg.stride||1,cfg.correct);
    if(t>=0&&t%4===0){
      const hat=t>start?advance():cur;
      let max=0,emax=0,smax=0,energy=0,e=0,he=0;
      for(let i=0;i<m;i++){
        const a=cur[i]**2,d=(hat[i]-cur[i])**2,h=(bc[i]-cur[i])**2;
        energy+=a;e+=d;he+=h;
        max=Math.max(a,max);emax=Math.max(d,emax);smax=Math.max(h,smax);
        if(t>start){
          if(mask[i]){bSum+=a;bErr+=d}else{aSum+=a;aErr+=d}
        }
      }
      if(t>start){power+=energy;err+=e;hostErr+=he}
      frames.push({t,ref:new Float32Array(cur),hat:new Float32Array(hat),base:new Float32Array(bc),
        rel:t>start?Math.sqrt(e/energy):null,uniform:t>start?Math.sqrt(he/energy):null,
        max:Math.sqrt(max),emax:Math.sqrt(emax),smax:Math.sqrt(smax)});
    }
    if(t===end)break;
    for(let z=1;z<n;z++)for(let i=z*w+1;i<z*w+n;i++){
      next[i]=2*cur[i]-old[i]+r2[i]*(cur[i-1]+cur[i+1]+cur[i-w]+cur[i+w]-4*cur[i]);
      bn[i]=2*bc[i]-bo[i]+host*(bc[i-1]+bc[i+1]+bc[i-w]+bc[i+w]-4*bc[i]);
    }
    if(t<start){
      const arg=(Math.PI*freq*t*.001)**2, pulse=(1-2*arg)*Math.exp(-arg);
      next[sz*w+sx]+=pulse;bn[sz*w+sx]+=pulse;
    }
    [old,cur,next]=[cur,next,old];[bo,bc,bn]=[bc,bn,bo];
  }
  return {frames,start,mask,overall:Math.sqrt(err/power),uniform:Math.sqrt(hostErr/power),
    regionA:Math.sqrt(aErr/aSum),regionB:Math.sqrt(bErr/bSum)};
}
if(typeof module!=='undefined')module.exports={simulate,forecast,medium,coefficients};
// Ray construction for horizontal layers. The interface lies halfway between rows.
function ray(cfg,rx,rz){
  const {speed,other,kind,sx,sz,depth}=cfg, z=depth-.5;
  if(kind!=='flat'||speed===other||sz>=z)return null;
  const dx=rx-sx, d1=z-sz, d2=Math.abs(rz-z), reflected=rz<z;
  const c2=reflected?speed:other;
  let lo=0,hi=1;
  for(let step=0;step<48;step++){
    const t=(lo+hi)/2;
    if(t/(speed*Math.hypot(t*dx,d1))<(1-t)/(c2*Math.hypot((1-t)*dx,d2)))lo=t;
    else hi=t;
  }
  const t=(lo+hi)/2;
  return {x:sx+dx*t,z,ms:5000*(Math.hypot(t*dx,d1)/speed+Math.hypot((1-t)*dx,d2)/c2),
    label:reflected?'Reflection':'Transmission',angle1:Math.atan2(Math.abs(dx*t),d1)*180/Math.PI,
    angle2:Math.atan2(Math.abs(dx*(1-t)),d2)*180/Math.PI};
}
if(typeof module!=='undefined')module.exports.ray=ray;
