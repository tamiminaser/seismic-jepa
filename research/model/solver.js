// Stage 3. Grid arrays include the pressure-release edges. No dependencies.
function material(kind,depth,x,z,n=192) {
  if(kind==='uniform')return false;
  if(kind==='flat')return z>=depth;
  if(kind==='dip')return z>=depth+(x-n/2)*.32;
  if(kind==='fold')return z>=depth-.105*n*Math.cos(2*Math.PI*(x-n/2)/(.84*n));
  if(kind==='lens')return ((x-.52*n)/(.25*n))**2+((z-depth)/(.108*n))**2<=1;
  throw Error('Unknown geometry');
}
// Two pseudo-acoustic stresses H and V on a common grid. M = [[a,b],[b,c]].
const vec=k=>new Float64Array(k);
function medium(cfg,n=192){
  const w=n+1,m=w*w,mask=new Uint8Array(m),a=vec(m),b=vec(m),c=vec(m);
  for(let z=0;z<=n;z++)for(let x=0;x<=n;x++){
    const i=z*w+x,B=material(cfg.kind,cfg.depth,x,z,n),e=B?cfg.epsB:cfg.eps,d=B?cfg.delB:cfg.delA;
    if(d>e||d<=-.5)throw Error('Require −0.5 < δ ≤ ε');
    mask[i]=+B;c[i]=((B?cfg.other:cfg.speed)/5000)**2;
    a[i]=c[i]*(1+2*e);b[i]=c[i]*Math.sqrt(1+2*d);
    if(!(a[i]+c[i]<1))throw Error('Time step is too large');
  }
  return {mask,a,b,c};
}
// X = I - 2 H / bound where H = M diag(Lx,Lz), Lx & Lz positive differences.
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
function forecast({a,b,c},prev,now,weights,n,degree=18,correct=false){
  const w=n+1,m=w*w,pair=()=>vec(2*m);
  let bound=0;
  for(let i=0;i<m;i++)bound=Math.max(bound,4*(a[i]+c[i]));
  const series=[1,1/16,1/128,5/4096];
  if(correct)bound*=series.reduce((s,x,j)=>s+x*4**j,0);
  if(!(bound>0&&bound<4))throw Error('CFL limit exceeded');
  const [A,B,C]=coefficients(weights,bound,degree),r=2/bound;
  let y=pair(),z=pair(),tmp=pair(),u=pair(),v=pair(),sum=pair();
  function matched(){
    u.set(z);sum.fill(0);
    for(const coef of series){
      for(let k=1;k<n;k++)for(let i=k*w+1;i<k*w+n;i++){
        const j=i+m;
        v[i]=2*u[i]-u[i-1]-u[i+1];v[j]=2*u[j]-u[j-w]-u[j+w];
        sum[i]+=coef*v[i];sum[j]+=coef*v[j];
      }
      const t=u;u=v;v=t;
    }
  }
  function apply(coef,input,out){
    y.fill(0);z.fill(0);
    for(let l=degree;l>=0;l--){
      const scale=l?2:1,h=coef[l];
      if(correct)matched();
      for(let k=1;k<n;k++)for(let i=k*w+1;i<k*w+n;i++){
        const j=i+m,Lx=correct?sum[i]:2*z[i]-z[i-1]-z[i+1],Lz=correct?sum[j]:2*z[j]-z[j-w]-z[j+w];
        tmp[i]=scale*(z[i]-r*(a[i]*Lx+b[i]*Lz))-y[i]+h*input[i];
        tmp[j]=scale*(z[j]-r*(b[i]*Lx+c[i]*Lz))-y[j]+h*input[j];
      }
      const t=y;y=z;z=tmp;tmp=t;
    }
    out.set(z);
  }
  let p0=now.slice(),p1=pair(),p2=pair(),first=true;
  apply(A,p0,p1);apply(B,p0.map((x,i)=>x-prev[i]),p2);
  for(let i=0;i<2*m;i++)p1[i]+=p2[i];
  // 4 ms rollout of the rotated states without any later observations.
  return ()=>{
    if(first){first=false;return p1}
    apply(C,p1,p2);
    for(let i=0;i<2*m;i++)p2[i]-=p0[i];
    const t=p0;p0=p1;p1=p2;p2=t;return p1;
  };
}
function compressed(mat,old,cur,weights,n,degree,s,correct){
  if(s===1)return forecast(mat,old,cur,weights,n,degree);
  if(s!==2||n%2)throw Error('Use even n and stride two');
  const nc=n/s,w=n+1,m=nc+1,m2=m*m,M=w*w;
  const restrict=p=>Float64Array.from({length:2*m2},(_,i)=>p[(i>=m2?M:0)+Math.floor(i%m2/m)*s*w+(i%m)*s]);
  const coarse={a:vec(m2),b:vec(m2),c:vec(m2)};
  for(let z=0;z<m;z++)for(let x=0;x<m;x++){
    const i=z*m+x,j=2*z*w+2*x;
    if(!correct||!x||!z||x===nc||z===nc){
      for(const k of ['a','b','c'])coarse[k][i]=mat[k][j]/4;
    }else{
      let slow=0,aa=0,bb=0;
      for(let dz=-1;dz<=1;dz++)for(let dx=-1;dx<=1;dx++){
        const k=j+w*dz+dx,wt=(dx?1:2)*(dz?1:2)/16;
        slow+=wt/mat.c[k];aa+=wt*mat.a[k]/mat.c[k];bb+=wt*mat.b[k]/mat.c[k];
      }
      coarse.c[i]=.25/slow;coarse.a[i]=aa*coarse.c[i];coarse.b[i]=bb*coarse.c[i];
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
  const temp=new Float64Array(m*w),out=new Float64Array(2*M);
  return ()=>{
    const p=advance();for(const channel of [0,1]){
    for(let z=0;z<m;z++)for(let x=0;x<w;x++){
      let v=0;for(let k=4*x;k<4*x+4;k++)v+=coefs[k]*p[channel*m2+z*m+indices[k]];
      temp[z*w+x]=v;
    }
    for(let z=0;z<w;z++)for(let x=0;x<w;x++){
      let v=0;for(let k=4*z;k<4*z+4;k++)v+=coefs[k]*temp[indices[k]*w+x];
      out[channel*M+z*w+x]=v;
    }
    }return out;
  };
}
// Uniform medium only. Project the smooth two-component source onto the fast
// discrete branch for each sine-mode pair. This changes the source, not the FD.
function fastSource(cfg,n){
  const m=n-1,w=n+1,T=vec(m*m),lam=vec(m);
  for(let i=0;i<m;i++){
    lam[i]=4*Math.sin(Math.PI*(i+1)/(2*n))**2;
    for(let j=0;j<m;j++)T[i*m+j]=Math.sqrt(2/n)*Math.sin(Math.PI*(i+1)*(j+1)/n);
  }
  function gaussian(s){
    const p=vec(m),z=vec(m);let sum=0;
    for(let j=0;j<m;j++){p[j]=Math.exp(-((j+1-s)**2)/8);sum+=p[j]}
    for(let i=0;i<m;i++)for(let j=0;j<m;j++)z[i]+=T[i*m+j]*p[j]/sum;
    return z;
  }
  function left(p){
    const out=vec(m*m);
    for(let i=0;i<m;i++)for(let k=0;k<m;k++){
      const t=T[i*m+k];for(let j=0;j<m;j++)out[i*m+j]+=t*p[k*m+j];
    }
    return out;
  }
  function decode(p){
    const t=left(p),tr=vec(m*m);
    for(let i=0;i<m;i++)for(let j=0;j<m;j++)tr[j*m+i]=t[i*m+j];
    return left(tr); // transposed interior, [x,z]
  }
  const X=gaussian(cfg.sx),Z=gaussian(cfg.sz),A=1+2*cfg.eps,b=Math.sqrt(1+2*cfg.delA);
  const ratio=(A+b)/(b+1),h=vec(m*m),v=vec(m*m);
  for(let z=0;z<m;z++)for(let x=0;x<m;x++){
    const xx=lam[x],zz=lam[z],gap=Math.sqrt((A*xx-zz)**2+4*b*b*xx*zz);
    const lo=(A*xx+zz-gap)/2,f=X[x]*Z[z]/gap;
    h[z*m+x]=f*((A*xx-lo)*ratio+b*zz);
    v[z*m+x]=f*(b*xx*ratio+zz-lo);
  }
  const H=decode(h),V=decode(v),out=vec(2*w*w);
  for(let z=0;z<m;z++)for(let x=0;x<m;x++){
    const i=(z+1)*w+x+1;out[i]=H[x*m+z];out[w*w+i]=V[x*m+z];
  }
  return out;
}
function simulate(cfg,weights,n=192,end=360,degree=18){
  const w=n+1,m=w*w,{sx,sz,freq}=cfg,start=4*Math.ceil(1500/freq/4);
  const mat=medium(cfg,n),{mask,a,b,c}=mat;
  const g=vec(m);let integral=0;
  for(let z=1;z<n;z++)for(let x=1;x<n;x++){
    const i=z*w+x;
    g[i]=cfg.source==='point'?+(x===sx&&z===sz):Math.exp(-((x-sx)**2+(z-sz)**2)/8);
    integral+=g[i];
  }
  if(cfg.source==='qp'&&cfg.kind!=='uniform')throw Error('qP source needs uniform coefficients');
  const projected=cfg.source==='qp'?fastSource(cfg,n):null;
  const src=[];
  for(let i=0;i<m;i++)if(g[i]>1e-18)src.push([i,g[i]/integral,(a[i]+b[i])/(b[i]+c[i])]);
  let past=vec(2*m),now=vec(2*m),next=vec(2*m),bo=vec(m),bc=vec(m),bn=vec(m);
  let advance,frames=[],power=0,err=0,isoErr=0,hPower=0,hErr=0;
  for(let t=-start;t<=end;t++){
    if(t===start)advance=compressed(mat,past,now,weights,n,degree,cfg.stride||1,cfg.correct);
    if(t>=0&&t%4===0){
      const hat=t>start?advance():now;
      let max=0,emax=0,smax=0,energy=0,e=0,he=0;
      const residual=new Float32Array(m);
      for(let i=0;i<m;i++){
        const j=i+m,p=now[j],d=hat[j]-p,h=bc[i]-p;
        residual[i]=d;energy+=p*p;e+=d*d;he+=h*h;
        max=Math.max(Math.abs(p),Math.abs(bc[i]),max);emax=Math.max(Math.abs(d),emax);smax=Math.max(Math.abs(h),smax);
        if(t>start){hPower+=now[i]**2;hErr+=(hat[i]-now[i])**2}
      }
      if(t>start){power+=energy;err+=e;isoErr+=he}
      frames.push({t,ref:new Float32Array(now.subarray(m)),hat:new Float32Array(hat.subarray(m)),base:new Float32Array(bc),residual,
        rel:t>start?Math.sqrt(e/energy):null,iso:t>start?Math.sqrt(he/energy):null,max,emax,smax});
    }
    if(t===end)break;
    for(let z=1;z<n;z++)for(let i=z*w+1;i<z*w+n;i++){
      const j=i+m,xx=now[i-1]+now[i+1]-2*now[i],zz=now[j-w]+now[j+w]-2*now[j];
      next[i]=2*now[i]-past[i]+(a[i]*xx+b[i]*zz);
      next[j]=2*now[j]-past[j]+(b[i]*xx+c[i]*zz);
      bn[i]=2*bc[i]-bo[i]+c[i]*(bc[i-1]+bc[i+1]+bc[i-w]+bc[i+w]-4*bc[i]);
    }
    if(t<start){
      const arg=(Math.PI*freq*t*.001)**2,pulse=(1-2*arg)*Math.exp(-arg);
      for(const [i,f,h] of src){if(!projected){next[i]+=pulse*f*h;next[i+m]+=pulse*f}bn[i]+=pulse*f}
    }
    if(projected&&t<start){const a=(Math.PI*freq*t*.001)**2,v=(1-2*a)*Math.exp(-a);for(let i=0;i<2*m;i++)next[i]+=v*projected[i]}
    [past,now,next]=[now,next,past];[bo,bc,bn]=[bc,bn,bo];
  }
  return {frames,start,mask,overall:Math.sqrt(err/power),iso:Math.sqrt(isoErr/power),horizontal:Math.sqrt(hErr/hPower)};
}
// Positive (qP) branch. Angles are measured from the vertical symmetry axis.
function group(speed,eps,delta,theta){
  const s=Math.sin(theta),c=Math.cos(theta),u=s*s,A=1+2*eps,k=2*(eps-delta);
  const T=1+(A-1)*u,D=Math.sqrt(T*T-4*k*u*(1-u)),lambda=(T+D)/2;
  const phase=speed*Math.sqrt(lambda);
  const derivative=speed*s*c*((A-1)*lambda-k*(1-2*u))/(D*Math.sqrt(lambda));
  return {phase,x:phase*s+derivative*c,z:phase*c-derivative*s};
}
function arrival(cfg,x,z){
  if(cfg.kind!=='uniform')return null;
  const dx=Math.abs(x-cfg.sx),dz=Math.abs(z-cfg.sz);
  if(!dx&&!dz)return null;
  let lo=0,hi=Math.PI/2;
  for(let j=0;j<44;j++){
    const t=(lo+hi)/2,g=group(cfg.speed,cfg.eps,cfg.delA,t);
    if(g.x*dz<g.z*dx)lo=t;else hi=t;
  }
  const g=group(cfg.speed,cfg.eps,cfg.delA,lo),v=Math.hypot(g.x,g.z);
  return {ms:5000*Math.hypot(dx,dz)/v,v,angle:Math.atan2(dx,dz)*180/Math.PI,phaseAngle:lo*180/Math.PI};
}
if(typeof module!=='undefined')module.exports={simulate,forecast,medium,coefficients,group,arrival,fastSource};
