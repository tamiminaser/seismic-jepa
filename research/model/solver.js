// Stage 4. 3D arrays are indexed x + w*(y + w*z), including six zero faces.
const vec=length=>new Float64Array(length);
function material(kind,h,x,y,z){
  if(kind==='uniform')return false;
  if(kind==='flat')return z>=h;
  if(kind==='dip')return z>=h+.30*(x-.5)-.18*(y-.5);
  if(kind==='dome')return z>=h-.14*Math.exp(-((x-.55)**2+(y-.47)**2)/.055);
  if(kind==='lens')return ((x-.55)/.245)**2+((y-.45)/.18)**2+((z-h)/.125)**2<=1;
  throw Error('Unknown geometry');
}
function medium(cfg){
  const {n,dx,kind,depth}=cfg,w=n+1,R=vec(w**3),mask=new Uint8Array(w**3);
  for(let z=0;z<w;z++)for(let y=0;y<w;y++)for(let x=0;x<w;x++){
    const i=x+w*(y+w*z);
    mask[i]=+material(kind,depth,x/n,y/n,z/n);
    R[i]=((mask[i]?cfg.other:cfg.speed)*.001/dx)**2;
    if(!(3*R[i]<1))throw Error('3D CFL condition violated');
  }
  return {R,mask};
}
function fdStep(n,R,a,b,c){
  const w=n+1,d=w*w;
  for(let z=1;z<n;z++)for(let y=1;y<n;y++){
    const j=z*d+y*w;
    for(let i=j+1;i<j+n;i++)
      c[i]=2*b[i]-a[i]+R[i]*(b[i-1]+b[i+1]+b[i-w]+b[i+w]+b[i-d]+b[i+d]-6*b[i]);
  }
}
function context(cfg,R,emit){
  const {n,sigma,dx,sx,sy,sz,freq}=cfg,w=n+1,m=w**3,H=8*Math.ceil(1500/freq/8);
  let a=vec(m),b=vec(m),c=vec(m);
  const ids=[],amp=[];
  const radius=Math.ceil(6*sigma/dx);
  let mass=0;
  for(let z=Math.max(1,sz-radius);z<=Math.min(n-1,sz+radius);z++)
    for(let y=Math.max(1,sy-radius);y<=Math.min(n-1,sy+radius);y++)
      for(let x=Math.max(1,sx-radius);x<=Math.min(n-1,sx+radius);x++){
        const dist=(x-sx)**2+(y-sy)**2+(z-sz)**2;
        const g=sigma?Math.exp(-dist*dx*dx/(2*sigma*sigma)):1;
        ids.push(x+w*(y+w*z));amp.push(g);mass+=g;
      }
  for(let t=-H;t<H;t++){
    if(emit&&t>=0&&t%8===0)emit(t,b);
    fdStep(n,R,a,b,c);
    const u=(Math.PI*freq*t*.001)**2,pulse=(1-2*u)*Math.exp(-u)/mass;
    for(let i=0;i<ids.length;i++)c[ids[i]]+=amp[i]*pulse;
    const v=a;a=b;b=c;c=v;
  }
  if(emit)emit(H,b);
  return {prev:a,now:b,H};
}
function reference(cfg,R,ctx){
  const n=cfg.n;
  let a=ctx.prev.slice(),b=ctx.now.slice(),c=vec(R.length);
  return ()=>{
    for(let t=0;t<8;t++){
      fdStep(n,R,a,b,c);
      const v=a;a=b;b=c;c=v;
    }
    return b;
  };
}
// Degree-18 Chebyshev approximation of the spectral functions for an 8 ms jump.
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
function forecast(R,prev,now,weights,n,correct=false){
  const w=n+1,d=w*w,m=w**3;
  let bound=0;
  for(let i=0;i<m;i++)bound=Math.max(bound,12*R[i]);
  const series=[1,1/16,1/128,5/4096];
  if(correct)bound*=series.reduce((sum,x,j)=>sum+x*4**j,0);
  if(!(bound>0&&bound<4))throw Error('Forecast CFL limit exceeded');
  const [A,B,C]=coefficients(weights,bound);
  const factor=2/bound;
  const pad=correct?3:0,W=w+2*pad,D=W*W,N=D*W;
  let a=vec(N),b=vec(N),c=vec(N);
  // Fused directional degree-four polynomial. Fill only ghost faces,
  // since the three axial stencils never access edge or corner ghosts.
  const face=correct?new Int32Array(6*(n-1)**2*pad*2):null;
  if(correct){
    let k=0;
    for(const [dx,dy,dz] of [[1,W,D],[W,D,1],[D,1,W]])
      for(let y=1;y<n;y++)for(let z=1;z<n;z++){
        const i=pad*dx+(pad+y)*dy+(pad+z)*dz;
        for(let offset=1;offset<=pad;offset++){
          face[k++]=i-offset*dx;face[k++]=i+offset*dx;
          face[k++]=i+(n+offset)*dx;face[k++]=i+(n-offset)*dx;
        }
      }
  }
  function apply(coef,input,out){
    a.fill(0);b.fill(0);
    let degree=coef.length-1;
    while(degree>0&&Math.abs(coef[degree])<5e-14)degree--;
    for(let l=degree;l>=0;l--){
      const k=coef[l],mult=l?2:1;
      if(correct)for(let j=0;j<face.length;j+=2)b[face[j]]=-b[face[j+1]];
      for(let z=1;z<n;z++)for(let y=1;y<n;y++){
        const j=z*d+y*w,p=(z+pad)*D+(y+pad)*W+pad;
        for(let x=1;x<n;x++){
          const i=j+x,h=p+x;
          const near=b[h-1]+b[h+1]+b[h-W]+b[h+W]+b[h-D]+b[h+D];
          const L=correct?(32154*b[h]-5880*near
            +588*(b[h-2]+b[h+2]+b[h-2*W]+b[h+2*W]+b[h-2*D]+b[h+2*D])
            -72*(b[h-3]+b[h+3]+b[h-3*W]+b[h+3*W]+b[h-3*D]+b[h+3*D])
            +5*(b[h-4]+b[h+4]+b[h-4*W]+b[h+4*W]+b[h-4*D]+b[h+4*D]))/4096:6*b[h]-near;
          c[h]=mult*(b[h]-factor*R[i]*L)-a[h]+k*input[i];
        }
      }
      const temp=a;a=b;b=c;c=temp;
    }
    if(!correct)out.set(b);
    else for(let z=1;z<n;z++)for(let y=1;y<n;y++){
      const j=z*d+y*w,p=(z+pad)*D+(y+pad)*W+pad;
      for(let x=1;x<n;x++)out[j+x]=b[p+x];
    }
  }
  let p0=now.slice(),p1=vec(m),p2=vec(m),first=true;
  apply(A,p0,p1);
  for(let i=0;i<m;i++)p2[i]=now[i]-prev[i];
  apply(B,p2,p2);
  for(let i=0;i<m;i++)p1[i]+=p2[i];
  // No reference samples after the handoff.
  return ()=>{
    if(first){first=false;return p1}
    apply(C,p1,p2);
    for(let i=0;i<m;i++)p2[i]-=p0[i];
    const temp=p0;p0=p1;p1=p2;p2=temp;return p1;
  };
}
function predictor(cfg,R,ctx,weights){
  const {n,grid}=cfg;
  if(!grid||grid==='full')return forecast(R,ctx.prev,ctx.now,weights,n,false);
  if(n%2)throw Error('Even interval count required');
  const w=n+1,h=n/2,m=h+1,correct=grid==='matched';
  const r=vec(m**3),before=vec(m**3),initial=vec(m**3);
  for(let z=0;z<m;z++)for(let y=0;y<m;y++)for(let x=0;x<m;x++){
    const i=x+m*(y+m*z),j=2*(x+w*(y+w*z));
    before[i]=ctx.prev[j];initial[i]=ctx.now[j];r[i]=R[j]/4;
    if(correct&&x&&x<h&&y&&y<h&&z&&z<h){
      let avg=0;
      for(let dz=-1;dz<=1;dz++)for(let dy=-1;dy<=1;dy++)for(let dx=-1;dx<=1;dx++)
        avg+=(dx?1:2)*(dy?1:2)*(dz?1:2)/R[j+dx+w*(dy+w*dz)];
      r[i]=16/avg;
    }
  }
  const advance=forecast(r,before,initial,weights,h,correct);
  const temp1=vec(m*m*w),temp2=vec(m*w*w),out=vec(w**3);
  // Half-grid Catmull-Rom, one direction at a time, odd extension at walls.
  function expand(p,dest,stride,lines){
    for(let j=0;j<lines;j++)for(let k=0;k<stride;k++){
      const a=j*m*stride+k,b=j*w*stride+k;
      for(let t=0;t<h;t++){
        const i=a+t*stride,o=b+2*t*stride;
        const left=t?p[i-stride]:-p[i+stride],right=t+2<m?p[i+2*stride]:-p[i];
        dest[o]=p[i];dest[o+stride]=(9*(p[i]+p[i+stride])-left-right)*.0625;
      }
      dest[b+n*stride]=p[a+h*stride];
    }
  }
  return ()=>{
    expand(advance(),temp1,1,m*m);
    expand(temp1,temp2,w,m);
    expand(temp2,out,w*w,1);
    return out;
  };
}
// Archive only display samples in Float32. Scores are computed in Float64.
function simulate(cfg,weights){
  const {R,mask}=medium(cfg),frames=[],end=240;
  const ctx=context(cfg,R,(t,p)=>{
    const ref=new Float32Array(p);
    frames.push({t,ref,hat:ref,rel:null,max:maxabs(p),emax:0});
  });
  const start=ctx.H;
  let a=performance.now(),fd=reference(cfg,R,ctx),b=performance.now(),pred=predictor(cfg,R,ctx,weights);
  let fdMs=b-a,predMs=performance.now()-b,norm=0,err=0,inside=0,errB=0;
  for(let t=start+8;t<=end;t+=8){
    a=performance.now();const p=fd();b=performance.now();const v=pred();
    fdMs+=b-a;predMs+=performance.now()-b;
    let e=0,s=0,max=0,emax=0;
    for(let i=0;i<p.length;i++){
      const x=p[i],delta=v[i]-x;
      s+=x*x;e+=delta*delta;max=Math.max(max,Math.abs(x));emax=Math.max(emax,Math.abs(delta));
      if(mask[i]){inside+=x*x;errB+=delta*delta}
    }
    err+=e;norm+=s;
    frames.push({t,ref:new Float32Array(p),hat:new Float32Array(v),rel:Math.sqrt(e/s),max,emax});
  }
  const archive=mask.byteLength+frames.reduce((a,f)=>a+f.ref.byteLength+(f.rel===null?0:f.hat.byteLength),0);
  return {frames,mask,start,overall:Math.sqrt(err/norm),regionB:inside?Math.sqrt(errB/inside):null,fdMs,predMs,archive};
}
function maxabs(v){let a=0;for(let i=0;i<v.length;i++)a=Math.max(a,Math.abs(v[i]));return a}
if(typeof module!=='undefined')module.exports={medium,material,context,reference,forecast,predictor,simulate};
