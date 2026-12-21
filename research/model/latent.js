function makeEngine(core,bank,weights,heads,closure){
const {vec,coefficients,materials,medium,operator,context,reference,predictor}=core;
const dominates=(u,v)=>{
    const g=u.h-v.h,b=u.a-v.a-g,t=u.c-v.c;
    return g>=0&&u.l>=v.l&&b>=0&&t>=0&&b*t>=(u.f-v.f)**2;
  };
function symbolBound(A,B){
  const upper=dominates(B,A)?B:dominates(A,B)?A:null;
  return upper?Math.max(upper.a,upper.c,upper.h,upper.l+Math.abs(upper.f+upper.l)):Math.max(A.norm,B.norm);
}
// Contract a rectangular tensor along one axis with row-major M.
function along(M,n,r,s,o,u,v,add=false){
  for(let g=0;g<o;g++){
    const a0=g*s*n,b0=g*s*r;
    if(s===1){
      let i=0;
      for(;i+3<r;i+=4){
        let A=0,B=0,C=0,D=0;
        for(let j=0,p=i*n;j<n;j++,p++){
          const f=u[a0+j];A+=f*M[p];B+=f*M[p+n];C+=f*M[p+2*n];D+=f*M[p+3*n];
        }
        const t=b0+i;
        if(add){v[t]+=A;v[t+1]+=B;v[t+2]+=C;v[t+3]+=D}
        else{v[t]=A;v[t+1]=B;v[t+2]=C;v[t+3]=D}
      }
      for(;i<r;i++){
        let val=0,p=i*n;
        for(let j=0;j<n;j++)val+=u[a0+j]*M[p+j];
        v[b0+i]=val+(add?v[b0+i]:0);
      }
    }else for(let i=0;i<r;i++){
      const p=i*n,b=b0+s*i;
      let l=0;
      for(;l<=s-8;l+=8){
        let A=0,B=0,C=0,D=0,E=0,F=0,G=0,H=0;
        for(let j=0,q=a0+l;j<n;j++,q+=s){
          const a=M[p+j];
          A+=a*u[q];B+=a*u[q+1];C+=a*u[q+2];D+=a*u[q+3];
          E+=a*u[q+4];F+=a*u[q+5];G+=a*u[q+6];H+=a*u[q+7];
        }
        const t=b+l;
        if(add){
          v[t]+=A;v[t+1]+=B;v[t+2]+=C;v[t+3]+=D;v[t+4]+=E;v[t+5]+=F;v[t+6]+=G;v[t+7]+=H;
        }else{
          v[t]=A;v[t+1]=B;v[t+2]=C;v[t+3]=D;v[t+4]=E;v[t+5]=F;v[t+6]=G;v[t+7]=H;
        }
      }
      for(;l<=s-4;l+=4){
        let A=0,B=0,C=0,D=0;
        for(let j=0,q=a0+l;j<n;j++,q+=s){
          const f=M[p+j];A+=f*u[q];B+=f*u[q+1];C+=f*u[q+2];D+=f*u[q+3];
        }
        const t=b+l;
        if(add){v[t]+=A;v[t+1]+=B;v[t+2]+=C;v[t+3]+=D}
        else{v[t]=A;v[t+1]=B;v[t+2]=C;v[t+3]=D}
      }
      for(;l<s;l++){
        let val=0;
        for(let j=0,q=a0+l;j<n;j++,q+=s)val+=u[q]*M[p+j];
        v[b+l]=val+(add?v[b+l]:0);
      }
    }
  }
}
function transpose(a,m,n){
  const b=vec(m*n);
  for(let i=0;i<m;i++)for(let j=0;j<n;j++)b[j*m+i]=a[i*n+j];
  return b;
}
function codec(basis){
  const {n,r}=basis,w=n+1,d=Float64Array.from(basis.d),e=transpose(d,w,r),a=vec(3*w*w*r),b=vec(3*w*r*r);
  function encode(u,M=e,components=3,z=vec(components*r**3)){
    along(M,w,r,w*w,components,u,a);
    along(M,w,r,w,r*components,a,b);
    along(M,w,r,1,r*r*components,b,z);
    return z;
  }
  const out=vec(3*w**3);
  function decode(z){
    along(d,r,w,1,r*r*3,z,b);
    along(d,r,w,w,r*3,b,a);
    along(d,r,w,w*w,3,a,out);
    return out;
  }
  const smooth=vec(w*r);
  for(let j=0;j<r;j++){
    let total=0;
    for(let i=0;i<w;i++)total+=smooth[j*w+i]=Math.max(0,1-Math.abs(i*(r+1)/n-j-1));
    for(let i=0;i<w;i++)smooth[j*w+i]/=total;
  }
  return {encode,decode,average:mask=>encode(mask instanceof Float64Array?mask:Float64Array.from(mask),smooth,1)};
}
function reduced(cfg,basis,mat,code){
  const {r}=basis,m=r*r*r,T=Float64Array.from(basis.t),U=transpose(T,r,r);
  const {A,B,props}=materials(cfg),f=props?null:code.average(mat.mask);
  const coeff=k=>props?code.average(mat[k]):f.map(v=>A[k]+(B[k]-A[k])*v);
  const a=coeff('a'),c=coeff('c'),k=coeff('k'),xy=code.average(mat.xy),xz=code.average(mat.xz),yz=code.average(mat.yz),p=coeff('f');
  const P=vec(m),Q=vec(m),Z=vec(m),L=vec(m),M=vec(m),N=vec(m);
  const m2=2*m,axis=(i,D,u,v,add=false)=>along(D,r,r,i===0?1:i===1?r:r*r,i===0?r*r:i===1?r:1,u,v,add);
  const corr=(key,R)=>Float64Array.from(basis[R],v=>v*A[key]);
  const Ra=corr('a','R'),Rc=corr('c','R'),Jh=corr('h','J'),Jl=corr('l','J');
  const norm=3*basis.norm*(props?mat.bound/12:symbolBound(A,B));
  function apply(u,out){
    const x=u.subarray(0,m),y=u.subarray(m,m2),z=u.subarray(m2);
    axis(0,T,x,P);axis(1,T,y,Q);axis(2,T,z,Z);
    axis(1,U,x,L);axis(0,U,y,L,true);
    axis(2,U,x,M);axis(0,U,z,M,true);
    axis(2,U,y,N);axis(1,U,z,N,true);
    for(let i=0;i<m;i++){
      const X=P[i],Y=Q[i],W=Z[i];
      P[i]=a[i]*X+k[i]*Y+p[i]*W;
      Q[i]=k[i]*X+a[i]*Y+p[i]*W;
      Z[i]=c[i]*W+p[i]*(X+Y);
      L[i]*=xy[i];M[i]*=xz[i];N[i]*=yz[i];
    }
    const vx=out.subarray(0,m),vy=out.subarray(m,m2),vz=out.subarray(m2);
    axis(0,U,P,vx);axis(1,T,L,vx,true);axis(2,T,M,vx,true);
    axis(1,U,Q,vy);axis(0,T,L,vy,true);axis(2,T,N,vy,true);
    axis(2,U,Z,vz);axis(0,T,M,vz,true);axis(1,T,N,vz,true);
    axis(0,Ra,x,vx,true);axis(1,Jh,x,vx,true);axis(2,Jl,x,vx,true);
    axis(0,Jh,y,vy,true);axis(1,Ra,y,vy,true);axis(2,Jl,y,vy,true);
    axis(0,Jl,z,vz,true);axis(1,Jl,z,vz,true);axis(2,Rc,z,vz,true);
  }
  return {apply,norm};
}
function projected(basis,mat,code){
  const K=operator(mat),out=vec(3*(mat.n+1)**3);
  function apply(x,y){
    K(code.decode(x),out);
    code.encode(out,undefined,3,y);
  }
  return {apply,norm:3*basis.norm*mat.bound/12};
}
function compressed(cfg,mat,ctx,basis,law,mode='pod'){
  const code=codec(basis),{apply:K,norm}=mode==='gal'?projected(basis,mat,code):reduced(cfg,basis,mat,code);
  let now=code.encode(ctx.now),prev=code.encode(ctx.prev);
  const len=now.length;
  let next=vec(len),temp=vec(len),tmp=vec(len);
  if(mode==='step'){
    function advance(){
      for(let t=0;t<8;t++){
        K(now,next);
        for(let i=0;i<len;i++)next[i]=2*now[i]-prev[i]-next[i];
        const v=prev;prev=now;now=next;next=v;
      }
      return now;
    }
    return {advance,decode:code.decode,encode:code.encode,norm,gamma:0};
  }
  const [A,B,C]=coefficients(law,norm,15),r=2/norm;
  function times(co,x,out){
    let d=co.length-1;
    while(d>1&&Math.abs(co[d])<1e-7)d--;
    for(let i=0;i<len;i++){temp[i]=co[d]*x[i];tmp[i]=0}
    let a=tmp,b=temp,c=vec(len);
    for(let k=d-1;k>=0;k--){
      K(b,c);
      const s=k?2:1,y=co[k];
      for(let j=0;j<len;j++)c[j]=s*(b[j]-r*c[j])-a[j]+y*x[j];
      const v=a;a=b;b=c;c=v;
    }
    out.set(b);
  }
  times(A,now,next);
  for(let j=0;j<len;j++)prev[j]=now[j]-prev[j];
  times(B,prev,prev);
  for(let j=0;j<len;j++)next[j]+=prev[j];
  // Cubic transfer matching the low-frequency phase slope and one band value.
  const [,,,w0,w1,w2]=law;
  const phi=x=>8*Math.sqrt(x)*(w0+w1*x+w2*x*x);
  const alpha=64*w0*w0;
  let gamma=0,beta=0;
  for(const g of [560,540,510,480,440,400]){
    const t=.012,c=(2*Math.cos(phi(t))-2+alpha*t+g*t**3)/(t*t);
    const P=x=>2-alpha*x+c*x*x-g*x**3;
    const gap=Math.sqrt(Math.max(0,c*c-3*g*alpha));
    const ends=[norm,(c-gap)/(3*g),(c+gap)/(3*g)].filter(v=>v>0&&v<=norm);
    if(ends.every(v=>Math.abs(P(v))<1.99999)){gamma=g;beta=c;break}
  }
  let first=true;
  function advance(){
    if(first){first=false;return next}
    if(gamma){
      K(next,temp);K(temp,tmp);K(tmp,prev);
      for(let i=0;i<len;i++)prev[i]=2*next[i]-alpha*temp[i]+beta*tmp[i]-gamma*prev[i];
    }else times(C,next,prev);
    for(let j=0;j<len;j++)prev[j]-=now[j];
    const v=now;now=next;next=prev;prev=v;return next;
  }
  return {advance,decode:code.decode,encode:code.encode,norm,gamma};
}
function fd2(cfg,mat,ctx){
  const {A,B}=materials(cfg);
  if((cfg.kind==='basin'?mat.bound:12*symbolBound(A,B))>=1)throw Error('The 2 ms solver fails its conservative stability check. Reduce the speed or select another solver.');
  const K=operator(mat),start=ctx.now.slice(),len=start.length;
  let a=ctx.prev.slice(),b=ctx.now.slice(),c=vec(len);
  function go(scale){
    K(b,c);
    for(let j=0;j<len;j++)c[j]=2*b[j]-a[j]-scale*c[j];
    const t=a;a=b;b=c;c=t;
  }
  go(1);go(1);a=start;
  let first=true;
  return ()=>{
    for(let k=first?1:0;k<4;k++)go(4);
    first=false;return b;
  };
}
// A uniform isotropic upper material bounds the quadratic form, including
// the harmonic shear means. Its Fourier symbol has max eigenvalue <= 12 a.
// Rounding margin ensures the comparison is conservative at the threshold.
function fullBound(cfg,mat){
  const {A,B,props}=materials(cfg),all=props||[A,B];
  let best=mat.bound;
  for(const u of all){
    if(u.h===u.l && u.a===u.c && Math.abs(u.f-u.k)<1e-13 && all.every(v=>dominates(u,v)))
      best=Math.min(best,12*u.a+1e-10);
  }
  return best;
}
// Six K products per 8 ms interval. Match Stage 5's phase slope and its
// value at x=.016, with high-order terms from a constrained polynomial.
// verify-polynomial.py checks the envelope of the shipped coefficients.
function shortPolynomial(){
  const [,,,w0,w1,w2]=weights, x=.016;
  const q=[2,-64*w0**2,0,-671.0274934058048,651.76343845024,-326.185389936,70.098012];
  const target=2*Math.cos(8*Math.sqrt(x)*(w0+w1*x+w2*x*x));
  q[2]=(target-q[0]-q[1]*x)/x**2-x*(q[3]+x*(q[4]+x*(q[5]+x*q[6])));
  return q;
}
function shortStep(cfg,mat,ctx){
  if(fullBound(cfg,mat)>1.31)
    throw Error('This grid and stiffness exceed the spectral limit of the six-product method. Select Stage 5 · Full or reduce grid size.');
  // The fitted full model initializes the first output. Only two full
  // displacements persist as the state, with separate work arrays.
  const K=operator(mat),q=shortPolynomial(),n=ctx.now.length;
  let past=ctx.now.slice(),now=predictor(mat,ctx,weights)(),a=vec(n),b=vec(n),first=true;
  function advance(){
    if(first){first=false;return now}
    K(now,a);
    for(let i=0;i<n;i++)a[i]=q[6]*a[i]+q[5]*now[i];
    for(let j=4;j>=1;j--){
      K(a,b);
      for(let i=0;i<n;i++)b[i]+=q[j]*now[i];
      const v=a;a=b;b=v;
    }
    K(a,b);
    for(let i=0;i<n;i++)b[i]+=2*now[i]-past[i];
    const v=past;past=now;now=b;b=v;
    return now;
  }
  return advance;
}
function block(cfg,mat,ctx,head,readout=false){
  const basis=bank[cfg.n].pod24,code=codec(basis),op=closure(core,mat,code,24);
  const a=vec(ctx.now.length),b=vec(a.length);
  const z=code.encode(ctx.now),v=code.encode(ctx.prev);
  for(let i=0;i<v.length;i++)v[i]=z[i]-v[i];
  // The optional readout uses the same learned displacement lift as the
  // propagation operator. 'a' is a deterministic cache of z, with no extra memory modes.
  let ready=false;
  function advance(){
    if(!ready)op.lift(z,head.u,a);
    op.lift(v,head.v,b);
    op.push(a,b,8,z,v);
    ready=false;
    return z;
  }
  function decode(q){
    if(!readout)return code.decode(q);
    op.lift(q,head.u,a);ready=q===z;
    return a;
  }
  return {advance,encode:code.encode,decode,plain:code.decode,readout,rank:24};
}
function prepare(cfg,mat,ctx,method){
  if(['guided','physics','learned','zero'].includes(method)){
    const q=method==='zero'?{u:[],v:[]}:method==='physics'?{u:[1,1,1,1],v:[1,1,1,1]}:heads['4'];
    return block(cfg,mat,ctx,q,method==='guided');
  }
  if(/^block[0-4]$/.test(method))return block(cfg,mat,ctx,heads[method.slice(5)]||{u:[],v:[]});
  if(method==='poly6')return {advance:shortStep(cfg,mat,ctx),decode:x=>x,rank:cfg.n+1};
  if(['fd','fast','full','exact'].includes(method)){
    const step=method==='fd'?reference(mat,ctx):method==='fast'?fd2(cfg,mat,ctx):predictor(mat,ctx,method==='exact'?null:weights);
    return {advance:step,decode:x=>x,rank:cfg.n+1};
  }
  const mode=method.slice(0,-2),basis=bank[cfg.n][method.replace(/^(gal|step)/,'pod')];
  if(!basis)throw Error('No spatial encoder for this grid');
  const engine=compressed(cfg,mat,ctx,basis,weights,mode);
  return {...engine,rank:basis.r};
}
function simulate(cfg,method=cfg.model||'pod20',capturePlain=false){
  const mat=medium(cfg),frames=[],m=mat.mask.length;
  const ctx=context(cfg,mat,(t,p)=>{
    const ref=new Float32Array(p);frames.push({t,ref,hat:ref,rel:null,floor:null,dynamic:null});
  });
  const start=ctx.H;
  let a=performance.now(),fd=reference(mat,ctx),b=performance.now(),pred=prepare(cfg,mat,ctx,method);
  const setup=performance.now()-b;
  let fdMs=b-a,step=0,decode=0,off=0,projection=0;
  const ss=[0,0,0],ee=[0,0,0];
  for(let t=start+8;t<=320;t+=8){
    a=performance.now();const ref=fd();b=performance.now();const z=pred.advance();
    const c=performance.now(),hat=pred.decode(z);
    decode+=performance.now()-c;step+=c-b;fdMs+=b-a;
    let sn=0,en=0;
    for(let k=0;k<3;k++){
      let s=0,e=0;
      for(let i=m*k;i<m*(k+1);i++){s+=ref[i]*ref[i];e+=(hat[i]-ref[i])**2}
      ss[k]+=s;ee[k]+=e;sn+=s;en+=e;
    }
    // Future references are only used for scoring after each prediction.
    let floor=0,miss=0;
    if(!Number.isFinite(en))throw Error('Nonfinite propagation. Try Stage 5 · Full.');
    if(pred.encode){
      const truth=pred.encode(ref);
      let retained=0,within=0;
      for(let k=0;k<truth.length;k++){retained+=truth[k]**2;within+=(truth[k]-z[k])**2}
      miss=Math.max(0,sn-retained);projection+=miss;
      floor=pred.readout?Math.max(0,en-within):miss;
      off+=floor;
    }
    frames.push({t,ref:new Float32Array(ref),hat:new Float32Array(hat),rel:Math.sqrt(en/sn),
      projection:Math.sqrt(miss/sn),floor:Math.sqrt(floor/sn),dynamic:Math.sqrt(Math.max(0,en-floor)/sn)});
    if(capturePlain&&pred.readout){
      const plain=pred.plain(z),f=frames[frames.length-1];
      f.plain=new Float32Array(plain);f.plainRel=Math.sqrt((miss+Math.max(0,en-floor))/sn);
    }
  }
  const archive=mat.mask.byteLength+frames.reduce((v,f)=>v+f.ref.byteLength+(f.rel===null?0:f.hat.byteLength),0);
  const sum=a=>a[0]+a[1]+a[2],err=sum(ee),total=sum(ss);
  return {frames,mask:mat.mask,start,projection:Math.sqrt(projection/total),overall:Math.sqrt(err/total),floor:Math.sqrt(off/total),
    dynamic:Math.sqrt(Math.max(0,err-off)/total),errors:ss.map((s,k)=>s?Math.sqrt(ee[k]/s):null),
    fdMs,predMs:setup+step+decode,setup,step,decode,rank:pred.rank,compression:m/pred.rank**3,archive,method};
}
return {simulate,prepare,block,codec,reduced,projected,compressed,symbolBound,shortPolynomial,fullBound};
}
if(typeof module!=='undefined')module.exports=makeEngine(require('./solver'),require('./basis.json'),require('./temporal.json'),require('node:fs').existsSync(__dirname+'/heads.json')?require('./heads.json'):null,require('./closure'));
