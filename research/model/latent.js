function makeEngine(core,bank,heads,closure){
const {vec,medium,context,reference,crop,PAD}=core;
// The physical block and each exterior interval have disjoint support.
function axis(basis,both){
 const {n,r,d}=basis,s=n+1,p=PAD,q=p/2,a=both?p:0,b=both?q:0;
 const w=s+a+p,h=r+b+q,D=vec(h*w);
 for(let i=0;i<s;i++)for(let j=0;j<r;j++)D[(i+a)*h+j+b]=d[i*r+j];
 for(let i=0;i<p-1;i++)for(let j=0;j<q;j++){
   const v=2/Math.sqrt(2*p-1)*Math.cos(Math.PI*(i+.5)*(j+.5)/(p-.5));
   D[(a+s+i)*h+r+b+j]=v;
   if(both)D[(a-1-i)*h+j]=v;
 }
 const E=vec(w*h);
 for(let i=0;i<w;i++)for(let j=0;j<h;j++)E[j*w+i]=D[i*h+j];
 function matrix(M,n,r){
   const limits=[];
   for(let i=0;i<r;i++){
    let l=0,t=n;
    while(l<t&&!M[i*n+l])l++;
    while(t>l&&!M[i*n+t-1])t--;
    limits.push(l,t);
   }
   return {n,r,M,limits};
 }
 return {down:matrix(E,w,h),up:matrix(D,h,w),h,w};
}
function along({n,r,M,limits},stride,blocks,u,v){
 for(let g=0;g<blocks;g++){
  const a=g*stride*n,b=g*stride*r;
  if(stride===1){
   for(let i=0;i<r;i++){
    let x=0,j=limits[2*i],end=limits[2*i+1];
    for(;j<end;j++)x+=M[i*n+j]*u[a+j];
    v[b+i]=x;
   }
   continue;
  }
  for(let i=0;i<r;i++){
   const l=limits[2*i],t=limits[2*i+1],off=i*n,base=b+i*stride;
   let k=0;
   for(;k+7<stride;k+=8){
    let A=0,B=0,C=0,D=0,E=0,F=0,G=0,H=0;
    for(let j=l,p=a+k+l*stride;j<t;j++,p+=stride){
     const m=M[off+j];
     A+=u[p]*m;B+=u[p+1]*m;C+=u[p+2]*m;D+=u[p+3]*m;
     E+=u[p+4]*m;F+=u[p+5]*m;G+=u[p+6]*m;H+=u[p+7]*m;
    }
    const y=base+k;
    v[y]=A;v[y+1]=B;v[y+2]=C;v[y+3]=D;v[y+4]=E;v[y+5]=F;v[y+6]=G;v[y+7]=H;
   }
   for(;k<stride;k++){
    let s=0;
    for(let j=l,p=a+k+l*stride;j<t;j++,p+=stride)s+=u[p]*M[off+j];
    v[base+k]=s;
   }
  }
 }
}
function codec(basis){
 const X=axis(basis,true),Z=axis(basis,false),w=X.w,k=X.h,t=Z.h,r=basis.r;
 const a=vec(3*w*w*t),b=vec(3*w*k*t),out=vec(3*w*w*Z.w),size=3*k*k*t;
 function encode(u,z=vec(size)){
  along(Z.down,w*w,3,u,a);along(X.down,w,3*t,a,b);along(X.down,1,k*t*3,b,z);return z;
 }
 function decode(z){
  along(X.up,1,k*t*3,z,b);along(X.up,w,3*t,b,a);along(Z.up,w*w,3,a,out);return out;
 }
 function retained(x,y){
  let s=0;
  for(let l=0;l<3;l++)for(let z=0;z<r;z++)for(let j=0;j<r;j++){
   const o=PAD/2+k*(j+PAD/2+k*(z+t*l));
   for(let i=o;i<o+r;i++)s+=(x[i]-(y?y[i]:0))**2;
  }
  return s;
 }
 return {encode,decode,retained,size};
}
function galerkin(cfg,mat,ctx,basis){
 const code=codec(basis),step=core.stepper(mat),z=code.encode(ctx.now);
 let b=code.decode(z).slice(),a=code.decode(code.encode(ctx.prev)).slice(),c=vec(b.length);
 function advance(){
  for(let k=0;k<8;k++){
   step(a,b,c);code.encode(c,z);
   const t=a;a=b;b=t;b.set(code.decode(z));
  }
  return z;
 }
 return {...code,rank:basis.r,advance};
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
  return {...code,advance,encode:code.encode,decode,plain:code.decode,readout,rank:24};
}
function prepare(cfg,mat,ctx,method){
  if(['guided','physics','learned','zero','fixedDetail'].includes(method)){
    const q=method==='zero'?{u:[],v:[]}:(method==='physics'||method==='fixedDetail')?{u:[1,1,1,1],v:[1,1,1,1]}:heads['4'];
    return block(cfg,mat,ctx,q,method==='guided'||method==='fixedDetail');
  }
  if(/^block[0-4]$/.test(method))return block(cfg,mat,ctx,heads[method.slice(5)]||{u:[],v:[]});
  if(method==='fd')return {advance:reference(mat,ctx),decode:x=>x,rank:cfg.n+1,size:3*mat.m};
  if(!/^gal(16|20|24|28|32|36)$/.test(method))throw Error('Unknown open-boundary model');
  const basis=bank[cfg.n][method.replace('gal','pod')];
  if(!basis)throw Error('Choose a smaller rank for this grid');
  return galerkin(cfg,mat,ctx,basis);
}
function simulate(cfg,method=cfg.model||'guided',capturePlain=false,progress=null){
  const mat=medium(cfg),frames=[],m=mat.mask.length;
  // Optional boundary diagnostic. Solve the same source independently in
  // a wider box. Do not initialize this test by zero-padding a smaller field.
  const wide=method==='wide';
  const refMat=wide?core.extend(cfg,core.physical(cfg),3*PAD):mat;
  const ctx=context(cfg,mat,(t,p)=>{
    const ref=crop(mat,p,new Float32Array(3*m));frames.push({t,ref,hat:ref,rel:null,floor:null,dynamic:null});
  });
  const start=ctx.H;
  const refCtx=wide?context(cfg,refMat,(t,p)=>{
    frames[t/8].ref=crop(refMat,p,new Float32Array(3*m));
  }):ctx;
  let a=performance.now(),fd=reference(refMat,refCtx),b=performance.now(),pred=prepare(cfg,mat,ctx,wide?'fd':method);
  const setup=performance.now()-b;
  let fdMs=b-a,step=0,decode=0,off=0,projection=0;
  const ss=[0,0,0],ee=[0,0,0];
  for(let t=start+8;t<=320;t+=8){
    if(progress)progress(t);
    a=performance.now();const raw=fd(),ref=crop(refMat,raw);b=performance.now();const z=pred.advance();
    const c=performance.now(),hat=crop(mat,pred.decode(z));
    decode+=performance.now()-c;step+=c-b;fdMs+=b-a;
    let sn=0,en=0;
    for(let k=0;k<3;k++){
      let s=0,e=0;
      for(let i=m*k;i<m*(k+1);i++){s+=ref[i]*ref[i];e+=(hat[i]-ref[i])**2}
      ss[k]+=s;ee[k]+=e;sn+=s;en+=e;
    }
    // Future references are only used for scoring after each prediction.
    let floor=0,miss=0;
    if(!Number.isFinite(en))throw Error('Nonfinite propagation. Choose direct continuation.');
    if(pred.encode){
      const truth=pred.encode(raw);
      let retained=pred.retained(truth),within=pred.retained(truth,z);
      miss=Math.max(0,sn-retained);projection+=miss;
      floor=pred.readout?Math.max(0,en-within):miss;
      off+=floor;
    }
    frames.push({t,ref:new Float32Array(ref),hat:new Float32Array(hat),rel:Math.sqrt(en/sn),
      projection:Math.sqrt(miss/sn),floor:Math.sqrt(floor/sn),dynamic:Math.sqrt(Math.max(0,en-floor)/sn)});
    if(capturePlain&&pred.readout){
      const plain=crop(mat,pred.plain(z)),f=frames[frames.length-1];
      f.plain=new Float32Array(plain);f.plainRel=Math.sqrt((miss+Math.max(0,en-floor))/sn);
    }
  }
  const archive=mat.mask.byteLength+frames.reduce((v,f)=>v+f.ref.byteLength+(f.hat===f.ref?0:f.hat.byteLength),0);
  const sum=a=>a[0]+a[1]+a[2],err=sum(ee),total=sum(ss);
  return {frames,mask:mat.mask,start,projection:Math.sqrt(projection/total),overall:Math.sqrt(err/total),floor:Math.sqrt(off/total),
    dynamic:Math.sqrt(Math.max(0,err-off)/total),errors:ss.map((s,k)=>s?Math.sqrt(ee[k]/s):null),
    fdMs,predMs:setup+step+decode,setup,step,decode,rank:pred.rank,compression:3*refMat.m/pred.size,archive,method};
}
return {simulate,prepare,block,codec,galerkin};
}
if(typeof module!=='undefined')module.exports=makeEngine(require('./solver'),require('./basis.json'),require('./heads.json'),require('./closure'));
