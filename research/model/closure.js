// Physics features for predicting the part of the fine displacement omitted by D.
// The encoder E = D^T is frozen. Q = I - DE. All terms have zero retained projection.
function buildClosure(core,mat,code,r){
  const {n,a,c,xy,xz,yz}=mat,w=n+1,d=w*w,m=w*d,N=3*m,R=3*r**3;
  const {vec}=core,K=core.operator(mat),inv=vec(N),work=vec(N),low=vec(R),h=vec(N);
  for(let z=1;z<n;z++)for(let y=1;y<n;y++)for(let x=1;x<n;x++){
    const i=x+w*y+d*z;
    inv[i]=.45/(a[i]+a[i+1]+xy[i]+xy[i-w]+xz[i]+xz[i-d]);
    inv[m+i]=.45/(a[i]+a[i+w]+xy[i]+xy[i-1]+yz[i]+yz[i-d]);
    inv[2*m+i]=.45/(c[i]+c[i+d]+xz[i]+xz[i-1]+yz[i]+yz[i-w]);
  }
  function remove(u){
    const p=code.decode(code.encode(u,undefined,3,low));
    for(let i=0;i<N;i++)u[i]-=p[i];
  }
  function features(base,count,emit){
    for(let j=0;j<count;j++){
      K(j===0?base:h,work);
      remove(work);
      for(let i=0;i<N;i++)work[i]*=inv[i];
      remove(work);
      if(j===0){for(let i=0;i<N;i++)h[i]=-work[i]}
      else{for(let i=0;i<N;i++)h[i]-=work[i]}
      emit(h,j);
    }
  }
  function lift(z,weights,out){
    out.set(code.decode(z));
    if(weights.length)features(out,weights.length,(v,j)=>{
      const alpha=weights[j];for(let i=0;i<N;i++)out[i]+=alpha*v[i];
    });
    return out;
  }
  // Same eight 1 ms source-free steps for the physical baseline and the residual branch.
  // Only the re-encoded pair survives the 8 ms interval as a recurrent state.
  const a0=vec(N),a1=vec(N),a2=vec(N);
  function push(u,v,steps=8,oz=vec(R),ov=vec(R)){
    let b=a0,a=a1,c=a2;
    b.set(u);
    for(let i=0;i<N;i++)a[i]=u[i]-v[i];
    for(let j=0;j<steps;j++){
      K(b,c);
      for(let k=0;k<N;k++)c[k]=2*b[k]-a[k]-c[k];
      const t=a;a=b;b=c;c=t;
    }
    code.encode(b,undefined,3,oz);
    for(let i=0;i<N;i++)a[i]=b[i]-a[i];
    code.encode(a,undefined,3,ov);
    return [oz,ov];
  }
  return {lift,push,features,remove};
}
if(typeof module!=='undefined')module.exports=buildClosure;
