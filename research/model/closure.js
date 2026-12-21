// Physics features for predicting the part of the fine displacement omitted by D.
// The encoder E = D^T is frozen. Q = I - DE. All terms have zero retained projection.
function buildClosure(core,mat,code,r){
  const {w,h:height,m,a,c,xy,xz,yz}=mat,d=w*w,N=3*m,R=code.size;
  const {vec}=core,K=core.operator(mat),inv=vec(N),work=vec(N),low=vec(R),h=vec(N);
  for(let z=0;z<height-1;z++)for(let y=1;y<w-1;y++)for(let x=1;x<w-1;x++){
    const i=x+w*y+d*z;
    inv[i]=.45/(a[i]+a[i+1]+xy[i]+xy[i-w]+xz[i]+xz[z?i-d:i]);
    inv[m+i]=.45/(a[i]+a[i+w]+xy[i]+xy[i-1]+yz[i]+yz[z?i-d:i]);
    inv[2*m+i]=.45/(c[i]+c[i+d]+xz[i]+xz[i-1]+yz[i]+yz[i-w]);
  }
  function remove(u){
    const p=code.decode(code.encode(u,low));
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
  const step=core.stepper(mat),a0=vec(N),a1=vec(N),a2=vec(N);
  function push(u,v,steps=8,oz=vec(R),ov=vec(R)){
    let b=a0,a=a1,c=a2;
    b.set(u);
    for(let i=0;i<N;i++)a[i]=u[i]-v[i];
    for(let j=0;j<steps;j++){
      step(a,b,c);
      const t=a;a=b;b=c;c=t;
    }
    code.encode(b,oz);
    for(let i=0;i<N;i++)a[i]=b[i]-a[i];
    code.encode(a,ov);
    return [oz,ov];
  }
  return {lift,push,features,remove};
}
if(typeof module!=='undefined')module.exports=buildClosure;
