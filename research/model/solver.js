// Shared by the standalone browser and the numerical regression test.
// Each snapshot is a row-major 191 x 191 interior, with depth increasing down.
function simulate({speed, freq, sx, sz, k}, weights) {
  const N=192, n=N-1, width=N+1, r=speed*.001/5, r2=r*r, step=4;
  const start=step*Math.ceil(1500/freq/step), end=360, frames=[];
  const vec=len=>new Float64Array(len), basis=vec(n*k), trans=vec(n*k);
  for(let i=0;i<n;i++) for(let j=0;j<k;j++)
    trans[j*n+i]=basis[i*k+j]=Math.sqrt(2/N)*Math.sin(Math.PI*(i+1)*(j+1)/N);
  function mul(a,b,m,h,w) {
    const out=vec(m*w);
    for(let i=0;i<m;i++) for(let j=0;j<h;j++) {
      const v=a[i*h+j], off=j*w, row=i*w;
      for(let l=0;l<w;l++) out[row+l]+=v*b[off+l];
    }
    return out;
  }
  const project=p=>mul(mul(trans,p,k,n,n),basis,k,n,k);
  const decode=z=>mul(basis,mul(z,trans,k,k,n),n,k,n);
  const [shear,b,c,w0,w1,w2]=weights;
  const phase=vec(k*k), v=vec(k*k), lam=vec(k);
  for(let i=0;i<k;i++) lam[i]=4*Math.sin(Math.PI*(i+1)/(2*N))**2;
  let u;
  function encode(prev,now) {
    const old=project(prev);
    u=project(now);
    for(let i=0;i<u.length;i++) {
      const q=r*Math.sqrt(lam[i%k]+lam[Math.floor(i/k)]), q2=q*q;
      v[i]=((u[i]-old[i])/q-shear*q*u[i])*(1+b*q2+c*q2*q2);
      phase[i]=q*(w0+w1*q2+w2*q2*q2);
    }
  }
  // Direct forecast. The future reference never enters this function.
  function predict(lag) {
    const z=vec(k*k);
    for(let i=0;i<z.length;i++) z[i]=Math.cos(lag*phase[i])*u[i]+Math.sin(lag*phase[i])*v[i];
    return z;
  }
  let old=vec(width*width), p=vec(width*width), next=vec(width*width);
  function interior(a) {
    const out=vec(n*n);
    for(let z=1;z<N;z++) out.set(a.subarray(z*width+1,z*width+N),(z-1)*n);
    return out;
  }
  let sum=0,err=0,dyn=0;
  for(let t=-start;t<=end;t++) {
    if(t>=0 && t%step===0) {
      const field=interior(p);
      if(t===start) encode(interior(old),field);
      let pred=field, rel=null, max=0, motion=null;
      if(t>start) {
        const z=predict(t-start);
        pred=decode(z);
        const actual=project(field);
        let d=0,a=0,e=0;
        for(let i=0;i<z.length;i++) d+=(actual[i]-z[i])**2;
        for(let i=0;i<field.length;i++){
          a+=field[i]**2;
          e+=(pred[i]-field[i])**2;
        }
        rel=Math.sqrt(e/a); motion=Math.sqrt(d/a); sum+=a; err+=e; dyn+=d;
      }
      for(let i=0;i<field.length;i++) max=Math.max(max,Math.abs(field[i]));
      frames.push({t,ref:new Float32Array(field),hat:new Float32Array(pred),rel,motion,max});
    }
    if(t===end) break;
    for(let z=1;z<N;z++) for(let i=z*width+1;i<z*width+N;i++)
      next[i]=(2-4*r2)*p[i]-old[i]+r2*(p[i-1]+p[i+1]+p[i-width]+p[i+width]);
    if(t<start){
      const a=(Math.PI*freq*t*.001)**2;
      next[sz*width+sx]+=(1-2*a)*Math.exp(-a);
    }
    [old,p,next]=[p,next,old];
  }
  return {frames,start,overall:Math.sqrt(err/sum),dynamics:Math.sqrt(dyn/sum),
          cutoff:Math.sqrt(Math.max(0,err-dyn)/sum)};
}
