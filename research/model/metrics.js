const C=require('./solver');
function extras(cfg,run){
  const {n}=cfg,w=n+1,d=w*w,m=d*w,id=run.mask;
  const faces=[];
  for(let z=1;z<n;z++)for(let y=1;y<n;y++)for(let x=1;x<n;x++){
    const i=x+w*y+d*z;
    if(id[i]!==id[i+1]||id[i]!==id[i-1]||id[i]!==id[i+w]||id[i]!==id[i-w]||id[i]!==id[i+d]||id[i]!==id[i-d])faces.push(i);
  }
  let contact=0,cRef=0,gather=0,gRef=0;
  for(const f of run.frames)if(f.rel!==null){
    for(let k=0;k<3;k++)for(const i of faces){
      let j=i+k*m;
      cRef+=f.ref[j]**2;contact+=(f.ref[j]-f.hat[j])**2;
    }
    for(let x=1;x<n;x++){
      const j=x+24*w+19*d;
      const a=C.sample(f.ref,j,n,cfg.dx,'uz'),b=C.sample(f.hat,j,n,cfg.dx,'uz');
      gather+=(a-b)**2;gRef+=a*a;
    }
  }
  return {contact:Math.sqrt(contact/cRef),gather:Math.sqrt(gather/gRef),last:run.frames.at(-1).rel,contactNodes:faces.length};
}
module.exports={extras};
