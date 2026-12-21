// Accumulate small Gram matrices. Training uses future latent targets only in the loss.
const C=require('./solver'),L=require('./latent'),bank=require('./basis.json'),designs=require('./shots'),fs=require('node:fs'),closure=require('./closure');
const dir=process.argv[2]||'cache',order=4,rank=24;
const diff=(u,v)=>u.map((x,i)=>x-v[i]);
function dot(a,b){let s=0;for(let k=0;k<a.length;k++)s+=a[k]*b[k];return s}
function gram(cols,target){
  const s=dot(target,target);
  return cols.map(u=>cols.map(v=>dot(u,v)/s));
}
const stats={order,rank,steps:8,train:[],validation:[]};
for(const set of ['train','validation'])for(const [i,cfg] of designs(set).entries()){
  if(process.argv[3] && i%4!==Number(process.argv[3]))continue;
  const mat=C.medium(cfg),N=3*mat.m,zero=C.vec(N);
  const basis=bank[mat.n]['pod'+rank],code=L.codec(basis);
  const {push,features}=closure(C,mat,code,rank);
  const K=C.operator(mat),f=C.vec(N),data=fs.readFileSync(dir+'/'+set+i+'.bin');
  const fields=new Float64Array(data.buffer,data.byteOffset,data.length/8);
  if(fields.length!==N*16)throw Error('Truncated training data');
  const read=j=>fields.subarray(j*N,(j+1)*N);
  for(let j=0;j<4;j++){
    const u=read(j*4),v=read(j*4+1),tz=code.encode(read(j*4+2)),tv=code.encode(read(j*4+3));
    const a=code.decode(code.encode(u)).slice(),b=code.decode(code.encode(v)).slice();
    const [z0,v0]=push(a,b);
    const Y=[diff(tz,z0)],V=[diff(tv,v0)],U=[diff(u,a)],W=[diff(v,b)];
    const ek=x=>{K(x,f);return code.encode(f)};
    const A=[ek(U[0])];
    features(a,order,h=>{
      const [x,y]=push(h,zero);
      Y.push(x);V.push(y);U.push(h.slice());A.push(ek(h));
    });
    features(b,order,h=>{
      const [x,y]=push(zero,h);
      Y.push(x);V.push(y);W.push(h.slice());
    });
    stats[set].push({shot:i,offset:j*40,Z:gram(Y,tz),V:gram(V,tv),U:gram(U,u),W:gram(W,v),A:gram(A,ek(u))});
  }
  console.log(set,i);
}
fs.writeFileSync(process.argv[3]?('part-'+process.argv[3]+'.json'):'statistics.json',JSON.stringify(stats));
