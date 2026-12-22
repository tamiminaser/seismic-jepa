// Time-major, then z (depth), y, x, component. Sample depths start at 64 m.
const NX=48, NY=48, NZ=39, N=NX*NY*NZ, T=70, dim=[NX,NY,NZ];
const at=(x,y,z)=>(z*NY+y)*NX+x;
const xyz=i=>[i%NX,Math.floor(i/NX)%NY,Math.floor(i/(NX*NY))];
const metres=(axis,i)=>(axis===2?i+1:i)*64;
const planeAxes={xz:[0,2,1],yz:[1,2,0],xy:[0,1,2]};
const axisName=['X','Y','Depth'];
const clamp=(a,l,h)=>Math.min(h,Math.max(l,a));
const fmt=v=>!Number.isFinite(v)?'—':Math.abs(v)<1e-30?'0':Math.abs(v)<.001?v.toExponential(2):String(Number(v.toPrecision(4)));
const percent=e=>Number.isFinite(e)?(e*100).toPrecision(3)+'%':'—';
const names=['Ux','Uy','Uz','|u|','∇ · u','|∇ × u|'];
const isPositive=c=>c===3||c===5;
const rocks=['#b2c3ce','#557595','#38c9b2','#9e9187','#a18196','#f6bd69','#90aaa7','#63628b','#aa6857','#f1e7d5'];
function normError(a,b){
  let denom=0,num=0;
  for(let i=0;i<a.length;i++)if(Number.isFinite(a[i])){
    denom+=a[i]*a[i];num+=(b[i]-a[i])**2;
  }
  return denom?Math.sqrt(num/denom):NaN;
}
function nodeValue(u,i,k,c){
  const j=(k*N+i)*3;
  if(c<=2)return u[j+c];
  if(c===3)return Math.sqrt(u[j]**2+u[j+1]**2+u[j+2]**2);
  // Derivatives are central differences on common interior sites only.
  const dx=3,dy=NX*3,dz=NX*NY*3;
  if(i%NX===0||i%NX===NX-1||i%(NX*NY)<NX||i%(NX*NY)>=NX*(NY-1)||i<NX*NY||i>=N-NX*NY)return NaN;
  if(c===4)return (u[j+dx]-u[j-dx]+u[j+dy+1]-u[j-dy+1]+u[j+dz+2]-u[j-dz+2])/128;
  const x=u[j+dy+2]-u[j-dy+2]-(u[j+dz+1]-u[j-dz+1]);
  const y=u[j+dz]-u[j-dz]-(u[j+dx+2]-u[j-dx+2]);
  const z=u[j+dx+1]-u[j-dx+1]-(u[j+dy]-u[j-dy]);
  return Math.sqrt(x*x+y*y+z*z)/128;
}
function makeGroup(a,b){
  const d=new Float32Array(a.length);
  let max=0,err=0;
  for(let i=0;i<a.length;i++){
    d[i]=b[i]-a[i];
    if(!Number.isFinite(a[i]))continue;
    max=Math.max(max,Math.abs(a[i]),Math.abs(b[i]));
    err=Math.max(err,Math.abs(d[i]));
  }
  return {data:[a,b,d],max,err};
}
function frame(u,k,c){
  const a=new Float32Array(N),b=new Float32Array(N),d=new Float32Array(N);
  let max=0,err=0;
  for(let i=0;i<N;i++){
    const av=nodeValue(u[0],i,k,c),bv=nodeValue(u[1],i,k,c);
    a[i]=av;b[i]=bv;d[i]=bv-av;
    if(!Number.isFinite(av))continue;
    max=Math.max(max,Math.abs(av),Math.abs(bv));err=Math.max(err,Math.abs(d[i]));
  }
  return {data:[a,b,d],max,err};
}
// Columns are always X or Y. Rows increase in depth or in Y for a map.
function planeIndex(mode,fixed,col,row){
  if(mode==='xz')return at(col,fixed,row);
  if(mode==='yz')return at(fixed,col,row);
  return at(col,row,fixed);
}
function splitPair(buf){
  if(buf.byteLength!==2*N*T*3*4)throw Error('A complete file must contain two 70-frame vector fields.');
  const u=new Float32Array(buf);
  return [u.subarray(0,u.length/2),u.subarray(u.length/2)];
}
function fieldTrace(u,p,c){
  return u.map(mat=>Float64Array.from({length:mat.length/(N*3)},(_,t)=>nodeValue(mat,at(...p),t,c)));
}
function lut(positive=false){
  const stops=positive?[[9,20,32],[29,93,107],[44,179,173],[255,218,125]]:[[111,219,255],[36,100,195],[10,22,36],[207,63,41],[255,205,116]];
  return Array.from({length:513},(_,i)=>{
    const t=i*(stops.length-1)/512,j=Math.min(stops.length-2,Math.floor(t));
    return stops[j].map((x,c)=>Math.round(x+(t-j)*(stops[j+1][c]-x)));
  });
}
const colors=[lut(),lut(true)];
const rgb=rocks.map(s=>[1,3,5].map(i=>parseInt(s.slice(i,i+2),16)));
