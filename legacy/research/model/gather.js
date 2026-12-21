// Time runs down. Use the same receiver coordinates and component as the trace.
function surveyData(){
  const alongX=$('gAxis').value!=='y',key=$('component').value,n=config.n,w=n+1;
  const records=[];
  for(const f of result.frames)for(let j=1;j<n;j++){
    const x=alongX?j:rx,y=alongX?ry:j,i=x+w*(y+w*rz);
    const a=sample(f.ref,i,n,config.dx,key),b=sample(f.hat,i,n,config.dx,key);
    records.push({t:f.t,x,y,z:rz,ref:a,hat:b,diff:b-a});
  }
  return {alongX,key,records};
}
function gather(){
  const {alongX,key,records}=surveyData(),mode=$('gData').value||'ref',n=config.n;
  const [ctx,w,h]=canvas2d($('gather')),left=48,top=23,W=w-60,H=h-44;
  if(W<=0||H<=0)return;
  let e=0,s=0;
  for(const r of records)if(r.t>result.start){e+=r.diff**2;s+=r.ref**2}
  $('gError').textContent='Forecast L₂  '+(s>0?pct(Math.sqrt(e/s)):'—');
  const peak=records.reduce((v,row)=>Math.max(v,mode==='diff'?Math.abs(row.diff):Math.max(Math.abs(row.ref),Math.abs(row.hat))),1e-20);
  const surf=document.createElement('canvas');surf.width=n-1;surf.height=41;
  const g=surf.getContext('2d'),im=g.createImageData(n-1,41);
  records.forEach((row,i)=>{
    const j=4*Math.max(0,Math.min(2048,Math.round(1024+row[mode]*1024/peak)));
    for(let k=0;k<4;k++)im.data[4*i+k]=lut[j+k];
  });
  g.putImageData(im,0,0);ctx.clearRect(0,0,w,h);
  ctx.drawImage(surf,.5,.5,n-2,40,left,top,W,H);
  ctx.font='11px Arial';ctx.fillStyle='#4b657e';ctx.textAlign='right';
  const Y=t=>top+H*t/320,X=j=>left+W*(j-1)/(n-2);
  for(let t=0;t<=320;t+=40)ctx.fillText(t===0?'0 ms':String(t),left-7,Y(t)+4);
  for(let j=0;j<=4;j++){
    const i=1+Math.round(j*(n-2)/4);
    ctx.textAlign=j===4?'right':j===0?'left':'center';
    ctx.fillText(Math.round(i*config.dx)+(j===4?' m':''),X(i),14);
  }
  const x=X(alongX?rx:ry),y=Y(frame*8);
  ctx.strokeStyle='#ffd87a';ctx.lineWidth=1;ctx.beginPath();ctx.moveTo(x,top);ctx.lineTo(x,top+H);ctx.moveTo(left,y);ctx.lineTo(left+W,y);ctx.stroke();
  ctx.setLineDash([3,5]);ctx.strokeStyle='#ffffffc0';ctx.beginPath();ctx.moveTo(left,Y(result.start));ctx.lineTo(left+W,Y(result.start));ctx.stroke();ctx.setLineDash([]);
  ctx.textAlign='center';ctx.fillText((alongX?'X':'Y')+' position (m)',left+W/2,h-4);
  $('gCaption').textContent=labels[key]+' · '+(n-1)+' receivers at '+Math.round(rz*config.dx)+' m depth · '+(alongX?'Y = '+Math.round(ry*config.dx):'X = '+Math.round(rx*config.dx))+' m · ±'+peak.toPrecision(3)+' a.u. · dashed line marks handoff';
}
$('gather').onclick=e=>{
  const b=$('gather').getBoundingClientRect(),n=config.n;
  const j=Math.min(n-1,Math.max(1,1+Math.round((n-2)*(e.clientX-b.left-48)/(b.width-60))));
  if($('gAxis').value==='y')ry=j;else rx=j;
  seek(Math.round(40*(e.clientY-b.top-23)/(b.height-44)));
};
$('gData').onchange=$('gAxis').onchange=gather;
$('gCSV').onclick=()=>{
  const {key,records}=surveyData(),d=config.dx;
  const rows=['time_ms,stage,x_m,y_m,z_m,component,reference,forecast,residual'];
  for(const r of records)rows.push([r.t,r.t<=result.start?'input':'forecast',r.x*d,r.y*d,r.z*d,key,r.ref,r.hat,r.diff].join(','));
  saveBlob(new Blob([rows.join('\r\n')+'\r\n'],{type:'text/csv'}),'Gather-'+key+'.csv');
};
