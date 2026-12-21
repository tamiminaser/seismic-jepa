// Orthographic, front-to-back volume integration on CPU. X,Y horizontal, Z down.
const bg=[9,21,41], palette=[[174,250,255],[43,205,246],[26,98,192],bg,[165,54,65],[255,118,58],[255,231,163]];
const lut=new Uint8ClampedArray(2049*4);
for(let i=0;i<=2048;i++){
  const v=i/1024-1,a=3+3*Math.sign(v)*Math.pow(Math.abs(v),.82),j=Math.min(5,Math.floor(a));
  for(let c=0;c<3;c++)lut[4*i+c]=palette[j][c]*(1-a+j)+palette[j+1][c]*(a-j);
  lut[4*i+3]=255;
}
const temp=document.createElement('canvas');
function canvas2d(el){
  const rect=el.getBoundingClientRect(),dpr=Math.min(window.devicePixelRatio||1,2);
  const w=Math.round(rect.width*dpr),h=Math.round(rect.height*dpr);
  if(el.width!==w||el.height!==h){el.width=w;el.height=h}
  const ctx=el.getContext('2d');ctx.setTransform(dpr,0,0,dpr,0,0);
  return [ctx,rect.width,rect.height];
}
function blit(el,img,grid=false){
  const [g,w,h]=canvas2d(el);
  if(temp.width!==img.width)temp.width=temp.height=img.width;
  temp.getContext('2d').putImageData(img,0,0);
  g.imageSmoothingEnabled=true;g.imageSmoothingQuality='high';
  const start=grid?.5:0;
  g.drawImage(temp,start,start,img.width-2*start,img.height-2*start,0,0,w,h);
  return [g,w,h];
}
function mark(g,x,y,source,r){
  g.beginPath();
  if(source){
    for(let i=0;i<8;i++){g.moveTo(x,y);g.lineTo(x+r*Math.cos(i*Math.PI/4),y+r*Math.sin(i*Math.PI/4))}
    g.strokeStyle='#091529';g.lineWidth=3.6;g.stroke();g.strokeStyle='white';g.lineWidth=1.7;g.stroke();
  }else{
    g.moveTo(x-r,y-r*.66);g.lineTo(x+r,y-r*.66);g.lineTo(x,y+r);g.closePath();
    g.fillStyle='#ffc850';g.strokeStyle='#10182b';g.lineWidth=1.4;g.fill();g.stroke();
  }
}
function section(el,plane,f,mode){
  const {n,sx,sy,sz}=config,w=n+1,d=w*w;
  const im=temp.getContext('2d').createImageData(w,w),p=im.data;
  const [off,a,b,x,y,z0,src1,src2,src3]=plane==='xz'?[ry*w,1,d,rx,rz,ry,sx,sz,sy]:
     plane==='yz'?[rx,w,d,ry,rz,rx,sy,sz,sx]:[rz*d,1,w,rx,ry,rz,sx,sy,sz];
  const mag=1024/((mode==='diff'?f.emax:f.max)||1);
  for(let v=0;v<w;v++)for(let u=0;u<w;u++){
    const i=off+a*u+b*v,k=4*(v*w+u),B=result.mask[i];
    if(mode==='velocity'){
      p[k]=B?36:18;p[k+1]=B?167:53;p[k+2]=B?165:86;
    }else{
      const val=mode==='diff'||mode==='fixed'?f.hat[i]-f.ref[i]:f[mode][i];
      const c=4*Math.min(2048,Math.max(0,Math.round(1024+mag*val)));
      const tint=B*Math.max(0,1-Math.abs(mag*val)/600);
      p[k]=lut[c]+10*tint;p[k+1]=lut[c+1]+28*tint;p[k+2]=lut[c+2]+29*tint;
      if((u&&B!==result.mask[i-a])||(v&&B!==result.mask[i-b])){
        p[k]+=(129-p[k])*.48;p[k+1]+=(211-p[k+1])*.48;p[k+2]+=(205-p[k+2])*.48;
      }
    }
    p[k+3]=255;
  }
  const [g,W,H]=blit(el,im,true),X=W*x/n,Y=H*y/n;
  g.setLineDash([4,4]);g.strokeStyle='#dceaf38a';g.lineWidth=1;g.beginPath();
  g.moveTo(X,0);g.lineTo(X,H);g.moveTo(0,Y);g.lineTo(W,Y);g.stroke();g.setLineDash([]);
  if(z0===src3)mark(g,W*src1/n,H*src2/n,true,7);
  mark(g,X,Y,false,6);
}
function trilinear(p,i,w,d,x,y,z){
  const a=p[i]+(p[i+1]-p[i])*x;
  const b=p[i+w]+(p[i+w+1]-p[i+w])*x;
  i+=d;
  const c=p[i]+(p[i+1]-p[i])*x;
  const e=p[i+w]+(p[i+w+1]-p[i+w])*x;
  return (a+(b-a)*y)*(1-z)+(c+(e-c)*y)*z;
}
function cube(f){
  const n=config.n,w=n+1,d=w*w,cut=$('view').value==='cut',mode=$('mode').value;
  const size=playing||drag?150:306,zoom=+$('zoom').value/100;
  const ratio=.57*zoom,ca=Math.cos(azimuth),sa=Math.sin(azimuth),ce=Math.cos(elevation),se=Math.sin(elevation);
  const nx=sa*ce,ny=-ca*ce,nz=-se,ux=ca,uy=sa,vx=sa*se,vy=-ca*se,vz=ce;
  const surface=temp.getContext('2d'),ims=maps.map(()=>surface.createImageData(size,size));
  const pixels=ims.map(i=>i.data);
  const p=f.ref,q=f.hat;
  const inv=1/(f.max||1),gain=mode==='auto'&&f.emax>1e-10*f.max?1/f.emax:inv;
  const step=playing||drag?1.0:.59,vel=mode==='velocity';
  const ch=new Float64Array(12);
  const sx=config.sx,sy=config.sy;
  for(let j=0;j<size;j++)for(let i=0;i<size;i++){
    const index=(j*size+i)*4;
    const X=((i+.5)/size-.5)*n/ratio,Y=((j+.5)/size-.5)*n/ratio;
    const ox=n*.5+ux*X+vx*Y,oy=n*.5+uy*X+vy*Y,oz=n*.5+vz*Y;
    const dx=nx||1e-12,dy=ny||1e-12,dz=nz||1e-12;
    const x0=-ox/dx,x1=(n-ox)/dx,y0=-oy/dy,y1=(n-oy)/dy,z0=-oz/dz,z1=(n-oz)/dz;
    const start=Math.min(Math.max(x0,x1),Math.max(y0,y1),Math.max(z0,z1));
    const end=Math.max(Math.min(x0,x1),Math.min(y0,y1),Math.min(z0,z1));
    ch.fill(0);
    for(let t=start-step*.35;t>end;t-=step){
      const x=ox+t*nx,y=oy+t*ny,z=oz+t*nz;
      if(cut&&x>=sx&&y<=sy)continue;
      const xx=Math.min(n-1,x|0),yy=Math.min(n-1,y|0),zz=Math.min(n-1,z|0),idx=xx+w*yy+d*zz;
      const a=trilinear(p,idx,w,d,x-xx,y-yy,z-zz),b=trilinear(q,idx,w,d,x-xx,y-yy,z-zz);
      const vals0=a*inv,vals1=b*inv,vals2=(b-a)*gain;
      if(vel&&ch[11]<.99){
        const B=result.mask[Math.round(x)+w*Math.round(y)+d*Math.round(z)];
        const opa=(1-ch[11])*(B?.36:.004)*step;
        ch[8]+=opa*(B?29:43);ch[9]+=opa*(B?177:102);ch[10]+=opa*(B?176:163);ch[11]+=opa;
      }
      for(let k=0;k<(vel?2:3);k++){
        const v=k===0?vals0:k===1?vals1:vals2,l=k*4,abs=Math.min(1,Math.abs(v));
        if(abs<.037||ch[l+3]>.993)continue;
        const opacity=(1-ch[l+3])*Math.min(.96,step*1.2*abs*abs);
        const color=4*Math.round(1024+Math.sign(v)*1024*Math.min(1,.12+abs*1.26));
        ch[l]+=opacity*lut[color];ch[l+1]+=opacity*lut[color+1];ch[l+2]+=opacity*lut[color+2];ch[l+3]+=opacity;
      }
    }
    for(let k=0;k<3;k++){
      const dst=pixels[k],l=4*k;
      for(let c=0;c<3;c++)dst[index+c]=ch[l+c]+(1-ch[l+3])*bg[c];
      dst[index+3]=255;
    }
  }
  maps.forEach((el,k)=>{
    const [g,W,H]=blit(el,ims[k]);
    const project=(x,y,z)=>[W*(.5+ratio*(ux*(x-.5)+uy*(y-.5))),H*(.5+ratio*(vx*(x-.5)+vy*(y-.5)+vz*(z-.5)))];
    g.strokeStyle='#8eaac458';g.lineWidth=1;g.beginPath();
    for(let axis=0;axis<3;axis++)for(let x=0;x<2;x++)for(let y=0;y<2;y++){
      const a=[x,y];a.splice(axis,0,0);g.moveTo(...project(...a));a[axis]=1;g.lineTo(...project(...a));
    }
    g.stroke();
    mark(g,...project(sx/n,sy/n,config.sz/n),true,6);
    mark(g,...project(rx/n,ry/n,rz/n),false,5.5);
    const L=Math.min(17,W/15),X=L*2,Y=H-L*2;
    g.font='bold 10px Arial';g.textBaseline='middle';g.textAlign='center';
    for(const [x,y,c,label] of [[ux,vx,'#ffac87','X'],[uy,vy,'#7ce6d6','Y'],[0,vz,'#a4bef8','Z']]){
      g.strokeStyle=c;g.fillStyle=c;g.lineWidth=1.3;g.beginPath();g.moveTo(X,Y);g.lineTo(X+x*L,Y+y*L);g.stroke();
      g.fillText(label,X+x*(L+8),Y+y*(L+8));
    }
  });
}
