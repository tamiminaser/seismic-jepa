// Orthographic ray casting of an analytic stratigraphic block. World Z increases down.
// Render triangles are unnecessary. Each pixel has a world-coordinate pick and a rock ID.
const Earth=(()=>{
const bound=(x,a=0,b=1)=>Math.max(a,Math.min(b,x));
const color=h=>[1,3,5].map(i=>parseInt(h.slice(i,i+2),16));
const scale=['#26396e','#2875a6','#28b7b4','#d8dc98','#ef9d43','#b63c46'].map(color);
function paint(v){
  const u=bound(v)*4.9999,i=Math.floor(u);
  return scale[i].map((c,k)=>c+(u-i)*(scale[i+1][k]-c));
}
function colors(c,key){
  let vals=c.rocks.map(r=>r[key]),min=Math.min(...vals),max=Math.max(...vals);
  return c.rocks.map((r,i)=>key==='rock'?color(r.color):paint((vals[i]-min)/(max-min||1)));
}
const defaults=()=>({az:.63,el:.52,zoom:1,view:'cut',top:118/640,xcut:.40,ycut:.57,depth:.89,prop:'rock',focus:9});
function projection(w,h,view){
  const {az,el,zoom}=view,c=Math.cos(az),s=Math.sin(az),e=Math.sin(el),v=Math.cos(el);
  const top=view.view==='bodies'?0:view.top,zc=(1+top)*.5;
  const dx=s*v,dy=-c*v,dz=-e;
  const k=zoom*Math.min(.835*w/(Math.abs(s)+Math.abs(c)),.845*h/((Math.abs(s)+Math.abs(c))*e+v*(1-top)));
  const px=w*.5,py=h*.49;
  const project=(x,y,z)=>[px+k*(c*(x-.5)+s*(y-.5)),py+k*(s*e*(x-.5)-c*e*(y-.5)+v*(z-zc))];
  return {top,zc,dx,dy,dz,k,c,s,e,v,px,py,project};
}
function grid(g,w,h,p,view){
  const grad=g.createLinearGradient(0,0,0,h);
  grad.addColorStop(0,'#0b192b');grad.addColorStop(1,'#142c42');
  g.fillStyle=grad;g.fillRect(0,0,w,h);
  const L=(a,b)=>{g.moveTo(...a);g.lineTo(...b)};
  const f=p.project;
  g.strokeStyle='#739cbc24';g.lineWidth=.9;g.beginPath();
  for(let k=-8;k<=16;k++){
    const x=k/8;L(f(x,-1,1),f(x,2,1));L(f(-1,x,1),f(2,x,1));
  }g.stroke();
  if(view.view==='bodies'){
    g.strokeStyle='#b2cad976';g.beginPath();
    for(let i=0;i<2;i++)for(let j=0;j<2;j++){
      L(f(i,j,0),f(i,j,1));L(f(i,0,j),f(i,1,j));L(f(0,i,j),f(1,i,j));
    }g.stroke();
  }
}
function axes(g,w,h,p,view){
  const f=p.project,ls=bound(w/46,11,17),q=bound(h*.065,14,35);
  const line=(a,b,col)=>{g.strokeStyle=col;g.beginPath();g.moveTo(...a);g.lineTo(...b);g.stroke()};
  g.font='600 '+ls+'px Arial';g.textAlign='center';g.textBaseline='middle';
  const ox=q*1.9,oy=h-1.98*q;
  for(const [u,v,lab,col] of [[p.c,p.s*p.e,'X','#fbbf80'],[p.s,-p.c*p.e,'Y','#70e6d7'],[0,p.v,'Z','#9cc9fa']]){
    g.lineWidth=2;line([ox,oy],[ox+q*u,oy+q*v],col);
    g.fillStyle=col;g.fillText(lab,ox+(q+13)*u,oy+(q+13)*v);
  }
  const x=p.c>=0?1:0,y=p.s>=0?1:0;
  g.lineWidth=1;g.font=ls*.84+'px Arial';g.fillStyle='#b7cde0';g.textAlign='left';
  const pt=z=>{const a=f(x,y,z);a[0]+=8;return a};
  line(pt(p.top),pt(1),'#c6d9e1a0');
  for(let z=Math.ceil(p.top*8);z<=8;z++){
    const [a,b]=pt(z/8);
    line([a,b],[a+(z%2?4:7),b],'#c6d9e1a0');
    if(!(z%2)&&a<w-51)g.fillText((z*80)+' m',a+11,b);
  }
}
function detailGain(meta,x,y,z,grain){
  const t=meta.t;
  let shade=1;
  if(meta.id===9)return .98+.017*Math.sin(79*z+16*y+Math.cos(17*x));
  if(meta.id===2)return .95+.055*Math.cos((y-.133*Math.sin(x*8-.82)-.045*Math.cos(16*x-.34))*112);
  if(meta.id===8)shade=.94+.04*Math.sin(25*x+32*z+6*y);
  else{
    const str=t*74+.45*Math.sin(t*38)+.16*Math.sin(y*16+x*12);
    const val=str-Math.floor(str);
    shade+=.036*Math.cos(str*3.14159)+.022*Math.cos(str*2.7)+.025*Math.cos(93*t);
    if(val<.15)shade-=.16*(1-val/.15);
    if(val>.89)shade+=.043;
  }
  if(meta.fault<.003)shade*=.25+meta.fault*140;
  return shade+grain;
}
function volume(c,view,can,small=false){
  const w=can.width,h=can.height,g=can.getContext('2d'),p=projection(w,h,view);
  grid(g,w,h,p,view);
  const image=g.getImageData(0,0,w,h),pixels=image.data;
  const rock=colors(c,view.prop),geo=geology(c),meta={},salt=geo.salt;
  const {dx,dy,dz,zc,top,px,py,k,s,e,v}=p;
  const invX=1/(dx||1e-14),invY=1/(dy||1e-14),invZ=1/dz;
  const picks=new Float32Array(w*h*3),ids=new Uint8Array(w*h).fill(255);
  const cut=view.view==='cut'||view.view==='voxel',raw=view.view==='voxel',only=view.view==='bodies';
  const map=raw?basinMedium(c).mask:null,n=c.n,r=n+1;
  const left=view.xcut,back=view.ycut,floor=Math.max(top+.01,view.depth);
  const l0=1/k;
  for(let j=0;j<h;j++){
    const Y=(j+.5-py)*l0,oz=zc+Y*v;
    const z0=(top-oz)*invZ,z1=(1-oz)*invZ;
    const bottom=(floor-oz)*invZ;
    for(let i=0;i<w;i++){
      const X=(i+.5-px)*l0;
      const ox=.5+p.c*X+s*e*Y,oy=.5+s*X-p.c*e*Y;
      const x0=-ox*invX,x1=(1-ox)*invX,y0=-oy*invY,y1=(1-oy)*invY;
      const fx=Math.max(x0,x1),fy=Math.max(y0,y1);
      const start=Math.min(fx,fy,z0),end=Math.max(Math.min(x0,x1),Math.min(y0,y1),z1);
      if(end>=start)continue;
      let t=start,side=t===z0?2:t===fx?0:1;
      const atx=ox+t*dx,aty=oy+t*dy,atz=oz+t*dz;
      let inner=false,body=false,saltFace=false;
      if(cut&&atx>=left&&aty<=back&&atz<floor){
        const tx=dx>0?(left-ox)*invX:-Infinity,ty=dy<0?(back-oy)*invY:-Infinity;
        t=Math.max(tx,ty,bottom);
        side=t===bottom?2:t===tx?0:1;
        inner=true;
      }
      if(only)t=end;
      if((inner||only)&&!raw&&c.width&&(inner||view.focus===9)){
        const stop=Math.max(t,end);
        // Intersect the solid salt left in the open corner. Refine the hit by bisection.
        const startSalt=Math.min(start,(.244-oz)*invZ);
        const inc=small?.019:.008;
        for(let u=startSalt;u>=stop;u-=inc){
          const z=oz+u*dz;
          if(salt(ox+u*dx,oy+u*dy,z)>0){
            let a=u,b=Math.min(start,u+inc);
            for(let k=0;k<8;k++){
              const m=(a+b)*.5;
              if(salt(ox+m*dx,oy+m*dy,oz+m*dz)>0)a=m;else b=m;
            }
            t=a;body=true;saltFace=true;break;
          }
        }
      }
      if(only&&view.focus!==9){
        const step=small?.018:.007;
        for(let u=start;u>end;u-=step){
          const z=oz+u*dz;
          if(view.focus===2&&(z<.08||z>.31)||view.focus===5&&(z<.11||z>.91))continue;
          if(geo.sample(ox+u*dx,oy+u*dy,z)===view.focus){
            let a=u,b=Math.min(start,u+step);
            for(let k=0;k<6;k++){
              const mid=(a+b)*.5;
              if(geo.sample(ox+mid*dx,oy+mid*dy,oz+mid*dz)===view.focus)a=mid;else b=mid;
            }
            t=a;body=true;break;
          }
        }
      }
      if((only&&!body)||t<end-1e-8)continue;
      const x=bound(ox+t*dx),y=bound(oy+t*dy),z=bound(oz+t*dz);
      const m=i+j*w;
      const id=raw?map[Math.round(x*n)+r*(Math.round(y*n)+r*Math.round(z*n))]:geo.sample(x,y,z,meta);
      picks[m*3]=x;picks[m*3+1]=y;picks[m*3+2]=z;
      ids[m]=id;
      let shade=side===2?1.07:side===1?.97:.78;
      if(inner&&!body){
        shade*=.98-.12*Math.exp(-24*Math.abs(z-floor))-.12*Math.exp(-23*Math.max(x-left,back-y));
        if(side===2)shade*=.9;
      }
      if(saltFace){
        const d=.0023;
        const u=salt(x-d,y,z)-salt(x+d,y,z),v=salt(x,y-d,z)-salt(x,y+d,z),q=salt(x,y,z-d)-salt(x,y,z+d);
        const norm=Math.hypot(u,v,q)||1;
        const light=(-.3*u-.45*v-.8*q)/norm,rim=bound((u*dx+v*dy+q*dz)/norm);
        shade=.61+.36*light+.18*rim+.13*Math.pow(1-rim,3);
        shade*=.88+.12*smoothStep(.99-z);
      }else if(body)shade=1.09-.34*z;
      if(!raw&&view.prop==='rock'){
        const noise=((((m*982451653)>>>6)%103)/102-.5)*.035;
        shade*=detailGain(meta,x,y,z,noise);
      }
      const base=rock[id],a0=m*4;
      const line=(i>0&&ids[m-1]!==id)||(j>0&&ids[m-w]!==id);
      if(line)shade*=.74;
      for(let f=0;f<3;f++)pixels[a0+f]=base[f]*shade+(saltFace?(f*6):0);
    }
  }
  // Local lighting for isolated sand bodies from their depth gradients.
  if(only&&view.focus!==9){
    for(let i=w+1;i<w*h-w-1;i++)if(ids[i]!==255&&ids[i-1]!==255&&ids[i-w]!==255){
      const d=bound((2*picks[3*i+2]-picks[3*i-1]-picks[3*(i-w)+2])*k,-1,1);
      for(let a=0;a<3;a++)pixels[i*4+a]*=.96-.24*d;
    }
  }
  g.putImageData(image,0,0);axes(g,w,h,p,view);
  function smoothStep(a){return bound(a*6)}
  return {project:p.project,locate:(u,v)=>{
    const i=Math.floor(u*w)+w*Math.floor(v*h);
    return ids[i]==null||ids[i]===255?null:{id:ids[i],xyz:[picks[i*3],picks[i*3+1],picks[i*3+2]]};
  }};
}
function slice(c,view,can,plane,at,flags=true){
  const w=can.width,h=can.height,g=can.getContext('2d'),geo=geology(c),meta={},cols=colors(c,view.prop);
  const im=g.createImageData(w,h),buf=im.data,ids=new Uint8Array(w*h);
  const [u,v]=plane==='xz'?[at[0],at[2]]:plane==='yz'?[at[1],at[2]]:[at[0],at[1]];
  for(let j=0;j<h;j++)for(let i=0;i<w;i++){
    const a=i/(w-1),b=j/(h-1),m=j*w+i;
    const x=plane==='yz'?at[0]:a,y=plane==='xz'?at[1]:plane==='yz'?a:b,z=plane==='xy'?at[2]:b;
    const id=ids[m]=geo.sample(x,y,z,meta);
    const intensity=(view.prop==='rock'?detailGain(meta,x,y,z,0):1)*((i&&ids[m-1]!==id||j&&ids[m-w]!==id)?.68:1);
    for(let q=0;q<3;q++)buf[m*4+q]=intensity*cols[id][q];buf[m*4+3]=255;
  }
  g.putImageData(im,0,0);
  if(flags){
    for(const [col,line] of [['#162d40a8',3],['#fff',1]]){
      g.lineWidth=line;g.strokeStyle=col;g.beginPath();g.moveTo(w*u,0);g.lineTo(w*u,h);g.moveTo(0,h*v);g.lineTo(w,h*v);g.stroke();
    }
    g.beginPath();g.arc(w*u,h*v,5,0,2*Math.PI);g.fillStyle='#ffca49';g.fill();g.strokeStyle='#122839';g.stroke();
  }
}
return {volume,slice,defaults,colors};
})();
