// Orthographic camera in grid units. R points right, D down and K towards the eye.
// Both rendering paths composite the full 3-D sampled fields, not image stacks.
const mid=[23.5,23.5,19], dot=(a,b)=>a[0]*b[0]+a[1]*b[1]+a[2]*b[2];
function camera(w,h,az,el,zoom){
  const c=Math.cos(az),s=Math.sin(az),v=Math.sin(el),u=Math.cos(el);
  const R=[c,s,0],D=[s*v,-c*v,u],K=[s*u,-c*u,-v];
  const unit=Math.min(w/78,h/84)*zoom;
  function project(p){
    const d=p.map((a,i)=>a-mid[i]);
    return [w*.5+unit*dot(R,d),h*.477+unit*dot(D,d)];
  }
  return {w,h,R,D,K,unit,project};
}
const vertexSource='#version 300 es\n'+
'void main(){vec2 p=vec2((gl_VertexID<<1)&2,gl_VertexID&2);gl_Position=vec4(2.*p-1.,0.,1.);}';
const fragmentSource='#version 300 es\n'+String.raw`
precision highp float;
precision highp sampler3D;
out vec4 frag;
uniform vec3 R,D,K,lo,hi;
uniform vec2 size;
uniform float unit,cut,geology;
uniform bool positive,iso;
uniform sampler3D wave;
uniform sampler3D rock;
const vec3 dims=vec3(48.,48.,39.);
vec3 paint(float t) {
  float a=abs(t);
  if(positive)return mix(vec3(.08,.63,.64),vec3(1.,.91,.50),smoothstep(.22,.94,a));
  if(t<0.)return mix(vec3(.08,.37,.92),vec3(.51,.95,1.),smoothstep(.06,.85,a));
  return mix(vec3(.95,.19,.09),vec3(1.,.84,.44),smoothstep(.09,.88,a));
}
void main(){
  vec2 xy=(vec2(gl_FragCoord.x,size.y-gl_FragCoord.y)-size*vec2(.5,.477))/unit;
  vec3 o=R*xy.x+D*xy.y+vec3(24.,24.,19.5);
  vec3 dir=-K;dir+=vec3(1e-7);
  vec3 t0=(lo-o)/dir,t1=(hi-o)/dir;
  vec3 mn=min(t0,t1),mx=max(t0,t1);
  float a=max(max(mn.x,mn.y),mn.z),b=min(min(mx.x,mx.y),mx.z);
  if(a>=b)discard;
  vec4 col=vec4(0.);
  bool inSalt=false;
  float prev=0.;
  vec3 texel=1./dims;
  for(int i=0;i<164;++i){
    float t=a+float(i)*.5+.24;
    if(t>b||col.a>.989)break;
    vec3 p=o+t*dir;
    vec3 uv=p/dims;
    float val=texture(wave,uv).r;
    float amp=abs(val);
    float signal=max(0.,(amp-cut)/(1.-cut));
    if(iso && signal>.0005){
      // First crossing, with the gradient of the selected scalar for relief.
      float fraction=clamp((amp-cut)/max(amp-prev,1e-8),0.,1.);
      vec3 q=uv-dir*(i==0?0.:.5*fraction)/dims;
      vec3 n=vec3(texture(wave,q+vec3(texel.x,0.,0.)).r-texture(wave,q-vec3(texel.x,0.,0.)).r,
                  texture(wave,q+vec3(0.,texel.y,0.)).r-texture(wave,q-vec3(0.,texel.y,0.)).r,
                  texture(wave,q+vec3(0.,0.,texel.z)).r-texture(wave,q-vec3(0.,0.,texel.z)).r);
      n=-sign(val)*n/max(length(n),.00001);
      if(i==0)n=mn.z==a?vec3(0.,0.,sign(K.z)):(mn.y==a?vec3(0.,sign(K.y),0.):vec3(sign(K.x),0.,0.));
      vec3 light=normalize(K-.55*D-.35*R);
      float l=.36+.58*max(0.,dot(n,light))+.15*max(0.,dot(n,K));
      vec3 hue=positive?vec3(.20,.87,.75):(val>0.?vec3(1.,.40,.19):vec3(.18,.64,1.));
      col+=(1.-col.a)*vec4(hue*l,1.);
      break;
    }
    if(signal>.0005){
      vec3 color=paint(val);
      float alpha=min(.8,.46*pow(signal,1.18));
      float shade=clamp(.96+.36*(amp-prev)-t*.004,.70,1.14);
      col+=(1.-col.a)*vec4(color*shade,1.)*alpha;
    }
    prev=amp;
    if(geology>.001){
      vec4 mat=texture(rock,uv);
      bool salt=mat.a>.5;
      if(salt!=inSalt){
        col+=(1.-col.a)*vec4(mat.a>.5?mat.rgb:vec3(.88,.87,.8),1.)*(.52*geology);
      }
      inSalt=salt;
      if(i==0)col+=(1.-col.a)*vec4(mat.rgb,1.)*(.16*geology);
    }
  }
  if(geology>.001){
    vec3 wall=texture(rock,(o+dir*(b-.01))/dims).rgb;
    float lighting=mx.z<=b+.001?.55:(mx.x<=b+.001?.75:.94);
    col+=(1.-col.a)*vec4(wall*lighting,1.)*geology;
  }
  frag=col;
}
`;
function shaderEngine(){
  const el=document.createElement('canvas');
  const gl=el.getContext('webgl2',{antialias:false,alpha:true,premultipliedAlpha:true,preserveDrawingBuffer:true});
  if(!gl||!gl.getExtension('OES_texture_float_linear'))return null;
  const program=gl.createProgram();
  for(const [kind,src] of [[gl.VERTEX_SHADER,vertexSource],[gl.FRAGMENT_SHADER,fragmentSource]]){
    const shader=gl.createShader(kind);
    gl.shaderSource(shader,src);gl.compileShader(shader);
    if(!gl.getShaderParameter(shader,gl.COMPILE_STATUS))throw Error(gl.getShaderInfoLog(shader));
    gl.attachShader(program,shader);
  }
  gl.linkProgram(program);
  if(!gl.getProgramParameter(program,gl.LINK_STATUS))throw Error(gl.getProgramInfoLog(program));
  gl.useProgram(program);
  const uniform=name=>gl.getUniformLocation(program,name);
  for(let i=0;i<2;i++){
    gl.activeTexture(gl.TEXTURE0+i);
    const target=gl.TEXTURE_3D;
    gl.bindTexture(target,gl.createTexture());
    for(const p of [gl.TEXTURE_MIN_FILTER,gl.TEXTURE_MAG_FILTER])gl.texParameteri(target,p,i?gl.NEAREST:gl.LINEAR);
    for(const p of [gl.TEXTURE_WRAP_S,gl.TEXTURE_WRAP_T,gl.TEXTURE_WRAP_R])gl.texParameteri(target,p,gl.CLAMP_TO_EDGE);
    gl.uniform1i(uniform(i?'rock':'wave'),i);
    gl.texStorage3D(target,1,i?gl.RGBA8:gl.R32F,NX,NY,NZ);
  }
  let last=null;
  const values=new Float32Array(N);
  return function(ctx,f,cfg,cam){
    if(gl.isContextLost())return splat(ctx,f,cfg,cam);
    const {w,h,R,D,K,unit}=cam;
    if(el.width!==w||el.height!==h){el.width=w;el.height=h;}
    gl.viewport(0,0,w,h);gl.clearColor(0,0,0,0);gl.clear(gl.COLOR_BUFFER_BIT);
    for(const [id,v] of Object.entries({R,D,K,lo:cfg.lo,hi:cfg.hi}))gl.uniform3fv(uniform(id),v);
    gl.uniform2f(uniform('size'),w,h);
    gl.uniform1f(uniform('unit'),unit);
    gl.uniform1f(uniform('cut'),cfg.cut);
    gl.uniform1f(uniform('geology'),cfg.geo);
    gl.uniform1i(uniform('iso'),cfg.iso?1:0);
    gl.uniform1i(uniform('positive'),cfg.pos?1:0);
    if(last!==cfg.rock){
      const data=new Uint8Array(N*4);
      for(let i=0;i<N;i++){
        const r=cfg.rock[i];
        data.set(rgb[r],4*i);data[4*i+3]=r===9?255:0;
      }
      gl.activeTexture(gl.TEXTURE1);
      gl.texSubImage3D(gl.TEXTURE_3D,0,0,0,0,NX,NY,NZ,gl.RGBA,gl.UNSIGNED_BYTE,data);
      last=cfg.rock;
    }
    for(let i=0;i<N;i++)values[i]=Number.isFinite(f[i])?f[i]/(cfg.lim||1):0;
    gl.activeTexture(gl.TEXTURE0);
    gl.texSubImage3D(gl.TEXTURE_3D,0,0,0,0,NX,NY,NZ,gl.RED,gl.FLOAT,values);
    gl.drawArrays(gl.TRIANGLES,0,3);ctx.drawImage(el,0,0);
  };
}
// GPU-independent fallback. Paint a smooth footprint for each contributing
// sample in back-to-front order, with a material outline at the far walls.
function splat(ctx,f,cfg,cam){
  const {w,h,R,D,K,unit}=cam,{lo,hi,rock,geo}=cfg;
  const canvas=document.createElement('canvas');
  const ratio=Math.min(1,360/w);
  canvas.width=Math.round(w*ratio);canvas.height=Math.round(h*ratio);
  const sc=canvas.getContext('2d'),img=sc.createImageData(canvas.width,canvas.height),pix=img.data;
  const radius=unit*ratio*1.35,pitch=canvas.width;
  const near=K.map((v,i)=>v>=0?hi[i]-1:lo[i]),far=K.map((v,i)=>v>=0?lo[i]:hi[i]-1);
  const order=K.map(v=>v>=0?1:-1);
  const sort=[0,1,2].sort((a,b)=>Math.abs(K[b])-Math.abs(K[a]));
  const [a,b,c]=sort,p=[];
  for(p[a]=far[a];p[a]!==near[a]+order[a];p[a]+=order[a]){
    for(p[b]=far[b];p[b]!==near[b]+order[b];p[b]+=order[b]){
      for(p[c]=far[c];p[c]!==near[c]+order[c];p[c]+=order[c]){
        const id=at(...p),q=f[id]/(cfg.lim||1),s=(Math.abs(q)-cfg.cut)/(1-cfg.cut);
        const wall=p[0]===far[0]||p[1]===far[1]||p[2]===far[2];
        const salt=rock[id]===9&&rock[id-order[a]*[1,NX,NX*NY][a]]!==9;
        if(!(s>0)&&!(geo&&(wall||salt)))continue;
        const tone=cfg.pos?[67+185*q,201,163]:q>0?[255,70+142*q,51+64*q]:[41-79*q,135-111*q,255];
        const color=s>0?tone:rgb[rock[id]],alpha=s>0?Math.min(1,.89*s**1.15):geo*(salt?.32:.53);
        const xy=cam.project(p),cx=xy[0]*ratio,cy=xy[1]*ratio;
        for(let y=Math.max(0,Math.floor(cy-radius));y<=Math.min(canvas.height-1,cy+radius);y++){
          for(let x=Math.max(0,Math.floor(cx-radius));x<=Math.min(pitch-1,cx+radius);x++){
            const m=1-((x-cx)**2+(y-cy)**2)/(radius*radius);
            if(m<=0)continue;
            const j=4*(y*pitch+x),opacity=alpha*m*m,old=pix[j+3]/255*(1-opacity),sum=opacity+old;
            for(let d=0;d<3;d++)pix[j+d]=(color[d]*opacity+pix[j+d]*old)/sum;
            pix[j+3]=255*sum;
          }
        }
      }
    }
  }
  sc.putImageData(img,0,0);ctx.drawImage(canvas,0,0,w,h);
}
let paint3D;
function drawVolume(ctx,field,cfg,cam){
  if(!paint3D){
    try{paint3D=shaderEngine()||splat;}catch(error){console.warn('Using software volume renderer.',error);paint3D=splat;}
  }
  show('surfaceOption',paint3D!==splat);
  paint3D(ctx,field,cfg,cam);
}
function pathLine(ctx,a,b,color,width=1){
  ctx.strokeStyle=color;ctx.lineWidth=width;
  ctx.beginPath();ctx.moveTo(...a);ctx.lineTo(...b);ctx.stroke();
}
function diamond(ctx,x,y,size){
  ctx.save();ctx.translate(x,y);ctx.rotate(Math.PI/4);ctx.fillStyle='#ffd382';ctx.strokeStyle='#271d0d';ctx.lineWidth=1.5;
  ctx.fillRect(-size,-size,2*size,2*size);ctx.strokeRect(-size,-size,2*size,2*size);ctx.restore();
}
function boxAxes(ctx,cam,cfg,source,markers){
  const {w,h,K,project}=cam;
  const min=cfg.lo.map(v=>v-.5),max=cfg.hi.map(v=>v-.5);
  const front=K.map((v,i)=>v>0?max[i]:min[i]);
  const far=K.map((v,i)=>v>0?min[i]:max[i]);
  const lw=w/440;
  ctx.font='500 '+Math.max(16,12*lw)+'px sans-serif';ctx.textBaseline='middle';ctx.textAlign='center';
  for(let i=0;i<3;i++){
    const j=(i+1)%3,k=(i+2)%3;
    for(const y of [min[j],max[j]])for(const z of [min[k],max[k]]){
      const p=[];p[i]=min[i];p[j]=y;p[k]=z;
      const a=project(p);p[i]=max[i];
      const hidden=far[j]===y&&far[k]===z;
      if(hidden)ctx.setLineDash([4*lw,4*lw]);
      pathLine(ctx,a,project(p),hidden?'#6989a851':'#7597b7a6',lw);
      ctx.setLineDash([]);
    }
    const p=front.slice();
    // Put horizontal scales below the block and the depth scale on its left.
    if(i!==2)p[2]=max[2];
    else for(const j of [0,1])p[j]=cam.R[j]>=0?min[j]:max[j];
    p[i]=(min[i]+max[i])*.5;
    const [x,y]=project(p);
    const label=axisName[i]+'  '+metres(i,cfg.lo[i])+'–'+metres(i,cfg.hi[i]-1)+' m';
    ctx.save();ctx.translate(x,y);ctx.rotate(Math.atan2(cam.D[i],cam.R[i]));
    if(cam.R[i]<0)ctx.rotate(Math.PI);
    ctx.fillStyle='#bdd4e8';ctx.shadowColor='#030b15';ctx.shadowBlur=5;
    if((max[i]-min[i])*cam.unit*Math.hypot(cam.R[i],cam.D[i])>ctx.measureText(label).width*.94)
      ctx.fillText(label,0,(i===2?(x<w/2?1:-1):1)*13*lw);
    ctx.restore();
  }
  if(markers){
    const inside=p=>p.every((v,i)=>v>=min[i]&&v<=max[i]);
    for(let i=0;i<96;i+=1){
      const p=[i/2,24,1.5];
      if(!inside(p))continue;
      ctx.fillStyle=i%4?'#74efd486':'#8ffff0';ctx.beginPath();ctx.arc(...project(p),lw*(i%4?1:1.8),0,Math.PI*2);ctx.fill();
    }
    const p=source.map((x,i)=>x/64-(i===2?1:0));
    if(inside(p))diamond(ctx,...project(p),4.8*lw);
  }
}
