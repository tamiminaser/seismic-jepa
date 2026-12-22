'use strict';

// The grid is [z,y,x] = [10,12,12]. Each point is an actual FD or decoded sample.
// Ray casting and slice interpolation share the same camera and interpolation code.
class VolumeView {
  constructor() {
    this.site=[6,6,3];
    this.coordinates=['probeX','probeY','probeZ'];
    this.reset();
    this.drag=null;
    this.hitMaps=[];
    this.coordinates.forEach((id,i)=>{
      $(id).oninput=()=>{stop();this.site[i]=Number($(id).value);wave()};
    });
    $('rendering').onchange=$('markers').onchange=$('cutoff').oninput=()=>wave();
    $('spin').onclick=()=>{this.azimuth+=Math.PI/2;wave()};
    $('resetAngle').onclick=()=>{this.reset();wave()};
    all('#plots canvas').forEach((canvas,j)=>{
      canvas.onpointerdown=e=>{
        if(mode!=='volume'||e.button!==0)return;
        this.drag={x:e.clientX,y:e.clientY,a:this.azimuth,e:this.elevation,moved:false};
        canvas.setPointerCapture(e.pointerId);
      };
      canvas.onpointermove=e=>{
        const d=this.drag;
        if(!d||mode!=='volume')return;
        const x=e.clientX-d.x,y=e.clientY-d.y;
        if(!d.moved&&Math.hypot(x,y)<3)return;
        d.moved=true;
        this.azimuth=d.a+x*.012;
        this.elevation=clamp(d.e-y*.008,.05,1.51);
        if(!this.pending)this.pending=requestAnimationFrame(()=>{
          this.pending=0;
          if(this.drag&&active==='wavefield'&&mode==='volume')wave();
        });
      };
      canvas.onpointerup=e=>{
        const d=this.drag;
        if(!d)return;
        this.drag=null;
        if(d.moved){wave();return}
        const rect=canvas.getBoundingClientRect();
        const i=Math.floor((e.clientX-rect.left)*this.cols/rect.width);
        const k=Math.floor((e.clientY-rect.top)*this.rows/rect.height);
        const hit=this.hitMaps[j][k*this.cols+i];
        if(hit===undefined||hit<0)return;
        stop();this.site=[hit%12,Math.floor(hit/12)%12,Math.floor(hit/144)];wave();
      };
      canvas.onpointercancel=canvas.onlostpointercapture=()=>{
        if(this.drag){this.drag=null;wave()}
      };
    });
  }
  reset(){this.azimuth=.72;this.elevation=.49}
  grid(){return this.site.map((i,j)=>i*8+(j===2?2:0))}
  offset(){const [x,y,z]=this.site;return z*144+y*12+x}
  move(dx,dy,dz){
    const [x,y,z]=this.site;
    this.site=[clamp(x+dx,0,11),clamp(y+dy,0,11),clamp(z+dz,0,9)];
  }
  draw(reference,forecast,scale,gain){
    const planes=$('rendering').value==='slices',threshold=Number($('cutoff').value)/100;
    $('cutoffLabel').hidden=planes;
    $('cutoffVal').textContent=pct(threshold*100,0);
    this.coordinates.forEach((id,i)=>{
      $(id).value=this.site[i];
      $(id+'out').textContent=this.grid()[i]*32+' m';
    });
    $('pickHint').textContent=planes?'Pick a point on a slice or move the three sliders.':'Pick the strongest visible contribution along a ray, or use the sliders.';
    const views=[0,1,2].map(i=>stage('view'+i));
    const {w,h}=views[0];
    const ca=Math.cos(this.azimuth), sa=Math.sin(this.azimuth);
    const ce=Math.cos(this.elevation), se=Math.sin(this.elevation);
    const mag=Math.min((w-22)/16,(h-32)/17.4);
    const cx=w/2,cy=h/2-3;
    const project=([x,y,z])=>[
      cx+mag*(ca*(x-5.5)-sa*(y-5.5)),
      cy+mag*(se*(sa*(x-5.5)+ca*(y-5.5))+ce*(z-4.5))
    ];
    const direction=[ce*sa,ce*ca,-se].map(a=>Math.abs(a)<1.e-9?1.e-9:a);
    const [dx,dy,dz]=direction;
    const resolution=planes?360:this.drag?132:234;
    const cols=this.cols=Math.max(1,Math.min(Math.round(w),resolution));
    const rows=this.rows=Math.max(1,Math.round(cols*h/w));
    const out=views.map(({g})=>g.createImageData(cols,rows));
    const hits=this.hitMaps=out.map(()=>new Int16Array(cols*rows).fill(-1));
    const data=out.map(im=>im.data);
    const trans=new Float64Array(3),pos=new Float64Array(3),neg=new Float64Array(3);
    const weight=new Float64Array(3),values=new Float64Array(3);
    const step=.42;
    const [sx,sy,sz]=this.site;
    for(let r=0;r<rows;r++){
      const b=((r+.5)*h/rows-cy)/mag, oz=4.5+ce*b;
      const z1=-oz/dz,z2=(9-oz)/dz;
      for(let c=0;c<cols;c++){
        const a=((c+.5)*w/cols-cx)/mag, p=r*cols+c;
        const ox=5.5+ca*a+se*sa*b,oy=5.5-sa*a+se*ca*b;
        const x1=-ox/dx,x2=(11-ox)/dx,y1=-oy/dy,y2=(11-oy)/dy;
        const near=Math.min(Math.max(x1,x2),Math.max(y1,y2),Math.max(z1,z2));
        const far=Math.max(Math.min(x1,x2),Math.min(y1,y2),Math.min(z1,z2));
        if(near<far)continue;
        // Cover both ends of each ray. Truncating the last integration
        // segment would produce spurious stripes near strong boundary motion.
        const count=planes?1:Math.max(1,Math.ceil((near-far)/step));
        const spacing=(near-far)/count;
        let first=near-spacing/2;
        if(planes){
          // Display only the nearest intersected plane, even where its amplitude is zero.
          first=-Infinity;
          const tx=(sx-ox)/dx,ty=(sy-oy)/dy,tz=(sz-oz)/dz;
          if(tx<=near+1.e-7&&tx>=far-1.e-7)first=tx;
          if(ty<=near+1.e-7&&ty>=far-1.e-7)first=Math.max(first,ty);
          if(tz<=near+1.e-7&&tz>=far-1.e-7)first=Math.max(first,tz);
          if(!Number.isFinite(first))continue;
        }
        pos.fill(0);neg.fill(0);weight.fill(0);trans.fill(1);
        for(let sample=0;sample<count;sample++){
          const t=first-sample*spacing;
          const x=clamp(ox+t*dx,0,11),y=clamp(oy+t*dy,0,11),z=clamp(oz+t*dz,0,9);
          const i=Math.min(x|0,10),j=Math.min(y|0,10),k=Math.min(z|0,8);
          const f=x-i,g=y-j,h=z-k,ix=k*144+j*12+i;
          const u=(1-f)*(1-g),v=f*(1-g),m=(1-f)*g,n=f*g;
          const A=reference,B=forecast;
          values[0]=((1-h)*(A[ix]*u+A[ix+1]*v+A[ix+12]*m+A[ix+13]*n)
                    +h*(A[ix+144]*u+A[ix+145]*v+A[ix+156]*m+A[ix+157]*n))/scale;
          values[1]=((1-h)*(B[ix]*u+B[ix+1]*v+B[ix+12]*m+B[ix+13]*n)
                    +h*(B[ix+144]*u+B[ix+145]*v+B[ix+156]*m+B[ix+157]*n))/scale;
          values[2]=(values[1]-values[0])*gain;
          for(let j=0;j<3;j++){
            const amplitude=values[j];
            const level=Math.min(1,Math.abs(amplitude));
            const q=planes?1:(level-threshold)/(1-threshold);
            if(q<=0)continue;
            const w=planes?level:trans[j]*q*(.26+.74*q)*(spacing/step);
            trans[j]-=w;
            if(amplitude>=0)pos[j]+=w;else neg[j]+=w;
            if(planes||w>weight[j]){
              weight[j]=w;
              hits[j][p]=Math.round(z)*144+Math.round(y)*12+Math.round(x);
            }
          }
          if(planes)break;
        }
        for(let j=0;j<3;j++){
          const layer=data[j],blue=neg[j],red=pos[j];
          layer[4*p]=249-226*blue-77*red;
          layer[4*p+1]=248-169*blue-195*red;
          layer[4*p+2]=244-99*blue-215*red;
          layer[4*p+3]=255;
        }
      }
    }
    const scratch=document.createElement('canvas');scratch.width=cols;scratch.height=rows;
    const ctx=scratch.getContext('2d');
    for(let j=0;j<3;j++){
      const {g}=views[j];
      ctx.putImageData(out[j],0,0);g.drawImage(scratch,0,0,w,h);
      this.frame(g,w,h,project,direction,planes);
    }
  }
  frame(g,w,h,project,direction,planes){
    const last=[11,11,9];
    for(let i=0;i<3;i++){
      const a=(i+1)%3,b=(i+2)%3;
      for(const va of [0,last[a]])for(const vb of [0,last[b]]){
        const q=[0,0,0];q[a]=va;q[b]=vb;
        const p=project(q);q[i]=last[i];
        const behind=(va>0)!==(direction[a]>0)&&(vb>0)!==(direction[b]>0);
        line(g,...p,...project(q),behind?'#294d621e':'#294d6260',.95,behind?[3,3]:[]);
      }
      if(planes){
        const q=[...this.site];
        const points=[[0,0],[0,last[b]],[last[a],last[b]],[last[a],0]].map(([x,y])=>{
          q[a]=x;q[b]=y;return project(q);
        });
        points.forEach((p,j)=>line(g,...p,...points[(j+1)%4],'#20455b61',.85));
      }
    }
    if($('markers').checked){
      const site=project(this.site),src=project(shot.xyz.map((v,i)=>(v-(i===2?64:0))/256));
      circle(g,...src,5,'#ffffff60',rust);
      circle(g,...site,3.6,ink);
    }
    const origin=project([0,0,0]),base=[w-30,25];
    for(let i=0;i<3;i++){
      const q=[0,0,0];q[i]=1;
      const axis=project(q).map((v,j)=>v-origin[j]),r=Math.hypot(...axis);
      if(r<1)continue;
      const unit=axis.map(v=>v/r);
      line(g,...base,base[0]+unit[0]*13,base[1]+unit[1]*13,ink,1.1);
      label(g,'xyz'[i],base[0]+unit[0]*20,base[1]+unit[1]*20,'center',ink,10,true);
    }
    label(g,sign(time())+' s',9,14,'left',sub,11,true);
    label(g,planes?'3 planes':'12 × 12 × 10',w/2,h-10,'center',sub,11);
  }
}
