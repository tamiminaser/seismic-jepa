// A reproducible figure made from the application canvases.
const {createCanvas}=require('@napi-rs/canvas'),fs=require('fs'),preset=require('./presets');
module.exports=function plot(f,api){
  const out=createCanvas(1260,951),g=out.getContext('2d'),ink='#11273a',gray='#516a7e',teal='#027964';
  const box=(x,y,w,h,c)=>{g.fillStyle=c;g.fillRect(x,y,w,h)};
  function label(t,x,y,size,color=ink,bold=false,align='left'){
    g.fillStyle=color;g.font=(bold?'bold ':'')+size+'px Arial';g.textAlign=align;g.fillText(t,x,y);
  }
  box(0,0,1260,951,'#f4f7f9');
  label('WAVEFIELD LAB    /    SYNTHETIC VTI MODEL',24,32,15,teal,true);
  label('Faulted salt basin',24,73,35,ink,true);
  label('640 m cube     /     49³ elastic grid     /     12 Hz vertical force',1236,70,18,gray,false,'right');
  g.drawImage(f.earth,24,99,864,560);
  label('Cutaway',46,133,19,'#ffffff',true);
  label('Top at 118 m',46,155,15,'#bacfe0');
  const c=preset('basin');
  box(905,99,331,560,'#ffffff');
  label('Rock unit',925,137,18,ink,true);
  label('Vp0',1139,137,18,ink,true,'right');label('Vs0',1213,137,18,ink,true,'right');
  label('Vertical speeds in m/s',925,161,15,gray);
  for(const [i,r] of c.rocks.entries()){
    const y=201+39*i;
    box(925,y-23,288,1,'#e3ebef');
    box(925,y-12,15,15,r.color);
    label(r.name,950,y,16);
    label(r.speed,1139,y,16,ink,false,'right');
    label(r.vs,1213,y,16,ink,false,'right');
  }
  box(924,583,289,57,'#e5f5f0');
  label('Galerkin 24³ forecast',936,607,15,teal,true);
  label('Vector error   '+f.headline.textContent,936,628,16,ink,true);
  label('Inline  /  Y = 320 m',24,701,18,ink,true);
  label('Reference gather  /  Vertical displacement',274,701,18,ink,true);
  label('47 receivers at 253 m depth',1234,701,16,gray,false,'right');
  g.drawImage(f.earthXZ,24,715,208,208);
  g.drawImage(f.gather,246,711,1000,235);
  fs.writeFileSync('Refined-Preview.png',out.toBuffer('image/png'));
};
