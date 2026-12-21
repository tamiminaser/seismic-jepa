// Generate the comparison figure from the app's own volume renderer and benchmark files.
const fs=require('node:fs'),{createCanvas}=require('@napi-rs/canvas');
const stats=require('./benchmark.json').shots,results=require('./results.json').shots;
module.exports=function plot(fields,api){
  const out=createCanvas(1260,888),g=out.getContext('2d'),ink='#112941',muted='#4c6577',teal='#007765',blue='#4269bb';
  const rect=(x,y,w,h,fill)=>{g.fillStyle=fill;g.fillRect(x,y,w,h)};
  function label(t,x,y,size,color=ink,bold=false,align='left'){
    g.textAlign=align;g.fillStyle=color;g.font=(bold?'bold ':'')+size+'px "Liberation Sans"';g.fillText(t,x,y);
  }
  rect(0,0,1260,888,'#f3f6fa');
  label('WAVEFIELD LAB     /     STAGE 6',28,30,15,teal,true);
  label('Can a compressed state forecast the elastic wavefield?',28,68,31,ink,true);
  label('VTI dome    /    14 Hz    /    136 ms',1232,65,17,muted,false,'right');
  for(const [i,k] of ['fd','pred','diff'].entries()){
    const x=28+408*i;
    label(['1 ms finite difference','Learned forecast','Residual'][i],x,112,20,ink,true);
    label(['41³ grid','20³ latent state',fields.gainText.textContent.split(' · ')[0].replace('Residual ','')+' gain'][i],x+388,112,16,muted,false,'right');
    g.drawImage(fields[k],x,125);
  }
  label('Vertical displacement at the same time and camera angle. The residual uses its own gain to reveal small differences.',28,540,17,muted);
  const names={pod16:'Learned 16³',pod20:'Learned 20³',pod24:'Learned 24³',sin20:'Fixed sine 20³',fast:'2 ms FD',fd:'1 ms FD'};
  for(const [j,key] of ['default','channel'].entries()){
    const x=28+j*612,st=stats[key].solvers,rows=results[key].methods;
    rect(x,563,592,274,'#fff');
    label(j?'Curved channel   /   49³':'VTI dome   /   41³',x+16,593,20,ink,true);
    label('Method',x+16,622,15,muted);label('Clock time',x+162,622,15,muted);label('Speed',x+462,622,15,muted,false,'right');label('L₂ error',x+572,622,15,muted,false,'right');
    for(const [i,id] of Object.keys(names).entries()){
      const y=652+i*32,t=st[id],hi=id==='pod20',fill=id.startsWith('pod')?teal:(id==='sin20'?blue:'#63788e');
      if(hi)rect(x+7,y-22,578,31,'#e5f5f0');
      label(names[id],x+16,y,17,hi?teal:ink,hi);
      rect(x+162,y-11,136*t.ms/700,9,fill);
      label(Math.round(t.ms)+' ms',x+382,y,16,ink,hi,'right');
      label(t.speedup.toFixed(2)+'×',x+462,y,16,ink,hi,'right');
      label(id==='fd'?'Reference':(100*rows[id].error).toFixed(2)+'%',x+572,y,16,ink,hi,'right');
    }
  }
  label('Median of five runs after warmup, including encoding and all full-grid reconstructions. Speed is relative to the 1 ms solver.',28,869,16,muted);
  fs.writeFileSync('Stage6-Comparison.png',out.toBuffer('image/png'));
}
