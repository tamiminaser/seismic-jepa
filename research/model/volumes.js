// Export all three original geological presets independently of the UI.
const fs=require('node:fs'),path=require('node:path'),preset=require('./presets'),{exportGeometry}=require('./solver');
const target=process.argv[2]||'volumes';
fs.mkdirSync(target,{recursive:true});
for(const shot of ['basin','rift','arch']){
  const cfg=preset(shot);
  fs.writeFileSync(path.join(target,shot+'.json'),JSON.stringify(cfg,null,2));
  for(const n of [48,128]){
    const f=fs.openSync(path.join(target,shot+'-'+(n+1)+'.vtk'),'w');
    for(const data of exportGeometry(cfg,n))fs.writeFileSync(f,Buffer.from(data));
    fs.closeSync(f);
  }
}
const rows=['rock_id,rock,hex_color,Vp0_m_s,Vs0_m_s,epsilon,delta,gamma'];
preset('basin').rocks.forEach((r,i)=>rows.push([i,r.name,r.color,r.speed,r.vs,r.eps,r.delta,r.gamma].join(',')));
fs.writeFileSync(path.join(target,'rock-key.csv'),rows.join('\r\n')+'\r\n');
