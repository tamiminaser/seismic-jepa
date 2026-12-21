// Export the model's own ray caster and collocated rock IDs on the solver grid.
const fs=require('fs'),path=require('path'),preset=require('./model/presets'),C=require('./model/solver');
const {createCanvas}=require('@napi-rs/canvas');
const earth=new Function('geology','basinMedium',fs.readFileSync(path.join(__dirname,'model/earth.js'),'utf8')+';return Earth;')(C.geology,C.medium);
const out=path.resolve(__dirname,'..','figures'),volume=createCanvas(1296,840);
const cfg=preset('basin');
earth.volume(cfg,earth.defaults(),volume,false);
fs.writeFileSync(path.join(out,'salt.png'),volume.toBuffer('image/png'));
const views=['basin','rift','arch'].map(k=>{
 const mat=C.medium(preset(k));return Array.from({length:49},(_,z)=>Array.from({length:49},(_,x)=>mat.mask[x+49*(24+49*z)]));
});
fs.writeFileSync(path.join(__dirname,'sections.json'),JSON.stringify({views,rocks:cfg.rocks}));
