// Pipe 20 displacement triplets per training shot into the fit.
const fs=require('node:fs'),{medium,context,reference}=require('./solver');
for(const cfg of JSON.parse(fs.readFileSync(0,'utf8'))){
  const mat=medium(cfg),ctx=context(cfg,mat),next=reference(mat,ctx);
  for(let i=0;i<20;i++){
    const bytes=Buffer.from(new Float32Array(require("./solver").crop(mat,next())).buffer);
    let p=0;
    while(p<bytes.length)p+=fs.writeSync(1,bytes,p,bytes.length-p);
  }
}
