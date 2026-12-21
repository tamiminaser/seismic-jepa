const fs=require('node:fs'),assert=require('node:assert/strict'),{Worker}=require('node:worker_threads');
const page=fs.readFileSync('Wavefield-Refined.html','utf8');
const code=page.match(/<script id="solverCode">([\s\S]*?)<\/script>/)[1];
const appended=page.match(/const code=\$\('solverCode'\).textContent\+'([^']*)'/)[1].replace('\\n','\n');
const adapter=`
const {parentPort}=require('node:worker_threads');
const self={postMessage:(r,t)=>parentPort.postMessage(r,t)};
parentPort.on('message', data=>self.onmessage({data}));`;
const worker=new Worker(adapter+code+appended,{eval:true});
worker.once('message',r=>{
  worker.terminate();
  assert.equal(r.frames.length,41);assert.equal(r.start,128);
  assert.equal(r.frames[14].ref,r.frames[14].hat);
  assert.notEqual(r.frames[17].ref,r.frames[17].hat);
  assert.equal(r.frames[40].hat.length,3*49**3);
  assert.equal(r.mask.length,49**3);
  assert(Math.abs(r.overall-require('./refined-results.json')[0].methods.gal24.overall)<1e-12);
  console.log('Worker and buffer transfer passed');
});
worker.postMessage({c:require('./presets')('basin'),law:'gal24'});
