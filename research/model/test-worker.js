// Exercise the exact worker payload embedded by the app in a separate Node thread.
const fs=require('node:fs'),assert=require('node:assert/strict'),{Worker}=require('node:worker_threads');
const page=fs.readFileSync('Wavefield-Stage5.html','utf8');
const code=page.match(/<script id="solverCode">([\s\S]*?)<\/script>/)[1];
const appended=page.match(/const code=\$\('solverCode'\).textContent\+'([^']*)'/)[1].replace('\\n','\n');
const adapter=`
const {parentPort}=require('node:worker_threads');
const self={postMessage:(r,t)=>parentPort.postMessage(r,t)};
parentPort.on('message', data=>self.onmessage({data}));`;
const worker=new Worker(adapter+code+appended,{eval:true});
worker.once('message',r=>{
  worker.terminate();
  assert.equal(r.frames.length,41);assert.equal(r.start,112);
  assert.equal(r.frames[14].ref,r.frames[14].hat);
  assert.notEqual(r.frames[15].ref,r.frames[15].hat);
  assert.equal(r.frames[40].hat.length,3*41**3);
  assert.equal(r.mask.length,41**3);
  assert(Math.abs(r.overall-require('./results.json').records.find(r=>r.name==='dome41').error)<1e-12);
  console.log('Worker computation and buffer transfer passed');
});
worker.postMessage({c:require('./presets')('default'),law:require('./model.json').weights});
