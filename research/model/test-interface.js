// Component tests for the actual bundled scripts, using simulated controls and real canvases.
const fs=require('node:fs'),assert=require('node:assert/strict');
const {createCanvas}=require('@napi-rs/canvas');
const src=fs.readFileSync('Wavefield-Stage6.html','utf8');
const scripts=[...src.matchAll(/<script[^>]*>([\s\S]*?)<\/script>/g)].map(m=>m[1]);
const fields={},css={setProperty(){}},values={mode:'auto',time:17,rate:1,view:'cut',sliceMode:'ref',model:'pod20'};
for(const [,id] of src.matchAll(/ id="(.*?)"/g)){
  assert(!fields[id],id);
  const chart=['trace','trio','errorsOverTime'].includes(id),w=chart?790:388,h=chart?155:388;
  const ob=fields[id]=chart||['fd','pred','diff','xz','yz','xy'].includes(id)?createCanvas(w,h):{};
  Object.assign(ob,{value:values[id],min:0,max:40,setPointerCapture(){},style:css,dataset:{},setAttribute(k,v){this[k]=v},
    getBoundingClientRect(){return {width:w,height:h,left:0,top:0}}});
}
fields.solverCode.textContent=scripts[0];
const doc={getElementById:id=>{assert(fields[id],id);return fields[id]},querySelector:()=>({style:css}),querySelectorAll:()=>[],
  createElement:name=>name==='canvas'?createCanvas(1,1):{click(){},remove(){}},
  body:{classList:{add(){},remove(){}},append(){}},addEventListener(){}};
let scheduled,blob;
const fakeUrl={createObjectURL:b=>{blob=b;return 'ok'},revokeObjectURL(){}};
const test=new Function('document','window','URL','cancelAnimationFrame','requestAnimationFrame','setTimeout',
   scripts.join('\n')+';return {current:()=>frame,getRun:()=>result};');
const api=test(doc,{devicePixelRatio:1,addEventListener(){}},fakeUrl,()=>{},fn=>scheduled=fn,fn=>fn());
assert.equal(fields.total.textContent,'11.36%');
assert.equal(fields.clock.textContent,'136 ms');
assert.equal(fields.stage.textContent,'Forecast +24 ms');
const set=(id,v)=>{fields[id].value=v;(fields[id].onchange||fields[id].oninput)()};
if(process.argv.includes('--plot'))require('./plot')(fields,api);
fields.next.onclick();assert.equal(api.current(),18);fields.back.onclick();assert.equal(api.current(),17);
fields.play.onclick();scheduled(performance.now()+405);assert(api.current()>17);fields.play.onclick();
fields.replay.onclick();assert.equal(api.current(),0);fields.play.onclick();
fields.time.oninput({target:{value:14}});assert.equal(fields.frameError.textContent,'Input');
fields.next.onclick();assert.equal(fields.stage.textContent,'Forecast +8 ms');
fields.errorsOverTime.onclick({clientX:765});assert(api.current()>37);
fields.trace.onclick({clientX:46});assert.equal(api.current(),0);
fields.xz.onclick({clientX:97,clientY:97});assert(fields.receiver.textContent.includes('160, 320, 160'));
fields.fd.onpointerdown({pointerId:1,clientX:100,clientY:60});fields.fd.onpointermove({pointerId:1,clientX:160,clientY:80});fields.fd.onpointerup();
set('view','volume');set('zoom',125);fields.camera.onclick();set('mode','velocity');set('mode','fixed');
set('view','yz');fields.pred.onpointerdown({clientX:97,clientY:97});assert(fields.receiver.textContent.includes('160, 160, 160'));
set('benchmark','channel');assert(fields.finding.textContent.includes('5.04%'));
set('model','sin20');assert.equal(fields.total.textContent,'11.78%');
set('model','fast');assert.equal(fields.total.textContent,'0.864%');
fields.channel.onclick();assert.equal(fields.dims.textContent,'49³ → 20³');assert.equal(fields.total.textContent,'5.04%');
fields.ps.onclick();assert.equal(fields.clock.textContent,'240 ms');assert(fields.notice.textContent.includes('spurious'));
set('component','div');set('sliceMode','diff');set('component','mag');fields.download.onclick();
blob.text().then(csv=>{
  const rows=csv.trim().split('\r\n');
  assert.equal(rows.length,42);
  assert(rows.every(s=>s.split(',').length===rows[0].split(',').length));
  assert.equal(rows[12].split(',')[1],'input');
  assert.equal(rows[13].split(',')[1],'forecast');
  assert(!csv.includes('NaN'));fields.reset.onclick();assert.equal(fields.total.textContent,'11.36%');
  console.log('UI, export, rank changes, plotting and controls passed');
});
