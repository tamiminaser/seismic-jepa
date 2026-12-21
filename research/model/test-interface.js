// npm install --no-save @napi-rs/canvas
// node test-interface.js
// Component tests with real 2D canvas surfaces, no browser or network needed.
const fs=require('node:fs'), assert=require('node:assert/strict');
const {createCanvas}=require('@napi-rs/canvas');
const src=fs.readFileSync('Wavefield-Stage4.html','utf8');
const code=[...src.matchAll(/<script>([\s\S]*?)<\/script>/g)].map(m=>m[1]).join('\n');
const fields={},css={setProperty(){}}, values={speed:1800,other:2600,freq:18,kind:'dome',size:64,source:'smooth',shot:'default',mode:'auto',time:18,rate:1,view:'cut',sliceMode:'ref',model:'new',grid:'full'};
for(const [,id] of src.matchAll(/ id="(.*?)"/g)) {
  const chart=id==='trace',w=chart?790:380,h=chart?155:380;
  const ob=fields[id]=['fd','pred','diff','trace','xz','yz','xy'].includes(id)?createCanvas(w,h):{};
  Object.assign(ob,{value:values[id],min:0,max:30,setPointerCapture(){},style:css,dataset:{},setAttribute(k,v){this[k]=v},
    getBoundingClientRect(){return {width:w,height:h,left:0,top:0}}});
}
const doc={getElementById:id=>fields[id],querySelector:()=>({style:css}),
  createElement:name=>name==='canvas'?createCanvas(1,1):{click(){},remove(){}},
  body:{classList:{add(){},remove(){}},append(){}},addEventListener(){}};
let scheduled,blob;
const fakeUrl={createObjectURL:b=>{blob=b;return 'ok'},revokeObjectURL(){}};
const test=new Function('document','window','URL','cancelAnimationFrame','requestAnimationFrame','setTimeout',
   code+';return {current:()=>frame,getRun:()=>result};');
const api=test(doc,{devicePixelRatio:1,addEventListener(){}},fakeUrl,()=>{},fn=>scheduled=fn,fn=>fn());
assert.equal(fields.total.textContent,'0.00133%');
assert.equal(fields.clock.textContent,'144 ms');
assert.equal(fields.stage.textContent,'Forecast +56 ms');
const set=(id,v)=>{fields[id].value=v;(fields[id].onchange||fields[id].oninput)()};
if(process.argv.includes('--plot')){
  const plot=createCanvas(1240,985),g=plot.getContext('2d');
  g.fillStyle='#f4f6f8';g.fillRect(0,0,1240,985);
  g.fillStyle='#142335';g.font='bold 26px Arial';g.fillText('Stage 4    /    3D acoustic propagation',28,41);
  g.font='18px Arial';g.fillStyle='#4c6171';g.fillText('65³ nodes     ·     18 Hz     ·     144 ms',913,39);
  ['fd','pred','diff','xz','yz','xy'].forEach((name,i)=>{
    const x=28+402*(i%3),y=i<3?0:440;
    g.fillStyle='#142335';g.font='bold 19px Arial';g.fillText(['Finite difference','JEPA-style forecast','Residual · auto gain','X–Z section','Y–Z section','X–Y depth slice'][i],x,86+y);
    g.drawImage(fields[name],x,102+y);
  });
  g.fillStyle='#4c6171';g.font='17px Arial';
  g.fillText('The lower panels show the reference at the receiver crosshair. The white star marks the source when it lies on the section.',28,957);
  fs.writeFileSync('Stage4-Comparison.png',plot.toBuffer('image/png'));
}
fields.next.onclick();assert.equal(api.current(),19);fields.back.onclick();assert.equal(api.current(),18);
fields.play.onclick();scheduled(performance.now()+405);assert(api.current()>18);fields.play.onclick();
fields.replay.onclick();assert.equal(api.current(),0);fields.play.onclick();
fields.time.oninput({target:{value:11}});assert.equal(fields.frameError.textContent,'Input');
fields.next.onclick();assert.equal(fields.stage.textContent,'Forecast +8 ms');
fields.trace.onclick({clientX:46});assert.equal(api.current(),0);
fields.xz.onclick({clientX:95,clientY:95});assert(fields.receiver.textContent.includes('160, 320, 160'));
fields.side.onclick();fields.below.onclick();fields.oblique.onclick();assert(fields.receiver.textContent.includes('440, 440, 400'));
fields.fd.onpointerdown({pointerId:1,clientX:100,clientY:60});fields.fd.onpointermove({pointerId:1,clientX:160,clientY:80});fields.fd.onpointerup();
set('view','volume');set('zoom',125);fields.camera.onclick();set('mode','velocity');set('mode','fixed');
set('view','yz');fields.pred.onpointerdown({clientX:95,clientY:95});assert(fields.receiver.textContent.includes('440, 160, 160'));
fields.error.onclick();assert(fields.table.innerHTML.includes('4.74%'));fields.memory.onclick();assert(fields.table.innerHTML.includes('MiB'));
set('model','old');assert.equal(fields.total.textContent,'0.00250%');
set('model','exact');assert.equal(fields.total.textContent,'< 10⁻⁸%');
set('model','new');set('grid','coarse');assert.equal(fields.total.textContent,'37.52%');
set('grid','matched');assert.equal(fields.total.textContent,'4.74%');
set('size',48);assert.equal(fields.total.textContent,'14.27%');set('shot','side');
set('kind','lens');set('source','point');set('sliceMode','diff');set('x',20);
fields.download.onclick();
blob.text().then(csv=>{
  const rows=csv.trim().split('\r\n');
  assert.equal(rows.length,32);
  assert(rows.every(s=>s.split(',').length===24));
  assert.equal(rows[12].split(',')[1],'input');
  assert.equal(rows[13].split(',')[1],'forecast');
  assert(!csv.includes('NaN'));fields.reset.onclick();assert.equal(fields.total.textContent,'0.00133%');
  console.log('Interface tests passed');
});
