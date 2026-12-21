// npm install --no-save @napi-rs/canvas
// node test-interface.js
// Component tests with real 2D canvas surfaces, no browser or network needed.
const fs=require('node:fs'), assert=require('node:assert/strict');
const {createCanvas}=require('@napi-rs/canvas');
const src=fs.readFileSync('Wavefield-Lab.html','utf8');
const code=[...src.matchAll(/<script>([\s\S]*?)<\/script>/g)].map(m=>m[1]).join('\n');
const fields={},css={setProperty(){}}, values={speed:2000,freq:24,modes:48,gain:20,time:40,rate:1,source:'96,96'};
for(const [,id] of src.matchAll(/ id="(.*?)"/g)) {
  const chart=id==='trace',w=chart?790:380,h=chart?155:380;
  const ob=fields[id]=['fd','pred','diff','trace'].includes(id)?createCanvas(w,h):{};
  Object.assign(ob,{value:values[id],min:0,max:90,style:css,dataset:{},setAttribute(k,v){this[k]=v},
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
assert.equal(fields.total.textContent,'3.09%');
assert.equal(fields.clock.textContent,'160 ms');
assert.equal(fields.stage.textContent,'Forecast +96 ms');
assert.equal(fields.frameError.textContent,'2.90%');
if(process.argv.includes('--plot')){
  const plot=createCanvas(1230,534),g=plot.getContext('2d');
  g.fillStyle='#f4f6f8';g.fillRect(0,0,1230,534);
  g.fillStyle='#142335';g.font='bold 26px Arial';g.fillText('2D acoustic propagation',26,40);
  g.font='18px Arial';g.fillStyle='#4c6171';g.fillText('2,000 m/s    ·    24 Hz    ·    160 ms    ·    48 × 48 modes',774,38);
  ['fd','pred','diff'].forEach((name,i)=>{
    const x=25+400*i;
    g.fillStyle='#142335';g.font='bold 19px Arial';g.fillText(['Finite difference','JEPA prediction','Residual  ×20'][i],x,83);
    g.drawImage(fields[name],x,99);
  });
  g.fillStyle='#4c6171';g.font='17px Arial';
  g.fillText('Peak-normalized pressure     /     Cyan is negative, orange is positive.     /     The white star marks the source and the triangle marks the receiver.',25,513);
  fs.writeFileSync('Wavefield-Comparison.png',plot.toBuffer('image/png'));
}
fields.next.onclick();assert.equal(api.current(),41);fields.back.onclick();assert.equal(api.current(),40);
fields.play.onclick();scheduled(performance.now()+405);assert(api.current()>40);fields.play.onclick();
fields.replay.onclick();assert.equal(api.current(),0);fields.play.onclick();
fields.time.oninput({target:{value:16}});assert.equal(fields.frameError.textContent,'Input');
fields.next.onclick();assert.equal(fields.stage.textContent,'Forecast +4 ms');
fields.trace.onclick({clientX:46});assert.equal(api.current(),0);
fields.fd.onclick({clientX:95,clientY:95});assert(fields.receiver.textContent.includes('240 m, z = 240 m'));
fields.modes.value=24;fields.modes.onchange();assert.equal(fields.total.textContent,'51.50%');
fields.freq.value=34;fields.freq.oninput();assert.equal(api.getRun().start,48);
fields.source.value='62,76';fields.source.onchange();assert(fields.sourceLabel.textContent.includes('310 m'));
fields.download.onclick();
blob.text().then(csv=>{
  const rows=csv.trim().split('\r\n');
  assert.equal(rows.length,92);
  assert(rows.every(s=>s.split(',').length===17));
  assert.equal(rows[13].split(',')[1],'input');
  assert.equal(rows[14].split(',')[1],'forecast');
  assert.equal(rows[90].split(',')[12],'240');
  assert(!csv.includes('NaN'));console.log('Interface tests passed');
});
