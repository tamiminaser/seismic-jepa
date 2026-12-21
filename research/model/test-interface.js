// npm install --no-save @napi-rs/canvas
// node test-interface.js
// Component tests with real 2D canvas surfaces, no browser or network needed.
const fs=require('node:fs'), assert=require('node:assert/strict');
const {createCanvas}=require('@napi-rs/canvas');
const src=fs.readFileSync('Wavefield-Stage2.html','utf8');
const code=[...src.matchAll(/<script>([\s\S]*?)<\/script>/g)].map(m=>m[1]).join('\n');
const fields={},css={setProperty(){}}, values={speed:1800,other:2800,depth:112,freq:22,kind:'flat',gain:'auto',time:46,rate:1,place:'receiver',view:'full',model:'new',grid:'full'};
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
assert.equal(fields.total.textContent,'0.0047%');
assert.equal(fields.clock.textContent,'184 ms');
assert.equal(fields.stage.textContent,'Forecast +112 ms');
const set=(id,v)=>{fields[id].value=v;(fields[id].onchange||fields[id].oninput)()};
if(process.argv.includes('--plot')){
  const plot=createCanvas(1240,580),g=plot.getContext('2d');
  g.fillStyle='#f4f6f8';g.fillRect(0,0,1240,580);
  g.fillStyle='#142335';g.font='bold 26px Arial';g.fillText('Stage 2    /    Heterogeneous acoustics',28,41);
  g.font='18px Arial';g.fillStyle='#4c6171';g.fillText('Flat interface     ·     22 Hz     ·     184 ms',905,39);
  ['fd','pred','fd'].forEach((name,i)=>{
    const x=28+402*i;
    if(i===2)set('view','scatter');
    g.fillStyle='#142335';g.font='bold 19px Arial';g.fillText(['Finite difference','JEPA prediction','Scattered reference'][i],x,88);
    g.drawImage(fields[name],x,106);
    g.font='bold 15px Arial';g.fillStyle='#e3eef5';
    g.fillText('A    1,800 m/s',x+14,132);g.fillText('B    2,800 m/s',x+14,470);
  });
  g.fillStyle='#4c6171';g.font='17px Arial';
  g.fillText('The dashed line marks the velocity change. The reflected wave travels upward. The transmitted wave moves faster in B.',28,522);
  g.fillText('The right panel subtracts the uniform A response. Each pressure view uses its reference peak for color scaling.',28,550);
  fs.writeFileSync('Stage2-Comparison.png',plot.toBuffer('image/png'));
  set('view','full');
}
fields.next.onclick();assert.equal(api.current(),47);fields.back.onclick();assert.equal(api.current(),46);
fields.play.onclick();scheduled(performance.now()+405);assert(api.current()>46);fields.play.onclick();
fields.replay.onclick();assert.equal(api.current(),0);fields.play.onclick();
fields.time.oninput({target:{value:18}});assert.equal(fields.frameError.textContent,'Input');
fields.next.onclick();assert.equal(fields.stage.textContent,'Forecast +4 ms');
fields.trace.onclick({clientX:46});assert.equal(api.current(),0);
fields.fd.onclick({clientX:95,clientY:95});assert(fields.receiver.textContent.includes('240 m, z = 240 m'));
fields.upper.onclick();assert(fields.path.textContent.includes('219.6'));
fields.rays.checked=true;fields.rays.onchange();fields.lower.onclick();assert(fields.path.textContent.includes('202.2'));
set('model','old');assert.equal(fields.total.textContent,'0.0023%');
set('model','exact');assert.equal(fields.total.textContent,'< 10⁻⁸%');
set('model','new');
set('grid','coarse');assert.equal(fields.total.textContent,'40.83%');
set('grid','matched');assert.equal(fields.total.textContent,'1.94%');
set('grid','full');set('freq',34);assert.equal(api.getRun().start,48);
for(const k of ['dip','fold','lens']){set('kind',k);assert(fields.rays.disabled)}
set('depth',124);set('view','scatter');set('other',1800);assert.equal(fields.uniform.textContent,'0%');
set('place','source');fields.pred.onclick({clientX:95,clientY:95});assert(fields.sourceLabel.textContent.includes('240 m'));
fields.download.onclick();
blob.text().then(csv=>{
  const rows=csv.trim().split('\r\n');
  assert.equal(rows.length,92);
  assert(rows.every(s=>s.split(',').length===25));
  assert.equal(rows[13].split(',')[1],'input');
  assert.equal(rows[14].split(',')[1],'forecast');
  assert.equal(rows[90].split(',')[13],'240');
  assert(!csv.includes('NaN'));fields.reset.onclick();assert.equal(fields.total.textContent,'0.0047%');
  console.log('Interface tests passed');
});
