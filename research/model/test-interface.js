// npm install --no-save @napi-rs/canvas
// node test-interface.js
// Component tests with real 2D canvas surfaces, no browser or network needed.
const fs=require('node:fs'), assert=require('node:assert/strict');
const {createCanvas}=require('@napi-rs/canvas');
const src=fs.readFileSync('Wavefield-Stage3.html','utf8');
const code=[...src.matchAll(/<script>([\s\S]*?)<\/script>/g)].map(m=>m[1]).join('\n');
const fields={},css={setProperty(){}}, values={speed:2000,other:2600,depth:116,freq:22,kind:'uniform',eps:28,delA:6,epsB:8,delB:2,source:'smooth',time:38,rate:1,place:'receiver',view:'iso',model:'new',grid:'full'};
for(const [,id] of src.matchAll(/ id="(.*?)"/g)) {
  const chart=id==='trace',w=chart?790:380,h=chart?155:380;
  const ob=fields[id]=['fd','pred','diff','trace'].includes(id)?createCanvas(w,h):{};
  Object.assign(ob,{value:values[id],min:0,max:90,style:css,dataset:{},setAttribute(k,v){this[k]=v},
    getBoundingClientRect(){return {width:w,height:h,left:0,top:0}}});
}
const doc={querySelectorAll:()=>[],getElementById:id=>fields[id],querySelector:()=>({style:css}),
  createElement:name=>name==='canvas'?createCanvas(1,1):{click(){},remove(){}},
  body:{classList:{add(){},remove(){}},append(){}},addEventListener(){}};
let scheduled,blob;
const fakeUrl={createObjectURL:b=>{blob=b;return 'ok'},revokeObjectURL(){}};
const test=new Function('document','window','URL','cancelAnimationFrame','requestAnimationFrame','setTimeout',
   code+';return {current:()=>frame,getRun:()=>result};');
const api=test(doc,{devicePixelRatio:1,addEventListener(){}},fakeUrl,()=>{},fn=>scheduled=fn,fn=>fn());
assert.equal(fields.total.textContent,'0.0020%');
assert.equal(fields.clock.textContent,'152 ms');
assert.equal(fields.stage.textContent,'Forecast +80 ms');
assert(fields.dataTable.innerHTML.includes('156 ms'));
const set=(id,v)=>{fields[id].value=v;(fields[id].onchange||fields[id].oninput)()};
if(process.argv.includes('--plot')){
  const plot=createCanvas(1240,642),g=plot.getContext('2d');
  g.fillStyle='#f4f6f8';g.fillRect(0,0,1240,642);
  g.fillStyle='#142335';g.font='bold 26px Arial';g.fillText('Stage 3    /    Directional wave propagation',28,41);
  g.font='18px Arial';g.fillStyle='#4c6171';g.fillText('2,000 m/s vertical    ·    22 Hz    ·    152 ms',852,39);
  ['fd','pred','diff'].forEach((name,i)=>{
    const x=28+402*i;
    g.fillStyle='#142335';g.font='bold 19px Arial';g.fillText(['VTI finite difference','JEPA-style forecast','Isotropic control'][i],x,86);
    g.drawImage(fields[name],x,102);
    g.font='bold 15px Arial';g.fillStyle='#e3eef5';
    g.fillText(i===2?'ε = δ = 0':'ε = 0.28     δ = 0.06',x+14,130);
  });
  g.fillStyle='#142335';g.font='bold 18px Arial';g.fillText('Pressure peaks at 300 m',28,523);
  g.font='16px Arial';g.fillStyle='#4c6171';g.fillText('Vertical and horizontal receivers share the same source and offset.',305,523);
  const start=310,scale=5.05;
  require('./results.json').arrivals.slice(0,3).map((r,j)=>[r.fd,['Horizontal','Oblique  ·  53.1°','Vertical'][j]]).forEach(([ms,label],i)=>{
    const y=558+31*i;
    g.fillStyle='#233b50';g.fillText(label,28,y);
    g.fillStyle='#dfe7ed';g.fillRect(start,y-11,scale*156,10);
    g.fillStyle=i===1?'#277d98':'#087969';g.fillRect(start,y-11,scale*ms,10);
    g.fillStyle='#142335';g.fillText(ms+' ms',start+scale*ms+15,y);
  });
  fs.writeFileSync('Stage3-Comparison.png',plot.toBuffer('image/png'));
}
fields.next.onclick();assert.equal(api.current(),39);fields.back.onclick();assert.equal(api.current(),38);
fields.play.onclick();scheduled(performance.now()+405);assert(api.current()>38);fields.play.onclick();
fields.replay.onclick();assert.equal(api.current(),0);fields.play.onclick();
fields.time.oninput({target:{value:18}});assert.equal(fields.frameError.textContent,'Input');
fields.next.onclick();assert.equal(fields.stage.textContent,'Forecast +4 ms');
fields.trace.onclick({clientX:46});assert.equal(api.current(),0);
fields.fd.onclick({clientX:95,clientY:95});assert(fields.receiver.textContent.includes('240 m, z = 240 m'));
fields.east.onclick();assert(fields.path.textContent.includes('120.1'));
fields.rays.checked=true;fields.rays.onchange();fields.down.onclick();assert(fields.path.textContent.includes('150.0'));
fields.diagonal.onclick();assert(fields.path.textContent.includes('137.0'));
fields.elliptic.onclick();assert(fields.path.textContent.includes('131.6'));
fields.isotropic.onclick();assert(api.getRun().iso<1e-10);fields.reset.onclick();
set('model','old');assert.equal(fields.total.textContent,'0.0047%');
set('model','exact');assert.equal(fields.total.textContent,'< 10⁻⁸%');
set('model','new');set('grid','coarse');assert.equal(fields.total.textContent,'28.59%');
set('grid','matched');assert.equal(fields.total.textContent,'0.558%');
set('source','qp');assert(api.getRun().overall<.02);set('source','point');assert(fields.notice.textContent.includes('High forecast error'));
set('freq',34);assert.equal(api.getRun().start,48);
for(const k of ['flat','dip','fold','lens']){set('kind',k);assert(fields.rays.disabled)}
set('depth',124);set('view','res');set('eps',2);assert.equal(+fields.delA.value,2);
set('place','source');fields.pred.onclick({clientX:95,clientY:95});assert(fields.sourceLabel.textContent.includes('240 m'));
fields.download.onclick();
blob.text().then(csv=>{
  const rows=csv.trim().split('\r\n');
  assert.equal(rows.length,92);
  assert(rows.every(s=>s.split(',').length===28));
  assert.equal(rows[13].split(',')[1],'input');
  assert.equal(rows[14].split(',')[1],'forecast');
  assert.equal(rows[90].split(',')[16],'240');
  assert(!csv.includes('NaN'));fields.reset.onclick();assert.equal(fields.total.textContent,'0.0020%');
  console.log('Interface tests passed');
});
