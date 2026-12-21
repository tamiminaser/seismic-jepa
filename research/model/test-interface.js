// Component tests for the actual bundled scripts, using simulated controls and real canvases.
const fs=require('node:fs'),assert=require('node:assert/strict');
const {createCanvas}=require('@napi-rs/canvas');
const src=fs.readFileSync('Wavefield-Guided.html','utf8');
const scripts=[...src.matchAll(/<script[^>]*>([\s\S]*?)<\/script>/g)].map(m=>m[1]);
const fields={},css={setProperty(){}},values={mode:'auto',time:17,rate:1,view:'cut',sliceMode:'ref',model:'pod20'};
for(const [,id] of src.matchAll(/ id="(.*?)"/g)){
  assert(!fields[id],id);
  const chart=['trace','trio','errorsOverTime','gather'].includes(id),w=chart?790:388,h=chart?155:388;
  const ob=fields[id]=chart||['fd','pred','diff','xz','yz','xy','earth','earthXZ','earthYZ','earthXY'].includes(id)?createCanvas(w,h):{};
  Object.assign(ob,{value:values[id],min:0,max:40,setPointerCapture(){},style:css,scrollIntoView(){},dataset:{},setAttribute(k,v){this[k]=v},
    getBoundingClientRect(){return {width:w,height:h,left:0,top:0}}});
}
fields.solverCode.textContent=scripts[0];
Object.defineProperty(fields.rockTable,'innerHTML',{set(s){
 for(const [,k,v] of s.matchAll(/id="(unit[^"]+)".*?value="([^"]*)"/g))fields[k]={value:v};
}});
fields.earth.getBoundingClientRect=()=>({width:864,height:560,left:0,top:0});
fields.gather.getBoundingClientRect=()=>({width:1000,height:235,left:0,top:0});
const doc={getElementById:id=>{assert(fields[id],id);return fields[id]},querySelector:()=>({style:css}),querySelectorAll:()=>[],
  createElement:name=>name==='canvas'?createCanvas(1,1):{click(){},remove(){}},
  body:{classList:{add(){},remove(){}},append(){}},addEventListener(){}};
let scheduled,blob;
const fakeUrl={createObjectURL:b=>{blob=b;return 'ok'},revokeObjectURL(){}};
const test=new Function('document','window','URL','cancelAnimationFrame','requestAnimationFrame','setTimeout',
   scripts.join('\n')+';return {current:()=>frame,getRun:()=>result,loadCase};');
const api=test(doc,{devicePixelRatio:1,addEventListener(){}},fakeUrl,()=>{},fn=>scheduled=fn,fn=>fn());
const set=(id,v)=>{fields[id].value=v;(fields[id].onchange||fields[id].oninput)()};

const rows=require('./guided-results.json');
const expected=(idx,method='guided')=>(rows[idx].methods[method].overall*100).toFixed(2)+'%';
assert.equal(fields.total.textContent,expected(3));
assert.equal(fields.clock.textContent,'176 ms');
assert.equal(fields.dims.textContent,'49³ → 24³');
assert.equal(fields.studio.hidden,false);
assert(fields.domain.textContent.includes('81 × 81 × 65'));
assert(fields.bcPlot.innerHTML.includes('<svg'));
set('bcShot','vertical');set('bcFace','5');assert(fields.bcScore.textContent.includes('17.99%'));
set('bcMode','1');assert(fields.bcTop.innerHTML.includes('<path'));
assert(fields.fullScores.innerHTML.includes(expected(0)));
assert(fields.jepaBars.innerHTML.includes(expected(3,'fixedDetail')));
assert(fields.gError.textContent.includes((100*rows[3].methods.guided.gather).toFixed(2)+'%'));
console.log('Salt shot, plots and interactive boundary comparisons passed');
if(process.argv.includes('--quick'))process.exit(0);
set('jepaMetric','overall');set('caseList',1);fields.loadStudy.onclick();
assert.equal(fields.total.textContent,expected(1));assert.equal(fields.width.value,75);
fields.tryLearned.onclick();assert.equal(fields.total.textContent,expected(1,'learned'));
fields.tryFast.onclick();assert.equal(api.getRun().overall,0);
console.log('Reserved shot, linear readout and direct solver passed');
