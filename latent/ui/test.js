// Pass the finished standalone HTML file, or omit it for an in-memory UI smoke test.
// Requires Node.js and @napi-rs/canvas in the test environment only.
'use strict';
const fs=require('node:fs'),path=require('node:path'),assert=require('node:assert/strict');
const {createCanvas}=require('@napi-rs/canvas');
const file=process.argv[2];
function fixture(){
  const build=(n,fn)=>Array.from({length:n},(_,i)=>fn(i));
  const line=build(2,m=>build(140,j=>build(96,i=>Math.sin(i*.12+j*.17)*(1+.001*m))));
  const slice=build(2,m=>build(70,k=>build(39,j=>build(48,i=>Math.cos(j*.32-i*.06+k*.08)*(1+.001*m)))));
  const r={source:'z',hz:1.6,xyz:[1024,1856,384],y_m:1856,rank:42,line,slice,volume_error:.001,line_error:.001};
  return {cases:{R2:{...r,rank:17,source:'x',hz:1.8},R1:r},names:{z:'Vertical force',x:'X force'}};
}
const source=fs.readFileSync(file||path.join(__dirname,'template.html'),'utf8');
const html=file?source:source.replace('/*PAYLOAD*/',()=>JSON.stringify(fixture()));
assert(!html.includes('/*PAYLOAD*/'),'Build the HTML with a JSON payload first');
assert(!/<script\s+src=|<link\s+rel="stylesheet"/.test(html),'Standalone viewer should be self-contained');
const ids={};
for(const [,tag,attr] of html.matchAll(/<(\w+) ([^>]*id="[^"]+"[^>]*)>/g)){
  const get=k=>(attr.match(new RegExp(k+'="([^"]+)"'))||[])[1];
  const id=get('id');assert(!ids[id]);
  if(tag==='canvas'){
    const c=ids[id]=createCanvas(+get('width'),+get('height'));
    c.getBoundingClientRect=()=>({left:0,top:0,width:c.width/2,height:c.height/2});
  }else ids[id]={value:get('value')||'',checked:attr.includes('checked'),options:[],appendChild(x){this.options.push(x);}};
}
let tick=null,resize=null;
const doc={getElementById:id=>ids[id],createElement:tag=>tag==='canvas'?createCanvas(1,1):{}};
const win={addEventListener(type,fn){if(type==='resize')resize=fn;}};
const code=html.split('<script>')[1].split('</script>')[0];
const ui=new Function('document','window','setInterval','clearInterval',
  code+';return {payload,csvText,rel,pct};')(doc,win,f=>{tick=f;return 1;},()=>{tick=null;});
const keys=Object.keys(ui.payload.cases);
assert(keys.length>0);
assert.deepEqual(ids.caseId.options.map(o=>o.value),keys);
assert.equal(ids.caseId.value,keys.includes('R1')?'R1':keys[0]);
const sameScale=()=>{
  assert.equal(ids.limitA.textContent,ids.limitB.textContent);
  assert.equal(ids.limitC.textContent,ids.limitD.textContent);
  for(const x of Object.values(ids))assert(!/NaN|Infinity|undefined/.test(x.textContent||'') || x===ids.traceErr);
};
for(const key of keys){
  const c=ui.payload.cases[key];
  ids.caseId.value=key;ids.caseId.onchange();
  assert.equal(ids.rank.textContent,c.rank);
  assert.equal(ids.lineErr.textContent,ui.pct(c.line_error));
  assert.equal(ids.volErr.textContent,ui.pct(c.volume_error));
  assert(c.volume_error>=0&&c.line_error>=0&&c.rank>0);
  assert(ids.src.textContent.includes(c.hz+' Hz'));
  assert.equal(c.line.length,2);assert.equal(c.slice.length,2);
  for(const a of c.line)assert(a.length===140&&a.every(r=>r.length===96&&r.every(Number.isFinite)));
  for(const a of c.slice)assert(a.length===70&&a.every(frame=>frame.length===39&&frame.every(r=>r.length===48&&r.every(Number.isFinite))));
  const actual=ui.rel(c.line[0].flat(),c.line[1].flat());
  // Allow for the export precision of waveforms used only for display.
  assert(Math.abs(actual-c.line_error)<2e-6+.001*c.line_error,'Reported error should match embedded gather for '+key);
  ids.gain.checked=true;ids.auto.checked=false;
  ids.time.value='0';ids.time.oninput();sameScale();
  assert.equal(ids.clock.textContent,'-0.76 s');
  const fixed=ids.limitA.textContent;
  ids.back.onclick();assert.equal(ids.clock.textContent,'2.00 s');
  assert.equal(ids.limitA.textContent,fixed);
  ids.next.onclick();assert.equal(ids.time.value,'0');
  ids.station.value='95';ids.station.oninput();assert.equal(ids.xpos.textContent,'3040 m');
  ids.gain.checked=false;ids.gain.onchange();
  for(const key of ['diffGain','gatherGain'])assert(ids[key].textContent.startsWith('×1.00'));
  ids.auto.checked=true;ids.auto.onchange();sameScale();
  ids.g1.onclick({clientX:43,clientY:12});assert.equal(ids.station.value,'0');assert.equal(ids.time.value,'0');
  ids.g2.onclick({clientX:378,clientY:221});assert.equal(ids.station.value,'95');assert.equal(ids.time.value,'69');
  ids.trace.onclick({clientX:53,clientY:80});assert.equal(ids.time.value,'0');
  ids.play.onclick();assert(tick);tick();assert.equal(ids.time.value,'1');
  ids.play.onclick();assert.equal(tick,null);
  const rows=ui.csvText().trim().split('\n');
  assert.equal(rows.length,1+140*96);
  for(const i of [0,95,96,5141,140*96-1]){
    const fields=rows[i+1].split(','),j=Math.floor(i/96),k=i%96;
    assert.equal(fields[0],key);
    const [s,x,y,z,a,b,d]=fields.slice(1).map(Number);
    assert.deepEqual([s,x,y,z],[(j*2-78)/100,k*32,1536,160]);
    assert.deepEqual([a,b,d],[c.line[0][j][k],c.line[1][j][k],b-a]);
  }
}
ids.auto.checked=false;ids.gain.checked=true;
ids.time.value='29';ids.time.oninput();
for(const w of [330,1120]){
  ids.trace.clientWidth=w;resize();
  const pixels=ids.trace.getContext('2d').getImageData(0,0,ids.trace.width,ids.trace.height).data;
  assert(pixels.some(v=>v>0));
}
for(const id of ['s0','s1','s2','g0','g1','g2','trace']){
  const pic=ids[id].toBuffer('image/png');assert(pic.length>1000);
  if(process.env.PREVIEW)fs.writeFileSync(path.join(process.env.PREVIEW,id+'.png'),pic);
}
console.log('Checked '+keys.length+' '+(file?'embedded':'fixture')+' shots, playback, linked cursors, color scales, gathers, sections and CSV.');
