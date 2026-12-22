// Exercise the actual bundled page, including software rendering, without a GPU.
// Requires Node.js and @napi-rs/canvas. Does not run a solver or need a server.
'use strict';
const fs=require('node:fs'),path=require('node:path'),assert=require('node:assert/strict');
const {createCanvas}=require('@napi-rs/canvas');
const html=fs.readFileSync(path.resolve(__dirname,'../Spatial-Explorer.html'),'utf8');
const code=html.split('<script>')[1].split('</script>')[0];
const ids={};
function element(){
  const attributes={};
  return {dataset:{},style:{},classList:{toggle(){}},hidden:false,append(){},appendChild(){},replaceChildren(){},
    setAttribute(k,v){attributes[k]=v;},getAttribute(k){return attributes[k];},addEventListener(){}};
}
for(const [,tag,attr] of html.matchAll(/<(\w+) ([^>]*id="[^"]+"[^>]*)>/g)){
  const get=k=>(attr.match(new RegExp(k+'="([^"]+)"'))||[])[1];
  const id=get('id');assert(!ids[id]);
  if(tag==='canvas'){
    const canvas=createCanvas(1,1);
    canvas.clientWidth=600;
    canvas.parentElement={getBoundingClientRect:()=>({width:284,height:242})};
    canvas.addEventListener=()=>{};
    ids[id]=canvas;
  }else ids[id]=Object.assign(element(),{value:get('value')||'',max:get('max'),checked:attr.includes('checked'),parentElement:element()});
}
ids.clip.value=-1;ids.field.value='2';ids.rate.value='1';
ids.previewBytes.textContent=html.split('type="application/octet-stream">')[1].split('</script>')[0];
const document={getElementById:id=>ids[id],body:element(),addEventListener(){},createElement(tag){
  if(tag!=='canvas')return element();
  const c=createCanvas(1,1),get=c.getContext.bind(c);
  c.getContext=type=>type==='2d'?get(type):null;
  return c;
}};
let pending;
const api=new Function('document','window','location','requestAnimationFrame',code+
  '\nreturn {planeRows,lineRows,traceRows,frame,at,nodeValue,planeIndex,render,N,archive,splitPair,getPreview:()=>preview};')(
    document,element(),{protocol:'file:'},fn=>{pending=fn;return 1;});
function paint(){if(pending){const run=pending;pending=null;run();}}
const {at,nodeValue,N}=api;
assert.equal(api.getPreview(),true,ids.detail.textContent);
assert.equal(ids.clock.textContent,'0.60 s');
assert.equal(ids.lim0.textContent,ids.lim1.textContent);
assert.equal(ids.lim2.textContent.split(' ')[0],'×11440');
assert.equal(Object.keys(api.archive.cases).length,12);
assert.throws(()=>api.splitPair(new ArrayBuffer(1)));
for(let j=0;j<3;j++)assert(ids['img'+j].toBuffer('image/png').length>1500);
ids.next.onclick();paint();assert.equal(ids.clock.textContent,'0.80 s');
ids.prev.onclick();paint();ids.section.onclick();
for(const [id,rows,expected] of [['xz',48*39,'0.00602%'],['yz',48*39,'0.00590%'],['xy',48*48,'0.00727%']]){
  ids[id].onclick();
  assert.equal(api.planeRows().length,rows+1);
  assert(ids.sectionStats.textContent.includes(expected),ids.sectionStats.textContent);
  assert.deepEqual(api.traceRows()[4].slice(1,6),[1024,1856,384,'0.60','uz']);
}
for(let c=0;c<6;c++){
  ids.field.value=c;ids.field.onchange();
  assert(!ids.probeA.textContent.includes('—'));
  assert.equal(ids.lim0.textContent,ids.lim1.textContent);
}
ids.gain.checked=false;ids.gain.onchange();assert(ids.lim2.textContent.startsWith('×1 '));
ids.gather.onclick();
assert.equal(ids.clock.textContent,'0.60 s');
assert.equal(api.traceRows().length,141);
for(const key of Object.keys(api.archive.cases)){
  ids.shot.value=key;ids.shot.onchange();
  const rows=api.lineRows();
  assert.equal(rows.length,13441);assert.equal(rows[1][0],key);
  assert.deepEqual(rows.at(-1).slice(1,6),[3040,1536,160,'2.00','uz']);
}
ids.shot.value='R1';ids.shot.onchange();ids.section.onclick();
assert.equal(ids.clock.textContent,'0.60 s');
// u=(2x-y,x+3y,4z) in metres has divergence 9 and curl (0,0,2).
const q=new Float32Array(3*N);
for(let z=0;z<39;z++)for(let y=0;y<48;y++)for(let x=0;x<48;x++)
  q.set([(2*x-y)*64,(x+3*y)*64,4*(z+1)*64],3*at(x,y,z));
for(const xyz of [[1,1,1],[46,46,37],[20,13,30]]){
  const i=at(...xyz);
  assert.equal(nodeValue(q,i,0,4),9);assert.equal(nodeValue(q,i,0,5),2);
}
for(const xyz of [[47,10,2],[6,0,9],[1,1,38]])assert(Number.isNaN(nodeValue(q,at(...xyz),0,4)));
console.log('Passed R1 offline preview, three paper sections, six fields, CSV, 12 gathers, synthetic divergence and curl.');
