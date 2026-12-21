// Exercise the bundled HTML offline with real canvas rendering and simulated inputs.
const fs=require('node:fs'),assert=require('node:assert/strict'),path=require('node:path');
const {createCanvas}=require('@napi-rs/canvas');
const root=path.resolve(__dirname,'../..');
const html=fs.readFileSync(process.argv[2]||path.join(root,'Wavefield-Guided.html'),'utf8');
const ids={},values={};
for(const [_,elem,at] of html.matchAll(/<(\w+) ([^>]*id="[^"]+"[^>]*)>/g)){
 const id=at.match(/id="([^"]+)"/)[1];
 const attr=k=>(at.match(new RegExp(k+'="([^"]+)"'))||[])[1];
 assert(!ids[id]);ids[id]=elem==='canvas'?createCanvas(+attr('width'),+attr('height')):{value:attr('value')||''};
}
const code=html.split('<script>')[1].split('</script>')[0];
const doc={getElementById:k=>ids[k],createElement:()=>createCanvas(10,10)};
for(const [k,v] of Object.entries({shot:JSON.parse(code.split('const data=')[1].split(';\n')[0]).shots,method:'learned_detail',layer:'0',field:'slice',freq:'16'}))ids[k].value=k==='shot'?Object.keys(v)[0]:v;
const runTest=new Function('document',code.replace("grid();load().catch", "grid();void Promise.resolve().catch")+';return {load,grid,show,cube,data,command};');
(async()=>{
 const test=runTest(doc);
 for(const [key,rec] of Object.entries(test.data.shots)){
  ids.shot.value=key;await test.load();
  assert(ids.name.textContent.startsWith(key));test.command();
  assert(ids.cmd.textContent.includes('custom.py'));
  for(const m of Object.keys(rec.metrics)){
   ids.method.value=m;ids.field.value='slice';ids.time.value='29';test.show();
   assert.equal(ids.err.textContent,(rec.metrics[m].volume*100).toFixed(3)+'%');
   ids.field.value='line';ids.time.value='0';test.show();
   assert(ids.timeText.textContent==='0.84 s');
  }
  console.log(key,ids.err.textContent);
 }
 if(test.data.gridLine)for(const f of [0,-1,-2,12,16]){
  ids.freq.value=String(f);test.grid();assert(ids.gridText.textContent.includes('%'));
  if(f<=0){
   const field=['base_fine','base_halfdt','halfdt_fine'][-f];
   for(const k of ['volume','line'])assert(ids.gridText.textContent.includes((test.data.grid[k][field]*100).toFixed(3)+'%'));
  }
 }
 for(const id of ['cube','forecast','trace','diff']){
  const pic=ids[id].toBuffer('image/png');assert(pic.length>1000);
  if(process.env.PREVIEW)fs.writeFileSync(path.join(process.env.PREVIEW,id+'.png'),pic);
 }
})().catch(e=>{console.error(e.message);process.exitCode=1});
