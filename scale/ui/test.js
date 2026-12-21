// Exercise the standalone HTML in Node, using real canvas rendering and simulated inputs.
const fs=require('node:fs'),assert=require('node:assert/strict'),path=require('node:path');
const {createCanvas}=require('@napi-rs/canvas');
const root=path.resolve(__dirname,'../..');
const html=fs.readFileSync(process.argv[2]||path.join(root,'Wavefield-Guided.html'),'utf8');
const ids={};
for(const [_,elem,at] of html.matchAll(/<(\w+) ([^>]*id="[^"]+"[^>]*)>/g)) {
  const id=at.match(/id="([^"]+)"/)[1];
  const attr=k=>(at.match(new RegExp(k+'="([^"]+)"'))||[])[1];
  assert(!ids[id]);
  const control=ids[id]=elem==='canvas'?createCanvas(+attr('width'),+attr('height')):{value:attr('value')||''};
  control.setAttribute=(k,v)=>{control[k]=v};
  control.querySelectorAll=()=>[...control.innerHTML.matchAll(/data-id="([^"]+)"/g)].map(m=>({
    dataset:{id:m[1]},setAttribute(k,v){this[k]=v}
  }));
  if(elem==='select') Object.defineProperty(control,'innerHTML',{
    set(markup){this.value=(markup.match(/value="([^"]+)"/)||[])[1]}
  });
}
for(const sm of html.matchAll(/<select id="([^"]+)"[^>]*>([\s\S]*?)<\/select>/g)) ids[sm[1]].innerHTML=sm[2];
const code=html.split('<script>')[1].split('</script>')[0];
const doc={getElementById:k=>ids[k],createElement:()=>createCanvas(10,10)};
const test=new Function('document',code+';return {ready,load,grid,show,cube,data,command,csvText,comparisons,relative};')(doc);

async function exercise() {
  await test.ready;
  for(const [key,rec] of Object.entries(test.data.shots)) {
    ids.shot.value=key;
    await test.load();
    assert(ids.name.textContent.startsWith(key));test.command();
    assert(ids.cmd.textContent.includes('custom.py'));
    assert(ids.cmd.textContent.includes('--x '+32*rec.params[4]));
    assert(ids.cmd.textContent.includes('--hz '+rec.params[7]));
    assert.equal(ids.csv.disabled,false);
    for(const layer of [0,1,2,3,4,5,6]) {
      ids.layer.value=String(layer);ids.depth.value=String(layer?79:0);ids.az.value=String(layer?90:-180);test.cube();
      assert(!ids.key.innerHTML.includes('NaN'));
    }
    ids.layer.value='0';ids.depth.value='24';ids.az.value='33';test.cube();
    let locked;
    for(const [m,metrics] of Object.entries(rec.metrics)) {
      ids.method.value=m;ids.field.value='slice';ids.scaling.value='shared';
      for(const t of [0,15,29]) {
        ids.time.value=String(t);test.show();
        assert.equal(ids.err.textContent,(metrics.volume*100).toFixed(3)+'%');
        assert.equal(ids.ferr.textContent,(metrics.curve[t]*100).toFixed(3)+'%');
        const scales=ids.scale.textContent+ids.gain.textContent;
        locked=locked||scales;
        assert.equal(scales,locked,'Gain must stay fixed for this shot and view');
        assert(!/NaN|Infinity/.test(scales));
      }
      ids.scaling.value='raw';test.show();
      assert(ids.gain.textContent.endsWith('×1.0'));
      ids.scaling.value='auto';ids.field.value='line';ids.time.value='0';test.show();
      assert.equal(ids.timeText.textContent,'0.84 s');
      assert(ids.samples.textContent.includes('0.84 s'));
      assert(!/NaN|Infinity/.test(ids.samples.textContent));
      const target={getBoundingClientRect:()=>({left:0,top:0,width:96,height:30})};
      ids.reference.onclick({currentTarget:target,clientX:96,clientY:30});
      assert.equal(ids.timeText.textContent,'2.00 s');assert.equal(ids.rxLabel.textContent,'3040 m');
      ids.step.onclick();assert.equal(ids.timeText.textContent,'0.84 s');
      const lines=test.csvText().split('\n');
      assert.equal(lines.length,2881);
      let diff=0,ref=0;
      lines.slice(1).forEach((row,i)=>{
        const [time,x,y,z,a,b,e]=row.split(',').map(Number);
        assert.equal(time,(840+40*Math.floor(i/96))/1e3);
        assert.equal(x,32*(i%96));assert.equal(y,1536);assert.equal(z,160);
        assert.equal(b-a,e);diff+=e*e;ref+=a*a;
      });
      assert(Math.abs(Math.sqrt(diff/ref)-metrics.line)<1e-8,'Gather score must match exported receiver values');
    }
    console.log(key,'checked',Object.keys(rec.metrics).length,'methods');
  }
  for(const v of test.comparisons) {
    ids.freq.value=v.id;test.grid();assert(ids.gridText.textContent.includes('%'));
    if(v.field) {
      for(const k of ['volume','line']) {
        const recorded=test.data.grid[k][v.field];
        assert(ids.gridText.textContent.includes((recorded*100).toFixed(3)+'%'));
        if(k==='line')assert(Math.abs(recorded-test.relative(v.a.flat(),v.b.flat()))<1e-7);
      }
    } else {
      const expected=test.relative(v.a.flat(),v.b.flat());
      assert(ids.gridText.textContent.includes((expected*100).toFixed(3)+'%'));
    }
  }
  if(test.data.grid&&test.data.local) assert.equal(test.comparisons.length,test.data.domainLines?9:7);
  for(const id of ['cube','forecast','trace','diff']) {
    const pic=ids[id].toBuffer('image/png');assert(pic.length>1000);
    if(process.env.PREVIEW) fs.writeFileSync(path.join(process.env.PREVIEW,id+'.png'),pic);
  }
  console.log('Verified',test.comparisons.length,'grid comparisons');
}
exercise().catch(e=>{console.error(e.stack);process.exitCode=1});
