// npm install --no-save @napi-rs/canvas
// node test-interface.js
// Component tests with real 2D canvas surfaces, no browser or network needed.
const fs=require('node:fs'), assert=require('node:assert/strict');
const {createCanvas}=require('@napi-rs/canvas');
const src=fs.readFileSync('Wavefield-Stage5.html','utf8');
const code=[...src.matchAll(/<script[^>]*>([\s\S]*?)<\/script>/g)].map(m=>m[1]).join('\n');
const fields={},css={setProperty(){}}, values={speed:1800,other:2600,freq:18,kind:'dome',size:64,source:'smooth',shot:'default',mode:'auto',time:18,rate:1,view:'cut',sliceMode:'ref',model:'new',grid:'full'};
for(const [,id] of src.matchAll(/ id="(.*?)"/g)) {
  const chart=['trace','trio'].includes(id),w=chart?790:380,h=chart?155:380;
  const ob=fields[id]=['fd','pred','diff','trace','trio','xz','yz','xy'].includes(id)?createCanvas(w,h):{};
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
assert.equal(fields.total.textContent,'0.000209%');
assert.equal(fields.clock.textContent,'136 ms');
assert.equal(fields.stage.textContent,'Forecast +24 ms');
const set=(id,v)=>{fields[id].value=v;(fields[id].onchange||fields[id].oninput)()};
if(process.argv.includes('--plot')){
  const plot=createCanvas(1240,783),g=plot.getContext('2d');
  g.fillStyle='#f4f6f8';g.fillRect(0,0,1240,783);
  g.fillStyle='#142335';g.font='bold 26px Arial';g.fillText('Stage 5    /    3D elastic VTI propagation',28,41);
  g.font='18px Arial';g.fillStyle='#4c6171';g.fillText('41³ nodes     ·     14 Hz     ·     136 ms',915,39);
  ['uz','div','curl'].forEach((key,i)=>{
    set('component',key);
    const x=28+402*i;
    g.fillStyle='#142335';g.font='bold 19px Arial';g.fillText(['Vertical displacement','Divergence','Curl Y'][i],x,86);
    g.drawImage(fields.fd,x,102);
  });
  set('component','uz');
  g.fillStyle='#4c6171';g.font='16px Arial';g.fillText('Reference fields from the VTI dome, each normalized to its own peak. Divergence and curl can each contain multiple modes.',28,511);
  const {measurements:mm}=require('./results.json');
  for(const [j,k1,k2,title] of [[0,'ps','null','P → S test    /    Curl Y'],[1,'sh','sh0','SH test    /    Y displacement']]){
    const x0=28+j*605,mid=662,scale=552/320;
    g.fillStyle='#152638';g.font='bold 19px Arial';g.fillText(title,x0,558);
    g.fillStyle='#147972';g.font='bold 16px Arial';g.textAlign='right';
    g.fillText(j?'Peak shifts 40 ms earlier':(require('./results.json').ratio.toFixed(1)+'× RMS in window'),x0+552,558);g.textAlign='left';
    if(!j){g.fillStyle='#dfece9';g.fillRect(x0+scale*(mm.ps.ms-32),594,64*scale,136)}
    const peak=Math.max(...[k1,k2].flatMap(k=>mm[k].trace.map(row=>Math.abs(row[1]))));
    g.font='14px Arial';
    for(const t of [0,80,160,240,320]){
      g.fillStyle='#d6dce4';g.fillRect(x0+scale*t,594,1,136);g.fillStyle='#556678';g.fillText(t===320?'320 ms':String(t),x0+scale*t-(t===320?36:1),755);
    }
    g.fillStyle='#bec9d5';g.fillRect(x0,mid,552,1);
    for(const [i,k] of [k1,k2].entries()){
      g.strokeStyle=g.fillStyle=i?'#be692e':'#147972';g.lineWidth=i?2:2.6;
      g.fillText(j?(i?'γ = 0':'γ = 0.24'):(i?'No interface':'Flat interface'),x0+135*i,581);
      if(j||!i){
        const t=mm[k].peakFD,y=mid-62*mm[k].trace[t/8][1]/peak;
        g.beginPath();g.arc(x0+scale*t,y,4,0,Math.PI*2);g.fill();
      }
      g.beginPath();for(const row of mm[k].trace)g.lineTo(x0+scale*row[0],mid-62*row[1]/peak);g.stroke();
    }
  }
  fs.writeFileSync('Stage5-Comparison.png',plot.toBuffer('image/png'));
}
fields.next.onclick();assert.equal(api.current(),18);fields.back.onclick();assert.equal(api.current(),17);
fields.play.onclick();scheduled(performance.now()+405);assert(api.current()>17);fields.play.onclick();
fields.replay.onclick();assert.equal(api.current(),0);fields.play.onclick();
fields.time.oninput({target:{value:14}});assert.equal(fields.frameError.textContent,'Input');
fields.next.onclick();assert.equal(fields.stage.textContent,'Forecast +8 ms');
fields.trace.onclick({clientX:46});assert.equal(api.current(),0);
fields.xz.onclick({clientX:95,clientY:95});assert(fields.receiver.textContent.includes('160, 320, 160'));
fields.fd.onpointerdown({pointerId:1,clientX:100,clientY:60});fields.fd.onpointermove({pointerId:1,clientX:160,clientY:80});fields.fd.onpointerup();
set('view','volume');set('zoom',125);fields.camera.onclick();set('mode','velocity');set('mode','fixed');
set('view','yz');fields.pred.onpointerdown({clientX:95,clientY:95});assert(fields.receiver.textContent.includes('160, 160, 160'));
set('model','old');assert.equal(fields.total.textContent,'0.001148%');
set('model','exact');assert.equal(fields.total.textContent,'< 10⁻⁸%');
fields.sh.onclick();assert.equal(fields.clock.textContent,'176 ms');set('angle',90);assert(fields.table.innerHTML.includes('1,460'));
fields.sh0.onclick();assert.equal(fields.clock.textContent,'216 ms');
fields.null.onclick();assert(fields.regionB.hidden);
fields.ps.onclick();assert.equal(fields.component.value,'curl');assert.equal(fields.clock.textContent,'240 ms');
set('component','div');set('sliceMode','diff');set('component','mag');fields.download.onclick();
blob.text().then(csv=>{
  const rows=csv.trim().split('\r\n');
  assert.equal(rows.length,42);
  assert(rows.every(s=>s.split(',').length===rows[0].split(',').length));
  assert.equal(rows[12].split(',')[1],'input');
  assert.equal(rows[13].split(',')[1],'forecast');
  assert(!csv.includes('NaN'));fields.reset.onclick();assert.equal(fields.total.textContent,'0.000209%');
  console.log('Interface tests passed');
});
