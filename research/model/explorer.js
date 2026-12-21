// Basin workspace. A change of view never changes the medium or the wavefield.
const basinNames={basin:'Salt basin',rift:'Faulted basin',arch:'Folded trap'};
const units=['speed','vs','eps','delta','gamma'];
const geomKnobs=['throwM','width','relief','channelWidth'],clipKnobs=['top','xcut','ycut','depth'];
let layout=basinSetup(),scenario='basin',earthCfg=null,eye=Earth.defaults(),hitmap=null,geoDrag=null,planeMemo='',renderRequest=0,geoPending=false;
const rockValues=['speed','vs','eps','delta','gamma'];
const sceneIDs={cutBlock:'cut',solidBlock:'block',bodyBlock:'bodies',cellBlock:'voxel'};
const pixelRatio=()=>Math.max(1,Math.min(1.7,window.devicePixelRatio||1));
function resetEarth(id){
  layout=basinSetup(id);scenario=id;eye=Earth.defaults();planeMemo='';
  if(!layout.width)eye.focus=5;
  $('bodyChoice').value=eye.focus;$('earthProp').value='rock';
  $('gData').value='ref';$('gAxis').value='x';
  for(const k of geomKnobs){$(k).value=layout[k];geoOutput(k)}
  restoreClip();rockEditor();
}
function geoOutput(k){$(k+'Out').textContent=$(k).value+' m';fill($(k))}
function restoreClip(){
  for(const k of clipKnobs){$(k).value=Math.round(eye[k]*640);eye[k]=+$(k).value/640;geoOutput(k)}
}
function rockEditor(){
  $('rockTable').innerHTML='<table><thead><tr><th>Rock ID</th><th>Vₚ₀</th><th>Vₛ₀</th><th>ε</th><th>δ</th><th>γ</th></tr></thead><tbody>'+layout.rocks.map((q,i)=>'<tr><td><span class="rockEntry"><i class="dotRock" style="background:'+q.color+'"></i>'+i+' · '+q.name+'</span></td>'+rockValues.map((key,j)=>'<td><input type="number" id="unit'+i+key+'" aria-label="'+q.name+' '+key+'" step="'+(j<2?25:.01)+'" value="'+q[key]+'"></td>').join('')+'</tr>').join('')+'</tbody></table>';
  $('rockAlert').textContent='';
}
$('applyRocks').onclick=()=>{
  const rows=layout.rocks.map((q,i)=>({...q,...Object.fromEntries(rockValues.map(k=>[k,$('unit'+i+k).value.trim()===''?NaN:+$('unit'+i+k).value]))}));
  try{
    for(const q of rows){
      if(rockValues.some(k=>!Number.isFinite(q[k]))||q.vs<400||q.speed>6000||q.speed<=q.vs)
        throw Error('Check '+q.name+'. Enter valid numbers with 400 ≤ Vₛ₀ < Vₚ₀ ≤ 6000 m/s.');
      try{tensor(q.speed,q.vs,q.eps,q.delta,q.gamma,earthCfg.dx)}catch(e){throw Error(q.name+' · '+e.message)}
    }
    basinMaterials({...earthCfg,rocks:rows});
    layout.rocks=rows;active='custom';compute();$('rockAlert').textContent='Properties applied.';
  }catch(e){$('rockAlert').textContent=e.message}
};
function studio(c){
  const basin=c.kind==='basin';
  $('studio').hidden=!basin;$('regionA').hidden=basin;$('regionB').hidden=basin||c.kind==='uniform';
  $('iso').hidden=basin;
  $('topTitle').textContent=basin?'3D basin model':'3D elastic forecasting';
  $('oldLabel').textContent=basin?'Other shots':'Experiments';
  if(!basin){earthCfg=null;return}
  earthCfg=c;planeMemo='';geoPending=true;
  $('geoName').textContent=active==='custom'?'Custom basin':basinNames[scenario];
  $('gridStamp').textContent=(c.n+1)+'³ grid  ·  '+c.dx.toFixed(1)+' m spacing';
  $('bodyChoice').value=eye.focus;
  rockKey();paintEarth();earthPlanes(true);
}
function rockKey(){
  if(!earthCfg)return;
  const k=eye.prop;
  if(k==='rock'){
    $('rockKey').innerHTML=earthCfg.rocks.map(q=>'<span class="rockEntry"><i class="dotRock" style="background:'+q.color+'"></i>'+q.name+'</span>').join('');
  }else{
    const vals=earthCfg.rocks.map(q=>q[k]),unit=['speed','vs'].includes(k)?' m/s':'';
    $('rockKey').innerHTML='<span>'+Math.min(...vals)+unit+'</span><i class="rockScale"></i><span>'+Math.max(...vals)+unit+'</span><span>Surface brightness shows orientation.</span>';
  }
}
function paintEarth(light=false){
  if(!earthCfg)return;
  const can=$('earth'),rect=can.getBoundingClientRect(),fac=light?Math.min(1,360/rect.width):Math.min(pixelRatio(),1450/rect.width);
  can.width=Math.max(1,Math.round(rect.width*fac));can.height=Math.max(1,Math.round(rect.height*fac));
  hitmap=Earth.volume(earthCfg,eye,can,light);
  for(const [id,mode] of Object.entries(sceneIDs))$(id).setAttribute('aria-pressed',String(mode===eye.view));
  const only=eye.view==='bodies',full=eye.view==='block';
  $('bodyChoice').hidden=!only;
  for(const k of clipKnobs)$(k).disabled=only||(full&&k!=='top');
  let help=eye.view==='voxel'?'Nearest solver samples. Salt is clipped with the other rocks.':
    only?'Isolated body · drag to rotate.':eye.view==='cut'?'Salt stays visible in the cut.':'Full block at the selected top depth.';
  if(only&&((eye.focus===9&&!earthCfg.width)||(eye.focus===2&&!earthCfg.channelWidth)))help='This body has zero width in the current model.';
  $('readRock').textContent=help+'  Scroll to zoom. Click a surface to move the receiver.';
}
function scheduleEarth(){
  if(renderRequest)cancelAnimationFrame(renderRequest);
  renderRequest=requestAnimationFrame(()=>{renderRequest=0;paintEarth(true)});
}
function settleEarth(){
  if(renderRequest)cancelAnimationFrame(renderRequest);
  renderRequest=0;paintEarth();
}
function earthPlanes(force=false){
  if(!earthCfg)return;
  const n=earthCfg.n,coords=[rx,ry,rz].map(z=>Math.min(n-1,Math.max(1,Math.round(z*n/receiverGrid))));
  const where=coords.map(t=>t/n),stamp=coords.join('-')+eye.prop;
  if(!force&&stamp===planeMemo)return;
  planeMemo=stamp;
  for(const [plane,axis,idx] of [['XZ','Y',1],['YZ','X',0],['XY','Z',2]]){
    const can=$('earth'+plane),size=Math.max(1,Math.round(can.getBoundingClientRect().width*pixelRatio()));
    can.width=can.height=size;Earth.slice(earthCfg,eye,can,plane.toLowerCase(),where);
    const s=$('geo'+axis);s.max=n-1;s.value=coords[idx];fill(s);
    $('geo'+axis+'Val').textContent=axis+' = '+Math.round(640*where[idx])+' m';
  }
  const id=geology(earthCfg).sample(...where),q=earthCfg.rocks[id];
  $('geoAt').textContent='Receiver · '+q.name+'   /   Vₚ₀ '+fmt(q.speed)+' m/s   /   Vₛ₀ '+fmt(q.vs)+' m/s';
}
function pointEarth(e){
  const rect=$('earth').getBoundingClientRect();
  return hitmap&&hitmap.locate((e.clientX-rect.left)/rect.width,(e.clientY-rect.top)/rect.height);
}
function moveEarth(xyz){
  if(!earthCfg)return;
  const n=earthCfg.n;
  [rx,ry,rz]=xyz.map(v=>Math.max(1,Math.min(n-1,Math.round(v*n))));
  receiverGrid=n;earthPlanes();
  if(!geoPending&&config&&config.kind==='basin')show(frame);
}
for(const [key,view] of Object.entries(sceneIDs))$(key).onclick=()=>{eye.view=view;settleEarth()};
$('bodyChoice').onchange=()=>{eye.focus=+$('bodyChoice').value;settleEarth()};
$('earthProp').onchange=()=>{eye.prop=$('earthProp').value;rockKey();settleEarth();earthPlanes(true)};
$('homeBlock').onclick=()=>{eye={...Earth.defaults(),focus:eye.focus,prop:eye.prop};restoreClip();settleEarth()};
$('resetGeo').onclick=()=>loadCase(scenario);
function zoomEarth(f){eye.zoom=Math.max(.62,Math.min(3,eye.zoom*f));settleEarth()}
$('inBlock').onclick=()=>zoomEarth(1.15);$('outBlock').onclick=()=>zoomEarth(1/1.15);
$('earth').onwheel=e=>{e.preventDefault();zoomEarth(Math.exp(-Math.sign(e.deltaY)*.12))};
$('earth').onpointerdown=e=>{
  geoDrag={x:e.clientX,y:e.clientY,az:eye.az,el:eye.el,id:e.pointerId,moved:false};
  $('earth').setPointerCapture(e.pointerId);
};
$('earth').onpointermove=e=>{
  if(geoDrag){
    if(e.pointerId!==geoDrag.id)return;
    const dx=e.clientX-geoDrag.x,dy=e.clientY-geoDrag.y;
    if(Math.hypot(dx,dy)<3&&!geoDrag.moved)return;
    geoDrag.moved=true;eye.az=geoDrag.az+dx*.008;eye.el=Math.max(.035,Math.min(1.56,geoDrag.el+dy*.007));scheduleEarth();
  }else{
    const hit=pointEarth(e);if(!hit||!earthCfg)return;
    const r=earthCfg.rocks[hit.id];
    $('readRock').textContent=r.name+'   /   XYZ '+hit.xyz.map(x=>Math.round(640*x)).join(', ')+' m   /   Vₚ₀ '+r.speed+'   ·   Vₛ₀ '+r.vs+' m/s   /   ε '+r.eps+'   δ '+r.delta+'   γ '+r.gamma;
  }
};
$('earth').onpointerup=e=>{
  if(!geoDrag)return;
  if(geoDrag.moved)settleEarth();else {const hit=pointEarth(e);if(hit)moveEarth(hit.xyz)}
  geoDrag=null;
};
$('earth').onpointercancel=$('earth').onlostpointercapture=()=>{if(geoDrag){geoDrag=null;settleEarth()}};
for(const k of clipKnobs){
  $(k).oninput=()=>{geoOutput(k);eye[k]=+$(k).value/640;scheduleEarth()};
  $(k).onchange=()=>{geoOutput(k);eye[k]=+$(k).value/640;settleEarth()};
}
for(const k of geomKnobs){
  $(k).oninput=()=>geoOutput(k);
  $(k).onchange=()=>{layout[k]=+$(k).value;geoOutput(k);active='custom';compute()};
}
for(const [id,axis,k] of [['XZ','Y',1],['YZ','X',0],['XY','Z',2]]){
  $('geo'+axis).oninput=()=>{const v=[rx,ry,rz].map(t=>t/receiverGrid);v[k]=+$('geo'+axis).value/earthCfg.n;moveEarth(v)};
  $('earth'+id).onclick=e=>{
    const rect=$('earth'+id).getBoundingClientRect(),v=[rx,ry,rz].map(t=>t/receiverGrid);
    v['XYZ'.indexOf(id[0])]=(e.clientX-rect.left)/rect.width;
    v['XYZ'.indexOf(id[1])]=(e.clientY-rect.top)/rect.height;
    moveEarth(v);
  };
}
function saveBlob(blob,name){
  const a=document.createElement('a');a.href=URL.createObjectURL(blob);a.download=name;
  document.body.append(a);a.click();a.remove();setTimeout(()=>URL.revokeObjectURL(a.href),1800);
}
$('vtk').onclick=()=>{
  const n=$('exportSize').value==='128'?128:earthCfg.n;
  saveBlob(new Blob(exportGeometry(earthCfg,n),{type:'application/octet-stream'}),'Basin-'+(n+1)+'-VTI.vtk');
};
window.addEventListener('resize',()=>{if(earthCfg){settleEarth();earthPlanes(true)}});
function basinReport(){
  $('reportB').innerHTML='<table><tr><th>Saved synthetic shot</th><th>Learned 16³</th><th>Learned 20³</th><th>Learned 24³</th><th>Fixed sine 20³</th><th>Full Stage 5</th></tr>'+
    Object.entries(checks.basin).map(([id,row])=>'<tr><td>'+basinNames[id]+'</td>'+['pod16','pod20','pod24','sin20','full'].map(k=>'<td>'+(row.methods[k]?pct(row.methods[k].overall):'—')+'</td>').join('')+'</tr>').join('')+'</table>';
}

// Score the forecast only. Each interior node touching another rock counts once.
function contactScore(run,n){
  const w=n+1,d=w*w,m=d*w,a=run.mask,faces=[];
  for(let z=1;z<n;z++)for(let y=1;y<n;y++)for(let x=1;x<n;x++){
    const i=x+w*y+d*z;
    if(a[i]!==a[i+1]||a[i]!==a[i-1]||a[i]!==a[i+w]||a[i]!==a[i-w]||a[i]!==a[i+d]||a[i]!==a[i-d])faces.push(i);
  }
  let s=0,e=0;
  for(const f of run.frames)if(f.rel!==null)for(let k=0;k<3;k++)for(const i of faces){
    const j=i+k*m;
    s+=f.ref[j]**2;e+=(f.ref[j]-f.hat[j])**2;
  }
  return s?pct(Math.sqrt(e/s)):'—';
}
const quickModels={try24:'gal24',tryZero:'zero',tryPhysics:'physics',tryLearned:'learned',tryGuided:'guided',tryFast:'poly6'};
function solverSwitch(){
  let m=$('model').value;
  const coarse=+$('size').value===32;
  $('rank32').disabled=$('rank36').disabled=coarse;

  const limited=coarse&&['gal32','gal36'].includes(m);
  if(limited)m=$('model').value='gal28';
  for(const [id,k] of Object.entries(quickModels))$(id).setAttribute('aria-pressed',String(k===m));
  const help=m==='guided'?'Eight learned weights correct the 8 ms latent forecast. The output also reconstructs fine detail from local elastic forces.':
    m==='learned'?'The learned correction is active in the propagator. The output uses the original linear decoder.':
    m==='zero'?'The same 8 ms physics block propagates the decoded states without a learned correction.':
    m==='physics'?'Four fixed relaxation steps use the same physics features with all weights set to one. The output uses the linear decoder.':
    m.startsWith('gal')?'The forecast stores compressed states. Each update uses the original rock map and elastic stencil on the fine grid. This preserves contacts and increases compute time.':
    m==='poly6'?'Full P6 keeps every grid point. It uses the fitted first frame and a six-product approximation for subsequent 8 ms steps.':
    m==='step20'?'Time-step check. The original averaged 20³ operator advances at 1 ms using finite differences.':
    /^(pod|sin)/.test(m)?'Original method. The solver averages rock stiffness onto the smaller grid. Try Galerkin at equal rank to isolate this approximation.':
    'This method keeps the full displacement field. Use the vector error and receiver line to check the forecast.';
  $('choiceNote').textContent=(limited?'The 33³ grid supports up to 28³ here. Selected Galerkin 28³. ':'')+help;
}
for(const [id,k] of Object.entries(quickModels))$(id).onclick=()=>{$('model').value=k;compute()};
function accuracyReport(){
  const metric=$('metric').value||'overall',ids=['pod20','gal20','pod24','gal24','gal36','poly6'];
  const labels=['Original 20³','Galerkin 20³','Original 24³','Galerkin 24³','Galerkin 36³','Full P6'];
  let html='<table><thead><tr><th>Geology</th><th>Source</th>'+labels.map(x=>'<th>'+x+'</th>').join('')+'</tr></thead><tbody>';
  checks.refined.forEach((r,i)=>{
    html+='<tr class="'+(i%3===0?'grouped':'')+'"><td>'+basinNames[r.basin]+'</td><td>'+r.freq+' Hz · '+r.name+'</td>';
    for(const id of ids){
      const v=r.methods[id][metric];
      html+='<td><button data-row="'+i+'" data-model="'+id+'" title="Load '+basinNames[r.basin]+' · '+r.name+' · '+names6[id]+'">'+(v===0?'0%':pct(v))+'</button></td>';
    }
    html+='</tr>';
  });
  $('savedGrid').innerHTML=html+'</tbody></table>';
  const notes={overall:'All three displacement components, all grid points and all saved frames after handoff.',contact:'All components at interior nodes touching a different rock across at least one face.',gather:'Vertical displacement along X at Y = 320 m and Z ≈ 253 m. Each gather has 47 interior receivers.',last:'Full vector error at 320 ms. Earlier frames do not contribute.',floor:'Error remaining after orthogonal projection of the reference into the chosen spatial basis. This is the best possible reconstruction within that basis.',dynamic:'Error inside the spatial basis. Its square plus the squared projection error equals the squared total.'};
  $('metricNote').textContent=notes[metric]+' Each percentage is relative to the same subset of the 1 ms reference. These are synthetic tests with fixed walls.';
  document.querySelectorAll('[data-row]').forEach(btn=>btn.onclick=()=>{
    const row=checks.refined[+btn.dataset.row];
    loadCase(row.basin,btn.dataset.model,row);
    $('waveTop').scrollIntoView({block:'start',behavior:'smooth'});
  });
  const keys=['fd','pod20','gal20','gal24','gal36','full','poly6'];
  $('costs').innerHTML='<table><tr><th>Method</th><th>State ratio</th><th>Vector error</th><th>Forecast</th><th>Time / FD</th></tr>'+keys.map(k=>{
    const a=checks.refined[0].methods[k],t=checks.costs[k];
    return '<tr><td>'+names6[k]+'</td><td>'+(a?a.compression:1).toFixed(2)+'×</td><td>'+(a?pct(a.overall):'Reference')+'</td><td>'+t.toFixed(0)+' ms</td><td>'+(t/checks.costs.fd).toFixed(2)+'×</td></tr>';
  }).join('')+'</table>';
}
$('metric').onchange=accuracyReport;

const studyMethods=['gal24','zero','physics','learned','guided'];
const studyTitles=['Galerkin','No correction','Fixed','Learned','Learned + detail'];
function caseName(row,index){
  const src=({vertical:'Vertical',x:'X force',y:'Y force',explosion:'Explosion'})[row.source];
  const name=index<3?['New salt basin','New folded basin','New faults'][index]:['Salt basin','Faulted basin','Folded trap'][index%3];
  return name+' · '+row.freq+' Hz · '+src;
}
function loadStudy(n,method){
  const row=checks.guided[n];
  if(n<3)loadCase('basin',method,row);
  else{
    const item=checks.refined[n-3];
    loadCase(item.basin,method,item);
  }
  $('waveTop').scrollIntoView({block:'start',behavior:'smooth'});
}
function studyReport(){
  const n=+$('caseList').value, row=checks.guided[n],metric=$('jepaMetric').value||'overall';
  const vals=studyMethods.map(k=>row.methods[k][metric]),maximum=Math.max(1e-9,...vals);
  $('jepaBars').innerHTML=vals.map((x,i)=>'<button data-study="'+n+'" data-solver="'+studyMethods[i]+'" title="Run '+studyTitles[i]+' on the saved shot"><span>'+studyTitles[i]+'</span><strong>'+pct(x)+'</strong><i style="width:'+(100*x/maximum).toFixed(3)+'%"></i></button>').join('');
  $('savedNote').textContent='Saved errors for the selected case. A shorter bar means less error. Choose a bar to load its shot and method. Live settings appear below.';
  const fit=checks.heads['4'];
  $('newTiming').textContent='Default salt forecast time in Node.js, median of three runs after warmup. '+['fd',...studyMethods].map(k=>names6[k]+' '+(checks.guidedTiming[k]/1000).toFixed(2)+' s').join(' · ')+'.';
  $('fitResult').textContent='12 training shots · 48 context–target pairs · 3 validation shots · 8 fitted coefficients. The validation error for the next pair of embeddings fell from '+pct(fit.validation0)+' to '+pct(fit.validation)+'. The table below measures free-running forecasts against 1 ms finite differences.';
  let html='<table><tr><th>Saved case</th>'+studyTitles.map(x=>'<th>'+x+'</th>').join('')+'</tr>';
  checks.guided.forEach((r,j)=>{
    html+='<tr'+(j===n?' class="focusRow"':'')+'><td>'+caseName(r,j)+'</td>';
    studyMethods.forEach(k=>html+='<td><button data-study="'+j+'" data-solver="'+k+'">'+pct(r.methods[k][metric])+'</button></td>');
    html+='</tr>';
  });
  $('fullScores').innerHTML=html+'</table>';
  document.querySelectorAll('[data-study]').forEach(b=>b.onclick=()=>loadStudy(+b.dataset.study,b.dataset.solver));
}
function initStudies(){
  const a=checks.guided.map((r,j)=>'<option value="'+j+'">'+caseName(r,j)+'</option>');
  $('caseList').innerHTML='<optgroup label="New test shots">'+a.slice(0,3).join('')+'</optgroup><optgroup label="Earlier tests">'+a.slice(3).join('')+'</optgroup>';
  $('caseList').value=3;
  $('caseList').onchange=$('jepaMetric').onchange=studyReport;
  $('loadStudy').onclick=()=>loadStudy(+$('caseList').value,'guided');
}
