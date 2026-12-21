function boundaryTests(){
 const test=checks.boundaries[$('bcShot').value||'vertical'],j=Number($('bcFace').value)||5;
 function plot(id,rows,positive){
   const max=Math.max(1e-20,...rows.flatMap(r=>r.slice(1).map(Math.abs))),end=rows.at(-1)[0];
   const X=t=>52+804*t/end,Y=v=>positive?143-v*121/max:84-v*62/max;
   let h='<svg aria-label="Time in milliseconds, normalized displacement" role="img" viewBox="0 0 889 181" style="display:block;width:100%;background:#f8fafb;border-radius:10px;font-size:13px;fill:#50657a">';
   if(positive)h+='<rect fill="#e9f4f0" x="'+X(144)+'" y="16" width="'+(856-X(144))+'" height="127"/>';
   for(const val of (positive?[0,.5,1]:[-1,0,1])){
     const y=Y(val*max);
     h+='<path stroke="#d9e2e6" d="M52 '+y+' H856"/><text x="42" y="'+(y+4)+'" text-anchor="end">'+val+'</text>';
   }
   for(let t=0;t<=end;t+=positive?40:30)
     h+='<text x="'+X(t)+'" y="166" text-anchor="middle">'+t+'</text>';
   for(const c of [1,2])h+='<path fill="none" stroke="'+(c===1?'#b4542d':'#087969')+'" stroke-width="2.3" '+(c===1?'stroke-dasharray="6 3"':'')+' d="'+rows.map((r,i)=>(i?'L':'M')+X(r[0])+' '+Y(r[c])).join(' ')+'"/>';
   $(id).innerHTML=h+'<text x="866" y="166">ms</text></svg>';
 }
 let a=0,b=0;
 const trace=test[48].map((f,i)=>{
   const gap=p=>Math.hypot(...f[j].map((x,k)=>x-test[p][i][j][k]));
   const x=gap(1),y=gap(16);if(f[0]>=144){a+=x*x;b+=y*y}
   return [f[0],x,y];
 });
 $('bcScore').textContent=(100*Math.sqrt(b/a)).toFixed(2)+'% of wall mismatch';
 $('bcCaption').textContent=test.cfg.freq+' Hz · '+test.faces[j-1]+' receiver at '+test.receivers[j-1].map(x=>Math.round(x*test.cfg.dx)).join(', ')+' m · Time in ms · Common peak normalization';
 plot('bcPlot',trace,true);
 const f=checks.surface[Number($('bcMode').value)||0];
 $('bcMirror').textContent='Relative difference from image solution '+f.rel.toExponential(2);
 plot('bcTop',f.traces.map(r=>[r[0],r[2],r[1]]),false);
}
for(const key of ['bcFace','bcMode','bcShot'])$(key).onchange=boundaryTests;
boundaryTests();
