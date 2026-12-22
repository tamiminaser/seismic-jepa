/* Optional offline smoke test for Node.js 18+.
 * Run node multiscale/test_viewer.cjs after generating the HTML.
 * This evaluates the viewer JavaScript in a minimal DOM with in-memory canvases.
 * It checks the data and event handlers, without testing layout in a browser.
 */
'use strict';
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');
const read = name => fs.readFileSync(path.join(__dirname, name), 'utf8');
const html = read('Multiscale-Explorer.html');
const scores = JSON.parse(read('results/scores.json'));
const prior = JSON.parse(read('results/prior.json')).tail.jepa;
const methods = ['jepa','direct','frozen','free','state','plain','fixed'];
const seeds = ['17','43','83'];
const shots = Array.from({length:8}, (_,i) => 'R'+(i+1));
const pct = fraction => (100*fraction).toFixed(2)+'%';

function options(id) {
  const select = html.split('<select id="'+id+'">')[1].split('</select>')[0];
  return Array.from(select.matchAll(/<option(?: value="([^"]+)")?>([^<]+)<\/option>/g),
                    m => ({value:m[1] || m[2], textContent:m[2]}));
}

const chart = new Proxy({
  createImageData(w,h) {return {data:new Uint8ClampedArray(w*h*4)};},
  moveTo(x,y) {assert(Number.isFinite(x) && Number.isFinite(y));},
  lineTo(x,y) {assert(Number.isFinite(x) && Number.isFinite(y));}
}, {get:(obj,k) => obj[k] || (()=>{})});

class Element {
  constructor(id) {
    this.children = [];
    this.style = {};
    this.dataset = {};
    this.attributes = {};
    this.events = {};
    this.options = [];
    this.value = {window:12, receiver:48}[id];
    this.clientWidth = 840;
    this.clientHeight = 210;
    this.classList = {toggle() {}};
    this.checked = false;
  }
  append(child) {this.children.push(child); child.parentElement=this;}
  add(option) {this.options.push(option); this.value ??= option.value;}
  get selectedOptions() {return this.options.filter(o => o.value===this.value);}
  focus() {}
  addEventListener(name,handler) {this.events[name] = handler;}
  getContext() {return chart;}
  setAttribute(k,v) {this.attributes[k] = v;}
  getBoundingClientRect() {return {left:10,width:this.clientWidth};}
  querySelector(name) {
    if (!this[name]) {this[name] = new Element(name); this.append(this[name]);}
    return this[name];
  }
  querySelectorAll(name) {return this.children.map(x => x.querySelector(name));}
}
const elements = new Map(Array.from(html.matchAll(/ id="([^"]+)"/g),
                                    m => [m[1],new Element(m[1])]));
const get = id => elements.get(id);
for (const id of ['arm','seed','gain']) options(id).forEach(o => get(id).add(o));
assert.deepEqual(get('arm').options.map(o=>o.value), methods);
assert.deepEqual(get('seed').options.map(o=>o.value), seeds);
assert.deepEqual(Object.keys(scores.tail).sort(), [...methods].sort());
const labels = Array.from(html.matchAll(/<th scope="col">([^<]+)<\/th>/g), m=>m[1]);
assert.deepEqual(labels, ['Shot','1D JEPA','1E JEPA',...options('arm').slice(1).map(o=>o.textContent)]);

const rows = get('scores').children;
const document = {
  getElementById:get, createElement:tag => new Element(tag),
  querySelectorAll(s) {
    if (s==='#scores tr') return rows;
    if (s==='#scores button') return rows.flatMap(r=>r.children.slice(2).map(td=>td.children[0]));
    return [];
  }
};
class Option {constructor(textContent,value) {Object.assign(this,{textContent,value});}}
const script = html.split('<script>')[1].split('</script>')[0];
vm.runInNewContext(script, {document, Option, window:{addEventListener(){}}, atob});
assert.deepEqual(get('shot').options.map(o=>o.value),shots);
assert.equal(rows.length,shots.length);

// Verify all four error cards and the most difficult four-frame late window.
for (const [index,key] of shots.entries()) {
  const row = rows[index];
  assert.equal(row.children[0].textContent,key);
  assert.equal(row.children[1].textContent,pct(prior.shots[key].volume));
  for (const [j,arm] of methods.entries()) {
    const button = row.children[j+2].children[0];
    button.onclick();
    assert.equal(button.attributes['aria-pressed'],'true');
    assert.equal(get('shot').value,key);
    assert.equal(get('arm').value,arm);
    const tail = scores.tail[arm];
    const mean = seeds.reduce((acc,s) => acc+tail.rows[key][s].volume,0)/seeds.length;
    assert.equal(button.textContent,pct(mean));
    assert.equal(button.textContent,pct(tail.shots[key].volume));
    for (const seed of seeds) {
      get('seed').value=seed;
      get('seed').onchange();
      const test = tail.rows[key][seed], before = prior.rows[key][seed];
      const expected = {full:scores.full[arm].rows[key][seed].volume,
                        vLate:test.volume, lLate:test.line, oldLate:before.volume};
      for (const [id,value] of Object.entries(expected)) {
        assert.equal(get(id).textContent,pct(value),[key,arm,seed,id].join('/'));
      }
      get('zoom').checked=true;
      get('zoom').onchange();
      const curve=get('errors').attributes['aria-label'].split('Selected method ')[1];
      const values=Array.from(curve.matchAll(/([\d.]+)%/g),m=>Number(m[1]));
      assert.equal(values.length,5);
      assert.equal(Math.max(...values).toFixed(2)+'%',pct(test.worst4));
      get('zoom').checked=false;
      get('zoom').onchange();
    }
  }
}
const medians=get('medians').children[0].children;
for (const [i,table] of [prior,...methods.map(a=>scores.tail[a])].entries()) {
  const ordered=shots.map(k=>table.shots[k].volume).sort((a,b)=>a-b);
  assert.equal(medians[i].textContent,pct((ordered[3]+ordered[4])/2));
  assert.equal(medians[i].textContent,pct(table.median.volume));
}

// Exercise interactive controls independently of model selection.
get('shot').value=shots[0];
get('shot').onchange();
get('arm').value='jepa';
get('arm').onchange();
for (const receiver of [0,35,95]) {
  get('receiver').value=receiver;
  get('receiver').events.input();
  assert.match(get('traceNote').textContent,/Trace error [\d.]+%/);
  assert(get('station').textContent.startsWith('Receiver '+(receiver+1)+' '));
}
const line=get('lLate').textContent;
for (const gain of get('gain').options) {
  get('gain').value=gain.value;
  get('gain').onchange();
  assert.equal(get('lLate').textContent,line);
  for (const id of ['sections','gathers']) {
    assert.equal(get(id).children[2].querySelector('h3').textContent,'Residual · '+gain.value+'×');
  }
}
get('peak').onclick();
get('errors').events.pointerdown({clientX:1});
assert.equal(get('window').value,0);
get('zoom').checked=true;
get('zoom').onchange();
assert.equal(get('window').value,10);
get('errors').events.pointerdown({clientX:2000});
assert.equal(get('window').value,14);
assert.match(get('inspect').textContent,/\+3.20\] s/);
console.log('Verified 168 viewer selections, seed means, shot medians, trace controls and late windows.');
