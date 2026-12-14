/* Dependency-free DOM-contract smoke test. Does not verify layout or browser compatibility. */
const assert = require('node:assert/strict');
const vm = require('node:vm');
const fs = require('node:fs');
const path = require('node:path');
const html = fs.readFileSync(path.join(__dirname, '..', 'index.html'), 'utf8');

class Element {
  constructor(tag){this.tag=tag;this.textContent='';this.children=[];this.handlers={};this.value='';}
  append(child){this.children.push(child);}
  replaceChildren(){this.children=[];}
  addEventListener(event, callback){this.handlers[event]=callback;}
  dispatch(event){this.handlers[event]();}
}

const ids = Object.fromEntries([...html.matchAll(/\bid="([^"]+)"/g)].map(([_,id])=>[id,new Element(id)]));
ids.payload.textContent=html.match(/<script type="application\/json" id="payload">([^]*?)<\/script>/)[1];
ids.split.value='test';
ids.cap.value='1';
const code = [...html.matchAll(/<script>([^]*?)<\/script>/g)].at(-1)[1];
vm.runInNewContext(code, {document:{getElementById:id=>ids[id],createElement:tag=>new Element(tag)}});
const text = el => el.textContent + el.children.map(text).join(' ');
assert.equal(ids.case.children.length,12);
assert.equal(ids.case.value,'T02');
assert.match(text(ids.traces.children[2]),/Canada/);
assert.match(text(ids.traces.children[2]),/verifier · retry/);
assert.match(text(ids.sources),/nova-live · approved/);
ids.case.value='T08'; ids.case.dispatch('change');
assert.match(text(ids.traces.children[2]),/Unsupported answer.*60 days/);
ids.case.value='T09'; ids.case.dispatch('change');
assert.match(text(ids.traces.children[2]),/Missed answer/);
ids.cap.value='2'; ids.cap.dispatch('change');
assert.match(text(ids.traces.children[2]),/Supported.*September/);
ids.split.value='dev'; ids.case.value='D01'; ids.split.dispatch('change');
assert.equal(ids.case.children.length,4);
assert.match(text(ids.traces.children[2]),/30 days/);
console.log('Report controls and trace content passed in a dependency-free DOM test.');
