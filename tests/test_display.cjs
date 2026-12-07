const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');
const {TextEncoder, TextDecoder} = require('node:util');

const html = fs.readFileSync('static/index.html', 'utf8');
const source = html.match(/<script>([\s\S]*?)<\/script>/)[1];
const nodes = new Map();
const submitted = [];
let releaseRequest = null;
let waitForRelease = false;
function element(tag) {
  return {tag, style: {}, children: [], focus() { this.focused = true; }, setAttribute(key, value) { this[key] = value; }, append(...items) { this.children.push(...items); },
    replaceChildren(...items) { this.children = items; }};
}
const context = {TextDecoder, document: {
  getElementById(id) { if (!nodes.has(id)) nodes.set(id, element(id)); return nodes.get(id); },
  createElement: element,
  createTextNode(text) { return {text}; },
}, fetch: async (url, options) => {
  if (url === '/api/config') return {ok:true,json:async()=>({low_cost_mode:true})};
  const request = JSON.parse(options.body); submitted.push(request);
  const payload = {
    verdict:'Insufficient evidence', explanation:'No source found.', claims:[{
      claim:'Claim A', verdict:'INSUFFICIENT', verdict_source:'none', explanation:'No checked source resolved this claim.',
      reviews:[], error:null, web:{status:'ok', answer:'An example source.', sources:[{
        url:'https://example.org/', title:'Example', end_index:10, published_date:'2026-01-02',
        assessment:'UNCLEAR', reason:'No verifiable passage found.'}], candidates:[]}
    }],
    limits:{low_cost_mode:request.low_cost_mode,max_claims:request.low_cost_mode?1:5,max_sources_per_claim:request.low_cost_mode?3:12},
    usage:{api_requests:2,web_search_requests:1,input_tokens:100,output_tokens:50,responses_with_usage:2}
  };
  const lines=[
    JSON.stringify({type:'claims',claims:[{index:0,text:'Claim A'}]})+'\n'+JSON.stringify({type:'claim',index:0,stage:'web_search'})+'\n',
    JSON.stringify({type:'claim',index:0,stage:'complete'})+'\n'+JSON.stringify({type:'result',data:payload})+'\n'
  ];
  return {ok:true,body:{getReader(){let index=0;return {async read(){
    if(index>=lines.length)return {done:true};
    if(index===1&&waitForRelease)await new Promise(resolve=>{releaseRequest=resolve});
    return {done:false,value:new TextEncoder().encode(lines[index++])};
  },releaseLock(){}}}}};
}};
vm.createContext(context);
vm.runInContext(source, context);
const answer = '**Supported.** See [NASA](https://example.org/a) for details.';
const cleaned = context.cleanModelFormatting(answer);
assert.equal(Array.from(cleaned.chars).join(''), 'Supported. See NASA for details.');
const endIndex = Array.from(answer.slice(0, answer.indexOf(' for details'))).length;
const rendered = context.renderWebAnswer(answer, [{url: 'https://example.org/a', title: 'NASA', end_index: endIndex}]);
assert.equal(rendered.children[1].href, 'https://example.org/a');
assert.equal(rendered.children[1].textContent, ' [1]');
assert.ok(rendered.children[0].text.endsWith('NASA'));
(async () => {
  await context.loadDefaultMode();
  nodes.get('start').onclick();
  assert.equal(nodes.get('composer').hidden, false);
  assert.equal(nodes.get('t').focused, true);
  nodes.get('close-composer').onclick();
  assert.equal(nodes.get('composer').hidden, true);
  nodes.get('new-check').onclick();
  assert.equal(nodes.get('composer').hidden, false);
  context.document.getElementById('t').value = 'A factual claim to check.';
  await nodes.get('go').onclick();
  assert.equal(nodes.get('workspace').hidden, false);
  const messages = nodes.get('sc').children.map(item => item.textContent).join(' ');
  assert.match(messages, /up to 1 claim/);
  assert.match(messages, /OpenAI requests: 2/);
  assert.match(messages, /not a bill or a spending cap/);
  assert.equal(nodes.get('out').hidden, false);
  const flatten = node => [node.textContent || '', node.text || '', ...(node.children || []).map(flatten)].join(' ');
  const claimContent = flatten(nodes.get('cl'));
  assert.match(claimContent, /No checked source resolved this claim/);
  assert.match(claimContent, /Publisher-reported date: 2026-01-02/);
  assert.match(claimContent, /No verifiable passage found/);
  assert.equal(submitted[0].low_cost_mode, true);
  nodes.get('lowcost').checked = false;
  nodes.get('lowcost').onchange();
  assert.match(nodes.get('modehelp').textContent, /more API credits/);
  await nodes.get('go').onclick();
  assert.equal(submitted[1].low_cost_mode, false);
  assert.match(nodes.get('sc').children[0].textContent, /Standard mode/);
  waitForRelease = true;
  const pending = nodes.get('go').onclick();
  assert.match(nodes.get('loading').textContent, /Checking claims/);
  assert.equal(nodes.get('lowcost').disabled, true);
  await new Promise(resolve=>setImmediate(resolve));
  assert.match(nodes.get('progress').children[0].textContent, /Searching the web/);
  releaseRequest();
  await pending;
  assert.equal(nodes.get('loading').textContent, '');
  assert.equal(nodes.get('lowcost').disabled, false);
  assert.match(nodes.get('progress').children[0].textContent, /Finished/);
  const errorStream = {ok:true,body:{getReader(){let done=false;return {async read(){
    if(done)return {done:true};done=true;
    return {done:false,value:new TextEncoder().encode(JSON.stringify({type:'error',detail:'OpenAI quota reached.'})+'\n')};
  },releaseLock(){}}}}};
  await assert.rejects(context.readVerification(errorStream,()=>{}), /OpenAI quota reached/);
  console.log('Display formatting, streaming progress, mode switch, citations, and usage passed.');
})().catch(error => { console.error(error); process.exitCode = 1; });
