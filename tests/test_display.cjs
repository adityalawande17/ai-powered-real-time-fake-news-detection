const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');

const html = fs.readFileSync('static/index.html', 'utf8');
const source = html.match(/<script>([\s\S]*?)<\/script>/)[1];
const nodes = new Map();
const submitted = [];
let releaseRequest = null;
let waitForRelease = false;
function element(tag) {
  return {tag, style: {}, children: [], append(...items) { this.children.push(...items); },
    replaceChildren(...items) { this.children = items; }};
}
const context = {document: {
  getElementById(id) { if (!nodes.has(id)) nodes.set(id, element(id)); return nodes.get(id); },
  createElement: element,
  createTextNode(text) { return {text}; },
}, fetch: async (url, options) => {
  if (url === '/api/config') return {ok:true,json:async()=>({low_cost_mode:true})};
  const request = JSON.parse(options.body); submitted.push(request);
  if (waitForRelease) await new Promise(resolve => { releaseRequest = resolve; });
  return {ok:true, json:async()=>({
    verdict:'Insufficient evidence', explanation:'No source found.', claims:[],
    limits:{low_cost_mode:request.low_cost_mode,max_claims:request.low_cost_mode?1:5,max_sources_per_claim:request.low_cost_mode?3:12},
    usage:{api_requests:2,web_search_requests:1,input_tokens:100,output_tokens:50,responses_with_usage:2}
  })};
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
  context.document.getElementById('t').value = 'A factual claim to check.';
  await nodes.get('go').onclick();
  const messages = nodes.get('sc').children.map(item => item.textContent).join(' ');
  assert.match(messages, /up to 1 claim/);
  assert.match(messages, /OpenAI requests: 2/);
  assert.match(messages, /not a bill or a spending cap/);
  assert.equal(nodes.get('out').hidden, false);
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
  releaseRequest();
  await pending;
  assert.equal(nodes.get('loading').textContent, '');
  assert.equal(nodes.get('lowcost').disabled, false);
  console.log('Display formatting, mode switch, citations, and usage passed.');
})().catch(error => { console.error(error); process.exitCode = 1; });
