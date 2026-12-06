const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');

const html = fs.readFileSync('static/index.html', 'utf8');
const source = html.match(/<script>([\s\S]*?)<\/script>/)[1];
const nodes = new Map();
function element(tag) {
  return {tag, style: {}, children: [], append(...items) { this.children.push(...items); }};
}
const context = {document: {
  getElementById(id) { if (!nodes.has(id)) nodes.set(id, element(id)); return nodes.get(id); },
  createElement: element,
  createTextNode(text) { return {text}; },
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
console.log('Display formatting and citation placement passed.');
