// Drives the real page (jsdom) against a running server: upload -> live run -> results -> preprocess -> compare.
// Usage: npm i jsdom @napi-rs/canvas && python tests/ui/make_ui_dataset.py && node tests/ui/ui_smoke.js
const { JSDOM, VirtualConsole } = require('jsdom');
const fs = require('fs');
const base = process.env.VISIONLAB_URL || 'http://127.0.0.1:7861';
const errors = [], log = [];
const vc = new VirtualConsole();
vc.on('jsdomError', e => errors.push('jsdomError: ' + e.message));
vc.on('error', (...a) => errors.push('console.error: ' + a.join(' ')));
const sleep = ms => new Promise(r => setTimeout(r, ms));
async function waitFor(fn, what, timeout = 60000) {
  const end = Date.now() + timeout;
  while (Date.now() < end) { try { const v = fn(); if (v) return v; } catch (_) {} await sleep(150); }
  throw new Error('timeout waiting for ' + what);
}
(async () => {
  const dom = await JSDOM.fromURL(base + '/', { runScripts: 'dangerously', resources: 'usable', pretendToBeVisual: true, virtualConsole: vc,
    beforeParse(w) { w.fetch = (u, o) => fetch(new URL(u, base), o); } });
  const w = dom.window, d = w.document, $ = s => d.querySelector(s), $$ = s => [...d.querySelectorAll(s)];
  await waitFor(() => $('#size').options.length > 3, 'boot');
  log.push('boot ok: ' + $('#server-note').textContent + ' | ' + $('#limits-text').textContent);

  const buf = fs.readFileSync(process.env.UI_DATASET_ZIP || 'ui_dataset.zip');
  const file = new w.File([buf], 'ui_dataset.zip', { type: 'application/zip' });
  const input = $('#file'); Object.defineProperty(input, 'files', { value: [file] });
  input.dispatchEvent(new w.Event('change'));
  await waitFor(() => !$('#settings').hidden, 'dataset ready');
  const summary = $('#dataset-summary').textContent;
  log.push('dataset summary: ' + summary.slice(0, 140));
  if (!summary.includes('cats')) throw new Error('class names missing');
  if (!summary.includes('<img src=x onerror')) throw new Error('evil name not shown as literal text');
  if (w.__pwned) throw new Error('XSS EXECUTED');
  if ($$('#dataset-summary img').length) throw new Error('injected <img> element found');

  $('#start').click();
  await waitFor(() => !$('#run').hidden, 'run panel');
  const seen = new Set(); let sawPct = false, sawStage = false, sawAgent = false;
  await waitFor(() => {
    const t = $('#run-panel').textContent;
    if (/\d+%/.test(t)) sawPct = true;
    $$('#run-panel .stage.active').forEach(s => seen.add(s.textContent.trim().slice(0, 30)));
    if ($$('#run-panel .stage').length >= 5) sawStage = true;
    if ($$('#run-panel .feed div').some(x => /request understanding/i.test(x.textContent))) sawAgent = true;
    return !$('#results').hidden;
  }, 'results').catch(e => { log.push('START HINT: ' + $('#start-hint').textContent); log.push('RUN PANEL AT TIMEOUT: ' + $('#run-panel').textContent.replace(/\s+/g,' ').slice(0,900)); throw e; });
  log.push('stages seen active: ' + [...seen].join(' | '));
  log.push('run panel text: ' + $('#run-panel').textContent.replace(/\s+/g, ' ').slice(0, 420));
  if (!sawPct || !sawStage) throw new Error('progress not rendered');

  const tabs = $$('#results-body .tabsbar .tab').map(t => t.textContent);
  { const cv = $('#run-panel canvas.sheet'); log.push('canvas display=' + (cv && cv.style.display) + ' size=' + (cv && cv.width) + 'x' + (cv && cv.height)); if (cv && cv.toDataURL) fs.writeFileSync('sheet.png', Buffer.from(cv.toDataURL().split(',')[1], 'base64')); log.push('legend: ' + $('#run-panel .legend').textContent); }
  log.push('result tabs: ' + tabs.join(', '));
  const rows = $$('#results-body table')[0].querySelectorAll('tbody tr').length;
  const figs = $$('#results-body .fig img').length;
  log.push(`readiness rows=${rows}, chips=${$$('#results-body .chip').length}`);
  // switch to charts and problem images tabs
  $$('#results-body .tab')[1].click(); $$('#results-body .tab')[2].click();
  const thumbs = $$('#results-body .thumb img').length;
  log.push(`chart images=${figs}, problem thumbnails=${thumbs}`);
  if (!rows || !figs) throw new Error('results incomplete');
  if (w.__pwned) throw new Error('XSS EXECUTED in results');
  if ($$('#results-body img[onerror], #results-body script').length) throw new Error('injected element in results');

  const ops = $$('#prep-form .op input'); log.push('preprocess options: ' + ops.map(o => o.value + (o.checked ? '*' : '')).join(', '));
  $('#pgo').click();
  await waitFor(() => $$('#prep-result .pair').length > 0, 'comparison pairs');
  log.push('prep result: ' + $('#prep-result').textContent.replace(/\s+/g, ' ').slice(0, 260));
  log.push('compare pairs=' + $$('#prep-result .pair').length + ', downloads=' + $$('#dl-body a').map(a => a.getAttribute('href').split('/').pop()).join(','));
  if (w.__pwned) throw new Error('XSS EXECUTED late');
  // every image src the page asks for must be reachable
  const srcs = [...new Set($$('img').map(i => i.getAttribute('src')))].slice(0, 12); let bad = 0;
  for (const s of srcs) { const r = await fetch(new URL(s, base)); if (!r.ok) { bad++; log.push('BAD IMG ' + r.status + ' ' + s.slice(0, 80)); } }
  log.push(`checked ${srcs.length} image URLs, broken=${bad}`);
  console.log(log.join('\n')); console.log('PAGE ERRORS:', errors.length ? errors : 'none');
  process.exit(errors.length || bad ? 1 : 0);
})().catch(e => { console.log(log.join('\n')); console.log('FAIL:', e.message, '\nPAGE ERRORS:', errors); process.exit(1); });
