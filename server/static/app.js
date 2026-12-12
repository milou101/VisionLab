/* VisionLab front end. No frameworks. All dynamic text is set with textContent (never innerHTML),
   because file names come from visitors' ZIP files. */
(() => {
'use strict';
const $ = (s, r = document) => r.querySelector(s);
const el = (tag, attrs = {}, ...kids) => {
  const n = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs || {})) {
    if (v === null || v === undefined || v === false) continue;
    if (k === 'class') n.className = v;
    else if (k === 'text') n.textContent = v;
    else if (k.startsWith('on')) n.addEventListener(k.slice(2), v);
    else if (k === 'dataset') Object.assign(n.dataset, v);
    else n.setAttribute(k, v === true ? '' : v);
  }
  for (const c of kids.flat()) if (c !== null && c !== undefined && c !== false) n.append(c.nodeType ? c : document.createTextNode(String(c)));
  return n;
};
const fmtInt = n => (n === null || n === undefined) ? '-' : Number(n).toLocaleString('en-US');
const fmtBytes = b => b < 1024 ? `${b} B` : b < 1048576 ? `${(b / 1024).toFixed(0)} KB` : b < 1073741824 ? `${(b / 1048576).toFixed(1)} MB` : `${(b / 1073741824).toFixed(2)} GB`;
const fmtDur = s => {
  if (s === null || s === undefined) return '-';
  s = Math.round(s);
  if (s < 60) return `${s} s`;
  const m = Math.floor(s / 60), r = s % 60;
  return m < 60 ? `${m} min ${r} s` : `${Math.floor(m / 60)} h ${m % 60} min`;
};
async function api(path, opts) {
  let r;
  try { r = await fetch(path, opts); } catch (e) { throw new Error('Could not reach the server. Check your connection.'); }
  if (!r.ok) {
    let msg = `Request failed (${r.status})`;
    try { const j = await r.json(); if (j.detail) msg = typeof j.detail === 'string' ? j.detail : JSON.stringify(j.detail); } catch (_) {}
    throw new Error(msg);
  }
  return r.json();
}

const OP_NAMES = {
  resize_to_fixed_input_size: "Resize to the model's input size",
  downscale_for_model_input: 'Shrink large images to save memory and time',
  aspect_ratio_preserving_pad_resize: 'Keep proportions when resizing (adds padding)',
  convert_to_consistent_channels: 'Give every image the same colour channels',
  grayscale_conversion: 'Convert to grayscale',
  contrast_enhancement_clahe: 'Boost local contrast (CLAHE)',
  brightness_correction: 'Even out brightness (gamma)',
  noise_reduction: 'Reduce noise',
  pixel_normalization: 'Scale pixel values to 0-1 (applied when training)',
};
const APPLIED_NAMES = { channel_conversion: 'Colour channels unified', denoise: 'Noise reduction', gamma_correction: 'Brightness evened out',
  clahe: 'Local contrast boosted', resize_direct: 'Resized (stretched to fit)', resize_pad: 'Resized (proportions kept, padded)' };
const STAGE_WHY = {
  discover: 'Listing every folder and file. This is quick, even for large datasets.',
  scan: 'Every image is read from disk once and decoded once. From that single decode VisionLab measures size, brightness, contrast, blur and two fingerprints used to find duplicates. Time grows with the number and size of images.',
  agent: 'The AI agent reads your request, decides which tools to use, checks their results and prepares recommendations. This step works on measurements that already exist, so it is usually short unless Gemini is slow to answer.',
  charts: 'Drawing the charts and picking example images for the report.',
  report: 'Writing the report files you can download.',
  process: 'Each image is read, transformed with the operations you chose, and saved to a separate folder.',
  pack: 'Putting the processed images into one ZIP file for download.',
  finish: 'Finishing up.',
};
const PRESETS = [
  ['Full readiness check', 'Is my dataset ready for CNN training? Check class balance, image quality (blur, brightness, contrast), duplicates and near-duplicates, and image sizes, then recommend only the preprocessing that the measurements justify.'],
  ['Duplicates and data leakage', 'Are there exact or near-duplicate images, especially across different classes? Explain the data leakage risk for train/validation/test splits.'],
  ['Image quality', 'Which images are blurry, too dark, overexposed or low contrast? Show how common each problem is.'],
  ['Sizes and resizing', 'Do my images have consistent sizes and aspect ratios, and do I need to resize them for my model?'],
];

const S = { cfg: null, ds: null, job: null, result: null, prep: null, panels: [] };

/* ------------------------------------------------------------------ steps rail */
function setSteps(map) {
  document.querySelectorAll('#steps li').forEach(li => {
    const v = map[li.dataset.step];
    li.classList.remove('done', 'on', 'off');
    if (v) li.classList.add(v);
  });
}
const scrollTo = id => { const n = $('#' + id); if (n && n.scrollIntoView) n.scrollIntoView(); };
const show = (id, on = true) => { const s = $('#' + id); if (s) s.hidden = !on; };

/* ------------------------------------------------------------------ boot */
async function boot() {
  try { S.cfg = await api('/api/config'); } catch (e) { $('#server-note').textContent = e.message; return; }
  const c = S.cfg;
  $('#limits-text').textContent = `ZIP up to ${c.max_upload_mb} MB, ${fmtInt(c.max_files)} files. JPG, PNG, BMP and TIFF images. Images above ${c.max_megapixels} megapixels are skipped on this server.`;
  const q = c.queue;
  $('#server-note').textContent = `${q.running} running, ${q.queued} waiting, ${q.workers} worker${q.workers > 1 ? 's' : ''}, ${c.scan_threads} image thread${c.scan_threads > 1 ? 's' : ''}`;
  if (!c.url_import) { $('#t-url').hidden = true; }
  const sel = $('#size');
  [64, 96, 128, 160, 224, 256, 299, 384, 512].forEach(n => sel.append(el('option', { value: n, text: `${n} x ${n}` })));
  sel.value = '224';
  const pr = $('#presets');
  PRESETS.forEach(([label, text]) => pr.append(el('button', { class: 'btn small', type: 'button', text: label, onclick: () => { $('#request').value = text; } })));
  $('#request').value = PRESETS[0][1];
  $('#gemini-hint').textContent = c.server_gemini
    ? `This server has a shared Gemini key (${c.gemini_model}), so you can leave the key box empty. Shared use is limited per hour.`
    : 'This server has no shared Gemini key. Paste your own free key from Google AI Studio to use Gemini.';
  $('#use-gemini').addEventListener('change', e => { $('#gemini-extra').hidden = !e.target.checked; });
  setSteps({ dataset: 'on', settings: 'off', run: 'off', results: 'off', prep: 'off', downloads: 'off' });
  wireDataset();
  $('#start').addEventListener('click', startAnalysis);
}

/* ------------------------------------------------------------------ dataset intake */
function wireDataset() {
  const tabs = { upload: [$('#t-upload'), $('#tab-upload')], url: [$('#t-url'), $('#tab-url')] };
  Object.entries(tabs).forEach(([k, [btn]]) => btn.addEventListener('click', () => {
    Object.entries(tabs).forEach(([kk, [b, p]]) => { const on = kk === k; b.classList.toggle('on', on); b.setAttribute('aria-selected', on); p.hidden = !on; });
  }));
  const drop = $('#drop'), file = $('#file');
  drop.addEventListener('click', e => { if (e.target !== file) file.click(); });
  drop.addEventListener('keydown', e => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); file.click(); } });
  ['dragenter', 'dragover'].forEach(ev => drop.addEventListener(ev, e => { e.preventDefault(); drop.classList.add('over'); }));
  ['dragleave', 'drop'].forEach(ev => drop.addEventListener(ev, e => { e.preventDefault(); drop.classList.remove('over'); }));
  drop.addEventListener('drop', e => { if (e.dataTransfer.files[0]) uploadFile(e.dataTransfer.files[0]); });
  file.addEventListener('change', () => { if (file.files[0]) uploadFile(file.files[0]); });
  $('#url-form').addEventListener('submit', async e => {
    e.preventDefault();
    try {
      showIngest('Contacting the link', null, 'indet');
      const ds = await api('/api/datasets/url', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ url: $('#url-input').value }) });
      pollDataset(ds.id);
    } catch (err) { showIngestError(err.message); }
  });
}

function showIngest(text, pct, mode) {
  const box = $('#ingest'); box.hidden = false; box.replaceChildren();
  const bar = el('div', { class: 'bar' + (pct === null ? ' indet' : '') }, el('span', { style: pct === null ? '' : `width:${pct}%` }));
  box.append(el('div', { class: 'mono', id: 'ingest-text', text }), bar);
}
function showIngestError(msg) {
  const box = $('#ingest'); box.hidden = false; box.replaceChildren(el('div', { class: 'err', role: 'alert', text: msg }));
}

function uploadFile(file) {
  const max = S.cfg.max_upload_mb * 1048576;
  if (file.size > max) return showIngestError(`This file is ${fmtBytes(file.size)}. The server accepts up to ${S.cfg.max_upload_mb} MB. Zip fewer images or use a link to a smaller file.`);
  if (!/\.zip$/i.test(file.name)) return showIngestError('Please choose a .zip file. Compress your dataset folder into a ZIP first.');
  showIngest('Starting upload', 0);
  show('dataset-summary', false); $('#dataset-summary').replaceChildren();
  const xhr = new XMLHttpRequest(), samples = [];
  xhr.open('POST', '/api/datasets');
  xhr.setRequestHeader('x-filename', encodeURIComponent(file.name));
  xhr.upload.onprogress = e => {
    const now = performance.now() / 1000; samples.push([now, e.loaded]);
    while (samples.length > 2 && now - samples[1][0] > 6) samples.shift();
    const [t0, b0] = samples[0]; const rate = now - t0 > 0.8 ? (e.loaded - b0) / (now - t0) : null;
    const left = rate && rate > 0 ? (file.size - e.loaded) / rate : null;
    const pct = file.size ? 100 * e.loaded / file.size : 0;
    showIngest(`Uploading ${fmtBytes(e.loaded)} of ${fmtBytes(file.size)} (${pct.toFixed(0)}%)` +
      (rate ? `, ${fmtBytes(rate)}/s` : '') + (left !== null ? `, about ${fmtDur(left)} left` : ', measuring speed'), pct);
  };
  xhr.onerror = () => showIngestError('The upload was interrupted. Check your connection and try again.');
  xhr.onload = () => {
    let body = {}; try { body = JSON.parse(xhr.responseText); } catch (_) {}
    if (xhr.status !== 200) return showIngestError(body.detail || `Upload failed (${xhr.status}).`);
    pollDataset(body.id);
  };
  xhr.send(file);
}

let dsTimer = null;
async function pollDataset(id) {
  clearTimeout(dsTimer);
  let ds;
  try { ds = await api(`/api/datasets/${id}`); } catch (e) { return showIngestError(e.message); }
  S.ds = ds;
  if (ds.state === 'downloading') {
    const pct = ds.bytes_total ? 100 * ds.bytes_done / ds.bytes_total : null;
    showIngest(`Downloading ${fmtBytes(ds.bytes_done)}` + (ds.bytes_total ? ` of ${fmtBytes(ds.bytes_total)}` : ''), pct);
  } else if (ds.state === 'extracting' || ds.state === 'uploading') {
    const pct = ds.files_total ? 100 * ds.files_done / ds.files_total : null;
    showIngest(ds.files_total ? `Unpacking: ${fmtInt(ds.files_done)} of ${fmtInt(ds.files_total)} files` : (ds.message || 'Checking the ZIP file'), pct);
  } else if (ds.state === 'failed') {
    return showIngestError(ds.error || 'The dataset could not be read.');
  } else if (ds.state === 'ready') {
    $('#ingest').hidden = true; renderDatasetSummary(ds);
    show('settings'); setSteps({ dataset: 'done', settings: 'on', run: 'off', results: 'off', prep: 'off', downloads: 'off' });
    return;
  }
  dsTimer = setTimeout(() => pollDataset(id), 700);
}

function renderDatasetSummary(ds) {
  const box = $('#dataset-summary'); box.hidden = false; box.replaceChildren();
  const max = Math.max(1, ...ds.classes.map(c => c.images));
  box.append(el('h3', { text: `${ds.name}: ${fmtInt(ds.total_images)} images in ${ds.classes.length} classes` }));
  const list = el('div', { class: 'classes' });
  ds.classes.forEach(c => list.append(el('div', { class: 'crow' }, el('span', { text: c.name }),
    el('div', { class: 'bar' }, el('span', { style: `width:${100 * c.images / max}%` })), el('span', { class: 'n mono', text: fmtInt(c.images) }))));
  box.append(list);
  box.append(el('p', { class: 'hint', text: 'Counted by file extension. Damaged files are found during the analysis.' + (ds.extra_files > 0 ? ` ${fmtInt(ds.extra_files)} other file(s) in the ZIP are not images and will be reported.` : '') }));
  if (ds.classes.length < 2) box.append(el('div', { class: 'err', text: 'Only one class folder was found. A classifier needs at least two; you can still run the checks.' }));
}

/* ------------------------------------------------------------------ live progress panel */
class Panel {
  constructor(container, jobId, onDone) {
    this.c = container; this.id = jobId; this.onDone = onDone; this.since = 0; this.events = []; this.fail = 0; this.stopped = false;
    S.panels.push(this); this.build(); this.poll();
  }
  build() {
    this.c.replaceChildren();
    this.status = el('div', { class: 'state', role: 'status', 'aria-live': 'polite' });
    this.queue = el('span', { class: 'hint' });
    this.pct = el('span', { class: 'pct', title: 'Overall progress, weighted by how long each step usually takes' });
    this.eta = el('span', { class: 'mono' });
    this.bar = el('div', { class: 'bar' }, this.barFill = el('span'));
    this.metrics = el('div', { class: 'metrics' });
    this.why = el('div', { class: 'why' });
    this.stages = el('ul', { class: 'stages' });
    this.canvas = el('canvas', { class: 'sheet', height: 120, 'aria-label': 'Contact sheet: one square per group of images, filled as images are completed' });
    this.legend = el('div', { class: 'legend' });
    this.agentFeed = el('div', { class: 'feed', 'aria-label': 'AI agent activity' });
    this.logFeed = el('div', { class: 'feed', 'aria-label': 'Log' });
    this.cancelBtn = el('button', { class: 'btn small', type: 'button', text: 'Cancel run', onclick: () => this.cancel() });
    this.c.append(
      el('div', { class: 'status-line' }, this.status, this.queue),
      el('div', { class: 'big' }, this.pct, this.eta), this.bar, this.metrics, this.why, this.stages,
      el('div', { class: 'sheet-wrap' }, this.canvas, this.legend),
      el('div', { class: 'cols' }, el('div', {}, el('h3', { text: 'AI agent activity' }), this.agentFeed),
        el('div', {}, el('h3', { text: 'Log and warnings' }), this.logFeed)),
      el('div', { class: 'actions' }, this.cancelBtn));
  }
  async cancel() { this.cancelBtn.disabled = true; try { await api(`/api/jobs/${this.id}/cancel`, { method: 'POST' }); } catch (e) { /* shown by next poll */ } }
  async poll() {
    if (this.stopped) return;
    let j;
    try { j = await api(`/api/jobs/${this.id}?since=${this.since}`); this.fail = 0; }
    catch (e) {
      this.fail += 1;
      this.status.textContent = /no longer on the server/.test(e.message) ? e.message : `Connection problem, retrying (${this.fail})...`;
      if (/no longer on the server/.test(e.message) || this.fail > 40) { this.stopped = true; this.onDone && this.onDone({ state: 'failed', error: e.message }); return; }
      return setTimeout(() => this.poll(), Math.min(1000 * this.fail, 5000));
    }
    this.render(j);
    if (['done', 'failed', 'cancelled'].includes(j.state)) { this.stopped = true; this.cancelBtn.hidden = true; this.onDone && this.onDone(j); return; }
    setTimeout(() => this.poll(), 1000);
  }
  render(j) {
    const p = j.progress, active = p.stages.find(s => s.status === 'active');
    if (j.state === 'queued') {
      this.status.textContent = 'Waiting for a free worker';
      this.queue.textContent = j.queue_position ? `You are number ${j.queue_position} in line. ${j.queue.running} run(s) in progress. Time depends on the runs ahead of you.` : '';
    } else {
      this.queue.textContent = '';
      this.status.textContent = j.state === 'running' ? (active ? `${active.label}...` : 'Working...')
        : j.state === 'done' ? 'Finished' : j.state === 'cancelled' ? 'Cancelled' : `Stopped: ${j.error || 'something went wrong'}`;
    }
    this.status.style.color = j.state === 'failed' ? 'var(--bad)' : '';
    this.pct.textContent = `${Math.floor(p.overall_percent)}%`;
    this.barFill.style.width = `${p.overall_percent}%`;
    let eta = j.state === 'queued' ? '' : j.state === 'done' ? `took ${fmtDur(p.elapsed_seconds)}` : 'estimating time left...';
    if (active && p.eta_seconds !== null) eta = `about ${fmtDur(p.eta_seconds)} left for this step`;
    else if (active && active.total === null) eta = 'step length not known yet';
    this.eta.textContent = eta;
    // counters from the image-processing stage
    const cs = p.stages.find(s => ['scan', 'process'].includes(s.id) && s.status !== 'pending') || active;
    this.metrics.replaceChildren();
    const m = (k, v, bad) => this.metrics.append(el('div', { class: 'metric' + (bad ? ' bad' : '') }, el('div', { class: 'v', text: v }), el('div', { class: 'k', text: k })));
    if (cs && cs.total !== null) {
      m('images found', fmtInt(cs.total)); m('done', fmtInt(cs.done)); m('left', fmtInt(Math.max(0, cs.total - cs.done)));
      m('unreadable or skipped', fmtInt(p.unreadable), p.unreadable > 0);
      if (p.reused) m('reused from an earlier run', fmtInt(p.reused));
    } else if (cs) m('files listed', fmtInt(cs.done));
    m('speed', p.rate ? `${p.rate} ${p.rate_unit}` : (active ? 'measuring...' : '-'));
    if (p.mb_per_second) m('data read', `${p.mb_per_second} MB/s`);
    m('elapsed', fmtDur(p.elapsed_seconds));
    // explanation
    this.why.replaceChildren();
    if (active) {
      this.why.append(el('div', { text: STAGE_WHY[active.id] || '' }));
      if (active.detail) this.why.append(el('div', { text: active.detail }));
      if (p.current) this.why.append(el('div', { class: 'mono', text: `Now: ${p.current}` }));
    } else this.why.hidden = true;
    this.why.hidden = !active;
    // stages
    this.stages.replaceChildren();
    p.stages.forEach(s => this.stages.append(el('li', { class: `stage ${s.status}` },
      el('span', { class: 'dot', text: { pending: 'o', active: '>', done: '\u2713', error: 'x', skipped: '-' }[s.status] }),
      el('span', { text: s.label + (s.status === 'active' && s.percent !== null ? ` (${Math.floor(s.percent)}%)` : '') }),
      el('span', { class: 'mono', text: s.status === 'pending' ? '' : fmtDur(s.seconds) }),
      s.detail && s.status !== 'pending' ? el('span', { class: 'detail', text: s.detail }) : null)));
    this.sheet(p);
    // feeds (append only)
    p.events.forEach(e => { this.events.push(e); this.logFeed.append(el('div', { class: e.level }, el('span', { class: 't', text: `${e.t}s` }), e.message)); });
    this.since = p.event_cursor; this.logFeed.scrollTop = this.logFeed.scrollHeight;
    if (p.agent.length !== (this.agentN || 0)) {
      this.agentFeed.replaceChildren(...p.agent.map(a => el('div', {}, el('span', { class: 't', text: `${a.t}s` }), el('b', { text: a.node.replace(/_/g, ' ') + ': ' }), a.text)));
      this.agentN = p.agent.length; this.agentFeed.scrollTop = this.agentFeed.scrollHeight;
    }
    if (!p.agent.length) this.agentFeed.textContent = 'The agent starts after the images are measured.';
  }
  sheet(p) {
    const b = p.buckets, cv = this.canvas, css = getComputedStyle(document.documentElement);
    const dpr = window.devicePixelRatio || 1, w = cv.clientWidth || 600;
    if (!b.length) { cv.style.display = 'none'; this.legend.textContent = ''; return; }
    cv.style.display = 'block';
    const cell = 12, gap = 3, cols = Math.max(1, Math.floor((w + gap) / (cell + gap))), rows = Math.ceil(b.length / cols);
    const h = rows * (cell + gap) + gap; cv.height = h * dpr; cv.width = w * dpr; cv.style.height = `${h}px`;
    const g = cv.getContext && cv.getContext('2d'); if (!g) return; g.scale(dpr, dpr); g.clearRect(0, 0, w, h);
    const blue = css.getPropertyValue('--blue').trim(), off = css.getPropertyValue('--cell').trim(), bad = css.getPropertyValue('--bad').trim();
    b.forEach(([done, badN, total], i) => {
      const x = gap + (i % cols) * (cell + gap), y = gap + Math.floor(i / cols) * (cell + gap);
      g.globalAlpha = 1; g.fillStyle = off; g.fillRect(x, y, cell, cell);
      if (done > 0) { g.fillStyle = badN > 0 ? bad : blue; g.globalAlpha = badN > 0 ? 1 : Math.max(.35, done / Math.max(total, 1)); g.fillRect(x, y, cell, cell); }
    });
    g.globalAlpha = 1;
    const per = Math.ceil(b.reduce((a, c) => a + c[2], 0) / b.length);
    this.legend.replaceChildren(
      el('span', {}, el('i', { style: 'background:var(--cell)' }), 'waiting'), el('span', {}, el('i', { style: 'background:var(--blue)' }), 'completed'),
      el('span', {}, el('i', { style: 'background:var(--bad)' }), 'contains unreadable images'),
      el('span', { text: `Each square is about ${fmtInt(per)} image${per > 1 ? 's' : ''}, filled as they finish.` }));
  }
}

/* ------------------------------------------------------------------ analysis */
async function startAnalysis() {
  const btn = $('#start'); btn.disabled = true; $('#start-hint').textContent = '';
  const body = { dataset_id: S.ds.id, request: $('#request').value.trim(), cnn_input_size: +$('#size').value,
    use_gemini: $('#use-gemini').checked, gemini_key: $('#gkey').value.trim() || null,
    quality_mode: $('#qmode').value, z_threshold: +$('#z').value, hamming_threshold: +$('#ham').value };
  try {
    const r = await api('/api/jobs', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) });
    S.job = r.job_id; S.result = null;
    ['results', 'prep', 'downloads'].forEach(i => show(i, false));
    show('run'); setSteps({ dataset: 'done', settings: 'done', run: 'on', results: 'off', prep: 'off', downloads: 'off' });
    scrollTo('run');
    new Panel($('#run-panel'), r.job_id, j => onAnalysisDone(j, btn));
  } catch (e) { $('#start-hint').textContent = e.message; $('#start-hint').style.color = 'var(--bad)'; btn.disabled = false; }
}

async function onAnalysisDone(j, btn) {
  btn.disabled = false;
  if (j.state !== 'done') { if (j.state === 'cancelled') $('#start-hint').textContent = 'The run was cancelled.'; return; }
  S.result = await api(`/api/jobs/${S.job}/result`);
  renderResults(S.result); renderPrep(S.result); renderDownloads('dl-body', S.job, S.result.downloads);
  ['results', 'prep', 'downloads'].forEach(i => show(i));
  setSteps({ dataset: 'done', settings: 'done', run: 'done', results: 'done', prep: 'on', downloads: 'on' });
  scrollTo('results');
}

/* ------------------------------------------------------------------ results */
const LEVEL = { ok: 'Fine', warning: 'Check', problem: 'Problem', not_analyzed: 'Not checked' };
function thumb(rel, caption, size = 240) {
  return el('figure', { class: 'thumb', style: 'margin:0' }, el('img', { loading: 'lazy', alt: caption || rel,
    src: `/api/datasets/${S.ds.id}/thumb?path=${encodeURIComponent(rel)}&size=${size}` }), el('figcaption', { text: caption || rel }));
}
function table(head, rows) {
  return el('table', {}, el('thead', {}, el('tr', {}, head.map(h => el('th', { text: h })))),
    el('tbody', {}, rows.map(r => el('tr', {}, r.map(c => el('td', {}, c))))));
}
function renderResults(res) {
  const root = $('#results-body'); root.replaceChildren();
  const r = res.report, tabs = [['summary', 'Summary'], ['charts', 'Charts'], ['images', 'Problem images'], ['recs', 'Recommendations'], ['how', 'How it ran']];
  const bar = el('div', { class: 'tabsbar', role: 'tablist' }), panes = {};
  tabs.forEach(([k, label], i) => {
    const b = el('button', { class: 'tab' + (i ? '' : ' on'), role: 'tab', type: 'button', text: label, 'aria-selected': i === 0 }), p = el('div', { role: 'tabpanel', hidden: i !== 0 });
    b.addEventListener('click', () => { bar.querySelectorAll('.tab').forEach(x => { x.classList.remove('on'); x.setAttribute('aria-selected', 'false'); }); b.classList.add('on'); b.setAttribute('aria-selected', 'true'); Object.values(panes).forEach(x => x.hidden = true); p.hidden = false; });
    bar.append(b); panes[k] = p;
  });
  root.append(bar, ...Object.values(panes));

  // summary
  const s = panes.summary, dup = r.duplicate_results, q = r.quality_statistics;
  const src = r.narrative_source === 'llm' ? `Written by Gemini from the measurements` : 'Computed summary (no LLM was used)';
  s.append(el('div', { class: 'answer' }, el('p', { text: r.executive_summary }), el('p', { text: r.direct_answer }), el('span', { class: 'badge', text: src })));
  const mm = el('div', { class: 'metrics' });
  const add = (k, v, bad) => mm.append(el('div', { class: 'metric' + (bad ? ' bad' : '') }, el('div', { class: 'v', text: v }), el('div', { class: 'k', text: k })));
  if (r.dataset_overview) { add('readable images', fmtInt(r.dataset_overview.total_valid_images)); add('classes', fmtInt(r.dataset_overview.num_classes)); add('unreadable or skipped', fmtInt(res.unreadable), res.unreadable > 0); }
  if (dup) { add('exact duplicate groups', fmtInt(dup.num_exact_groups), dup.num_exact_groups > 0); add('near-duplicate groups', fmtInt(dup.num_near_groups), dup.num_near_groups > 0); add('groups across classes', fmtInt(dup.cross_class_groups), dup.cross_class_groups > 0); }
  if (q) { const f = q.flag_counts; add('blurry', fmtInt(f.blurry)); add('too dark', fmtInt(f.dark)); add('overexposed', fmtInt(f.overexposed)); add('low contrast', fmtInt(f.low_contrast)); }
  s.append(mm, el('h3', { text: 'Readiness for CNN training' }),
    table(['Area', 'Result', 'What the measurements show'], r.readiness.map(i => [i.aspect, el('span', { class: `chip ${i.level}`, text: LEVEL[i.level] }), i.note])));
  s.append(el('p', { class: 'hint', text: 'Quality measurements cannot prove that a dataset is suitable for training. Labels are not verified, and groups of duplicates should stay together when you split into training and validation sets.' }));
  if (r.analyses_not_run.length) s.append(el('p', { class: 'hint', text: `Not checked for this request: ${r.analyses_not_run.join(', ')}.` }));

  // charts
  const figs = el('div', { class: 'figs' });
  res.figures.forEach(f => figs.append(el('figure', { class: 'fig', style: 'margin:0' }, el('figcaption', { text: f.title }),
    el('a', { href: f.url, target: '_blank', rel: 'noopener' }, el('img', { src: f.url, alt: f.title, loading: 'lazy' })))));
  panes.charts.append(res.figures.length ? figs : el('p', { text: 'No charts were produced for this request.' }));

  // problem images
  const im = panes.images; let any = false;
  const names = { blurry: 'Blurry (low sharpness)', dark: 'Too dark', overexposed: 'Overexposed', low_contrast: 'Low contrast' };
  Object.entries(res.flagged).forEach(([k, list]) => { any = true;
    im.append(el('h3', { text: `${names[k] || k}: ${fmtInt(q.flag_counts[k])} flagged` }), el('p', { class: 'hint', text: `Showing up to ${list.length}. Flags are statistical hints; look before you remove anything.` }),
      el('div', { class: 'thumbs' }, list.map(rel => thumb(rel))));
  });
  if (res.duplicate_groups.length) { any = true; im.append(el('h3', { text: 'Duplicate groups' }), el('p', { class: 'hint', text: 'Nothing is deleted. Groups across classes are listed first because they can mean wrong labels.' }));
    res.duplicate_groups.forEach(g => im.append(el('p', { class: 'mono', text: `${g.kind === 'exact' ? 'Identical files' : 'Very similar images'}${g.cross_class ? ' in DIFFERENT classes' : ''} (${g.size})` }),
      el('div', { class: 'thumbs' }, g.items.map(it => thumb(it.rel, `${it.cls}: ${it.rel.split('/').pop()}`))))); }
  if (res.unreadable) { any = true; im.append(el('p', { class: 'err', text: `${fmtInt(res.unreadable)} file(s) could not be read or are larger than this server allows. They are listed in the report.` })); }
  if (!any) im.append(el('p', { text: 'No problem images were flagged.' }));

  // recommendations
  panes.recs.append(r.recommended_preprocessing ? table(['Operation', 'Type', 'Status', 'Why'], r.recommended_preprocessing.map(x =>
    [OP_NAMES[x.operation] || x.operation.replace(/_/g, ' '), x.category.replace('_', ' '), el('span', { class: `chip ${x.status}`, text: x.status.replace('_', ' ') }), x.rationale]))
    : el('p', { text: 'Preprocessing advice was not requested.' }));
  if (r.suggested_cnn_input) panes.recs.append(el('h3', { text: 'Suggested CNN input' }), el('p', { class: 'mono', text: `${r.suggested_cnn_input.input_size} x ${r.suggested_cnn_input.input_size}, ${r.suggested_cnn_input.channels} channel(s), resize: ${r.suggested_cnn_input.resize_mode}` }),
    el('p', { class: 'hint', text: r.suggested_cnn_input.note }));

  // how it ran
  const h = panes.how, sc = res.scan;
  h.append(el('h3', { text: 'What the agent did' }), el('div', { class: 'feed', style: 'max-height:none' }, res.agent.map(a => el('div', {}, el('span', { class: 't', text: `${a.t}s` }), el('b', { text: a.node.replace(/_/g, ' ') + ': ' }), a.text))));
  h.append(el('h3', { text: 'Tools executed' }), table(['Tool', 'Status', 'Seconds', 'Note'], r.tool_history.map(t => [t.tool, t.status, String(t.duration_s), t.message || ''])));
  h.append(el('h3', { text: 'Measurement pass' }), el('p', { class: 'mono', text: `${fmtInt(sc.images)} images, ${sc.scan_seconds} s, ${sc.images_per_second || '-'} images/s, ${sc.workers} thread(s), ${fmtBytes(sc.bytes || 0)} read, ${fmtInt(sc.reused_from_cache)} reused from cache. Each image was read and decoded once.` }),
    el('p', { class: 'hint', text: `Settings: quality flags ${res.settings.quality_mode}, z ${res.settings.z_threshold}, near-duplicate distance ${res.settings.hamming_threshold}, Gemini ${res.settings.use_gemini ? 'requested' : 'off'}.` }));
}

/* ------------------------------------------------------------------ preprocessing */
function renderPrep(res) {
  const f = $('#prep-form'); f.replaceChildren(); $('#prep-run').replaceChildren(); $('#prep-result').replaceChildren();
  const ops = el('div', { class: 'ops' });
  res.pipeline_ops.forEach(o => ops.append(el('label', { class: 'op' },
    el('input', { type: 'checkbox', value: o.operation, checked: o.status === 'recommended' }),
    el('div', {}, el('div', { class: 't', text: OP_NAMES[o.operation] || o.operation }), el('div', { class: 'why-op', text: o.rationale })),
    el('span', { class: `chip ${o.status}`, text: o.status.replace('_', ' ') }))));
  const exact = res.report.duplicate_results ? res.report.duplicate_results.num_exact_redundant_files : 0;
  f.append(ops, el('div', { class: 'grid2' },
    el('div', {}, el('label', { for: 'psize', text: 'Output image size' }), el('select', { id: 'psize' }, [64, 96, 128, 160, 224, 256, 299, 384, 512].map(n => el('option', { value: n, text: `${n} x ${n}`, selected: n === res.settings.cnn_input_size })))),
    el('div', {}, exact > 0 ? el('label', { class: 'check' }, el('input', { type: 'checkbox', id: 'pexcl' }), `Leave out ${fmtInt(exact)} identical copy(ies) from the processed copy`) : null)),
    el('div', { class: 'actions' }, el('button', { class: 'btn primary', id: 'pgo', type: 'button', text: 'Process images', onclick: startPrep }),
      el('span', { class: 'hint', text: 'Choosing no operation still saves a copy at the original quality.' })));
}
async function startPrep() {
  const btn = $('#pgo'); btn.disabled = true;
  const ops = [...document.querySelectorAll('#prep-form .op input:checked')].map(i => i.value);
  try {
    const r = await api(`/api/jobs/${S.job}/preprocess`, { method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ operations: ops, input_size: +$('#psize').value, exclude_duplicates: !!($('#pexcl') && $('#pexcl').checked) }) });
    S.prep = r.job_id; $('#prep-result').replaceChildren();
    new Panel($('#prep-run'), r.job_id, j => onPrepDone(j, btn));
  } catch (e) { $('#prep-result').replaceChildren(el('div', { class: 'err', role: 'alert', text: e.message })); btn.disabled = false; }
}
let compareSeed = 1;
async function onPrepDone(j, btn) {
  btn.disabled = false; const out = $('#prep-result'); out.replaceChildren();
  if (j.state !== 'done') return out.append(el('div', { class: 'err', text: j.state === 'cancelled' ? 'The run was cancelled.' : (j.error || 'The run stopped.') }));
  const res = await api(`/api/jobs/${S.prep}/result`);
  const mm = el('div', { class: 'metrics' });
  [['images written', fmtInt(res.processed)], ['skipped', fmtInt(res.skipped)], ['left out', fmtInt(res.excluded)], ['output size', `${res.input_size} x ${res.input_size}`], ['ZIP size', `${res.zip_mb} MB`]]
    .forEach(([k, v]) => mm.append(el('div', { class: 'metric' }, el('div', { class: 'v', text: v }), el('div', { class: 'k', text: k }))));
  const applied = Object.entries(res.operation_counts);
  out.append(mm, el('h3', { text: 'Operations actually applied' }), applied.length
    ? table(['Operation', 'Images changed'], applied.map(([k, v]) => [APPLIED_NAMES[k] || k, fmtInt(v)]))
    : el('p', { text: 'No transformation was needed, so the images were copied as they are.' }),
    ...res.notes.map(n => el('p', { class: 'hint', text: n })), el('h3', { text: 'Original and processed' }));
  const gal = el('div', { class: 'pairs' }); out.append(gal, el('div', { class: 'actions' },
    el('button', { class: 'btn small', type: 'button', text: 'Show other examples', onclick: () => { compareSeed += 1; loadPairs(gal); } })));
  loadPairs(gal);
  renderDownloads('dl-body', S.job, S.result.downloads, S.prep, res.downloads);
}
async function loadPairs(gal) {
  gal.replaceChildren(el('p', { class: 'hint', text: 'Loading examples...' }));
  try {
    const { pairs } = await api(`/api/jobs/${S.prep}/compare?n=8&seed=${compareSeed}`);
    gal.replaceChildren(...pairs.map(p => el('figure', { class: 'pair', style: 'margin:0' },
      el('div', { class: 'two' }, el('div', {}, el('img', { src: p.original, alt: `Original ${p.name}`, loading: 'lazy' }), el('div', { class: 'cap', text: 'Original' })),
        el('div', {}, el('img', { src: p.processed, alt: `Processed ${p.name}`, loading: 'lazy' }), el('div', { class: 'cap', text: 'Processed' }))),
      el('figcaption', { class: 'cap', text: `${p.class}: ${p.name.split('/').pop()}` }))));
    if (!pairs.length) gal.replaceChildren(el('p', { text: 'No pairs to show.' }));
  } catch (e) { gal.replaceChildren(el('div', { class: 'err', text: e.message })); }
}

/* ------------------------------------------------------------------ downloads */
function renderDownloads(id, analysisJob, dl, prepJob, prepDl) {
  const box = $('#' + id); box.replaceChildren();
  const group = (title, job, map) => { if (!map) return; box.append(el('h3', { text: title }), el('div', { class: 'dl' },
    Object.entries(map).map(([k, label]) => el('a', { class: 'btn' + (k === 'processed_zip' ? ' primary' : ''), href: `/api/jobs/${job}/download/${k}`, download: '', text: label }))));
  };
  group('Report and charts', analysisJob, dl); if (prepJob) group('Processed images', prepJob, prepDl);
  box.append(el('p', { class: 'hint', text: 'Files stay on the server for a limited time after your last visit. Download what you need.' }));
}

let booted = false; const once = () => { if (!booted) { booted = true; boot(); } };
document.addEventListener('DOMContentLoaded', once);
if (document.readyState !== 'loading') once();
})();
