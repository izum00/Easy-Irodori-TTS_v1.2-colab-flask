(() => {
'use strict';
const $ = (s, r = document) => r.querySelector(s);
const $$ = (s, r = document) => [...r.querySelectorAll(s)];
const el = (tag, attrs = {}, kids = []) => {
  const n = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (k === 'class') n.className = v; else if (k === 'text') n.textContent = v;
    else if (k.startsWith('on')) n.addEventListener(k.slice(2), v); else if (v !== false && v != null) n.setAttribute(k, v === true ? '' : v);
  }
  for (const c of [].concat(kids)) if (c != null) n.append(c.nodeType ? c : document.createTextNode(c));
  return n;
};
const lsGet = (k, d = null) => { try { const v = localStorage.getItem(k); return v == null ? d : v; } catch (_) { return d; } };
const lsSet = (k, v) => { try { localStorage.setItem(k, v); } catch (_) {} };
const DRAFT = 'easy-v12-flask-draft', VOL = 'easy-irodori-playback-volume';
const RF_ONLY = ['cfg_scale_text', 'cfg_scale_caption', 'cfg_scale_speaker', 'cfg_guidance_mode', 't_schedule_mode', 'sway_coeff',
  'cfg_scale_raw', 'speaker_kv_scale_raw', 'cfg_min_t', 'cfg_max_t', 'truncation_factor_raw', 'rescale_k_raw', 'rescale_sigma_raw'];

let cfg = null, settings = {}, refs = [], currentJob = null, pollTimer = null, runStart = 0, tick = null;
let modelSteps = {}, lastModel = null, revision = 0, selected = new Set(), playingAll = false;

function toast(msg, error = false) {
  const n = el('div', { class: error ? 'error' : '', text: msg });
  $('#toast').append(n); setTimeout(() => n.remove(), error ? 7000 : 3500);
}
async function api(path, opt = {}) {
  const init = { method: opt.method || 'GET', headers: {} };
  if (opt.body !== undefined) { init.body = opt.body instanceof FormData ? opt.body : JSON.stringify(opt.body);
    if (!(opt.body instanceof FormData)) init.headers['Content-Type'] = 'application/json'; }
  let res;
  try { res = await fetch(path, init); } catch (e) { throw new Error('サーバーに接続できません。Colabが動いているか確認してください。'); }
  let data = {}; try { data = await res.json(); } catch (_) {}
  if (!res.ok) { const err = new Error(data.error || `エラー (${res.status})`); err.data = data; throw err; }
  return data;
}
const debounce = (fn, ms) => { let t; return (...a) => { clearTimeout(t); t = setTimeout(() => fn(...a), ms); }; };
const fmtTime = (ts) => new Date(ts * 1000).toLocaleTimeString('ja-JP', { hour: '2-digit', minute: '2-digit', second: '2-digit' });

/* ---------------- タブ ---------------- */
function initTabs() {
  $$('.tab').forEach(b => b.addEventListener('click', () => {
    $$('.tab').forEach(t => { const on = t === b; t.classList.toggle('active', on); t.setAttribute('aria-selected', on); });
    $$('.tabpanel').forEach(p => p.hidden = p.id !== 'tab-' + b.dataset.tab);
    if (b.dataset.tab === 'dict') loadDictionary();
  }));
  $$('#adv-tabs .subtab').forEach(b => b.addEventListener('click', () => {
    $$('#adv-tabs .subtab').forEach(t => t.classList.toggle('active', t === b));
    $('#adv-device').hidden = b.dataset.adv !== 'device'; $('#adv-internal').hidden = b.dataset.adv !== 'internal';
  }));
}

/* ---------------- フォーム ---------------- */
function enhanceSliders() {
  $$('input[type=range]').forEach(r => {
    if (r.id === 'f-volume') return;
    const num = el('input', { type: 'number', min: r.min, max: r.max, step: r.step, 'aria-label': (r.previousElementSibling?.textContent || '') + ' の数値' });
    const wrap = el('div', { class: 'sl' });
    r.parentNode.insertBefore(wrap, r); wrap.append(r, num);
    r._num = num;
    r.addEventListener('input', () => { num.value = r.value; });
    num.addEventListener('input', () => { if (num.value !== '' && !isNaN(num.value)) { r.value = num.value; r.dispatchEvent(new Event('change', { bubbles: true })); } });
  });
}
function setField(node, v) {
  if (node.type === 'checkbox') node.checked = !!v; else node.value = v ?? '';
  if (node._num) node._num.value = node.value;
}
function getField(node) {
  if (node.type === 'checkbox') return node.checked;
  if (node.type === 'range' || node.type === 'number') return node.value === '' ? '' : Number(node.value);
  return node.value;
}
const keyed = () => $$('[data-key]');
function readValues() {
  const v = {}; keyed().forEach(n => { v[n.dataset.key] = getField(n); }); return v;
}
function fillSelect(sel, options, value) {
  sel.innerHTML = '';
  options.forEach(o => sel.append(el('option', { value: o.value, text: o.label })));
  if (value != null && options.some(o => o.value === value)) sel.value = value;
}
function currentModel() { return cfg.models.find(m => m.id === $('#f-checkpoint').value) || cfg.models[0]; }
function isMF() { return $('#f-checkpoint').value === cfg.mf; }

function refreshPrecisions(which) {
  const dev = $(`#f-${which}_device`).value, list = cfg.precisions[dev] || ['fp32'];
  const sel = $(`#f-${which}_precision`), cur = sel.value;
  fillSelect(sel, list.map(p => ({ value: p, label: p })), list.includes(cur) ? cur : list[0]);
}
function updateVisibility() {
  const mode = $('#f-mode').value;
  $('#ref-group').hidden = !(mode === 'clone' || mode === 'both');
  $('#caption-group').hidden = !(mode === 'design' || mode === 'both');
  const m = currentModel();
  $('#custom-checkpoint-field').hidden = m.id !== '__custom__';
  $('#model-note').textContent = m.note || '';
  const lic = $('#model-license'); lic.hidden = m.license !== 'gemma';
  lic.textContent = m.license === 'gemma' ? 'このモデルはGemma利用規約と禁止用途ポリシーに従います（クレジット・利用条件タブ参照）。' : '';
  const mf = isMF();
  RF_ONLY.forEach(k => { const n = $(`[data-key="${k}"]`); if (n) { n.disabled = mf; if (n._num) n._num.disabled = mf; } });
  const sway = $('#f-t_schedule_mode').value === 'sway';
  const sc = $('#f-sway_coeff'); sc.disabled = mf || !sway; sc._num.disabled = sc.disabled;
  $('#steps-info').textContent = mf ? 'MFは少ない回数（初期値4）で生成します。' : '多いほど時間がかかります。最初は40で試してください。';
}
function onModelChange() {
  const prev = lastModel, m = currentModel();
  if (prev) modelSteps[prev] = Number($('#f-num_steps').value);
  setField($('#f-num_steps'), modelSteps[m.id] ?? m.steps);
  const dev = $('#f-model_device').value, list = cfg.precisions[dev] || [];
  if (list.includes(m.precision)) { $('#f-model_precision').value = m.precision; }
  lastModel = m.id; updateVisibility();
}

/* ---------------- 下書き保存 ---------------- */
function snapshot() {
  const v = readValues(); return { mode: $('#f-mode').value, enabled: $('#f-dict-enabled').checked, speed: Number($('#f-speed').value),
    values: v, modelSteps, revision: ++revision };
}
const saveDraft = debounce(() => {
  const s = snapshot(); lsSet(DRAFT, JSON.stringify(s));
  if (settings.restore_input) api('/api/remember', { method: 'POST', body: s }).catch(() => {});
}, 800);
function applyState(s) {
  if (!s || typeof s !== 'object') return;
  if (s.mode && [...$('#f-mode').options].some(o => o.value === s.mode)) $('#f-mode').value = s.mode;
  if (typeof s.enabled === 'boolean') $('#f-dict-enabled').checked = s.enabled;
  if (typeof s.speed === 'number') setField($('#f-speed'), s.speed);
  modelSteps = s.modelSteps || modelSteps;
  const v = s.values || {};
  const skip = new Set(['model_device', 'codec_device', 'model_precision', 'codec_precision', 'lora_adapter_raw']);
  keyed().forEach(n => { const k = n.dataset.key; if (k in v && !skip.has(k)) setField(n, v[k]); });
  if (!$('#f-checkpoint').value) $('#f-checkpoint').value = cfg.defaults.checkpoint;
}

/* ---------------- お手本の音声 ---------------- */
function renderRefs() {
  const ol = $('#reflist'); ol.innerHTML = '';
  refs.forEach((r, i) => {
    const move = (d) => { const j = i + d; if (j < 0 || j >= refs.length) return; [refs[i], refs[j]] = [refs[j], refs[i]]; renderRefs(); };
    ol.append(el('li', {}, [
      el('span', { text: `${i + 1}.` }), el('span', { class: 'name', title: r.name, text: `${r.name} (${(r.size / 1048576).toFixed(1)}MB)` }),
      el('span', { class: 'btns' }, [
        el('button', { type: 'button', class: 'btn small', title: '上へ', text: '↑', onclick: () => move(-1) }),
        el('button', { type: 'button', class: 'btn small', title: '下へ', text: '↓', onclick: () => move(1) }),
        el('button', { type: 'button', class: 'btn small', title: '削除', text: '✕', onclick: () => { refs.splice(i, 1); renderRefs(); } })]),
      el('audio', { controls: true, preload: 'none', src: `/api/ref/${r.id}` })]));
  });
}
async function uploadFiles(files) {
  const fd = new FormData(); [...files].forEach(f => fd.append('files', f));
  if (![...files].length) return;
  $('#dropzone').textContent = 'アップロード中…';
  try { const d = await api('/api/upload', { method: 'POST', body: fd }); refs.push(...d.files); renderRefs(); }
  catch (e) { toast(e.message, true); }
  $('#dropzone').textContent = 'クリックするか、音声ファイルをここへドロップ';
}
function initRefs() {
  const dz = $('#dropzone'), input = $('#ref-input');
  dz.addEventListener('click', () => input.click());
  dz.addEventListener('keydown', e => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); input.click(); } });
  input.addEventListener('change', () => { uploadFiles(input.files); input.value = ''; });
  ['dragenter', 'dragover'].forEach(t => dz.addEventListener(t, e => { e.preventDefault(); dz.classList.add('over'); }));
  ['dragleave', 'drop'].forEach(t => dz.addEventListener(t, e => { e.preventDefault(); dz.classList.remove('over'); }));
  dz.addEventListener('drop', e => uploadFiles(e.dataTransfer.files));
}

/* ---------------- 絵文字・辞書プレビュー ---------------- */
function initEmoji() {
  const tabs = $('#emoji-tabs'), grid = $('#emoji-grid'), text = $('#f-text');
  const show = (i) => {
    $$('.subtab', tabs).forEach((b, j) => b.classList.toggle('active', i === j)); grid.innerHTML = '';
    (cfg.emojis[i]?.items || []).forEach(it => {
      const b = el('button', { type: 'button', class: 'emoji', title: `${it.label}：${it.description}`, text: `${it.emoji} ${it.label}` });
      b.addEventListener('mousedown', e => e.preventDefault());  // 文章欄のカーソル位置を保つ
      b.addEventListener('click', () => {
        const s = text.selectionStart ?? text.value.length, e = text.selectionEnd ?? text.value.length;
        text.value = text.value.slice(0, s) + it.emoji + text.value.slice(e);
        const c = s + it.emoji.length; text.focus({ preventScroll: true }); text.setSelectionRange(c, c);
        text.dispatchEvent(new Event('input', { bubbles: true }));
      });
      grid.append(b);
    });
  };
  tabs.innerHTML = '';
  if (!cfg.emojis.length) { grid.textContent = '絵文字を読み込めませんでした。'; return; }
  cfg.emojis.forEach((g, i) => tabs.append(el('button', { type: 'button', class: 'subtab', text: g.title, onclick: () => show(i) })));
  show(0);
}
let previewSeq = 0;
async function updatePreview() {
  const seq = ++previewSeq, box = $('#dict-preview'), text = $('#f-text').value;
  if (!text.trim()) { box.className = 'preview empty'; box.textContent = '文章を入力すると、ここに読み上げる文章が表示されます。'; $('#preview-count').textContent = ''; return; }
  try {
    const d = await api('/api/preview', { method: 'POST', body: { text, enabled: $('#f-dict-enabled').checked } });
    if (seq !== previewSeq) return;
    box.className = 'preview'; box.innerHTML = '';
    d.segments.forEach(s => box.append(s.from ? el('mark', { title: `元の表記：${s.from}`, text: s.t }) : document.createTextNode(s.t)));
    $('#preview-count').textContent = d.count ? `${d.count}か所を置き換え` : (($('#f-dict-enabled').checked) ? '置き換えなし' : '辞書オフ');
  } catch (e) { box.className = 'preview'; box.textContent = e.message; }
}
const updatePreviewSoon = debounce(updatePreview, 350);

/* ---------------- 生成 ---------------- */
function setStatus(msg, error = false) { const s = $('#status'); s.textContent = msg; s.classList.toggle('error', error); }
function setBusy(on) {
  $('#btn-generate').disabled = false; $('#btn-cancel').hidden = !on;
}
async function generate() {
  if (!$('#f-text').value.trim()) { setStatus('文章が空欄です。文章欄に読み上げたい文章を入力してください。', true); $('#f-text').focus(); return; }
  const body = { mode: $('#f-mode').value, dictionary_enabled: $('#f-dict-enabled').checked, speed: Number($('#f-speed').value),
    values: readValues(), ref_ids: refs.map(r => r.id) };
  if (isMF()) body.values.checkpoint = cfg.mf;
  $('#btn-generate').disabled = true;
  try {
    const d = await api('/api/generate', { method: 'POST', body });
    selected = new Set(); showJob(d.job); startPolling(d.job.id); refreshHistory();
  } catch (e) { setStatus(e.message, true); toast(e.message, true); }
  finally { $('#btn-generate').disabled = false; }
}
function startPolling(id) {
  clearTimeout(pollTimer); clearInterval(tick); runStart = performance.now();
  const loop = async () => {
    try {
      const d = await api(`/api/jobs/${id}`);
      if (currentJob && currentJob.id === id) showJob(d.job);
      if (['queued', 'running'].includes(d.job.status)) { pollTimer = setTimeout(loop, 450); return; }
      clearInterval(tick); setBusy(false); refreshHistory(); pollStatus();
    } catch (e) { setStatus(e.message, true); clearInterval(tick); setBusy(false); }
  };
  tick = setInterval(() => { if (currentJob && ['queued', 'running'].includes(currentJob.status)) renderStatus(currentJob); }, 500);
  loop();
}
function renderStatus(j) {
  const sec = ((performance.now() - runStart) / 1000).toFixed(1), bar = $('#progress'), fill = $('#progress-bar');
  if (j.status === 'queued') { setStatus(`順番待ちです（${j.position}番目）`); bar.hidden = false; bar.classList.add('indeterminate'); return; }
  if (j.status === 'running') {
    const done = j.items.length, stepFrac = j.steps ? Math.min(j.step / j.steps, 1) : 0;
    const frac = (done + (j.phase.startsWith('音声を生成') ? stepFrac : 0)) / j.total;
    bar.hidden = false; bar.classList.toggle('indeterminate', !j.steps && !done); fill.style.width = `${Math.min(frac * 100, 100)}%`;
    let msg = `${j.phase}　${done}/${j.total}件完了`; if (j.steps) msg += `　（${j.step}/${j.steps}ステップ）`;
    setStatus(`${msg}　経過 ${sec}秒`); return;
  }
  bar.hidden = true; bar.classList.remove('indeterminate');
  if (j.status === 'done') {
    const t = j.timings || {}; let m = `${j.items.length}件の音声ができました。`;
    if (t.total != null) m += `（合計${t.total}秒`; if (t.first_audio != null) m += `・最初の音声まで${t.first_audio}秒`; if (t.total != null) m += '）';
    setStatus(m);
  } else if (j.status === 'cancelled') setStatus(j.items.length ? `中止しました。できあがった${j.items.length}件は使えます。` : '中止しました。');
  else if (j.status === 'error') setStatus(j.error || 'エラーが発生しました。', true);
}
async function cancelJob() {
  if (!currentJob) return; try { await api(`/api/jobs/${currentJob.id}/cancel`, { method: 'POST' }); setStatus('中止しています…'); } catch (e) { toast(e.message, true); }
}

/* ---------------- 結果の一覧 ---------------- */
let renderedFor = null;
function showJob(j) {
  const first = !currentJob || currentJob.id !== j.id;
  currentJob = j; lsSet('easy-last-job', j.id);
  if (first) { renderedFor = null; $('#results').innerHTML = ''; selected = new Set(); }
  renderStatus(j); setBusy(['queued', 'running'].includes(j.status));
  renderResults(j); renderLog(j);
}
function renderResults(j) {
  const ul = $('#results'), have = new Map($$('li[data-index]', ul).map(li => [Number(li.dataset.index), li]));
  $('.empty', ul)?.remove();
  j.items.forEach(it => {
    if (have.has(it.index)) return;
    const audio = el('audio', { controls: true, preload: 'auto', src: it.url });
    audio.volume = Number($('#f-volume').value) / 100;
    audio.addEventListener('play', () => { $$('#results li').forEach(l => l.classList.remove('playing')); li.classList.add('playing'); });
    audio.addEventListener('ended', () => { li.classList.remove('playing'); if (playingAll) playNext(it.index); });
    audio.addEventListener('pause', () => { if (!audio.ended) li.classList.remove('playing'); });
    const cb = el('input', { type: 'checkbox', 'aria-label': `${it.index}番を選択` });
    cb.addEventListener('change', () => { cb.checked ? selected.add(it.index) : selected.delete(it.index); updateZip(); });
    const li = el('li', { 'data-index': it.index }, [
      el('div', { class: 'head' }, [el('label', { class: 'check' }, [cb, el('b', { text: `#${it.index}` })]),
        el('span', { class: 'meta', text: `${it.duration.toFixed(2)}秒 ・ シード ${it.seed} ・ ${(it.size / 1048576).toFixed(2)}MB` })]),
      el('a', { class: 'btn small', href: it.download, download: it.name, title: it.name, text: 'WAV' }), audio]);
    const next = [...ul.children].find(c => Number(c.dataset.index) > it.index);
    ul.insertBefore(li, next || null); have.set(it.index, li);
    if (it.index === 1 && $('#f-autoplay').checked) audio.play().catch(() => {});
  });
  // 未完了の候補の仮表示
  $$('li.pending', ul).forEach(n => n.remove());
  if (['queued', 'running'].includes(j.status)) {
    for (let i = j.items.length + 1; i <= j.total; i++) {
      const active = i === j.items.length + 1 && j.status === 'running';
      const pend = el('li', { class: 'pending' }, [el('div', { text: `#${i} ${active ? '生成中…' : '生成待ち'}` })]);
      if (active) { const bar = el('div', { class: 'miniprogress' }, [el('div')]); bar.firstChild.style.width = j.steps ? `${Math.min(100 * j.step / j.steps, 100)}%` : '0'; pend.append(bar); }
      ul.append(pend);
    }
  }
  if (!ul.children.length) ul.append(el('li', { class: 'empty', text: j.status === 'error' ? '音声は作られませんでした。' : 'まだ音声はありません。' }));
  $('#results-tools').hidden = !j.items.length;
  $('#results-sub').textContent = j.items.length ? `${j.items.length}件 ・ ${j.text.slice(0, 24)}${j.text.length > 24 ? '…' : ''}` : '';
  const exp = j.export;
  $('#export-note').textContent = !exp.enabled ? '自動保存はオフです。必要な音声はWAVかZIPで保存してください。'
    : `自動保存：${exp.done}件完了${exp.pending ? `（${exp.pending}件を裏で保存中）` : ''}${exp.notes.length ? '\n' + exp.notes.join('\n') : ''}`;
  updateZip();
}
function updateZip() {
  if (!currentJob) return;
  const id = currentJob.id, all = $('#btn-zip-all'), sel = $('#btn-zip-sel');
  all.href = `/api/jobs/${id}/zip`;
  sel.href = `/api/jobs/${id}/zip?items=${[...selected].sort((a, b) => a - b).join(',')}`;
  sel.classList.toggle('disabled', !selected.size); sel.textContent = selected.size ? `選択の${selected.size}件をZIPで保存` : '選択をZIPで保存';
}
function playNext(index) {
  const lis = $$('#results li[data-index]'), i = lis.findIndex(l => Number(l.dataset.index) === index);
  const next = lis[i + 1]; if (next) $('audio', next).play().catch(() => { playingAll = false; }); else playingAll = false;
}
function renderLog(j) {
  $('#log').value = [j.error ? `【エラー】${j.error}` : '', j.detail || '', j.log || ''].filter(Boolean).join('\n\n');
  const t = j.timings || {}, labels = { wait: '待ち', prepare: 'モデル準備〜開始', first_audio: '最初の音声まで', generate: '生成', total: '合計' };
  const box = $('#timings'); box.innerHTML = '';
  Object.entries(labels).forEach(([k, l]) => { if (t[k] != null) box.append(el('span', { text: `${l}：${t[k]}秒` })); });
}
function initResultTools() {
  $('#btn-select-all').addEventListener('click', () => {
    const boxes = $$('#results li[data-index] input[type=checkbox]'), all = boxes.every(b => b.checked);
    boxes.forEach(b => { b.checked = !all; b.dispatchEvent(new Event('change')); });
    $('#btn-select-all').textContent = all ? '全選択' : '全解除';
  });
  $('#btn-play-all').addEventListener('click', () => {
    const first = $('#results li[data-index] audio'); if (!first) return;
    $$('#results audio').forEach(a => { a.pause(); a.currentTime = 0; }); playingAll = true; first.play().catch(() => { playingAll = false; });
  });
  $('#btn-stop-all').addEventListener('click', () => { playingAll = false; $$('#results audio').forEach(a => a.pause()); });
  const vol = $('#f-volume'); vol.value = lsGet(VOL, '75'); $('#volume-value').textContent = vol.value;
  vol.addEventListener('input', () => { $('#volume-value').textContent = vol.value; lsSet(VOL, vol.value);
    $$('audio').forEach(a => { if (!a.closest('#reflist')) a.volume = vol.value / 100; }); });
  const ap = $('#f-autoplay'); ap.checked = lsGet('easy-autoplay') === '1'; ap.addEventListener('change', () => lsSet('easy-autoplay', ap.checked ? '1' : '0'));
}

/* ---------------- 履歴 ---------------- */
async function refreshHistory() {
  try {
    const { jobs } = await api('/api/jobs'), ul = $('#history'); ul.innerHTML = '';
    $('#history-count').textContent = jobs.length ? `${jobs.length}件` : '';
    if (!jobs.length) { ul.append(el('li', { class: 'empty', text: '履歴はありません。' })); return; }
    const label = { queued: '待機中', running: '生成中', done: '完了', error: 'エラー', cancelled: '中止' };
    jobs.forEach(j => ul.append(el('li', { class: currentJob && currentJob.id === j.id ? 'current' : '' }, [
      el('div', {}, [el('div', { text: j.text || '(空)' }), el('div', { class: 't', text: `${fmtTime(j.created)} ・ ${label[j.status] || j.status} ・ ${j.count}/${j.total}件` })]),
      el('div', { class: 'btns' }, [
        el('button', { type: 'button', class: 'btn small', text: '表示', onclick: () => openJob(j.id) }),
        el('button', { type: 'button', class: 'btn small danger', text: '削除', disabled: ['queued', 'running'].includes(j.status), onclick: () => deleteJob(j.id) })])])));
  } catch (_) {}
}
async function openJob(id) {
  try { const d = await api(`/api/jobs/${id}`); showJob(d.job); if (['queued', 'running'].includes(d.job.status)) startPolling(id); refreshHistory(); window.scrollTo({ top: 0, behavior: 'smooth' }); }
  catch (e) { toast(e.message, true); }
}
async function deleteJob(id) {
  try { await api(`/api/jobs/${id}`, { method: 'DELETE' });
    if (currentJob && currentJob.id === id) { currentJob = null; $('#results').innerHTML = '<li class="empty">まだ音声はありません。</li>'; $('#results-tools').hidden = true; }
    refreshHistory(); } catch (e) { toast(e.message, true); }
}

/* ---------------- 状態表示 ---------------- */
async function pollStatus() {
  if (document.hidden) return;
  try {
    const s = await api('/api/status'), m = s.memory;
    $('#chip-device').textContent = s.device ? `GPU：${s.device}` : 'GPU：なし（CPU）';
    $('#chip-vram').textContent = m.vram_total ? `VRAM ${m.vram_used}/${m.vram_total}GB` : '';
    $('#chip-ram').textContent = `RAM ${m.ram_app}GB使用 / 空き${m.ram_free}GB`;
    const e = s.engine, c = $('#chip-model'); c.className = 'chip ' + (e.status === 'ready' ? 'ok' : e.status === 'loading' ? 'busy' : '');
    c.textContent = e.status === 'ready' ? `モデル：準備完了` : e.status === 'loading' ? (e.message || 'モデル：読み込み中…') : 'モデル：未読み込み';
  } catch (_) {}
}

/* ---------------- 辞書 ---------------- */
async function loadDictionary() {
  try { renderDict(await api('/api/dictionary')); } catch (e) { $('#d-status').textContent = e.message; $('#d-status').classList.add('error'); }
}
function renderDict(d, message) {
  const st = $('#d-status'); st.classList.toggle('error', !!d.error);
  st.textContent = d.error || message || `${d.entries.length}件登録されています。`;
  const tb = $('#d-table tbody'); tb.innerHTML = '';
  if (!d.entries.length) tb.append(el('tr', {}, [el('td', { class: 'empty', colspan: 3, text: '登録はありません。' })]));
  d.entries.forEach(e => tb.append(el('tr', {}, [el('td', { text: e.word }), el('td', { text: e.reading }), el('td', {}, [
    el('button', { type: 'button', class: 'btn small', text: '編集', onclick: () => { $('#d-word').value = e.word; $('#d-reading').value = e.reading; $('#d-word').focus(); } }), ' ',
    el('button', { type: 'button', class: 'btn small danger', text: '削除', onclick: async () => {
      try { const r = await api('/api/dictionary', { method: 'DELETE', body: { word: e.word } }); renderDict(r, r.message); updatePreview(); } catch (x) { toast(x.message, true); } } })])])));
}
function initDictionary() {
  $('#d-save').addEventListener('click', async () => {
    try { const r = await api('/api/dictionary', { method: 'POST', body: { word: $('#d-word').value, reading: $('#d-reading').value } });
      renderDict(r, r.message); updatePreview(); } catch (e) { $('#d-status').textContent = e.message; $('#d-status').classList.add('error'); }
  });
  $('#d-refresh').addEventListener('click', loadDictionary);
  $$('.example').forEach(b => b.addEventListener('click', () => { $('#d-word').value = b.dataset.w; $('#d-reading').value = b.dataset.r; }));
}

/* ---------------- オプション ---------------- */
function applyTheme(t) { document.documentElement.dataset.theme = t; lsSet('easy-theme', t); }
function fillOptions(s) {
  $$('[data-opt]').forEach(n => { const v = s[n.dataset.opt]; if (n.type === 'checkbox') n.checked = !!v; else n.value = v ?? ''; });
  updateOptionState(); updateExample();
}
function readOptions() {
  const o = {}; $$('[data-opt]').forEach(n => { o[n.dataset.opt] = n.type === 'checkbox' ? n.checked : n.value; }); return o;
}
function updateOptionState() {
  $('#o-output_dir').disabled = !$('#o-custom_output').checked; $('#o-pattern').disabled = !$('#o-custom_pattern').checked;
  $$('.token').forEach(b => b.disabled = !$('#o-custom_pattern').checked);
}
const updateExample = debounce(async () => {
  try { const q = new URLSearchParams({ custom: $('#o-custom_pattern').checked ? '1' : '0', pattern: $('#o-pattern').value });
    $('#o-example').value = (await api('/api/filename-preview?' + q)).name; } catch (_) {}
}, 250);
function initOptions() {
  fillSelect($('#o-wav_format'), cfg.wav_formats.map(f => ({ value: f.id, label: f.label })));
  fillOptions(settings);
  $$('[data-opt]').forEach(n => n.addEventListener('input', () => {
    $('#o-status').textContent = '変更あり（未保存）'; updateOptionState(); updateExample();
    if (n.dataset.opt === 'theme') applyTheme(n.value);
  }));
  $$('.token').forEach(b => b.addEventListener('click', () => { const p = $('#o-pattern'); p.value += b.dataset.t; p.dispatchEvent(new Event('input', { bubbles: true })); }));
  $('#o-save').addEventListener('click', async () => {
    try { const d = await api('/api/settings', { method: 'POST', body: readOptions() }); settings = d.settings; applyTheme(settings.theme);
      $('#o-status').textContent = d.message; toast('設定を保存しました。'); } catch (e) { $('#o-status').textContent = e.message; toast(e.message, true); }
  });
  let stamp = '';
  $('#c-inspect').addEventListener('click', async () => {
    try { const d = await api('/api/cleanup'); $('#c-list').value = d.text; stamp = d.stamp; $('#c-delete').disabled = !d.can_delete; } catch (e) { toast(e.message, true); }
  });
  $('#c-delete').addEventListener('click', async () => {
    if (!confirm('表示している内部の試聴用音声を削除します。よろしいですか？')) return;
    try { const d = await api('/api/cleanup', { method: 'POST', body: { stamp } }); toast(d.message); $('#c-list').value = d.message; $('#c-delete').disabled = true; refreshHistory(); }
    catch (e) { toast(e.message, true); }
  });
}

/* ---------------- 初期化 ---------------- */
async function init() {
  initTabs(); enhanceSliders(); initRefs(); initResultTools(); initDictionary();
  try { cfg = await api('/api/config'); } catch (e) { setStatus(e.message, true); toast(e.message, true); return; }
  settings = cfg.settings; applyTheme(settings.theme || 'system');
  if (cfg.author) { const c = $('#credit-line'); c.hidden = false; c.innerHTML = ''; c.append('Easy-Irodori-TTS 制作：' + cfg.author + ' (', el('a', { href: 'https://www.youtube.com/@yuupro', target: '_blank', rel: 'noopener', text: 'YouTube' }), ') with Codex'); }
  fillSelect($('#f-checkpoint'), cfg.models.map(m => ({ value: m.id, label: m.label })));
  fillSelect($('#f-mode'), cfg.modes.map(m => ({ value: m[1], label: m[0] })));
  fillSelect($('#f-preset'), [{ value: '', label: '説明の入力例を選ぶ…' }, ...cfg.presets.map(p => ({ value: p, label: p }))]);
  ['model', 'codec'].forEach(w => { fillSelect($(`#f-${w}_device`), cfg.devices.map(d => ({ value: d, label: d })), cfg.defaults[`${w}_device`]); refreshPrecisions(w); });
  keyed().forEach(n => { if (n.tagName !== 'SELECT' || n.options.length) { if (n.dataset.key in cfg.defaults) setField(n, cfg.defaults[n.dataset.key]); } });
  $('#f-model_device').value = cfg.defaults.model_device; $('#f-codec_device').value = cfg.defaults.codec_device;
  refreshPrecisions('model'); refreshPrecisions('codec');
  setField($('#f-speed'), 1); $('#f-dict-enabled').checked = true; $('#f-mode').value = 'design';
  // 前回の入力（オプションでONのときだけ復元）
  if (settings.restore_input) {
    let saved = null; try { saved = JSON.parse(lsGet(DRAFT) || 'null'); } catch (_) {}
    const server = cfg.restore && cfg.restore.values ? cfg.restore : null;
    applyState((saved && (!server || (saved.revision || 0) >= (server.revision || 0))) ? saved : server || saved);
  }
  lastModel = $('#f-checkpoint').value;
  const m0 = currentModel(); if (!(m0.id in modelSteps) && !settings.restore_input) setField($('#f-num_steps'), m0.steps);
  initEmoji(); initOptions(); updateVisibility(); updatePreview();

  $('#f-checkpoint').addEventListener('change', onModelChange);
  $('#f-mode').addEventListener('change', updateVisibility);
  $('#f-t_schedule_mode').addEventListener('change', updateVisibility);
  $('#f-model_device').addEventListener('change', () => refreshPrecisions('model'));
  $('#f-codec_device').addEventListener('change', () => refreshPrecisions('codec'));
  $('#f-preset').addEventListener('change', e => { if (e.target.value) { $('#f-caption').value = e.target.value; e.target.value = ''; saveDraft(); } });
  $('#f-text').addEventListener('input', updatePreviewSoon);
  $('#f-dict-enabled').addEventListener('change', updatePreview);
  $('#btn-preview').addEventListener('click', updatePreview);
  $('#f-text').addEventListener('keydown', e => { if ((e.ctrlKey || e.metaKey) && e.key === 'Enter') { e.preventDefault(); generate(); } });
  document.addEventListener('input', e => { if (e.target.closest('#tab-create')) saveDraft(); });
  document.addEventListener('change', e => { if (e.target.closest('#tab-create')) saveDraft(); });
  $('#btn-generate').addEventListener('click', generate);
  $('#btn-cancel').addEventListener('click', cancelJob);
  $('#btn-unload').addEventListener('click', async () => { try { toast((await api('/api/unload', { method: 'POST' })).message); pollStatus(); } catch (e) { toast(e.message, true); } });
  $('#btn-refresh-model').addEventListener('click', async () => {
    toast('モデルを確認しています…'); try { toast((await api('/api/refresh-model', { method: 'POST', body: { values: readValues() } })).message); pollStatus(); } catch (e) { toast(e.message, true); } });

  // 再読み込み後も、進行中の生成や直前の結果へ戻れるようにする
  await refreshHistory();
  try {
    const { jobs } = await api('/api/jobs'), run = jobs.find(j => ['queued', 'running'].includes(j.status)), last = lsGet('easy-last-job');
    const pick = run || jobs.find(j => j.id === last) || jobs[0];
    if (pick) await openJob(pick.id);
  } catch (_) {}
  window.scrollTo(0, 0);
  pollStatus(); setInterval(pollStatus, 3000);
}
init();
})();
