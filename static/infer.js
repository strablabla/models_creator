// Inference tab: pick or drop a model, drop images, view predictions as a mosaic
// or one under the other with a before/after slider, at an adjustable size.
(() => {
  const st = { sid: null, results: [], files: [], mode: 'mosaic', show: 'overlay', color: [0, 224, 255], running: false };
  const resEl = $('#inf-results');

  // ---------- model ----------
  // An nnU-Net model switches the tab to volumes (infer3d.js shows them).
  const is3dModel = name => (MODELS.find(m => m.name === name) || {}).framework === 'nnunet';
  function applyMode() {
    const is3d = is3dModel($('#inf-model').value);
    $$('#tab-infer .only-2d').forEach(e => e.classList.toggle('hidden', is3d));
    $$('#tab-infer .only-3d').forEach(e => e.classList.toggle('hidden', !is3d));
    bus.emit('infer-mode', is3d);
    renderThresholds();
  }

  // ---------- thresholds ----------
  // A model of overlapping classes gives a sigmoid per class: each is compared
  // with a threshold, the same for all the classes or one per class.
  const thr = {};  // model name -> thresholds of its classes
  function overlapClasses() {
    const m = MODELS.find(x => x.name === $('#inf-model').value);
    const c = m && m.config;
    return c && c.overlap && c.classes && c.classes.length > 1 && m.framework !== 'nnunet' ? c.classes : null;
  }
  const perClass = () => !!overlapClasses() && $('#inf-thr-mode').value === 'per';
  function classThresholds() {
    const cls = overlapClasses(), name = $('#inf-model').value;
    if (!thr[name] || thr[name].length !== cls.length) thr[name] = cls.map(() => +$('#inf-threshold').value);
    return thr[name];
  }
  function renderThresholds() {
    const is3d = is3dModel($('#inf-model').value), cls = is3d ? null : overlapClasses(), per = !!cls && perClass();
    if (is3d) $('#inf-inst').classList.add('hidden');
    $('#inf-thr-mode-row').classList.toggle('hidden', !cls);
    $('#inf-threshold-row').classList.toggle('hidden', is3d || per);
    const box = $('#inf-thr-classes');
    box.classList.toggle('hidden', !per);
    box.innerHTML = '';
    if (!per) return;
    const values = classThresholds();
    cls.forEach((c, k) => {
      const l = document.createElement('label');
      l.innerHTML = '<i></i><span class="n"></span><input type="range" min="0.05" max="0.95" step="0.05"><span class="v"></span>';
      $('i', l).style.background = safeColor(c.color);
      $('.n', l).textContent = c.name;
      $('.n', l).title = c.name;
      const r = $('input', l);
      r.value = values[k];
      $('.v', l).textContent = (+values[k]).toFixed(2);
      r.addEventListener('input', () => { values[k] = +r.value; $('.v', l).textContent = (+r.value).toFixed(2); });
      r.addEventListener('change', rerun);
      box.appendChild(l);
    });
  }
  $('#inf-thr-mode').addEventListener('change', () => { renderThresholds(); rerun(); });
  function thresholdText() {
    if (!perClass()) return `threshold ${(+$('#inf-threshold').value).toFixed(2)}`;
    return 'thresholds ' + classThresholds().map(t => t.toFixed(2)).join(' / ');
  }
  function rerun() { if (st.files.length) run([...st.files], false); }
  bus.on('models', list => {
    fillSelect($('#inf-model'), list.map(m => ({
      value: m.name,
      label: m.framework === 'nnunet'
        ? `${m.name} · nnU-Net 3D` + (m.best ? ` (Dice ${fmtPct(m.validation?.dice ?? m.best.val.ema_dice)})` : '')
        : `${m.name} · ${FRAMEWORK_NAMES[m.framework] || ''}` + (m.config?.task === 'tracking' ? ' · tracking' : '') + (m.config?.in_channels && m.config.in_channels !== 3 ? ` · ${m.config.in_channels} ch` : '') + (m.best ? ` (recall ${fmtPct(m.best.val.recall)})` : ''),
    })), $('#inf-model').value, 'No model — train one or drop a model file');
    applyMode();
  });
  bus.on('use-model', name => { $('#inf-model').value = name; applyMode(); });
  bus.on('tab', t => { if (t === 'infer') refreshModels(); });

  async function uploadModel(file) {
    if (!/\.(pt|pth|keras|h5|zip)$/i.test(file.name)) { toast('A .pt, .pth, .keras, .h5 file, or the .zip of an nnU-Net model, is needed', true); return; }
    const fd = new FormData();
    fd.append('file', file, file.name);
    toast(/\.(keras|h5)$/i.test(file.name) ? 'Loading the model (TensorFlow starts the first time: up to a minute)…'
      : /\.zip$/i.test(file.name) ? 'Loading the nnU-Net model…' : 'Loading the model…');
    try {
      const r = await api('/api/models', { method: 'POST', body: fd });
      await refreshModels();
      $('#inf-model').value = r.name;
      applyMode();
      toast(`Model "${r.name}" ready (${r.kind})`);
    } catch (e) { toast(e.message, true); }
  }
  setupDrop($('#model-drop'), files => { if (files[0]) uploadModel(files[0].file); });
  $('#model-pick').addEventListener('change', e => { if (e.target.files[0]) uploadModel(e.target.files[0]); e.target.value = ''; });

  // ---------- running ----------
  $('#inf-threshold').addEventListener('input', e => { $('#inf-threshold-v').textContent = (+e.target.value).toFixed(2); });

  async function run(files, append) {
    const model = $('#inf-model').value;
    if (!model) { toast('Choose or drop a model', true); return; }
    if (is3dModel(model)) { bus.emit('infer3d-files', files); return; }
    files = files.filter(f => IMAGE_RE.test(f.path || f.file.name));
    if (!files.length) { toast('No image in what was dropped', true); return; }
    if (st.running) { toast('A prediction is already running', true); return; }
    st.running = true;
    if (!append || !st.sid) {
      st.sid = (await api('/api/inference/sessions', { method: 'POST' })).id;
      st.results = []; st.files = [];
      resetInstances();
      resEl.innerHTML = '';
    }
    st.files.push(...files);
    const prog = $('#inf-progress');
    const BATCH = 4;
    let done = 0, errors = 0;
    try {
      for (let i = 0; i < files.length; i += BATCH) {
        const fd = new FormData();
        fd.append('model', model);
        fd.append('threshold', $('#inf-threshold').value);
        if (perClass()) fd.append('thresholds', JSON.stringify(classThresholds()));
        for (const f of files.slice(i, i + BATCH)) fd.append('files', f.file, f.file.name);
        try {
          const r = await api(`/api/inference/sessions/${st.sid}/predict`, { method: 'POST', body: fd });
          for (const it of r) { st.results.push(it); resEl.appendChild(makeCard(it)); }
        } catch (e) { errors++; toast(e.message, true); }
        done = Math.min(files.length, i + BATCH);
        setProgress(prog, done, files.length, `Predicting… ${done} / ${files.length}`);
      }
      setupInstances();
      setProgress(prog, 1, 1, `${st.results.length} image(s) with "${model}" at ${thresholdText()}` + (errors ? ` — ${errors} batch(es) failed` : ''));
    } finally {
      st.running = false;
      updateCount();
    }
  }

  setupDrop($('#img-drop'), files => run(files, true));
  $('#img-pick').addEventListener('change', e => { run(filesFromInput(e.target), true); e.target.value = ''; });
  $('#inf-model').addEventListener('change', async () => {
    applyMode();
    if (!is3dModel($('#inf-model').value) && st.files.length &&
        await askConfirm(`${st.files.length} image(s) are shown with the previous model.`,
          { title: 'Run the images again with this model?', ok: 'Run again', cancel: 'Not now' })) run([...st.files], false);
  });
  $('#inf-threshold').addEventListener('change', rerun);

  // ---------- the objects (overlapping classes) ----------
  // Each connected component of a class is an object; with interchangeable classes
  // (Cell A, B, C…) objects that touch or overlap are in different classes (app/instances.py).
  // any segmentation model (not tracking); the method by default: channels with
  // interchangeable classes, else shapes
  function setupInstances() {
    const it = st.results.find(r => r.tracks == null);
    $('#inf-inst').classList.toggle('hidden', !it);
    if (!it) return;
    const groups = !!(it.groups && it.groups.length);
    $('#inf-inst-method').value = groups ? 'channels' : 'shapes';
    // interchangeable classes: the objects are what the model is for, separated at once
    if (groups) separateObjects(true);
  }

  async function separateObjects(auto = false) {
    if (!st.sid) return;
    $('#inf-inst-msg').textContent = 'Separating…';
    try {
      const r = await api(`/api/inference/sessions/${st.sid}/instances`, {
        method: 'POST', json: { min_size: +$('#inf-inst-min').value || 0, method: $('#inf-inst-method').value },
      });
      let n = 0, o = 0;
      for (const c of $$('.res', resEl)) {
        const x = r[c._name];
        if (!x) continue;
        n += x.objects; o += x.overlapping;
        $('.inst-cap', c).textContent = `${x.objects} object${x.objects === 1 ? '' : 's'}` + (x.overlapping ? ` · ${x.overlapping} overlapping` : '');
        const im = new Image();
        im.onload = () => { c._inst = im; paint(c); };
        im.src = `/api/inference/sessions/${st.sid}/instances/${enc(c._name)}?t=${Date.now()}`;
      }
      $('#inf-inst-msg').textContent = `${n} object(s), ${o} overlapping another one · instances.csv in the zip`;
      $('[data-show=objects]').classList.remove('hidden');
      if ((auto && st.show === 'overlay') || !auto) setShow('objects');
    } catch (e) { $('#inf-inst-msg').textContent = ''; toast(e.message, true); }
  }
  $('#inf-inst-run').addEventListener('click', () => separateObjects());

  // ---------- display ----------
  const escapeAttr = t => String(t).replace(/[&<>"']/g, c => `&#${c.charCodeAt(0)};`);
  const safeColor = c => (/^#[0-9a-f]{6}$/i.test(c) ? c : '#ffffff');
  // classes: the mask holds the class of each pixel (0..N), each shown in its
  // color; overlapping classes: one bit per class, the colors of a pixel's classes mixed
  function colorize(maskImg, canvas, opaque, classes, overlap) {
    canvas.width = maskImg.naturalWidth; canvas.height = maskImg.naturalHeight;
    const x = canvas.getContext('2d');
    x.drawImage(maskImg, 0, 0);
    const id = x.getImageData(0, 0, canvas.width, canvas.height), d = id.data;
    const [r, g, b] = st.color;
    let cols = classes ? [[0, 0, 0], ...classes.map(c => hexToRgb(safeColor(c.color)))] : null;
    if (classes && overlap) {
      const rgb = cols.slice(1);
      cols = Array.from({ length: 256 }, (_, v) => {
        const on = rgb.filter((_, k) => v & (1 << k));
        return on.length ? [0, 1, 2].map(j => Math.round(on.reduce((a, c) => a + c[j], 0) / on.length)) : [0, 0, 0];
      });
    }
    for (let i = 0; i < d.length; i += 4) {
      if (cols) {
        const v = d[i] === 255 && !overlap ? 1 : d[i], c = cols[v] || [255, 255, 255];
        d[i] = c[0]; d[i + 1] = c[1]; d[i + 2] = c[2]; d[i + 3] = opaque || v ? 255 : 0;
        continue;
      }
      const on = d[i] > 127;
      if (opaque) { d[i] = d[i + 1] = d[i + 2] = on ? 255 : 0; d[i + 3] = 255; }
      else { d[i] = r; d[i + 1] = g; d[i + 2] = b; d[i + 3] = on ? 255 : 0; }
    }
    x.putImageData(id, 0, 0);
  }

  function makeCard(it) {
    const c = document.createElement('div');
    c.className = 'res';
    c.innerHTML = `<div class="frame"><img draggable="false"><canvas></canvas>
        <div class="split hidden"></div><span class="lbl l hidden" style="left:6px">image</span><span class="lbl r hidden" style="right:6px">prediction</span></div>
      <div class="cap"><span class="nm"></span><span class="muted">${it.width}×${it.height} · ${it.tracks != null
        ? `${it.tracks} track${it.tracks === 1 ? '' : 's'} <a href="#" class="tk-open" title="Open in Processing › Tracking: date by date, table, CSV">open</a>`
        : (it.coverage * 100).toFixed(1) + '%'}</span></div>` +
      (it.overlap ? '<div class="cap inst-cap muted"></div>' : '') +
      (it.classes ? `<div class="cap cls-shares">${it.classes.map((k, i) =>
        `<span title="${escapeAttr(k.name)}"><i style="background:${safeColor(k.color)}"></i>${((it.class_shares?.[i] || 0) * 100).toFixed(1)}%</span>`).join('')}</div>` : '');
    $('.nm', c).textContent = it.name;
    $('.nm', c).title = it.name;
    c._name = it.name;
    const base = `/api/inference/sessions/${st.sid}`;
    $('img', c).src = `${base}/imgs/${enc(it.name)}`;
    const m = new Image();
    m.onload = () => { c._mask = m; paint(c); };
    // U-Net tracking: the tracks, each in its color, instead of the mask
    c._tracks = it.tracks != null;
    c._classes = it.classes || null;
    c._overlap = !!it.overlap;
    m.src = `${base}/${c._tracks ? 'tracks' : 'masks'}/${enc(it.name)}`;
    if (c._tracks) $('.tk-open', c).addEventListener('click', e => { e.preventDefault(); showTab('process'); bus.emit('tk-open', it.source); });
    c._split = 0.5;
    const frame = $('.frame', c);
    let drag = false;
    const setSplit = e => {
      const r = frame.getBoundingClientRect();
      c._split = Math.min(1, Math.max(0, (e.clientX - r.left) / r.width));
      placeSplit(c);
    };
    frame.addEventListener('pointerdown', e => {
      if (st.mode !== 'column' || st.show === 'image') return;
      drag = true; frame.setPointerCapture(e.pointerId); setSplit(e);
    });
    frame.addEventListener('pointermove', e => { if (drag) setSplit(e); });
    frame.addEventListener('pointerup', () => (drag = false));
    frame.addEventListener('dblclick', () => {
      if (st.mode === 'mosaic') { setMode('column'); requestAnimationFrame(() => c.scrollIntoView({ block: 'center' })); }
    });
    return c;
  }

  function paint(c) {
    if (!c._mask) return;
    const cv = $('canvas', c);
    if (st.show === 'objects' && c._inst) {  // the objects separated, already in colors
      cv.width = c._inst.naturalWidth; cv.height = c._inst.naturalHeight;
      const x = cv.getContext('2d');
      x.clearRect(0, 0, cv.width, cv.height);
      x.drawImage(c._inst, 0, 0);
      cv.style.opacity = $('#inf-opacity').value / 100;
      cv.style.display = 'block';
      placeSplit(c);
      return;
    }
    if (c._tracks) {  // already in colors
      cv.width = c._mask.naturalWidth; cv.height = c._mask.naturalHeight;
      const x = cv.getContext('2d');
      if (st.show === 'mask') { x.fillStyle = '#000'; x.fillRect(0, 0, cv.width, cv.height); } else x.clearRect(0, 0, cv.width, cv.height);
      x.drawImage(c._mask, 0, 0);
    } else colorize(c._mask, cv, st.show === 'mask', c._classes, c._overlap);
    cv.style.opacity = st.show === 'mask' || c._tracks ? 1 : $('#inf-opacity').value / 100;  // tracks: their colors as they are
    cv.style.display = st.show === 'image' ? 'none' : 'block';
    placeSplit(c);
  }

  function placeSplit(c) {
    const split = st.mode === 'column' && st.show !== 'image';
    const cv = $('canvas', c);
    $('.split', c).classList.toggle('hidden', !split);
    $('.lbl.l', c).classList.toggle('hidden', !split);
    $('.lbl.r', c).classList.toggle('hidden', !split);
    if (split) {
      const p = c._split * 100;
      $('.split', c).style.left = `calc(${p}% - 1px)`;
      cv.style.clipPath = `inset(0 0 0 ${p}%)`;
    } else {
      cv.style.clipPath = 'none';
    }
  }

  function repaintAll() { $$('.res', resEl).forEach(paint); }
  function updateOpacity() {
    if (st.show === 'mask') return;
    $$('.res', resEl).forEach(c => { if (!c._tracks || st.show === 'objects') $('canvas', c).style.opacity = $('#inf-opacity').value / 100; });
  }

  function setMode(mode) {
    st.mode = mode;
    $$('#inf-mode button').forEach(b => b.classList.toggle('active', b.dataset.mode === mode));
    resEl.className = mode;
    // each mode keeps its own size
    const sz = $('#inf-size');
    if (mode === 'column') { sz.min = 300; sz.max = 2400; sz.value = st.colSize ||= 800; }
    else { sz.min = 100; sz.max = 1000; sz.value = st.mosSize ||= 260; }
    applySize();
    $$('.res', resEl).forEach(placeSplit);
  }
  function applySize() {
    const v = +$('#inf-size').value;
    if (st.mode === 'column') st.colSize = v; else st.mosSize = v;
    resEl.style.setProperty('--size', v + 'px');
    $('#inf-size-v').textContent = v + ' px';
  }
  $$('#inf-mode button').forEach(b => b.addEventListener('click', () => setMode(b.dataset.mode)));
  function setShow(v) {
    st.show = v;
    $$('#inf-show button').forEach(x => x.classList.toggle('active', x.dataset.show === v));
    repaintAll();
  }
  $$('#inf-show button').forEach(b => b.addEventListener('click', () => setShow(b.dataset.show)));
  $('#inf-size').addEventListener('input', applySize);
  $('#inf-opacity').addEventListener('input', updateOpacity);
  $('#inf-color').addEventListener('input', e => { st.color = hexToRgb(e.target.value); repaintAll(); });
  resEl.addEventListener('wheel', e => {
    if (!e.ctrlKey) return; // Ctrl + wheel: image size
    e.preventDefault();
    const sz = $('#inf-size');
    sz.value = Math.round(+sz.value * Math.exp(-e.deltaY * 0.001));
    applySize();
  }, { passive: false });

  function updateCount() {
    $('#inf-count').textContent = st.results.length ? `${st.results.length} result(s)` : '';
  }

  $('#inf-zip').addEventListener('click', () => {
    if (!st.sid || !st.results.length) return toast('No results', true);
    location.href = `/api/inference/sessions/${st.sid}/zip`;
  });
  $('#inf-to-ds').addEventListener('click', async () => {
    if (!st.sid || !st.results.length) return toast('No results', true);
    const name = await askText('The images and their predicted masks go to this dataset (existing or new), ' +
      'marked "to verify" in Annotation.', DATASETS[0]?.name || 'predictions',
      { title: 'Add to a dataset', ok: 'Add', placeholder: 'Dataset name' });
    if (!name) return;
    try {
      const r = await api(`/api/inference/sessions/${st.sid}/to_dataset`, { method: 'POST', json: { dataset: name.trim() } });
      toast(`${r.added} image(s) added to "${name}", to correct in Annotation`);
      refreshDatasets();
    } catch (e) { toast(e.message, true); }
  });
  $('#inf-clear').addEventListener('click', () => {
    st.sid = null; st.results = []; st.files = [];
    resetInstances();
    resEl.innerHTML = '';
    $('#inf-progress').classList.add('hidden');
    updateCount();
  });

  function resetInstances() {
    $('#inf-inst').classList.add('hidden');
    $('#inf-inst-msg').textContent = '';
    $('[data-show=objects]').classList.add('hidden');
    if (st.show === 'objects') setShow('overlay');
  }

  setMode('mosaic');
})();
