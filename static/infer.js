// Inference tab: pick or drop a model, drop images, view predictions as a mosaic
// or one under the other with a before/after slider, at an adjustable size.
// "Compare with" a second model: the same images predicted by both (a session
// each), shown side by side in each card.
(() => {
  const st = { sid: null, results: [], files: [], mode: 'mosaic', show: 'overlay', color: [0, 224, 255], running: false,
    sidB: null, resultsB: [], modelA: '', modelB: '' };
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
  function overlapClasses(name = $('#inf-model').value) {
    const m = MODELS.find(x => x.name === name);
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
    fillSelect($('#inf-model2'), [{ value: '', label: '— none —' }, ...list.filter(m => m.framework !== 'nnunet').map(m => ({
      value: m.name, label: `${m.name} · ${FRAMEWORK_NAMES[m.framework] || ''}` + (m.best ? ` (recall ${fmtPct(m.best.val.recall)})` : ''),
    }))], $('#inf-model2').value);
    applyMode();
  });
  bus.on('use-model', name => { $('#inf-model').value = name; applyMode(); });
  bus.on('tab', t => { if (t === 'infer') { refreshModels(); refreshDatasets(); refreshTestSets(); } });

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

  // the form of a prediction request: the second model takes the per-class
  // thresholds of the first when it has as many overlapping classes, else the threshold
  function predictForm(model, files) {
    const fd = new FormData();
    fd.append('model', model);
    fd.append('threshold', $('#inf-threshold').value);
    const cls = overlapClasses(model);
    if (perClass() && cls && cls.length === classThresholds().length) fd.append('thresholds', JSON.stringify(classThresholds()));
    for (const f of files) fd.append('files', f.file, f.file.name);
    return fd;
  }

  async function run(files, append) {
    const model = $('#inf-model').value;
    if (!model) { toast('Choose or drop a model', true); return; }
    if (is3dModel(model)) { bus.emit('infer3d-files', files); return; }
    files = files.filter(f => IMAGE_RE.test(f.path || f.file.name));
    if (!files.length) { toast('No image in what was dropped', true); return; }
    if (st.running) { toast('A prediction is already running', true); return; }
    const modelB = $('#inf-model2').value;
    // added images with other models than those shown: all of them again
    if (append && st.sid && (model !== st.modelA || modelB !== st.modelB)) { files = [...st.files, ...files]; append = false; }
    st.running = true;
    try {
      if (!append || !st.sid) {
        st.sid = (await api('/api/inference/sessions', { method: 'POST' })).id;
        st.sidB = modelB ? (await api('/api/inference/sessions', { method: 'POST' })).id : null;
        st.results = []; st.resultsB = []; st.files = [];
        st.modelA = model; st.modelB = modelB;
        // the settings of these predictions, for the export
        st.runSettings = { threshold: +$('#inf-threshold').value, thresholds: perClass() ? [...classThresholds()] : null,
          classes: (overlapClasses() || []).map(c => c.name) };
        resetInstances();
        resEl.innerHTML = '';
        setMode(st.mode);
      }
    } catch (e) { st.running = false; toast(e.message, true); return; }
    st.files.push(...files);
    const prog = $('#inf-progress');
    const BATCH = 4;
    let done = 0, errors = 0, errorsB = 0;
    try {
      for (let i = 0; i < files.length; i += BATCH) {
        const part = files.slice(i, i + BATCH);
        try {
          const r = await api(`/api/inference/sessions/${st.sid}/predict`, { method: 'POST', body: predictForm(model, part) });
          let rB = null;
          if (st.sidB) {
            try { rB = await api(`/api/inference/sessions/${st.sidB}/predict`, { method: 'POST', body: predictForm(modelB, part) }); }
            catch (e) { errorsB++; toast(`${modelB}: ${e.message}`, true); }
          }
          r.forEach((it, k) => {
            const itB = rB ? rB[k] : null;
            st.results.push(it);
            if (itB) st.resultsB.push(itB);
            resEl.appendChild(makeCard(it, itB));
          });
        } catch (e) { errors++; toast(e.message, true); }
        done = Math.min(files.length, i + BATCH);
        setProgress(prog, done, files.length, `Predicting… ${done} / ${files.length}`);
      }
      setupInstances();
      setProgress(prog, 1, 1, `${st.results.length} image(s) with "${model}"` + (modelB ? ` and "${modelB}"` : '') + ` at ${thresholdText()}`
        + (errors ? ` — ${errors} batch(es) failed` : '') + (errorsB ? ` — ${errorsB} batch(es) failed with "${modelB}"` : ''));
    } finally {
      st.running = false;
      updateCount();
    }
  }

  setupDrop($('#img-drop'), files => run(files, true));
  $('#img-pick').addEventListener('change', e => { run(filesFromInput(e.target), true); e.target.value = ''; });

  // ---------- a test set: data_examples/tests, or the Data tab ----------
  // the folders of data_examples/tests (by species: tests/celegans/…, tests/yeast/…),
  // then the datasets of Data whose name holds "test": all their images are added
  const testSets = { examples: [], data: [] };
  function fillTestSets() {
    const sel = $('#inf-ds'), cur = sel.value;
    sel.innerHTML = '';
    const groups = new Map();
    for (const t of testSets.examples) {
      const g = t.group || 'other';
      if (!groups.has(g)) groups.set(g, []);
      groups.get(g).push({ value: `ex:${t.path}`, label: `${t.name} (${t.count})` });
    }
    const data = testSets.data.map(d => ({ value: `ds:${d.name}`, label: `${d.name} (${d.count})` }));
    const order = [...groups.keys()].sort((a, b) => (a === 'other') - (b === 'other') || a.localeCompare(b));
    const all = [...order.map(g => [`tests / ${g}`, groups.get(g)]), ...(data.length ? [['Data', data]] : [])];
    if (!all.length) { fillSelect(sel, [], null, 'No test set'); return; }
    for (const [label, opts] of all) {
      const og = document.createElement('optgroup');
      og.label = label;
      for (const v of opts) {
        const o = document.createElement('option');
        o.value = v.value; o.textContent = v.label;
        og.appendChild(o);
      }
      sel.appendChild(og);
    }
    if ([...sel.options].some(o => o.value === cur)) sel.value = cur;
  }
  async function refreshTestSets() {
    try { testSets.examples = await api('/api/test-sets'); } catch { testSets.examples = []; }
    fillTestSets();
  }
  bus.on('datasets', list => {
    testSets.data = list.filter(d => d.count && /test/i.test(d.name));
    fillTestSets();
  });
  refreshTestSets();
  $('#inf-ds-add').addEventListener('click', async () => {
    const v = $('#inf-ds').value;
    if (!v) { toast('No test set in data_examples/tests, nor in Data', true); return; }
    const [kind, ref] = [v.slice(0, 2), v.slice(3)];
    try {
      let list;   // [name of the file, url]
      if (kind === 'ex') {
        const t = testSets.examples.find(t => t.path === ref);
        list = (t ? t.files : []).map(f => [f, `/api/test-sets/${ref.split('/').map(enc).join('/')}/image/${enc(f)}`]);
      } else {
        list = (await api(`/api/datasets/${enc(ref)}/items`)).map(it => [`${it.name}.png`, `/api/datasets/${enc(ref)}/image/${enc(it.name)}`]);
      }
      if (!list.length) { toast(`No image in "${ref}"`, true); return; }
      toast(`Loading the ${list.length} images of "${ref}"…`);
      const files = await Promise.all(list.map(async ([n, url]) => {
        const r = await fetch(url);
        if (!r.ok) throw new Error(`${n}: ${r.statusText}`);
        const b = await r.blob();
        return { file: new File([b], n, { type: b.type }), path: n };
      }));
      run(files, true);
    } catch (e) { toast(e.message, true); }
  });
  $('#inf-model').addEventListener('change', async () => {
    applyMode();
    if (!is3dModel($('#inf-model').value) && st.files.length &&
        await askConfirm(`${st.files.length} image(s) are shown with the previous model.`,
          { title: 'Run the images again with this model?', ok: 'Run again', cancel: 'Not now' })) run([...st.files], false);
  });
  $('#inf-model2').addEventListener('change', async () => {
    const m = $('#inf-model2').value;
    if (is3dModel($('#inf-model').value) || !st.files.length || m === st.modelB) return;
    if (await askConfirm(`${st.files.length} image(s) are shown` + (st.modelB ? ` compared with "${st.modelB}".` : ' with one model.'),
      { title: m ? `Run the images again, compared with "${m}"?` : 'Show the images with the first model only?', ok: 'Run again', cancel: 'Not now' }))
      run([...st.files], false);
  });
  $('#inf-threshold').addEventListener('change', rerun);

  // ---------- the objects (overlapping classes) ----------
  // Each connected component of a class is an object; with interchangeable classes
  // (Cell A, B, C…) objects that touch or overlap are in different classes (app/instances.py).
  // any segmentation model (not tracking); the method by default: channels with
  // interchangeable classes, else shapes
  // the sessions shown: [sid, results, model, index of its pane in the cards]
  const sessions = () => [[st.sid, st.results, st.modelA, 0], ...(st.sidB ? [[st.sidB, st.resultsB, st.modelB, 1]] : [])]
    .filter(([sid, res]) => sid && res.some(r => r.tracks == null));
  const hasGroups = res => res.some(r => r.groups && r.groups.length);
  function setupInstances() {
    const ss = sessions();
    $('#inf-inst').classList.toggle('hidden', !ss.length);
    $('#inf-combine-row').classList.toggle('hidden', ss.length < 2);
    if (!ss.length) return;
    $('#inf-inst-method').value = hasGroups(ss[0][1]) ? 'channels' : 'shapes';
    // interchangeable classes: the objects are what the model is for, separated at once
    if (ss.some(([, res]) => hasGroups(res))) separateObjects(true);
    else if (ss.length > 1 && $('#inf-combine').checked) combineObjects();
  }

  // ---------- A corrected by B ----------
  // B: a model of the parts of objects that no other covers, one blob per object;
  // each blob of B goes to the object of A it shares most with (app/instances.py
  // correct). Shown in a third pane of each card.
  async function combineObjects() {
    if (sessions().length < 2) return;
    const method = st.instMethods?.[0] || (hasGroups(st.results) ? 'channels' : 'shapes');
    const prev = st.instInfo?.text || '';
    $('#inf-inst-msg').textContent = [prev, 'A corrected by B…'].filter(Boolean).join(' · ');
    try {
      const r = await api(`/api/inference/sessions/${st.sid}/combine`, {
        method: 'POST', json: { other: st.sidB, min_size: +$('#inf-inst-min').value || 0, method },
      });
      if (!$('#inf-combine').checked) return;  // unchecked meanwhile
      let n = 0, nj = 0, na = 0;
      for (const c of $$('.res', resEl)) {
        const x = r[c._name];
        if (!x) continue;
        n += x.objects; nj += x.joined; na += x.added;
        let p = c._panes.find(q => q._combined);
        if (!p) {
          p = makePane(c, c._panes[0]._it, st.sid, ['A+B', 'A corrected by B'], c._panes[0]._it, 'combined');
          c._panes.push(p);
          $('.panes', c).appendChild(p);
          c.classList.add('trio');
          applyZoom(c);
        }
        $('.stats', p).textContent = `${x.objects} object${x.objects === 1 ? '' : 's'} (${x.a} in A)`;
        $('.inst-cap', p).textContent = `${x.joined} joined · ${x.added} added by B`;
        const im = new Image();
        im.onload = () => { p._mask = p._inst = im; paint(p); };
        im.src = `/api/inference/sessions/${st.sid}/combined/${enc(c._name)}?t=${Date.now()}`;
      }
      st.combined = true;
      st.combinedText = `${n} object(s), ${nj} blob(s) of B joining pieces of A, ${na} object(s) added (objects of A by ${method})`;
      resEl.classList.add('trios');
      $('#inf-inst-msg').textContent = [prev, `A corrected by B: ${st.combinedText} · combined.csv in the zip`].filter(Boolean).join(' · ');
    } catch (e) { $('#inf-inst-msg').textContent = prev; toast(e.message, true); }
  }
  function removeCombined() {
    st.combined = false;
    resEl.classList.remove('trios');
    for (const c of $$('.res', resEl)) {
      for (const p of c._panes.filter(q => q._combined)) p.parentNode.removeChild(p);
      c._panes = c._panes.filter(p => !p._combined);
      c.classList.remove('trio');
    }
    $('#inf-inst-msg').textContent = st.instInfo?.text || '';
  }
  $('#inf-combine').addEventListener('change', e => (e.target.checked ? combineObjects() : removeCombined()));

  async function separateObjects(auto = false) {
    const ss = sessions();
    if (!ss.length) return;
    $('#inf-inst-msg').textContent = 'Separating…';
    const msgs = [];
    st.instInfo = { methods: {}, min_size: +$('#inf-inst-min').value || 0, text: '' };
    st.instMethods = [];
    try {
      for (const [sid, res, model, k] of ss) {
        // at once: each model with its method (channels with interchangeable classes, else shapes)
        const method = auto ? (hasGroups(res) ? 'channels' : 'shapes') : $('#inf-inst-method').value;
        st.instMethods[k] = method;
        st.instInfo.methods['AB'[k]] = method === 'channels' ? 'Channels (connected components)' : 'Shapes (watershed + circle)';
        const r = await api(`/api/inference/sessions/${sid}/instances`, {
          method: 'POST', json: { min_size: +$('#inf-inst-min').value || 0, method },
        });
        let n = 0, o = 0;
        for (const c of $$('.res', resEl)) {
          const p = c._panes[k], x = p && r[p._name];
          if (!x) continue;
          n += x.objects; o += x.overlapping;
          $('.inst-cap', p).textContent = `${x.objects} object${x.objects === 1 ? '' : 's'}` + (x.overlapping ? ` · ${x.overlapping} overlapping` : '');
          const im = new Image();
          im.onload = () => { p._inst = im; paint(p); };
          im.src = `/api/inference/sessions/${sid}/instances/${enc(p._name)}?t=${Date.now()}`;
        }
        msgs.push((ss.length > 1 || st.sidB ? `${model}: ` : '') + `${n} object(s), ${o} overlapping another one` + (ss.length > 1 ? ` (${method})` : ''));
      }
      $('#inf-inst-msg').textContent = msgs.join(' · ') + ' · instances.csv in the zip';
      st.instInfo.text = msgs.join(' · ');
      $('[data-show=objects]').classList.remove('hidden');
      if ((auto && st.show === 'overlay') || !auto) setShow('objects');
      if (ss.length > 1 && $('#inf-combine').checked) await combineObjects();
    } catch (e) { $('#inf-inst-msg').textContent = msgs.join(' · '); toast(e.message, true); }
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

  // a card: the image with the prediction of each model (a pane each), its name under them
  function makeCard(it, itB) {
    const c = document.createElement('div');
    const pair = !!st.sidB;
    c.className = 'res' + (pair ? ' pair' : '');
    c.innerHTML = `<div class="panes"></div><div class="cap"><span class="nm"></span><span class="muted">${it.width}×${it.height}</span></div>`;
    $('.nm', c).textContent = it.name;
    $('.nm', c).title = it.name;
    c._name = it.name;
    c._split = 0.5;
    c._z = 1; c._tx = 0; c._ty = 0;  // zoom: factor, shift (fractions of the frame), the same in the panes
    c._panes = [makePane(c, it, st.sid, pair ? ['A', st.modelA] : null)];
    if (pair) c._panes.push(makePane(c, itB, st.sidB, ['B', st.modelB], it));
    c._panes.forEach(p => $('.panes', c).appendChild(p));
    return c;
  }

  // it: the result of a model (null: its prediction failed, the image alone, from `img`);
  // kind 'combined': A corrected by B, already in colors, loaded by combineObjects
  function makePane(c, it, sid, title, img = it, kind = null) {
    const p = document.createElement('div');
    p.className = 'pane';
    p._card = c;
    p._it = it;
    p._combined = kind === 'combined';
    p.innerHTML = (title ? '<div class="mname"><i></i><span></span></div>' : '') +
      `<div class="frame"><div class="zoom"><img draggable="false"><canvas></canvas></div>
        <div class="split hidden"></div><span class="lbl l hidden" style="left:6px">image</span><span class="lbl r hidden" style="right:6px">prediction</span>
        <span class="lbl z hidden" title="Double-click: the whole image again"></span></div>` +
      `<div class="cap muted stats">${p._combined ? '' : !it ? 'no prediction' : it.tracks != null
        ? `${it.tracks} track${it.tracks === 1 ? '' : 's'} <a href="#" class="tk-open" title="Open in Processing › Tracking: date by date, table, CSV">open</a>`
        : (it.coverage * 100).toFixed(1) + '% of the image'}</div>` +
      (it && it.tracks == null ? '<div class="cap inst-cap muted"></div>' : '') +
      (it && it.classes && !p._combined ? `<div class="cap cls-shares">${it.classes.map((k, i) =>
        `<span title="${escapeAttr(k.name)}"><i style="background:${safeColor(k.color)}"></i>${((it.class_shares?.[i] || 0) * 100).toFixed(1)}%</span>`).join('')}</div>` : '');
    if (title) {
      $('.mname i', p).textContent = title[0];
      $('.mname span', p).textContent = title[1];
      $('.mname', p).title = title[1];
    }
    const base = `/api/inference/sessions/${it ? sid : st.sid}`;
    $('img', p).src = `${base}/imgs/${enc(img.name)}`;
    if (it && p._combined) p._name = it.name;
    else if (it) {
      p._name = it.name;
      const m = new Image();
      m.onload = () => { p._mask = m; paint(p); };
      // U-Net tracking: the tracks, each in its color, instead of the mask
      p._tracks = it.tracks != null;
      p._classes = it.classes || null;
      p._overlap = !!it.overlap;
      m.src = `${base}/${p._tracks ? 'tracks' : 'masks'}/${enc(it.name)}`;
      if (p._tracks) $('.tk-open', p).addEventListener('click', e => { e.preventDefault(); showTab('process'); bus.emit('tk-open', it.source); });
    }
    // Stacked: the before / after slider, the same in the panes of a card.
    // Zoom (Shift + wheel, at the cursor) and its shift (drag), the same in the panes too.
    const frame = $('.frame', p);
    let drag = null;
    const setSplit = e => {
      const r = frame.getBoundingClientRect();
      c._split = Math.min(1, Math.max(0, (e.clientX - r.left) / r.width));
      c._panes.forEach(placeSplit);
    };
    frame.addEventListener('wheel', e => {
      if (!e.shiftKey || e.ctrlKey) return;
      e.preventDefault();
      const r = frame.getBoundingClientRect();
      zoomAt(c, (e.clientX - r.left) / r.width, (e.clientY - r.top) / r.height, Math.exp(-(e.deltaY || e.deltaX) * 0.002));
    }, { passive: false });
    frame.addEventListener('pointerdown', e => {
      if (e.button !== 0) return;
      const r = frame.getBoundingClientRect();
      const split = st.mode === 'column' && st.show !== 'image';
      const onSplit = split && Math.abs(e.clientX - r.left - c._split * r.width) < 14;
      if (c._z > 1 && !onSplit) drag = { x: e.clientX, y: e.clientY, tx: c._tx, ty: c._ty, w: r.width, h: r.height };
      else if (split) { drag = { split: true }; setSplit(e); }
      else return;
      frame.setPointerCapture(e.pointerId);
      if (!drag.split) frame.classList.add('panning');
    });
    frame.addEventListener('pointermove', e => {
      if (!drag) return;
      if (drag.split) return setSplit(e);
      c._tx = drag.tx + (e.clientX - drag.x) / drag.w;
      c._ty = drag.ty + (e.clientY - drag.y) / drag.h;
      applyZoom(c);
    });
    const end = () => { drag = null; frame.classList.remove('panning'); };
    frame.addEventListener('pointerup', end);
    frame.addEventListener('pointercancel', end);
    frame.addEventListener('dblclick', () => {
      if (c._z > 1) { c._z = 1; applyZoom(c); return; }  // zoomed: the whole image again
      if (st.mode === 'mosaic') { setMode('column'); requestAnimationFrame(() => c.scrollIntoView({ block: 'center' })); }
    });
    return p;
  }

  // zoom by f at (u, v) (fractions of the frame): that point stays under the cursor
  function zoomAt(c, u, v, f) {
    const z = Math.min(40, Math.max(1, c._z * f));
    c._tx = u - (u - c._tx) / c._z * z;
    c._ty = v - (v - c._ty) / c._z * z;
    c._z = z;
    applyZoom(c);
  }
  function applyZoom(c) {
    if (c._z <= 1.001) { c._z = 1; c._tx = c._ty = 0; }
    c._tx = Math.min(0, Math.max(1 - c._z, c._tx));  // the image always fills the frame
    c._ty = Math.min(0, Math.max(1 - c._z, c._ty));
    for (const p of c._panes) {
      const fr = $('.frame', p), on = c._z > 1;
      $('.zoom', p).style.transform = on ? `translate(${c._tx * 100}%, ${c._ty * 100}%) scale(${c._z})` : '';
      fr.classList.toggle('zoomed', on);
      fr.classList.toggle('px', c._z >= 4);  // the pixels, sharp
      $('.lbl.z', p).classList.toggle('hidden', !on);
      $('.lbl.z', p).textContent = `×${c._z.toFixed(c._z < 10 ? 1 : 0)}`;
      placeSplit(p);
    }
  }

  // p: a pane
  function paint(p) {
    if (!p._mask) return;
    const cv = $('canvas', p);
    if (st.show === 'objects' && p._inst) {  // the objects separated, already in colors
      cv.width = p._inst.naturalWidth; cv.height = p._inst.naturalHeight;
      const x = cv.getContext('2d');
      x.clearRect(0, 0, cv.width, cv.height);
      x.drawImage(p._inst, 0, 0);
      cv.style.opacity = $('#inf-opacity').value / 100;
      cv.style.display = 'block';
      placeSplit(p);
      return;
    }
    if (p._tracks || p._combined) {  // already in colors
      cv.width = p._mask.naturalWidth; cv.height = p._mask.naturalHeight;
      const x = cv.getContext('2d');
      if (st.show === 'mask') { x.fillStyle = '#000'; x.fillRect(0, 0, cv.width, cv.height); } else x.clearRect(0, 0, cv.width, cv.height);
      x.drawImage(p._mask, 0, 0);
    } else colorize(p._mask, cv, st.show === 'mask', p._classes, p._overlap);
    cv.style.opacity = st.show === 'mask' || p._tracks ? 1 : $('#inf-opacity').value / 100;  // tracks: their colors as they are
    cv.style.display = st.show === 'image' ? 'none' : 'block';
    placeSplit(p);
  }

  function placeSplit(p) {
    const split = st.mode === 'column' && st.show !== 'image';
    const cv = $('canvas', p);
    $('.split', p).classList.toggle('hidden', !split);
    $('.lbl.l', p).classList.toggle('hidden', !split);
    $('.lbl.r', p).classList.toggle('hidden', !split);
    if (split) {
      const c = p._card, q = c._split * 100;
      $('.split', p).style.left = `calc(${q}% - 1px)`;
      // the canvas is zoomed: the split in its own coordinates
      const local = Math.min(1, Math.max(0, (c._split - c._tx) / c._z));
      cv.style.clipPath = `inset(0 0 0 ${local * 100}%)`;
    } else {
      cv.style.clipPath = 'none';
    }
  }

  function repaintAll() { $$('.pane', resEl).forEach(paint); }
  function updateOpacity() {
    if (st.show === 'mask') return;
    $$('.pane', resEl).forEach(p => { if (!p._tracks || st.show === 'objects') $('canvas', p).style.opacity = $('#inf-opacity').value / 100; });
  }

  function setMode(mode) {
    st.mode = mode;
    $$('#inf-mode button').forEach(b => b.classList.toggle('active', b.dataset.mode === mode));
    resEl.className = mode + (st.sidB ? ' pairs' : '') + (st.combined ? ' trios' : '');
    // each mode keeps its own size
    const sz = $('#inf-size');
    if (mode === 'column') { sz.min = 300; sz.max = 2400; sz.value = st.colSize ||= 800; }
    else { sz.min = 100; sz.max = 1000; sz.value = st.mosSize ||= 260; }
    applySize();
    $$('.pane', resEl).forEach(placeSplit);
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
    st.sidB = null; st.resultsB = []; st.modelA = st.modelB = '';
    resEl.className = st.mode;
    resetInstances();
    resEl.innerHTML = '';
    $('#inf-progress').classList.add('hidden');
    updateCount();
  });

  function resetInstances() {
    st.instInfo = null;
    st.instMethods = null;
    st.combined = false;
    resEl.classList.remove('trios');
    $('#inf-inst').classList.add('hidden');
    $('#inf-inst-msg').textContent = '';
    $('[data-show=objects]').classList.add('hidden');
    if (st.show === 'objects') setShow('overlay');
  }

  // ---------- export: one HTML file ----------
  // static/export.html with the data of this inference in it: the models (their
  // record: training, scores, curves), the settings, and each image with the
  // prediction (mask, objects) of each model, as data URIs (a file opened from
  // the disk can then still color its masks in a canvas).
  const toDataURL = async url => {
    const b = await (await fetch(url)).blob();
    return new Promise((ok, ko) => { const r = new FileReader(); r.onload = () => ok(r.result); r.onerror = ko; r.readAsDataURL(b); });
  };
  async function exportHtml() {
    const cards = $$('.res', resEl);
    if (!st.sid || !cards.length) return toast('No results', true);
    if (st.running) return toast('A prediction is running', true);
    const now = new Date(), stamp = new Date(now - now.getTimezoneOffset() * 6e4).toISOString().slice(0, 16);
    const title = await askText('A single HTML file: the model' + (st.sidB ? 's' : '') + ' used (training, scores, curves) and all the results, ' +
      'to view as in Inference (mosaic, stacked, mask, objects, zoom), without the app.',
      `Inference ${st.modelA}${st.modelB ? ` vs ${st.modelB}` : ''}`, { title: 'Export as HTML', ok: 'Export', placeholder: 'Title' });
    if (!title) return;
    const prog = $('#inf-progress');
    try {
      const tpl = await (await fetch('/static/export.html', { cache: 'no-cache' })).text();
      const models = [];
      for (const [k, name] of [['A', st.modelA], ['B', st.modelB]]) {
        if (!name) continue;
        let history = null;
        try { history = await api(`/api/models/${enc(name)}/history`); } catch (e) { /* no record: an uploaded model */ }
        models.push({ key: k, name, summary: MODELS.find(m => m.name === name) || { name }, history });
      }
      const images = [];
      for (const [i, c] of cards.entries()) {
        setProgress(prog, i, cards.length, `Exporting… ${i} / ${cards.length}`);
        const p0 = c._panes[0];
        const it0 = p0._it || {};
        const img = await toDataURL($('img', p0).src);
        const panes = [];
        for (const p of c._panes.filter(q => !q._combined)) {  // the export shows A and B
          const it = p._it;
          if (!it || !p._mask) { panes.push(null); continue; }
          panes.push({
            coverage: it.coverage, classes: it.classes || null, class_shares: it.class_shares || null,
            overlap: !!it.overlap, tracks: it.tracks ?? null,
            objects: $('.inst-cap', p)?.textContent || '',
            mask: await toDataURL(p._mask.src),
            inst: p._inst ? await toDataURL(p._inst.src) : null,
          });
        }
        // A corrected by B, when shown: its picture of the objects
        const pc = st.combined && c._panes.find(q => q._combined && q._inst);
        const combined = pc ? { stats: $('.stats', pc).textContent, objects: $('.inst-cap', pc).textContent, inst: await toDataURL(pc._inst.src) } : null;
        images.push({ name: c._name, width: it0.width, height: it0.height, img, panes, combined });
      }
      const data = {
        title: title.trim(), date: stamp, models, images,
        settings: { ...(st.runSettings || {}), objects: st.instInfo ? { ...st.instInfo, shown: st.show === 'objects' } : null,
          combined: st.combined ? st.combinedText : null },
      };
      // in a <script type="application/json">: no "<" in it, so it cannot end the script
      const json = JSON.stringify(data).replace(/</g, '\\u003c');
      const html = tpl.replace('__EXPORT_DATA__', () => json).replace('<title>Inference</title>', () => `<title>${escapeAttr(data.title)}</title>`);
      const a = document.createElement('a');
      a.href = URL.createObjectURL(new Blob([html], { type: 'text/html' }));
      a.download = `${data.title.replace(/[\\/:*?"<>|]+/g, '_').slice(0, 120) || 'inference'}.html`;
      document.body.appendChild(a); a.click(); a.remove();
      setTimeout(() => URL.revokeObjectURL(a.href), 60000);
      setProgress(prog, 1, 1, `Exported: ${a.download} (${(html.length / 1e6).toFixed(1)} MB, ${images.length} image(s))`);
    } catch (e) { toast(e.message, true); prog.classList.add('hidden'); }
  }
  $('#inf-export').addEventListener('click', exportHtml);

  setMode('mosaic');
})();
