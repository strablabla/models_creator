// Processing tab: processings of the predicted (or annotated) masks.
// Tracking: the objects of a sequence of masks (2D images or 3D volumes, in
// name order) linked from frame to frame, by nearest neighbours, the Hungarian
// algorithm or a Kalman filter; the tracks drawn over the frames.
// Correction (2D): with "Correct" on, clicks pick two objects A and B; the
// buttons swap, join, cut... their tracks; the result can then be saved as the
// track labels of a dataset image (to train a U-Net tracking model).
(() => {
  const st = { sources: [], res: null, ver: 0, t: 0, cache: new Map(), sel: null, timer: null, method: 'hungarian',
               edit: false, picks: [] };
  const cv = $('#tk-canvas'), ctx = cv.getContext('2d');
  const src = () => st.sources.find(s => s.id === $('#tk-source').value);
  const qs = () => `source=${enc(st.res.source)}&v=${st.ver}`;

  // Same as color() in app/tracking.py
  const trackColor = id => `hsl(${(id * 137.508) % 360}, 75%, 55%)`;

  // ---------- sub-tabs (Tracking is the first processing) ----------
  $$('#proc-sub button').forEach(b => b.addEventListener('click', () => {
    $$('#proc-sub button').forEach(x => x.classList.toggle('active', x === b));
    $$('#tab-process .proc-pane').forEach(p => p.classList.toggle('hidden', p.id !== 'proc-' + b.dataset.sub));
  }));

  // ---------- sources ----------
  async function loadSources() {
    const cur = $('#tk-source').value;
    try { st.sources = await api('/api/tracking/sources'); } catch (e) { toast(e.message, true); return; }
    fillSelect($('#tk-source'), st.sources.map(s => ({
      value: s.id, label: `${s.kind_name} · ${s.name} · ${s.frames} frames${s.labels ? ' · track labels' : ''}${s.tracked ? ' · tracked' : ''}`,
    })), cur, 'No sequence: predict or annotate at least 2 images or volumes');
    sourceChanged(cur !== $('#tk-source').value || !st.res);
  }
  // from Inference: the tracks of an image predicted by a U-Net tracking model
  bus.on('tk-open', async id => {
    await loadSources();
    if (!st.sources.some(s => s.id === id)) return;
    $('#tk-source').value = id;
    sourceChanged();
  });

  function sourceChanged(load = true) {
    const s = src();
    $('#tk-src-info').textContent = !s ? '' : s.kind === 'ch2d'
      ? `${s.frames} dates, one per channel. Objects: the pixels of each channel above its Otsu threshold (inside the mask when it is drawn)${s.labels ? ', or the track labels (Labels)' : ''}.`
      : `${s.frames} frames, in name order: ${s.first} → ${s.last}` + (s.dims === 3 ? '. 3D: objects in 3D, shown as a projection along Z.' : '');
    $('#tk-class-row').classList.toggle('hidden', !(s && s.dims === 3 && s.classes.length > 1));
    const tk = !!s && s.kind === 'tk2d';
    $('#tk-method button[data-m=unet]').classList.toggle('hidden', !tk);
    if (tk && !s.tracked) setMethod('unet');
    if (!tk && st.method === 'unet') setMethod('hungarian');
    const lab = !!s && s.kind === 'ch2d' && s.labels;
    $('#tk-method button[data-m=labels]').classList.toggle('hidden', !lab);
    if (lab && !s.tracked) setMethod('labels');
    if (!lab && st.method === 'labels') setMethod('hungarian');
    if (s && s.dims === 3) {
      fillSelect($('#tk-class'), [{ value: '0', label: 'all classes' },
        ...s.classes.map((c, i) => ({ value: String(i + 1), label: c.name }))], $('#tk-class').value);
    }
    if (!load) return;
    if (s && s.tracked) api(`/api/tracking/result?source=${enc(s.id)}`).then(r => show(r, true)).catch(() => clear());
    else clear();
  }
  $('#tk-source').addEventListener('change', () => sourceChanged());
  $('#tk-refresh').addEventListener('click', loadSources);
  bus.on('tab', t => { if (t === 'process') loadSources(); else stop(); });

  // ---------- method and parameters ----------
  const HELP = {
    nearest: 'Each object goes to the nearest track, the closest pairs first. Simple and fast; identities may swap when objects come close.',
    hungarian: 'The links of a frame are chosen together: as many objects as possible, then the smallest sum of squared distances (Hungarian algorithm). Better with dense objects.',
    kalman: 'A Kalman filter (constant velocity) predicts where each track goes; predictions and objects are paired by the Hungarian algorithm. Keeps identities when objects cross; the gap may be longer.',
    unet: 'The U-Net tracking model gave, on each object, its move to the next date: each track goes where its move points. Objects that touch or cross are shared between their tracks. Max distance: for a track whose point falls outside every object. No gap.',
    labels: 'The track labels of the image as they are: each number is a track. To check them, or correct them (Correct, under the view).',
  };
  function setMethod(m) {
    st.method = m;
    $$('#tk-method button').forEach(b => b.classList.toggle('active', b.dataset.m === m));
    $('#tk-method-help').textContent = HELP[m];
    $$('#tk-form .tk-kalman').forEach(e => e.classList.toggle('hidden', m !== 'kalman'));
    $('#tk-gap').disabled = m === 'unet' || m === 'labels';
    ['#tk-dist', '#tk-minsize', '#tk-minlen'].forEach(q => { $(q).disabled = m === 'labels'; });
  }
  $$('#tk-method button').forEach(b => b.addEventListener('click', () => setMethod(b.dataset.m)));
  setMethod('hungarian');

  $('#tk-form').addEventListener('submit', async e => {
    e.preventDefault();
    const s = src();
    if (!s) return toast('No source', true);
    const btn = $('#tk-run');
    btn.disabled = true;
    $('#tk-msg').textContent = '';
    btn.textContent = 'Tracking…';
    try {
      const r = await api('/api/tracking/run', { method: 'POST', json: {
        source: s.id, method: st.method,
        max_dist: +$('#tk-dist').value, max_gap: +$('#tk-gap').value,
        min_size: +$('#tk-minsize').value, min_length: +$('#tk-minlen').value,
        cls: s.dims === 3 ? +($('#tk-class').value || 0) : 0,
        sigma_acc: +$('#tk-sacc').value, sigma_meas: +$('#tk-smeas').value,
      } });
      s.tracked = true;
      show(r, false);
      toast(`${r.tracks.length} track(s) in ${r.seconds} s`);
    } catch (err) {
      $('#tk-msg').textContent = err.message;
    } finally {
      btn.disabled = false;
      btn.textContent = 'Track';
    }
  });

  // ---------- result ----------
  function clear() {
    stop();
    st.res = null; st.sel = null; st.cache.clear(); st.picks = [];
    $('#tk-edit').classList.add('hidden');
    $('#tk-metrics').innerHTML = '';
    $('#tk-table').innerHTML = '';
    $('#tk-sel').textContent = '';
    $('#tk-empty').classList.remove('hidden');
    cv.classList.add('hidden');
    $('#tk-t').max = 0;
    $('#tk-t-v').textContent = '';
  }

  // keep: after a correction, stay on the same frame
  function show(res, restoreForm, keep = false) {
    stop();
    st.res = res; st.ver++; st.cache.clear(); st.picks = [];
    if (!keep || !res.tracks.some(t => t.id === st.sel)) st.sel = null;
    for (const tr of res.tracks) tr.byT = new Map(tr.points.map(p => [p.t, p]));
    const p = res.params;
    if (restoreForm) {  // the form shows the parameters of the result shown
      setMethod(p.method);
      $('#tk-dist').value = p.max_dist; $('#tk-gap').value = p.max_gap;
      $('#tk-minsize').value = p.min_size; $('#tk-minlen').value = p.min_length;
      $('#tk-sacc').value = p.sigma_acc; $('#tk-smeas').value = p.sigma_meas;
      if (res.dims === 3) $('#tk-class').value = String(p.class);
    }
    $('#tk-kf-row').classList.toggle('hidden', p.method !== 'kalman');
    $('#tk-empty').classList.add('hidden');
    cv.classList.remove('hidden');
    const n = res.tracks.length, nObj = res.objects.reduce((a, b) => a + b, 0);
    const mean = f => n ? res.tracks.reduce((a, t) => a + f(t), 0) / n : null;
    const names = { nearest: 'Nearest', hungarian: 'Hungarian', kalman: 'Kalman', unet: 'U-Net', labels: 'Labels' };
    const metric = (k, v) => `<div class="metric"><div class="k">${k}</div><div class="v">${v}</div></div>`;
    $('#tk-metrics').innerHTML =
      metric('Method', `${names[p.method]} <small>${res.edits ? `+ ${res.edits} correction${res.edits > 1 ? 's' : ''}` : res.seconds + ' s'}</small>`) +
      metric('Tracks', `${n}${res.dropped ? ` <small>+ ${res.dropped} short</small>` : ''}`) +
      metric('Objects / frame', (nObj / res.frames.length).toFixed(1)) +
      metric('Mean length', n ? `${mean(t => t.n).toFixed(1)} <small>frames</small>` : '–') +
      metric('Mean speed', n ? `${mean(t => t.speed).toFixed(1)} <small>px / frame</small>` : '–');
    renderTable();
    $('#tk-t').max = res.frames.length - 1;
    renderEdit();
    go(keep ? st.t : 0);
    if (st.sel != null) $$('#tk-table tr[data-id]').forEach(r => r.classList.toggle('sel', +r.dataset.id === st.sel));
  }

  function renderTable() {
    const res = st.res;
    const f1 = v => v.toFixed(1);
    $('#tk-table').innerHTML = `<thead><tr><th>Track</th><th>Frames</th><th>Points</th><th title="Distance travelled (px)">Path</th>
      <th title="From the first to the last position (px)">Net</th><th title="Path / duration (px per frame)">Speed</th><th title="Mean size (px or voxels)">Size</th></tr></thead><tbody>` +
      res.tracks.map(t => `<tr data-id="${t.id}"><td><span class="sw2" style="background:${trackColor(t.id)}"></span>${t.id}</td>
        <td>${t.start} – ${t.end}</td><td>${t.n}</td><td>${f1(t.path)}</td><td>${f1(t.net)}</td><td>${f1(t.speed)}</td>
        <td>${Math.round(t.points.reduce((a, p) => a + p.size, 0) / t.n)}</td></tr>`).join('') + '</tbody>';
    if (!res.tracks.length) $('#tk-table').innerHTML += '<tbody><tr><td colspan="7" class="muted">No track: try a larger max distance or a smaller min length.</td></tr></tbody>';
  }
  $('#tk-table').addEventListener('click', e => {
    const row = e.target.closest('tr[data-id]');
    if (!row) return;
    select(+row.dataset.id, true);
  });

  function select(id, jump) {
    st.sel = st.sel === id ? null : id;
    $$('#tk-table tr[data-id]').forEach(r => r.classList.toggle('sel', +r.dataset.id === st.sel));
    const tr = st.res.tracks.find(t => t.id === st.sel);
    $('#tk-sel').textContent = tr ? `track ${tr.id}: frames ${tr.start}–${tr.end} (${st.res.frames[tr.start]} → ${st.res.frames[tr.end]})` : '';
    if (tr && jump && (st.t < tr.start || st.t > tr.end)) go(tr.start);
    else draw();
    if (tr) $(`#tk-table tr[data-id="${tr.id}"]`)?.scrollIntoView({ block: 'nearest' });
  }

  // ---------- frames ----------
  function loadImg(url) {
    return new Promise((ok, ko) => { const i = new Image(); i.onload = () => ok(i); i.onerror = ko; i.src = url; });
  }
  function frame(t) {
    if (!st.cache.has(t)) {
      st.cache.set(t, Promise.all([loadImg(`/api/tracking/image/${t}?${qs()}`), loadImg(`/api/tracking/overlay/${t}?${qs()}`)])
        .then(([img, ov]) => ({ img, ov })));
    }
    return st.cache.get(t);
  }

  async function go(t) {
    if (!st.res) return;
    t = Math.max(0, Math.min(st.res.frames.length - 1, t));
    st.t = t;
    $('#tk-t').value = t;
    $('#tk-t-v').textContent = `${t + 1} / ${st.res.frames.length} · ${st.res.frames[t]} · ${st.res.objects[t]} objects`;
    const res = st.res;
    try {
      const f = await frame(t);
      if (st.t !== t || st.res !== res) return;
      st.frame = f;
      draw();
    } catch (e) { toast('Could not load the frame', true); }
    frame(t + 1 < res.frames.length ? t + 1 : t);  // prefetch
  }

  function draw() {
    const f = st.frame, res = st.res;
    if (!f || !res) return;
    const W = f.img.naturalWidth, H = f.img.naturalHeight;
    // the frame fills the stage (small volumes are enlarged); the canvas has
    // the resolution of the screen, so that trails and IDs stay sharp
    const s = Math.min($('#tk-stage').clientWidth / W, Math.max(260, innerHeight * 0.62) / H);
    const cw = Math.round(W * s), ch = Math.round(H * s), dpr = devicePixelRatio || 1;
    if (cv.width !== Math.round(cw * dpr) || cv.height !== Math.round(ch * dpr)) {
      cv.width = Math.round(cw * dpr); cv.height = Math.round(ch * dpr);
      cv.style.width = cw + 'px'; cv.style.height = ch + 'px';
    }
    st.scale = s;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.imageSmoothingEnabled = s < 2;
    ctx.globalAlpha = 1;
    ctx.drawImage(f.img, 0, 0, cw, ch);
    ctx.globalAlpha = $('#tk-opacity').value / 100;
    ctx.drawImage(f.ov, 0, 0, cw, ch);
    const t = st.t, trail = +$('#tk-trail').value, kf = $('#tk-kf').checked && res.params.method === 'kalman';
    const lw = 2, ids = $('#tk-ids').checked;
    // centroids are in pixel indices: pixel i covers [i, i + 1)
    const xy = p => kf ? [(p.fx + 0.5) * s, (p.fy + 0.5) * s] : [(p.x + 0.5) * s, (p.y + 0.5) * s];
    ctx.lineJoin = ctx.lineCap = 'round';
    ctx.font = '600 12px system-ui, sans-serif';
    for (const tr of res.tracks) {
      if (tr.start > t || tr.end < t - trail) continue;
      const on = st.sel == null || st.sel === tr.id;
      ctx.globalAlpha = on ? 1 : 0.3;
      ctx.strokeStyle = ctx.fillStyle = trackColor(tr.id);
      ctx.lineWidth = st.sel === tr.id ? lw * 2 : lw;
      if (trail > 0) {
        ctx.beginPath();
        let started = false;
        for (const p of tr.points) {
          if (p.t < t - trail || p.t > t) continue;
          const [x, y] = xy(p);
          if (started) ctx.lineTo(x, y); else { ctx.moveTo(x, y); started = true; }
        }
        ctx.stroke();
      }
      const p = tr.byT.get(t);
      if (!p) continue;
      const [x, y] = xy(p);
      ctx.beginPath();
      ctx.arc(x, y, lw * 2, 0, Math.PI * 2);
      ctx.fill();
      if (ids) {
        ctx.lineWidth = lw * 1.2;
        ctx.strokeStyle = '#000';
        ctx.strokeText(tr.id, x + lw * 3, y - lw * 3);
        ctx.fillText(tr.id, x + lw * 3, y - lw * 3);
      }
    }
    ctx.globalAlpha = 1;
    // the picked objects: a ring, dashed when at another frame
    st.picks.forEach((k, n) => {
      const x = (k.x + 0.5) * s, y = (k.y + 0.5) * s;
      ctx.setLineDash(k.t === t ? [] : [4, 4]);
      ctx.lineWidth = 2.5;
      ctx.strokeStyle = '#fff';
      ctx.beginPath();
      ctx.arc(x, y, Math.max(10, 7 * s), 0, Math.PI * 2);
      ctx.stroke();
      ctx.setLineDash([]);
      ctx.font = '700 14px system-ui, sans-serif';
      ctx.lineWidth = 3; ctx.strokeStyle = '#000'; ctx.fillStyle = '#fff';
      const lx = x - Math.max(10, 7 * s) - 12, ly = y - Math.max(10, 7 * s);
      ctx.strokeText('AB'[n], lx, ly); ctx.fillText('AB'[n], lx, ly);
    });
  }

  // a click on an object (or near a trail) selects its track; in correction
  // mode, it picks the object (A, then B)
  cv.addEventListener('click', e => {
    if (!st.res) return;
    const r = cv.getBoundingClientRect();
    const x = e.clientX - r.left, y = e.clientY - r.top, s = st.scale || 1;  // screen pixels
    if (st.edit) return pickAt(x / s, y / s);
    const trail = +$('#tk-trail').value;
    let best = null, bestD = Infinity;
    for (const tr of st.res.tracks) {
      for (const p of tr.points) {
        if (p.t > st.t || p.t < st.t - Math.max(trail, 0)) continue;
        const d = Math.hypot((p.x + 0.5) * s - x, (p.y + 0.5) * s - y);
        if (d < bestD) { bestD = d; best = tr.id; }
      }
    }
    if (best != null && bestD < 15) select(best, false);
    else if (st.sel != null) select(st.sel, false);  // click in the void: unselect
  });

  // ---------- correction ----------
  const canEdit = () => st.res && st.res.dims === 2;
  const canSave = () => st.res && ['ch2d', 'tk2d'].includes(st.res.kind);
  function renderEdit() {
    $('#tk-edit').classList.toggle('hidden', !canEdit());
    if (!canEdit()) return;
    $('#tk-save-labels').classList.toggle('hidden', !canSave());
    const sv = st.res.saved_to;
    $('#tk-saved').textContent = sv ? `saved: ${sv.dataset} › ${sv.item}` : '';
    $('#tk-undo').disabled = !st.res.undo;
    renderPicks();
  }
  function renderPicks() {
    const d = k => `<b>${'AB'[st.picks.indexOf(k)]}</b> ${k.track ? `track ${k.track}` : 'no track'}, date ${k.t}`;
    $('#tk-picks').innerHTML = !st.edit ? 'Turn on to pick objects and correct their tracks.'
      : st.picks.length ? st.picks.map(d).join(' · ') + (st.picks.length === 1 ? ' · then B (another date: ← →)' : '')
      : 'Click an object (A), then another (B).';
    const n = st.picks.length, [A, B] = st.picks;
    const ok = {
      swap: n === 2 && A.t === B.t && A.track && B.track && A.track !== B.track,
      // two tracks (or two loose objects) of the same date cannot become one
      join: n === 2 && !(A.track && A.track === B.track) && !(A.t === B.t && !!A.track === !!B.track),
      cut: n >= 1 && !!A.track, untrack: n >= 1 && !!A.track, delete: n >= 1 && !!A.track,
    };
    $$('#tk-edit [data-op]').forEach(b => { b.disabled = !st.edit || !ok[b.dataset.op]; });
  }
  $('#tk-editmode').addEventListener('change', e => {
    st.edit = e.target.checked; st.picks = [];
    renderPicks(); draw();
  });
  async function pickAt(x, y) {
    try {
      const k = await api(`/api/tracking/pick?source=${enc(st.res.source)}&t=${st.t}&x=${x}&y=${y}`);
      if (k.i < 0) { st.picks = []; }
      else {
        const same = st.picks.findIndex(q => q.t === k.t && q.i === k.i);
        if (same >= 0) st.picks.splice(same, 1);
        else st.picks = st.picks.length >= 2 ? [k] : [...st.picks, k];
      }
      renderPicks(); draw();
    } catch (err) { toast(err.message, true); }
  }
  async function doEdit(op) {
    const [A, B] = st.picks;
    if (!A) return;
    const btn = $(`#tk-edit [data-op="${op}"]`);
    if (btn.disabled) return;
    try {
      const r = await api('/api/tracking/edit', { method: 'POST', json: {
        source: st.res.source, op, t: A.t, i: A.i, t2: B ? B.t : 0, i2: B ? B.i : 0 } });
      show(r, false, true);
    } catch (err) { toast(err.message, true); }
  }
  $$('#tk-edit [data-op]').forEach(b => b.addEventListener('click', () => doEdit(b.dataset.op)));
  async function undo() {
    if (!st.res || !st.res.undo) return;
    try { show(await api('/api/tracking/undo', { method: 'POST', json: { source: st.res.source } }), false, true); }
    catch (err) { toast(err.message, true); }
  }
  $('#tk-undo').addEventListener('click', undo);
  $('#tk-save-labels').addEventListener('click', async () => {
    const res = st.res, s = src();
    let dataset = null;
    if (res.kind === 'ch2d') {
      if (s && s.labels && !(await askConfirm(`${s.item} (dataset ${s.dataset}) already has track labels: these ${res.tracks.length} tracks replace them.`,
        { title: 'Replace the track labels?', ok: 'Replace', danger: true }))) return;
    } else {
      const same = DATASETS.filter(d => d.channels === (s ? s.frames : 0)).map(d => d.name);
      dataset = await askText(`The image and its ${res.tracks.length} tracks go to this dataset (existing or new).` +
        (same.length ? `\nDatasets with ${s.frames} channels: ${same.join(', ')}` : ''), res.saved_to?.dataset || same[0] || 'tracks',
        { title: 'Save as track labels', ok: 'Save', placeholder: 'Dataset name' });
      if (!dataset) return;
    }
    try {
      const r = await api('/api/tracking/save_labels', { method: 'POST', json: { source: res.source, dataset } });
      res.saved_to = { dataset: r.dataset, item: r.item };
      renderEdit();
      refreshDatasets().catch(() => {});
      toast(`${r.tracks} track(s) saved as the track labels of ${r.dataset} › ${r.item}`);
    } catch (err) { toast(err.message, true); }
  });

  // ---------- playing ----------
  function stop() {
    clearInterval(st.timer); st.timer = null;
    $('#tk-play').textContent = '▶';
  }
  function play() {
    if (st.timer) return stop();
    if (!st.res) return;
    if (st.t >= st.res.frames.length - 1) go(0);
    $('#tk-play').textContent = '❚❚';
    st.timer = setInterval(() => {
      if (st.t >= st.res.frames.length - 1) return stop();
      go(st.t + 1);
    }, 150);
  }
  $('#tk-play').addEventListener('click', play);
  $('#tk-prev').addEventListener('click', () => { stop(); go(st.t - 1); });
  $('#tk-next').addEventListener('click', () => { stop(); go(st.t + 1); });
  $('#tk-t').addEventListener('input', e => { stop(); go(+e.target.value); });
  ['#tk-trail', '#tk-opacity', '#tk-ids', '#tk-kf'].forEach(s => $(s).addEventListener('input', draw));
  addEventListener('resize', () => { if (currentTab === 'process') draw(); });
  $('#tk-csv').addEventListener('click', () => {
    if (!st.res) return toast('No tracking result', true);
    location.href = `/api/tracking/csv?source=${enc(st.res.source)}`;
  });

  document.addEventListener('keydown', e => {
    if (currentTab !== 'process' || !st.res) return;
    const tag = e.target.tagName;
    if ((tag === 'INPUT' && !['range', 'checkbox'].includes(e.target.type)) || tag === 'SELECT' || tag === 'TEXTAREA') return;
    if (e.key === 'ArrowLeft') { e.preventDefault(); stop(); go(st.t - 1); }
    else if (e.key === 'ArrowRight') { e.preventDefault(); stop(); go(st.t + 1); }
    else if (e.key === ' ') { e.preventDefault(); play(); }
    else if (st.edit && canEdit() && !e.altKey && !e.metaKey) {
      const k = e.key.toLowerCase();
      if (e.ctrlKey && k === 'z') { e.preventDefault(); undo(); }
      else if (e.ctrlKey) return;
      else if (k === 'escape') { st.picks = []; renderPicks(); draw(); }
      else if (k === 'delete') doEdit('delete');
      else if ({ s: 'swap', j: 'join', c: 'cut', u: 'untrack' }[k]) doEdit({ s: 'swap', j: 'join', c: 'cut', u: 'untrack' }[k]);
    }
  });

  clear();
})();
