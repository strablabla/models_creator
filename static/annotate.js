// Annotation tab: image + mask overlay, brush / eraser / polygon / rectangle / fill,
// undo-redo, zoom and pan. The mask is a Uint8Array of 512x512 classes: 0 is the
// background, 1..N the classes of the dataset (one class: 0/1, saved as 0/255).
// With overlapping classes it holds one bit per class (class k: bit k - 1), so a
// pixel may have several; painting sets the bit of the class picked, erasing clears it.
(() => {
  const S = 512;
  const stage = $('#stage'), box = $('#canvases');
  const imgC = $('#img-canvas'), maskC = $('#mask-canvas'), uiC = $('#ui-canvas');
  const imgX = imgC.getContext('2d'), maskX = maskC.getContext('2d'), uiX = uiC.getContext('2d');
  const cursor = $('#cursor');

  const st = {
    ds: null, items: [], idx: -1, loadToken: 0,
    mask: new Uint8Array(S * S), undo: [], redo: [], dirty: false,
    tool: 'brush', size: 20, classes: [{ name: 'Object', color: '#ff2d55' }], active: 1, overlap: false,
    view: { scale: 1, tx: 0, ty: 0 },
    drawing: false, last: null, poly: [], rect: null, panning: null, spaceDown: false, mouse: null,
  };

  // ---------- rendering ----------
  let renderQueued = false;
  function render() {
    if (renderQueued) return;
    renderQueued = true;
    requestAnimationFrame(() => {
      renderQueued = false;
      const id = maskX.createImageData(S, S), d = id.data, m = st.mask;
      const cols = colorTable();
      const outline = $('#mask-outline').checked;
      for (let i = 0; i < S * S; i++) {
        const v = m[i];
        if (!v) continue;
        if (outline) {
          const x = i % S, y = (i / S) | 0;
          const inner = x > 0 && x < S - 1 && y > 0 && y < S - 1 && m[i - 1] === v && m[i + 1] === v && m[i - S] === v && m[i + S] === v;
          if (inner) continue;
        }
        const [r, g, b] = cols[v] || [255, 255, 255];
        const k = i * 4;
        d[k] = r; d[k + 1] = g; d[k + 2] = b; d[k + 3] = 255;
      }
      maskX.putImageData(id, 0, 0);
      drawUI();
    });
  }

  // the color of each mask value; with overlapping classes the mean of the
  // colors of its classes
  function colorTable() {
    const rgb = st.classes.map(c => hexToRgb(c.color));
    if (!st.overlap) return [[0, 0, 0], ...rgb];
    return Array.from({ length: 256 }, (_, v) => {
      const on = rgb.filter((_, k) => v & (1 << k));
      if (!on.length) return v ? [255, 255, 255] : [0, 0, 0];
      return [0, 1, 2].map(j => Math.round(on.reduce((a, c) => a + c[j], 0) / on.length));
    });
  }

  function drawUI() {
    uiX.clearRect(0, 0, S, S);
    const lw = 1.5 / st.view.scale;
    uiX.lineWidth = lw;
    if (st.poly.length) {
      uiX.strokeStyle = '#fff';
      uiX.fillStyle = 'rgba(255,255,255,.15)';
      uiX.beginPath();
      st.poly.forEach((p, i) => (i ? uiX.lineTo(p[0], p[1]) : uiX.moveTo(p[0], p[1])));
      if (st.mouse) uiX.lineTo(st.mouse[0], st.mouse[1]);
      uiX.closePath();
      uiX.fill();
      uiX.stroke();
      for (const p of st.poly) {
        uiX.fillStyle = '#fff';
        uiX.fillRect(p[0] - 2 * lw, p[1] - 2 * lw, 4 * lw, 4 * lw);
      }
    }
    if (st.rect) {
      const [x0, y0, x1, y1] = st.rect;
      uiX.strokeStyle = '#fff';
      uiX.setLineDash([4 * lw, 3 * lw]);
      uiX.strokeRect(Math.min(x0, x1), Math.min(y0, y1), Math.abs(x1 - x0), Math.abs(y1 - y0));
      uiX.setLineDash([]);
    }
  }

  function applyView() {
    const v = st.view;
    box.style.transform = `translate(${v.tx}px, ${v.ty}px) scale(${v.scale})`;
    imgC.style.imageRendering = v.scale >= 2 ? 'pixelated' : 'auto';
    updateCursor();
    drawUI();
  }

  function fit() {
    const r = stage.getBoundingClientRect();
    const s = Math.min(r.width / S, r.height / S) * 0.94;
    st.view = { scale: s, tx: (r.width - S * s) / 2, ty: (r.height - S * s) / 2 };
    applyView();
  }

  function toImage(e) {
    const r = stage.getBoundingClientRect();
    return [(e.clientX - r.left - st.view.tx) / st.view.scale, (e.clientY - r.top - st.view.ty) / st.view.scale];
  }

  function updateCursor() {
    const show = st.mouse && ['brush', 'eraser'].includes(effectiveTool()) && st.idx >= 0;
    cursor.style.display = show ? 'block' : 'none';
    if (!show) return;
    const d = st.size * st.view.scale;
    cursor.style.width = cursor.style.height = d + 'px';
    cursor.style.left = st.mouse[0] * st.view.scale + st.view.tx + 'px';
    cursor.style.top = st.mouse[1] * st.view.scale + st.view.ty + 'px';
    cursor.style.borderColor = effectiveTool() === 'eraser' ? '#ffd23f' : '#fff';
  }

  function effectiveTool() { return st.spaceDown ? 'pan' : st.tool; }

  function setStageClass() {
    const t = effectiveTool();
    stage.classList.toggle('pan', t === 'pan');
    stage.classList.toggle('poly', t === 'polygon' || t === 'rect');
    stage.classList.toggle('fillc', t === 'fill');
  }

  // ---------- editing primitives ----------
  function pushUndo() {
    st.undo.push(st.mask.slice());
    if (st.undo.length > 60) st.undo.shift();
    st.redo = [];
  }
  function changed() { st.dirty = true; $('#an-dirty').textContent = '● modified'; render(); }

  // "keep other classes": painting changes only the background (and the pixels
  // of its class), erasing only the pixels of the class picked
  const protect = () => !st.overlap && st.classes.length > 1 && $('#an-protect').checked;
  const bit = () => 1 << (st.active - 1);
  function put(i, v) {
    const m = st.mask;
    if (st.overlap) m[i] = v ? m[i] | bit() : m[i] & ~bit();
    else if (!protect() || (v ? m[i] === 0 || m[i] === v : m[i] === st.active)) m[i] = v;
  }

  function stamp(cx, cy, v) {
    const r = st.size / 2, m = st.mask, keep = protect() || st.overlap;
    const r2 = r * r;
    const y0 = Math.max(0, Math.floor(cy - r)), y1 = Math.min(S - 1, Math.ceil(cy + r));
    for (let y = y0; y <= y1; y++) {
      const dy = y + 0.5 - cy;
      const h = r2 - dy * dy;
      if (h < 0) continue;
      const w = Math.sqrt(h);
      const x0 = Math.max(0, Math.ceil(cx - w - 0.5)), x1 = Math.min(S - 1, Math.floor(cx + w - 0.5));
      if (keep) for (let i = y * S + x0; i <= y * S + x1; i++) put(i, v);
      else m.fill(v, y * S + x0, y * S + x1 + 1);
    }
    if (st.size <= 1.5) {
      const x = Math.floor(cx), y = Math.floor(cy);
      if (x >= 0 && y >= 0 && x < S && y < S) put(y * S + x, v);
    }
  }

  function line(a, b, v) {
    const dist = Math.hypot(b[0] - a[0], b[1] - a[1]);
    const step = Math.max(0.5, st.size / 4);
    const n = Math.max(1, Math.ceil(dist / step));
    for (let i = 1; i <= n; i++) stamp(a[0] + (b[0] - a[0]) * i / n, a[1] + (b[1] - a[1]) * i / n, v);
  }

  function fillPath(drawPath, v) {
    const c = document.createElement('canvas');
    c.width = c.height = S;
    const x = c.getContext('2d');
    x.fillStyle = '#fff';
    x.beginPath();
    drawPath(x);
    x.fill();
    const d = x.getImageData(0, 0, S, S).data;
    for (let i = 0; i < S * S; i++) if (d[i * 4 + 3] > 127) put(i, v);
  }

  function closePolygon(erase) {
    if (st.poly.length >= 3) {
      pushUndo();
      const pts = st.poly;
      fillPath(x => pts.forEach((p, i) => (i ? x.lineTo(p[0], p[1]) : x.moveTo(p[0], p[1]))), erase ? 0 : st.active);
      changed();
    }
    st.poly = [];
    drawUI();
  }

  function floodFill(px, py, v) {
    const x0 = Math.floor(px), y0 = Math.floor(py);
    if (x0 < 0 || y0 < 0 || x0 >= S || y0 >= S) return;
    const m = st.mask, from = m[y0 * S + x0];
    // overlapping classes: the region of the same classes gets (or loses) the class picked
    if (st.overlap) v = v ? from | bit() : from & ~bit();
    if (from === v) return;
    pushUndo();
    const stack = [y0 * S + x0];
    m[y0 * S + x0] = v;
    while (stack.length) {
      const i = stack.pop(), x = i % S;
      if (x > 0 && m[i - 1] === from) { m[i - 1] = v; stack.push(i - 1); }
      if (x < S - 1 && m[i + 1] === from) { m[i + 1] = v; stack.push(i + 1); }
      if (i >= S && m[i - S] === from) { m[i - S] = v; stack.push(i - S); }
      if (i < S * (S - 1) && m[i + S] === from) { m[i + S] = v; stack.push(i + S); }
    }
    changed();
  }

  // ---------- pointer ----------
  stage.addEventListener('contextmenu', e => e.preventDefault());
  stage.addEventListener('pointerdown', e => {
    if (st.idx < 0) return;
    stage.setPointerCapture(e.pointerId);
    const p = toImage(e);
    const tool = effectiveTool();
    if (tool === 'pan' || e.button === 1 || e.button === 2) {
      st.panning = { x: e.clientX, y: e.clientY, tx: st.view.tx, ty: st.view.ty };
      stage.classList.add('panning');
      return;
    }
    if (e.button !== 0) return;
    if (tool === 'brush' || tool === 'eraser') {
      pushUndo();
      st.drawing = true;
      st.drawValue = tool === 'eraser' || e.shiftKey ? 0 : st.active;
      st.last = p;
      stamp(p[0], p[1], st.drawValue);
      changed();
    } else if (tool === 'polygon') {
      const last = st.poly[st.poly.length - 1];
      if (!last || Math.hypot(last[0] - p[0], last[1] - p[1]) > 2 / st.view.scale) st.poly.push(p);
      drawUI();
    } else if (tool === 'rect') {
      st.rect = [p[0], p[1], p[0], p[1]];
      st.rectErase = e.shiftKey;
    } else if (tool === 'fill') {
      floodFill(p[0], p[1], e.shiftKey ? 0 : st.active);
    }
  });

  stage.addEventListener('pointermove', e => {
    const p = toImage(e);
    st.mouse = p;
    if (st.panning) {
      st.view.tx = st.panning.tx + e.clientX - st.panning.x;
      st.view.ty = st.panning.ty + e.clientY - st.panning.y;
      applyView();
      return;
    }
    if (st.drawing) {
      line(st.last, p, st.drawValue);
      st.last = p;
      changed();
    } else if (st.rect) {
      st.rect[2] = p[0]; st.rect[3] = p[1];
      drawUI();
    } else if (st.poly.length) {
      drawUI();
    }
    updateCursor();
  });

  function endPointer(e) {
    if (st.panning) { st.panning = null; stage.classList.remove('panning'); }
    st.drawing = false;
    if (st.rect) {
      const [x0, y0, x1, y1] = st.rect;
      st.rect = null;
      if (Math.abs(x1 - x0) >= 1 && Math.abs(y1 - y0) >= 1) {
        pushUndo();
        fillPath(x => x.rect(Math.min(x0, x1), Math.min(y0, y1), Math.abs(x1 - x0), Math.abs(y1 - y0)), st.rectErase || e.shiftKey ? 0 : st.active);
        changed();
      }
      drawUI();
    }
  }
  stage.addEventListener('pointerup', endPointer);
  stage.addEventListener('pointercancel', endPointer);
  stage.addEventListener('pointerleave', () => { st.mouse = null; updateCursor(); });
  stage.addEventListener('dblclick', e => { if (st.tool === 'polygon') closePolygon(e.shiftKey); });

  stage.addEventListener('wheel', e => {
    e.preventDefault();
    const r = stage.getBoundingClientRect();
    const mx = e.clientX - r.left, my = e.clientY - r.top;
    const f = Math.exp(-e.deltaY * 0.0015);
    const ns = Math.min(30, Math.max(0.1, st.view.scale * f));
    st.view.tx = mx - (mx - st.view.tx) * ns / st.view.scale;
    st.view.ty = my - (my - st.view.ty) * ns / st.view.scale;
    st.view.scale = ns;
    applyView();
  }, { passive: false });

  new ResizeObserver(() => { if (currentTab === 'annotate') fit(); }).observe(stage);

  // ---------- toolbar ----------
  function setTool(t) {
    if (st.tool === 'polygon' && t !== 'polygon') { st.poly = []; drawUI(); }
    st.tool = t;
    $$('#tools button').forEach(b => b.classList.toggle('active', b.dataset.tool === t));
    setStageClass();
    updateCursor();
  }
  $$('#tools button').forEach(b => b.addEventListener('click', () => setTool(b.dataset.tool)));

  function setSize(v) {
    st.size = Math.max(1, Math.min(120, Math.round(v)));
    $('#brush-size').value = st.size;
    $('#brush-size-v').textContent = st.size;
    updateCursor();
  }
  $('#brush-size').addEventListener('input', e => setSize(+e.target.value));
  const opacity = () => { maskC.style.opacity = $('#mask-visible').checked ? $('#mask-opacity').value / 100 : 0; };
  $('#mask-opacity').addEventListener('input', opacity);
  $('#mask-visible').addEventListener('change', opacity);
  $('#mask-outline').addEventListener('change', render);
  opacity();

  function undo() {
    if (!st.undo.length) return;
    st.redo.push(st.mask);
    st.mask = st.undo.pop();
    changed();
  }
  function redo() {
    if (!st.redo.length) return;
    st.undo.push(st.mask);
    st.mask = st.redo.pop();
    changed();
  }
  $('#undo').addEventListener('click', undo);
  $('#redo').addEventListener('click', redo);
  $('#invert').addEventListener('click', () => { if (st.idx < 0) return; pushUndo(); const a = st.active, m = st.mask, b = bit(); for (let i = 0; i < S * S; i++) m[i] = st.overlap ? m[i] ^ b : m[i] === 0 ? a : m[i] === a ? 0 : m[i]; changed(); });
  $('#clear').addEventListener('click', () => { if (st.idx < 0) return; pushUndo(); st.mask.fill(0); changed(); });
  $('#fit').addEventListener('click', fit);
  $('#save').addEventListener('click', () => save());
  $('#prev').addEventListener('click', () => go(st.idx - 1));
  $('#next').addEventListener('click', () => go(st.idx + 1));
  $('#delete-item').addEventListener('click', async () => {
    const it = st.items[st.idx];
    if (!it || !(await askConfirm(`"${it.name}" and its mask leave the dataset "${st.ds}".`,
      { title: 'Remove this image?', ok: 'Remove', danger: true }))) return;
    await api(`/api/datasets/${enc(st.ds)}/items/${enc(it.name)}`, { method: 'DELETE' });
    st.dirty = false;
    const i = st.idx;
    st.items.splice(i, 1);
    st.idx = -1;
    renderList();
    if (st.items.length) go(Math.min(i, st.items.length - 1)); else showEmpty('This dataset is empty.');
  });

  // ---------- keyboard ----------
  document.addEventListener('keydown', e => {
    if (currentTab !== 'annotate') return;
    const tag = e.target.tagName;
    if ((tag === 'INPUT' && !['range', 'checkbox', 'color'].includes(e.target.type)) || tag === 'SELECT' || tag === 'TEXTAREA') return;
    const k = e.key.toLowerCase();
    if (e.ctrlKey || e.metaKey) {
      if (k === 'z' && !e.shiftKey) { e.preventDefault(); undo(); }
      else if (k === 'y' || (k === 'z' && e.shiftKey)) { e.preventDefault(); redo(); }
      else if (k === 's') { e.preventDefault(); save(); }
      return;
    }
    if (k === ' ') { e.preventDefault(); if (!st.spaceDown) { st.spaceDown = true; setStageClass(); updateCursor(); } return; }
    const tools = { b: 'brush', e: 'eraser', p: 'polygon', r: 'rect', f: 'fill' };
    if (tools[k]) setTool(tools[k]);
    else if (k === '[') setSize(st.size / 1.25);
    else if (k === ']') setSize(st.size * 1.25 + 1);
    else if (k === 'h') { $('#mask-visible').checked = !$('#mask-visible').checked; opacity(); }
    else if (k === 'o') { $('#mask-outline').checked = !$('#mask-outline').checked; render(); }
    else if (k === '0') fit();
    else if (k >= '1' && k <= '9') setActive(+k);
    else if (k === 'v') markVerified();
    else if (k === 'arrowleft' || k === 'a') { e.preventDefault(); go(st.idx - 1); }
    else if (k === 'arrowright' || k === 'd') { e.preventDefault(); go(st.idx + 1); }
    else if (k === 'enter' && st.tool === 'polygon') closePolygon(e.shiftKey);
    else if (k === 'escape') { st.poly = []; st.rect = null; drawUI(); }
    else if (k === 'backspace' && st.poly.length) { st.poly.pop(); drawUI(); }
  });
  document.addEventListener('keyup', e => {
    if (e.key === ' ') { st.spaceDown = false; setStageClass(); updateCursor(); }
  });

  // ---------- loading / saving ----------
  function loadImg(src) {
    return new Promise((res, rej) => { const i = new Image(); i.onload = () => res(i); i.onerror = rej; i.src = src; });
  }

  async function save() {
    const it = st.items[st.idx];
    if (!it || !st.dirty) return true;
    const c = document.createElement('canvas');
    c.width = c.height = S;
    const x = c.getContext('2d'), id = x.createImageData(S, S), d = id.data;
    let any = false;
    // one class: 0 / 255; several: the class numbers; overlapping: the bits
    const one = st.classes.length === 1 && !st.overlap;
    for (let i = 0; i < S * S; i++) {
      const v = one ? (st.mask[i] ? 255 : 0) : st.mask[i];
      if (v) any = true;
      d[i * 4] = d[i * 4 + 1] = d[i * 4 + 2] = v; d[i * 4 + 3] = 255;
    }
    x.putImageData(id, 0, 0);
    const blob = await new Promise(r => c.toBlob(r, 'image/png'));
    const fd = new FormData();
    fd.append('file', blob, it.name + '.png');
    try {
      await api(`/api/datasets/${enc(st.ds)}/mask/${enc(it.name)}`, { method: 'PUT', body: fd });
      st.dirty = false;
      $('#an-dirty').textContent = 'saved';
      it.annotated = any;
      const th = $(`.thumb[data-i="${st.idx}"] .dot`);
      if (th) th.classList.toggle('on', any);
      updateCount();
      return true;
    } catch (e) {
      toast('Could not save: ' + e.message, true);
      return false;
    }
  }

  async function go(i) {
    if (i < 0 || i >= st.items.length || i === st.idx) return;
    if (st.dirty && !(await save())) return;
    st.idx = i;
    const it = st.items[i];
    const token = ++st.loadToken;
    $$('.thumb.sel').forEach(t => t.classList.remove('sel'));
    const th = $(`.thumb[data-i="${i}"]`);
    if (th) { th.classList.add('sel'); th.scrollIntoView({ block: 'nearest' }); }
    $('#an-name').textContent = it.name;
    $('#an-pos').textContent = `${i + 1} / ${st.items.length}`;
    renderReview();
    $('#an-dirty').textContent = '';
    const base = `/api/datasets/${enc(st.ds)}`;
    try {
      const [img, mask] = await Promise.all([
        loadImg(`${base}/image/${enc(it.name)}?t=${Date.now()}`),
        loadImg(`${base}/mask/${enc(it.name)}?t=${Date.now()}`),
      ]);
      if (token !== st.loadToken) return;
      imgX.clearRect(0, 0, S, S);
      imgX.drawImage(img, 0, 0, S, S);
      const c = document.createElement('canvas');
      c.width = c.height = S;
      const x = c.getContext('2d');
      x.drawImage(mask, 0, 0, S, S);
      const d = x.getImageData(0, 0, S, S).data;
      const m = new Uint8Array(S * S);
      const one = st.classes.length === 1, full = (1 << st.classes.length) - 1;  // 255 is class 1
      for (let k = 0; k < S * S; k++) {
        const v = d[k * 4];
        m[k] = st.overlap ? v & full : one ? (v > 0 ? 1 : 0) : v === 255 ? 1 : v;
      }
      st.mask = m;
      st.undo = []; st.redo = []; st.poly = []; st.dirty = false;
      $('#stage-empty').classList.add('hidden');
      box.classList.remove('hidden');
      render();
    } catch (e) {
      toast('Could not load ' + it.name, true);
    }
  }

  function updateCount() {
    const a = st.items.filter(i => i.annotated).length;
    const r = st.items.filter(i => i.to_review).length;
    $('#an-count').textContent = `${a} / ${st.items.length} annotated` + (r ? ` · ${r} to verify` : '');
  }

  // ---------- predicted masks to verify ----------
  function renderReview() {
    const it = st.items[st.idx];
    const on = !!(it && it.to_review);
    $('#an-review').classList.toggle('hidden', !on);
    $('#an-verified').classList.toggle('hidden', !on);
  }

  async function markVerified() {
    const it = st.items[st.idx];
    if (!it || !it.to_review) return;
    if (st.dirty && !(await save())) return;
    try {
      await api(`/api/datasets/${enc(st.ds)}/review/${enc(it.name)}`, { method: 'PUT', json: { to_review: false } });
    } catch (e) { toast(e.message, true); return; }
    it.to_review = false;
    const th = $(`.thumb[data-i="${st.idx}"] .rev`);
    if (th) th.remove();
    renderReview();
    updateCount();
    // on to the next one to verify, after this one, then from the start
    const n = st.items.length;
    for (let k = 1; k < n; k++) {
      const j = (st.idx + k) % n;
      if (st.items[j].to_review) { if ($('#an-only-review').checked) renderList(); go(j); return; }
    }
    toast('All the masks of this dataset are verified');
    if ($('#an-only-review').checked) renderList();
  }
  $('#an-verified').addEventListener('click', markVerified);

  function renderList() {
    const el = $('#an-list');
    el.innerHTML = '';
    const onlyEmpty = $('#an-only-empty').checked, onlyReview = $('#an-only-review').checked;
    st.items.forEach((it, i) => {
      if (onlyEmpty && it.annotated && i !== st.idx) return;
      if (onlyReview && !it.to_review && i !== st.idx) return;
      const d = document.createElement('div');
      d.className = 'thumb' + (i === st.idx ? ' sel' : '');
      d.dataset.i = i;
      d.innerHTML = `<img loading="lazy"><span class="dot${it.annotated ? ' on' : ''}"></span>` +
        (it.to_review ? '<span class="rev" title="Prediction to verify">?</span>' : '') + '<span class="nm"></span>';
      $('img', d).src = `/api/datasets/${enc(st.ds)}/image/${enc(it.name)}?size=128`;
      $('.nm', d).textContent = it.name;
      d.title = it.name;
      d.addEventListener('click', () => go(i));
      el.appendChild(d);
    });
    if (!el.children.length && st.items.length) {  // a filter hides every image: say which
      const why = onlyReview ? 'No mask to verify in this dataset' : 'Every image of this dataset is annotated';
      el.innerHTML = `<div class="muted small" style="grid-column: 1 / -1; padding: 8px 2px">${why}: uncheck "${onlyReview ? 'to verify' : 'not annotated'}" above to see the ${st.items.length} images.</div>`;
    }
    updateCount();
  }
  $('#an-only-empty').addEventListener('change', renderList);
  $('#an-only-review').addEventListener('change', renderList);

  function showEmpty(msg) {
    $('#stage-empty').textContent = msg;
    $('#stage-empty').classList.remove('hidden');
    box.classList.add('hidden');
    $('#an-name').textContent = '';
    $('#an-pos').textContent = '';
    $('#an-review').classList.add('hidden');
    $('#an-verified').classList.add('hidden');
  }

  // ---------- classes ----------
  function renderClasses() {
    const el = $('#an-classes');
    el.innerHTML = '';
    st.classes.forEach((c, i) => {
      const k = i + 1;
      const row = document.createElement('div');
      row.className = 'cls' + (st.active === k ? ' sel' : '');
      row.title = 'Click: paint with this class (' + (k <= 9 ? `key ${k}` : '') + ') · double-click the name: rename';
      row.innerHTML = `<span class="k">${k <= 9 ? k : ''}</span><input type="color"><span class="n"></span>` +
        (st.classes.length > 1 ? '<button title="Remove this class: its pixels become background in every mask">×</button>' : '');
      $('input', row).value = c.color;
      $('.n', row).textContent = c.name;
      row.addEventListener('click', e => { if (!['INPUT', 'BUTTON'].includes(e.target.tagName)) setActive(k); });
      $('input', row).addEventListener('input', e => { c.color = e.target.value; render(); });
      $('input', row).addEventListener('change', saveClasses);
      $('.n', row).addEventListener('dblclick', async () => {
        const n = await askText('', c.name, { title: 'Rename the class', ok: 'Rename' });
        if (!n || n.trim() === c.name) return;
        c.name = n.trim();
        saveClasses();
      });
      const rm = $('button', row);
      if (rm) rm.addEventListener('click', () => removeClass(k));
      el.appendChild(row);
    });
    $('#an-protect').closest('label').classList.toggle('hidden', st.classes.length < 2 || st.overlap);
    $('#an-overlap').checked = st.overlap;
    $('#an-overlap-note').classList.toggle('hidden', !st.overlap);
  }

  // overlapping classes on / off: the server turns the masks into bits, or back
  $('#an-overlap').addEventListener('change', async e => {
    const on = e.target.checked;
    e.target.checked = st.overlap;
    if (!st.ds) return;
    if (on && st.classes.length > 8) { toast('At most 8 classes can overlap', true); return; }
    if (!(await askConfirm(on
      ? 'A pixel may then have several classes: painting adds the class picked without removing the others, ' +
        'and the network trained on this dataset gives each class on its own (a sigmoid and a threshold per class). ' +
        'The masks drawn so far are kept.'
      : 'Each pixel then has one class: where several classes overlap, the pixel keeps the last of them (highest number).',
      { title: on ? 'Overlapping classes?' : 'One class per pixel?', ok: on ? 'Allow overlaps' : 'One class per pixel', danger: !on }))) return;
    if (st.dirty && !(await save())) return;
    try {
      const r = await api(`/api/datasets/${enc(st.ds)}/overlap`, { method: 'PUT', json: { overlap: on } });
      st.overlap = r.overlap;
      st.classes = r.classes;
    } catch (err) { toast(err.message, true); return; }
    renderClasses();
    refreshDatasets();
    const i = st.idx;
    st.idx = -1;
    if (i >= 0) go(i);
  });

  function setActive(k) {
    if (k < 1 || k > st.classes.length) return;
    st.active = k;
    renderClasses();
    if (st.tool === 'eraser') setTool('brush');
  }

  async function saveClasses() {
    if (!st.ds) return;
    try {
      st.classes = await api(`/api/datasets/${enc(st.ds)}/classes`, { method: 'PUT', json: { classes: st.classes } });
    } catch (e) { toast(e.message, true); }
    renderClasses();
    render();
  }

  $('#an-add-class').addEventListener('click', async () => {
    if (!st.ds) return;
    const k = st.classes.length + 1;
    if (st.overlap && st.classes.length >= 8) { toast('At most 8 classes can overlap', true); return; }
    const n = await askText(st.classes.length === 1 && !st.overlap
      ? 'The masks of this dataset then hold one class per pixel; what is drawn so far stays the first class.' : '',
      `Class ${k}`, { title: 'New class', ok: 'Add' });
    if (!n) return;
    // the mask in hand is saved with the classes it had (one class: 0 / 255)
    if (st.dirty && !(await save())) return;
    const palette = ['#ff2d55', '#00e0ff', '#ffd23f', '#3ccf91', '#b36bff', '#ff8a00', '#4c8dff', '#ff5cf0', '#a8e10c', '#00b3a4', '#ff6b6b', '#c9a227'];
    const used = new Set(st.classes.map(c => c.color.toLowerCase()));
    st.classes.push({ name: n.trim(), color: palette.find(p => !used.has(p)) || palette[(k - 1) % palette.length] });
    st.active = k;
    await saveClasses();
  });

  async function removeClass(k) {
    const c = st.classes[k - 1];
    if (!(await askConfirm(`Its pixels become background in every mask of "${st.ds}", and the classes after it move down by one.`,
      { title: `Remove the class "${c.name}"?`, ok: 'Remove', danger: true }))) return;
    if (st.dirty && !(await save())) return;
    try {
      st.classes = await api(`/api/datasets/${enc(st.ds)}/classes/remove`, { method: 'POST', json: { index: k } });
    } catch (e) { toast(e.message, true); return; }
    st.active = Math.min(st.active, st.classes.length);
    renderClasses();
    const i = st.idx;
    st.items = await api(`/api/datasets/${enc(st.ds)}/items`);
    st.idx = -1;
    renderList();
    if (st.items.length) go(Math.min(Math.max(i, 0), st.items.length - 1));
  }

  async function openDataset(name) {
    if (st.dirty) await save();
    st.ds = name;
    st.idx = -1;
    $('#an-dataset').value = name;
    if (!name) { st.items = []; renderList(); showEmpty('Import a dataset in the Data tab.'); return; }
    st.classes = await api(`/api/datasets/${enc(name)}/classes`);
    st.overlap = (await api(`/api/datasets/${enc(name)}/overlap`)).overlap;
    st.active = 1;
    renderClasses();
    st.items = await api(`/api/datasets/${enc(name)}/items`);
    renderList();
    fit();
    if (st.items.length) go(0); else showEmpty('This dataset is empty.');
  }

  $('#an-dataset').addEventListener('change', e => openDataset(e.target.value));
  bus.on('datasets', list => {
    fillSelect($('#an-dataset'), list.map(d => d.name), st.ds, 'No dataset');
  });
  bus.on('open-dataset', name => openDataset(name));
  bus.on('tab', async t => {
    if (t !== 'annotate') return;
    await refreshDatasets();
    if (!st.ds || !DATASETS.some(d => d.name === st.ds)) openDataset(DATASETS[0]?.name || '');
    requestAnimationFrame(fit);
  });
  bus.on('tab-leave', t => { if (t === 'annotate' && st.dirty) save(); });
  bus.on('quit', () => { if (st.dirty) window.pendingSave = save(); });
  window.addEventListener('beforeunload', e => { if (st.dirty) { e.preventDefault(); e.returnValue = ''; } });

  // add images to the open dataset
  setupDrop($('#an-drop'), async files => {
    if (!st.ds) { toast('Choose a dataset first', true); return; }
    const { imgs, masks } = classify(files);
    if (!imgs.length) return;
    const prog = $('#import-progress');
    const r = await uploadToDataset(st.ds, imgs, masks, prog, classesFile(files));
    toast(`${r.images} images in "${st.ds}"` + (r.errors.length ? ` — ${r.errors.length} error(s)` : ''), r.errors.length > 0);
    const cur = st.items[st.idx]?.name;
    st.items = await api(`/api/datasets/${enc(st.ds)}/items`);
    st.idx = -1;
    renderList();
    const j = Math.max(0, st.items.findIndex(i => i.name === cur));
    go(j);
  });

  renderClasses();
  setTool('brush');
  setSize(20);
})();
