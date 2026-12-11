// Training tab: start/stop a training, follow its curves, list models.
// 2D datasets train a U-Net (PyTorch or TensorFlow); 3D datasets train nnU-Net.
(() => {
  const form = $('#train-form');
  let polling = null, lastState = null;

  // series: [{values, color, label}]
  function drawChartAt(canvas, series, { fixed01 = false, mark = null } = {}) {
    const dpr = window.devicePixelRatio || 1;
    const W = canvas.clientWidth, H = canvas.clientHeight;
    if (!W) return;
    canvas.width = W * dpr; canvas.height = H * dpr;
    const x = canvas.getContext('2d');
    x.scale(dpr, dpr);
    x.clearRect(0, 0, W, H);
    const css = getComputedStyle(document.documentElement);
    const muted = css.getPropertyValue('--muted'), line = css.getPropertyValue('--line');
    const all = series.flatMap(s => s.values).filter(v => v != null && isFinite(v));
    const L = 44, R = 10, T = 8, B = 22;
    x.font = '11px system-ui, sans-serif';
    if (!all.length) {
      x.fillStyle = muted; x.textAlign = 'center';
      x.fillText('Waiting for the first epoch…', W / 2, H / 2);
      return;
    }
    let lo = Math.min(...all), hi = Math.max(...all);
    const pad = (hi - lo) * 0.1;
    if (fixed01) { lo = Math.max(0, lo - pad - 0.01); hi = Math.min(1, hi + pad + 0.01); }
    else { lo = lo >= 0 ? Math.max(0, lo - pad) : lo - pad; hi = hi + pad || 1; }  // nnU-Net losses go below 0
    if (hi - lo < 1e-6) { hi += 0.01; lo -= 0.01; }
    const n = Math.max(...series.map(s => s.values.length));
    const px = i => L + (n <= 1 ? (W - L - R) / 2 : i * (W - L - R) / (n - 1));
    const py = v => T + (1 - (v - lo) / (hi - lo)) * (H - T - B);
    x.strokeStyle = line; x.fillStyle = muted; x.lineWidth = 1; x.textAlign = 'right'; x.textBaseline = 'middle';
    for (let k = 0; k <= 4; k++) {
      const v = lo + (hi - lo) * k / 4, y = py(v);
      x.beginPath(); x.moveTo(L, y); x.lineTo(W - R, y); x.stroke();
      x.fillText(fixed01 ? (v * 100).toFixed(hi - lo < 0.05 ? 1 : 0) + '%' : v.toPrecision(3), L - 6, y);
    }
    x.textAlign = 'center'; x.textBaseline = 'top';
    const stepE = Math.max(1, Math.ceil(n / 8));
    for (let i = 0; i < n; i += stepE) x.fillText(String(i + 1), px(i), H - B + 6);
    if (mark != null && mark >= 0 && mark < n) {  // the best epoch (the weights kept)
      x.strokeStyle = muted; x.lineWidth = 1; x.setLineDash([2, 3]);
      x.beginPath(); x.moveTo(px(mark), T); x.lineTo(px(mark), H - B); x.stroke();
      x.setLineDash([]);
    }
    for (const s of series) {
      x.strokeStyle = s.color; x.fillStyle = s.color; x.lineWidth = 2;
      x.setLineDash(s.dash ? [5, 4] : []);
      x.beginPath();
      s.values.forEach((v, i) => (i ? x.lineTo(px(i), py(v)) : x.moveTo(px(i), py(v))));
      x.stroke();
      x.setLineDash([]);
      if (s.values.length <= 40) s.values.forEach((v, i) => { x.beginPath(); x.arc(px(i), py(v), 2.5, 0, 7); x.fill(); });
    }
  }

  function renderCharts(s) {
    const h = s.history || [];
    const css = getComputedStyle(document.documentElement);
    const cTrain = css.getPropertyValue('--train'), cVal = css.getPropertyValue('--val');
    const pick = (split, key) => h.map(r => r[split][key]);
    const nn = s.config && s.config.framework === 'nnunet';
    const mark = s.best ? h.findIndex(r => r.epoch === s.best.epoch) : -1;
    const drawChart = (c, series, o = {}) => drawChartAt(c, series, { ...o, mark });
    drawChart($('#ch-loss'), [{ values: pick('train', 'loss'), color: cTrain }, { values: pick('val', 'loss'), color: cVal }]);
    if (nn) {
      $('#ch-accuracy-t').textContent = 'Pseudo Dice (validation)';
      $('#ch-recall-t').textContent = 'Pseudo Dice per class';
      drawChart($('#ch-accuracy'), [{ values: pick('val', 'ema_dice'), color: cTrain }, { values: pick('val', 'dice'), color: cVal }], { fixed01: true });
      const classes = classesOf(s.config.dataset);
      const nc = h.length ? h[h.length - 1].val.per_class.length : 0;
      drawChart($('#ch-recall'), Array.from({ length: nc }, (_, k) => ({
        values: h.map(r => r.val.per_class[k]), color: classes[k]?.color || cVal,
      })), { fixed01: true });
      $('#tr-legend').innerHTML = '<span class="sw val"></span> validation (loss, pseudo Dice) <span class="sw train"></span> training loss, Dice moving average (EMA)' +
        classes.slice(0, nc).map(c => ` <span class="sw" style="background:${c.color}"></span> ${escapeHtml(c.name)}`).join('');
    } else {
      const tk = s.config && s.config.task === 'tracking';
      $('#ch-accuracy-t').textContent = 'Accuracy';
      $('#ch-recall-t').textContent = tk ? 'Displacement error (px)' : 'Recall';
      drawChart($('#ch-accuracy'), [{ values: pick('train', 'accuracy'), color: cTrain }, { values: pick('val', 'accuracy'), color: cVal }], { fixed01: true });
      if (tk) drawChart($('#ch-recall'), [{ values: pick('train', 'disp_err'), color: cTrain }, { values: pick('val', 'disp_err'), color: cVal }]);
      else drawChart($('#ch-recall'), [{ values: pick('train', 'recall'), color: cTrain }, { values: pick('val', 'recall'), color: cVal }], { fixed01: true });
      $('#tr-legend').innerHTML = '<span class="sw train"></span> training <span class="sw val"></span> validation';
    }
    if (mark >= 0) $('#tr-legend').insertAdjacentHTML('beforeend', ' <span class="sw best"></span> best epoch (the model kept)');
  }

  function escapeHtml(t) { const d = document.createElement('div'); d.textContent = t; return d.innerHTML; }
  function classesOf(ds) { return (VOLUME_SETS.find(d => d.name === ds) || {}).classes || []; }

  function metric(k, v, sub) {
    return `<div class="metric"><div class="k">${k}</div><div class="v">${v}${sub ? ` <small>${sub}</small>` : ''}</div></div>`;
  }

  function renderStatus(s) {
    const running = s.state === 'running' || s.state === 'starting';
    const nn = s.config && s.config.framework === 'nnunet';
    $('#tr-start').disabled = running;
    $('#tr-stop').disabled = !running;
    const h = s.history || [];
    // a saved model: the metrics of its best epoch, the one whose weights it holds
    const last = s.viewing ? (h.find(r => s.best && r.epoch === s.best.epoch) || h[h.length - 1]) : h[h.length - 1];
    let line = escapeHtml(s.message || '');
    if (s.viewing) {
      const c = s.config;
      line = `<b>${escapeHtml(c.model_name)}</b> (saved model)${c.dataset ? ` on "${escapeHtml(c.dataset)}"` : ''} · ${FRAMEWORK_NAMES[c.framework] || ''}` +
        `${s.date ? ' · ' + escapeHtml(s.date.replace('T', ' ')) : ''}<br>${h.length} epoch${h.length === 1 ? '' : 's'}` +
        `${s.total_seconds ? `, ${fmtDuration(s.total_seconds)} of training` : ''}${s.best ? ` · the metrics of its best epoch, ${s.best.epoch}` : ''}` +
        `${h.length ? '' : ' · no curves recorded for this model'} · <a href="#" id="tr-back">${running ? 'back to the training running' : 'close'}</a>`;
    } else if (s.config) {
      const c = s.config;
      const what = nn ? `nnU-Net ${c.configuration}` : (s.params ? (s.params / 1e6).toFixed(2) + ' M parameters' : '');
      line = `<b>${escapeHtml(c.model_name)}</b> on "${escapeHtml(c.dataset)}" · ${escapeHtml(s.device || '')} · ${what}` +
        (nn && s.plan ? ` · patch ${s.plan.patch_size.join('×')}, batch ${s.plan.batch_size}` : '') + '<br>' + line;
    }
    if (!s.config) line = 'No training running.';
    $('#tr-status').innerHTML = line;
    const back = $('#tr-back');
    if (back) back.addEventListener('click', e => { e.preventDefault(); closeView(); });
    const prog = $('#tr-progress');
    prog.style.display = s.viewing ? 'none' : '';
    if (s.viewing) {
      setProgress(prog, 0, 1, '');
    } else if (s.epochs && (!nn || s.batches)) {
      const e0 = s.epoch0 || 0;  // a continued training: the epochs before it
      const doneBatches = Math.max(0, (s.epoch || 1) - 1 - e0) * (s.batches || 1) + (s.batch || 0);
      const total = (s.epochs - e0) * (s.batches || 1);
      let txt = nn && s.phase !== 'training' && s.phase !== 'done' && !h.length
        ? 'Preparing (nnU-Net plans and preprocesses the volumes)…'
        : `Epoch ${s.epoch || 0} / ${s.epochs}${s.epoch0 ? ` (continued from epoch ${s.epoch0})` : ''} · ${nn ? 'iteration' : 'batch'} ${s.batch || 0} / ${s.batches || '?'}`;
      if (s.batch_loss != null && running) txt += ` · batch loss ${s.batch_loss.toFixed(4)}`;
      if (running && nn && h.length) {
        const sec = h.slice(-5).reduce((a, r) => a + r.seconds, 0) / Math.min(5, h.length);
        txt += ` · ≈ ${fmtDuration(sec * (s.epochs - h.length))} left`;
      } else if (running && !nn && s.started && doneBatches > 0) {
        const el = Date.now() / 1000 - s.started;
        txt += ` · ≈ ${fmtDuration(el / doneBatches * (total - doneBatches))} left`;
      }
      if (nn && s.phase === 'validation') txt = 'Final validation on the whole validation volumes…';
      setProgress(prog, s.state === 'done' ? total : doneBatches, total, txt);
    } else {
      setProgress(prog, 0, 1, '');
    }
    const b = s.best;
    if (nn) {
      const classes = classesOf(s.config.dataset), v = s.validation;
      $('#tr-metrics').innerHTML = last ? [
        metric('Loss (val)', fmtNum(last.val.loss), `train ${fmtNum(last.train.loss, 3)}`),
        metric('Pseudo Dice (val)', fmtPct(last.val.dice), `EMA ${fmtPct(last.val.ema_dice)}`),
        ...last.val.per_class.slice(0, 6).map((d, k) => metric(`Dice ${escapeHtml(classes[k]?.name || 'class ' + (k + 1))}`, fmtPct(d))),
        b ? metric('Best epoch', b.epoch, `EMA Dice ${fmtPct(b.val.ema_dice)}${b.elapsed != null ? ` · after ${fmtDuration(b.elapsed)}` : ''}`) : '',
        v && v.dice != null ? metric('Validation Dice', fmtPct(v.dice), 'whole volumes') : '',
      ].join('') : '';
    } else {
      $('#tr-metrics').innerHTML = last ? [
        metric('Loss (val)', fmtNum(last.val.loss), `train ${fmtNum(last.train.loss, 3)}`),
        metric('Accuracy (val)', fmtPct(last.val.accuracy), `train ${fmtPct(last.train.accuracy)}`),
        metric('Recall (val)', fmtPct(last.val.recall), `train ${fmtPct(last.train.recall)}`),
        metric(last.val.class_iou ? 'Mean IoU (val)' : 'IoU (val)', fmtPct(last.val.iou), `train ${fmtPct(last.train.iou)}`),
        ...(last.val.class_iou || []).slice(0, 8).map((v, k) => metric(`IoU ${escapeHtml(s.config.classes?.[k]?.name || 'class ' + (k + 1))}`,
          v == null ? '–' : fmtPct(v), last.train.class_iou?.[k] == null ? '' : `train ${fmtPct(last.train.class_iou[k])}`)),
        last.val.objects_f1 != null ? metric('Objects found (val)', `${last.val.objects_found} / ${last.val.objects}`,
          `F1 ${fmtPct(last.val.objects_f1)} · IoU ${fmtPct(last.val.objects_iou)}`) : '',
        last.val.disp_err != null ? metric('Displacement error (val)', `${last.val.disp_err.toFixed(2)} px`, `train ${last.train.disp_err.toFixed(2)} px`) : '',
        b ? metric('Best epoch', b.epoch, `val loss ${fmtNum(b.val.loss, 3)}${b.elapsed != null ? ` · after ${fmtDuration(b.elapsed)}` : ''}`) : '',
      ].join('') : '';
    }
    renderCharts(s);
    // a 2D model just trained can be trained further
    const canGoOn = !s.viewing && !running && !nn && s.config && s.best && (s.state === 'done' || s.state === 'stopped');
    $('#tr-continue-box').classList.toggle('hidden', !canGoOn);
    lastConfig = canGoOn ? s.config : null;
    const log = $('#tr-log');
    log.classList.toggle('hidden', !(nn && s.log && s.log.length));
    if (nn && s.log) {
      const pre = $('pre', log), atEnd = pre.scrollTop + pre.clientHeight >= pre.scrollHeight - 4;
      pre.textContent = s.log.join('\n');
      if (atEnd) pre.scrollTop = pre.scrollHeight;
    }
    if (s.viewing) return;
    if (lastState && lastState !== s.state && !running) refreshModels();
    lastState = s.state;
  }

  // ---------- the scores of a saved model ----------
  // Its curves and metrics in the panel instead of those of the training, until closed.
  let viewing = null;
  async function showScores(name) {
    try {
      const m = await api(`/api/models/${enc(name)}/history`);
      viewing = { ...m, viewing: true, state: 'saved' };
    } catch (e) { toast(e.message, true); return; }
    markViewed();
    poll();
    $('#tr-status').scrollIntoView({ behavior: 'smooth', block: 'start' });
  }
  function closeView() {
    viewing = null;
    markViewed();
    poll();
  }
  function markViewed() {
    for (const c of $$('#model-list .card')) c.classList.toggle('viewing', !!viewing && c.dataset.name === viewing.name);
  }

  async function poll() {
    try {
      const s = await api('/api/train/status');
      if (viewing) {
        renderStatus({ ...viewing, state: s.state });
        $('#tr-start').disabled = s.state === 'running' || s.state === 'starting';
        $('#tr-stop').disabled = !(s.state === 'running' || s.state === 'starting');
        if (lastState && lastState !== s.state && s.state !== 'running' && s.state !== 'starting') refreshModels();
        lastState = s.state;
      } else renderStatus(s);
      const running = s.state === 'running' || s.state === 'starting';
      clearTimeout(polling);
      if (currentTab === 'train' || running) polling = setTimeout(poll, running ? 1000 : 4000);
    } catch (e) {
      polling = setTimeout(poll, 3000);
    }
  }

  // ---------- continuing a training ----------
  // Fills the form to start from the model under its own name: the server then
  // goes on with its epochs, curves and time, and keeps it unless an epoch is better.
  let lastConfig = null;
  function continueFrom(name, c) {
    c = c || {};
    const sel = $('#tr-dataset'), v = '2d:' + (c.dataset || '');
    if (![...sel.options].some(o => o.value === v)) { toast(`The dataset "${c.dataset}" of ${name} is not there any more`, true); return; }
    sel.value = v;
    if (c.task) $('#tr-task').value = c.task;
    $('#tr-overlap').checked = !!c.overlap;
    $('#tr-groups').value = groupsText(c.groups);
    $('#tr-groups').dataset.ds = c.dataset || '';
    updateForm();
    $('#tr-init').value = name;
    if ($('#tr-init').value !== name) { toast(`${name} cannot start a training on "${c.dataset}" (channels or classes differ)`, true); return; }
    $('#tr-name').value = name;
    for (const k of ['epochs', 'batch_size', 'lr', 'val_split']) if (c[k] != null && form.elements[k]) form.elements[k].value = c[k];
    for (const k of ['augment', 'only_annotated', 'skip_to_review']) if (c[k] != null && form.elements[k]) form.elements[k].checked = !!c[k];
    renderInit();
    renderFramework();
    form.scrollIntoView({ behavior: 'smooth', block: 'start' });
    $('#tr-epochs').focus();
    $('#tr-epochs').select();
  }
  $('#tr-continue').addEventListener('click', () => { if (lastConfig) continueFrom(lastConfig.model_name, lastConfig); });

  // ---------- form ----------
  function selected() {
    const v = $('#tr-dataset').value || '';
    return { is3d: v.startsWith('3d:'), name: v.slice(3) };
  }

  function updateForm() {
    const { is3d } = selected();
    $$('#train-form .only-2d').forEach(e => e.classList.toggle('hidden', is3d));
    $$('#train-form .only-3d').forEach(e => e.classList.toggle('hidden', !is3d));
    const ep = $('#tr-epochs');
    if (is3d && ep.dataset.mode !== '3d') { ep.dataset.v2d = ep.value; ep.value = ep.dataset.v3d || 100; }
    if (!is3d && ep.dataset.mode === '3d') { ep.dataset.v3d = ep.value; ep.value = ep.dataset.v2d || 30; }
    ep.dataset.mode = is3d ? '3d' : '2d';
    renderTask();
    renderOverlap();
    renderInit();
    renderFramework();
  }

  // overlapping classes: for a segmentation of several classes; forced when
  // the masks of the dataset overlap
  function renderOverlap() {
    const { is3d, name } = selected();
    const d = DATASETS.find(x => x.name === name);
    const nc = (d && d.classes && d.classes.length) || 1;
    const show = !is3d && $('#tr-task').value !== 'tracking' && nc > 1;
    $('#tr-overlap-row').classList.toggle('hidden', !show);
    const cb = $('#tr-overlap');
    cb.disabled = !!(d && d.overlap);
    if (d && d.overlap) cb.checked = true;
    $('#tr-overlap-why').textContent = d && d.overlap ? '(the masks of this dataset overlap)' : '(a sigmoid and a threshold per class)';
    renderGroups();
  }
  // interchangeable classes: "1-3, 4-6" <-> [[1, 2, 3], [4, 5, 6]]
  function parseGroups(t) {
    const out = [];
    for (const part of (t || '').split(/[,;|]/).map(x => x.trim()).filter(Boolean)) {
      const r = part.match(/^(\d+)\s*-\s*(\d+)$/);
      const g = r ? Array.from({ length: Math.max(0, +r[2] - +r[1] + 1) }, (_, k) => +r[1] + k) : part.split(/\s+/).map(Number);
      if (g.some(isNaN) || g.length < 2) throw new Error(`"${part}": a group is 2 classes or more, e.g. 1-3 or 1 2 3`);
      out.push(g);
    }
    return out;
  }
  function groupsText(gs) {
    return (gs || []).map(g => g.every((k, i) => i === 0 || k === g[i - 1] + 1) ? `${g[0]}-${g[g.length - 1]}` : g.join(' ')).join(', ');
  }
  // classes named "Cell A", "Cell B", "Cell C" (same name, another letter or number): a group
  function guessGroups(classes) {
    const by = new Map();
    classes.forEach((c, k) => {
      const m = c.name.trim().match(/^(.*\S)\s+([A-Za-z]|\d+)$/);
      if (!m) return;
      const key = m[1].toLowerCase();
      if (!by.has(key)) by.set(key, []);
      by.get(key).push(k + 1);
    });
    return [...by.values()].filter(g => g.length >= 2);
  }
  function renderGroups() {
    const { is3d, name } = selected();
    const d = DATASETS.find(x => x.name === name);
    const show = !is3d && overlapOn();
    $('#tr-groups-row').classList.toggle('hidden', !show);
    const inp = $('#tr-groups');
    if (show && d && inp.dataset.ds !== name) {  // another dataset: its groups guessed from the names
      inp.dataset.ds = name;
      inp.value = groupsText(guessGroups(d.classes || []));
    }
    let msg = '';
    if (show && inp.value.trim()) {
      try {
        const gs = parseGroups(inp.value), cls = (d && d.classes) || [];
        msg = gs.map(g => g.map(k => escapeHtml(cls[k - 1]?.name || `class ${k}`)).join(' / ')).join(' · ') +
          ': each object takes the class of its group the network chooses, two neighbors never the same one, ' +
          'so the objects come out separated (one connected component = one object, with its whole shape). PyTorch only.';
      } catch (e) { msg = escapeHtml(e.message); }
    }
    $('#tr-groups-note').classList.toggle('hidden', !msg);
    $('#tr-groups-note').innerHTML = msg;
  }
  $('#tr-groups').addEventListener('input', renderGroups);

  function overlapOn() { return !$('#tr-overlap-row').classList.contains('hidden') && $('#tr-overlap').checked; }
  $('#tr-overlap').addEventListener('change', () => { renderGroups(); renderInit(); });

  // ---------- starting from an existing model ----------
  // The models whose weights fit the selected dataset: nnU-Net for a 3D one;
  // for a 2D one a U-Net with as many input channels, of the same kind (tracking or not).
  function initCandidates() {
    const { is3d, name } = selected();
    if (is3d) return MODELS.filter(m => m.framework === 'nnunet');
    const d = DATASETS.find(x => x.name === name);
    const tk = $('#tr-task').value === 'tracking';
    return MODELS.filter(m => {
      if (m.framework === 'nnunet' || !m.config) return false;
      if ((m.config.task === 'tracking') !== tk) return false;
      if (tk) return m.framework === 'pytorch';
      const nc = (d && d.classes && d.classes.length) || 1, ov = overlapOn();
      return (m.config.in_channels || 3) === ((d && d.channels) || 3) && !!m.config.overlap === ov &&
        (m.config.out_channels || 1) === (ov ? nc : nc === 1 ? 1 : nc + 1);
    });
  }

  function initModel() {
    const v = $('#tr-init').value;
    return v ? MODELS.find(m => m.name === v) : null;
  }

  function renderInit() {
    const sel = $('#tr-init'), cur = sel.value;
    const list = initCandidates();
    sel.innerHTML = '<option value="">New network (random weights)</option>' +
      list.map(m => `<option value="${escapeHtml(m.name)}">${escapeHtml(m.name)} · ${FRAMEWORK_NAMES[m.framework] || ''}` +
                    `${m.dataset ? ` · trained on "${escapeHtml(m.dataset)}"` : ''}</option>`).join('');
    if (list.some(m => m.name === cur)) sel.value = cur;
    const m = initModel(), { is3d, name } = selected();
    // the size of the network is that of the starting model
    $$('#train-form select[name=base], #train-form select[name=depth], #train-form select[name=configuration]')
      .forEach(e => { e.disabled = !!m; });
    if (m && m.config) {
      if (is3d) form.elements.configuration.value = m.config.configuration;
      else { form.elements.base.value = m.config.base; form.elements.depth.value = m.config.depth; }
    }
    const note = $('#tr-init-note');
    note.classList.toggle('hidden', !m);
    const goOn = m && !is3d && m.name === $('#tr-name').value.trim();
    if (goOn) {
      note.innerHTML = `<b>Continues ${escapeHtml(m.name)}</b>${m.best ? ` (best epoch ${m.best.epoch}${m.total_seconds ? `, ${fmtDuration(m.total_seconds)} of training` : ''})` : ''}: ` +
        'from its weights, for the epochs given here, its epoch numbers, curves and time going on. ' +
        'It is replaced only by an epoch better than its best one (validation loss); otherwise it stays as it is. ' +
        'Change the model name to keep it and make a new one instead.';
    } else if (m) {
      note.innerHTML = `Starts from the weights of <b>${escapeHtml(m.name)}</b> and trains them further on ` +
        `"${escapeHtml(name)}": ${is3d ? 'same configuration and plans (patch, spacing, normalization) as this model' :
          `same network (${m.config.base} base filters, depth ${m.config.depth})`}, framework ${FRAMEWORK_NAMES[m.framework]}. ` +
        (is3d ? 'With other classes, only the last layer starts afresh. ' :
          'A smaller learning rate than for a new network (e.g. 0.0001) keeps more of what it learnt. ') +
        'Give the new model another name to keep the old one.';
    }
    const d = (is3d ? VOLUME_SETS : DATASETS).find(x => x.name === name);
    $('#tr-review-n').textContent = d && d.to_review ? `(${d.to_review} in this dataset)` : '(none in this dataset)';
  }
  $('#tr-init').addEventListener('change', () => { renderInit(); renderFramework(); });
  $('#tr-name').addEventListener('input', () => renderInit());
  $('#tr-task').addEventListener('change', renderInit);
  bus.on('models', () => renderInit());

  // U-Net tracking: only for a dataset with track labels
  function renderTask() {
    const { is3d, name } = selected();
    const d = DATASETS.find(x => x.name === name);
    const tk = !is3d && $('#tr-task').value === 'tracking';
    const note = $('#tr-task-note');
    note.classList.toggle('hidden', !tk);
    if (tk) {
      note.innerHTML = d && d.tracks
        ? `${d.tracks} image(s) with track labels. The network learns, at each date, where the objects are and how far they move to the next date; ` +
          'Inference links them into tracks (PyTorch only).'
        : 'This dataset has no track labels: drop with the images a TIFF mask of one page per date, each object with its number (0 = background).';
    }
  }
  $('#tr-task').addEventListener('change', () => { renderTask(); renderOverlap(); renderInit(); });

  let SETTINGS = null, NNUNET = null;
  function renderFramework() {
    const { is3d } = selected();
    if (is3d) {
      $('#tr-framework').innerHTML = `Framework: <b>nnU-Net</b>${NNUNET ? ' ' + NNUNET : ''} (3D dataset) · PyTorch`;
      $('#tr-nnunet-note').innerHTML = 'nnU-Net chooses the network, patch size and augmentation from the volumes. ' +
        'Its default is 1000 epochs of 250 iterations: on a CPU an epoch of a 3D network takes minutes, so start with few epochs or ' +
        'iterations to check, or train on a machine with an NVIDIA GPU. The best model (EMA pseudo Dice) is saved after each improvement.';
      return;
    }
    const m = initModel();
    if (m) { $('#tr-framework').innerHTML = `Framework: <b>${FRAMEWORK_NAMES[m.framework]}</b> (that of the starting model)`; return; }
    if (!SETTINGS) return;
    $('#tr-framework').innerHTML = `Framework: <b>${FRAMEWORK_NAMES[SETTINGS.framework]}</b> · <a href="#" id="tr-fw-link">change in Settings</a>`;
    $('#tr-fw-link').addEventListener('click', e => { e.preventDefault(); showTab('settings'); });
  }

  form.addEventListener('submit', async e => {
    e.preventDefault();
    const fd = new FormData(form);
    const { is3d, name } = selected();
    const cfg = {
      dataset: name,
      model_name: fd.get('model_name').trim(),
      epochs: +fd.get('epochs'), val_split: +fd.get('val_split'),
      only_annotated: fd.get('only_annotated') === 'on',
      skip_to_review: fd.get('skip_to_review') === 'on',
      init_model: fd.get('init_model') || null,
    };
    if (is3d) {
      Object.assign(cfg, {
        framework: 'nnunet', configuration: form.elements.configuration.value,
        iterations: +fd.get('iterations'), val_iterations: +fd.get('val_iterations'),
        sparse: fd.get('sparse') === 'on', final_validation: fd.get('final_validation') === 'on',
      });
    } else {
      Object.assign(cfg, {
        task: fd.get('task'), overlap: overlapOn(),
        groups: null,
        batch_size: +fd.get('batch_size'), lr: +fd.get('lr'),
        base: +form.elements.base.value, depth: +form.elements.depth.value, augment: fd.get('augment') === 'on',
      });
    }
    $('#tr-msg').textContent = '';
    if (!cfg.dataset) { $('#tr-msg').textContent = 'Choose a dataset.'; return; }
    if (!is3d && overlapOn() && $('#tr-groups').value.trim()) {
      try { cfg.groups = parseGroups($('#tr-groups').value); } catch (err) { $('#tr-msg').textContent = err.message; return; }
    }
    const existing = MODELS.some(m => m.name === cfg.model_name);
    const goOn = !is3d && cfg.init_model === cfg.model_name;  // continued: replaced only by a better epoch
    if (existing && !goOn && !(await askConfirm('The training saves its best model under this name, in place of the one there.',
      { title: `The model "${cfg.model_name}" exists. Replace it?`, ok: 'Replace', danger: true }))) return;
    try {
      await api('/api/train', { method: 'POST', json: cfg });
      viewing = null;
      markViewed();
      poll();
    } catch (err) {
      $('#tr-msg').textContent = err.message;
    }
  });
  $('#tr-stop').addEventListener('click', async () => { await api('/api/train/stop', { method: 'POST' }); poll(); });

  function suggestName() {
    const { is3d, name } = selected();
    const d = new Date();
    const stamp = `${d.getFullYear()}${String(d.getMonth() + 1).padStart(2, '0')}${String(d.getDate()).padStart(2, '0')}_${String(d.getHours()).padStart(2, '0')}${String(d.getMinutes()).padStart(2, '0')}`;
    $('#tr-name').value = `${is3d ? 'nnunet' : 'unet'}_${name || 'model'}_${stamp}`.replace(/[\/\\:*?"<>| ]/g, '_');
  }
  $('#tr-dataset').addEventListener('change', () => { updateForm(); suggestName(); });

  function fillDatasets() {
    const sel = $('#tr-dataset'), cur = sel.value;
    sel.innerHTML = '';
    const group = (label, list, prefix, what) => {
      if (!list.length) return;
      const g = document.createElement('optgroup');
      g.label = label;
      for (const d of list) {
        const o = document.createElement('option');
        o.value = prefix + d.name;
        o.textContent = `${d.name} (${d.annotated}/${d.count} ${what} annotated${d.to_review ? `, ${d.to_review} to verify` : ''})`;
        g.appendChild(o);
      }
      sel.appendChild(g);
    };
    group('2D images · U-Net', DATASETS, '2d:', 'images');
    group('3D volumes · nnU-Net', VOLUME_SETS, '3d:', 'volumes');
    if (!sel.options.length) sel.innerHTML = '<option value="">No dataset</option>';
    if ([...sel.options].some(o => o.value === cur)) sel.value = cur;
    updateForm();
    if (!$('#tr-name').value) suggestName();
  }
  bus.on('datasets', fillDatasets);
  bus.on('train-dataset', v => { $('#tr-dataset').value = v; updateForm(); suggestName(); });
  bus.on('tab', t => { if (t === 'train') { refreshDatasets(); refreshModels(); poll(); } });
  window.addEventListener('resize', () => { if (currentTab === 'train') poll(); });
  bus.on('theme', () => { if (currentTab === 'train') poll(); });
  bus.on('settings', s => { SETTINGS = s; renderFramework(); });
  api('/api/system').then(i => { NNUNET = (i.libraries || []).find(l => l.name === 'nnU-Net')?.version || null; renderFramework(); }).catch(() => {});

  // ---------- models ----------
  window.MODELS = [];
  // the images of the training: those it used (train + validation), else (a model
  // trained before they were recorded) those of its dataset now
  function imagesText(m, unit = 'image') {
    const im = m.images, pl = n => `${n} ${unit}${n === 1 ? '' : 's'}`;
    if (im && im.train != null) return ` · ${pl(im.train + im.val)} (${im.train} train, ${im.val} val)`;
    return `<span class="ds-now" data-ds="${escapeHtml(m.dataset)}" data-unit="${unit}"
      title="The number of images used was not recorded for this model: its dataset has this many now"></span>`;
  }
  function fillDatasetCounts() {
    for (const e of $$('#model-list .ds-now')) {
      const u = e.dataset.unit, d = (u === 'volume' ? VOLUME_SETS : DATASETS).find(x => x.name === e.dataset.ds);
      const n = d ? d.count : null;
      e.textContent = n != null ? ` · ${n} ${u}${n === 1 ? '' : 's'} in the dataset now` : '';
    }
  }
  bus.on('datasets', fillDatasetCounts);
  function modelDetails(m) {
    const b = m.best;
    if (m.framework === 'nnunet') {
      const c = m.config || {};
      const cls = (m.classes || []).map(x => x.name).join(', ');
      return `<div class="muted small">${m.dataset ? `dataset "${escapeHtml(m.dataset)}"${imagesText(m, 'volume')} · ` : ''}${m.date ? m.date.replace('T', ' ') + ' · ' : ''}model ${m.size_mb} MB
          <br>${c.configuration || ''}${c.patch_size ? `, patch ${c.patch_size.join('×')}` : ''}${c.folds > 1 ? `, ${c.folds} folds` : ''}${cls ? ` · ${escapeHtml(cls)}` : ''}
          ${m.init_model ? `<br>started from "${escapeHtml(m.init_model)}"` : ''}</div>
        ${b ? `<div class="small">epoch ${b.epoch} · EMA pseudo Dice ${fmtPct(b.val.ema_dice)}${m.validation && m.validation.dice != null ? ` · validation Dice ${fmtPct(m.validation.dice)}` : ''}</div>` : ''}
        ${trained(m)}`;
    }
    return `<div class="muted small">${m.dataset ? `dataset "${escapeHtml(m.dataset)}"${imagesText(m)} · ` : ''}${m.date ? m.date.replace('T', ' ') + ' · ' : ''}model ${m.size_mb} MB
          ${m.config ? `<br>${m.config.task === 'tracking' ? `<b>tracking</b>, ${m.config.frames} dates · ` : ''}${m.config.base} base filters, depth ${m.config.depth}${m.config.classes && m.config.classes.length > 1 ? ` · ${m.config.classes.length} ${m.config.overlap ? 'overlapping ' : ''}classes` : ''}${m.config.groups ? `, interchangeable ${groupsText(m.config.groups)}` : ''}${m.config.in_channels && m.config.in_channels !== 3 ? ` · ${m.config.in_channels} channels in` : ''}` : ''}
          ${m.init_model ? `<br>started from "${escapeHtml(m.init_model)}"` : ''}</div>
        ${b ? `<div class="small">best epoch ${b.epoch} · loss ${fmtNum(b.val.loss, 3)} · ${b.val.disp_err != null
          ? `acc ${fmtPct(b.val.accuracy)} · move error ${b.val.disp_err.toFixed(2)} px`
          : `${b.val.class_iou ? 'mean IoU' : 'IoU'} ${fmtPct(b.val.iou)}${b.val.objects_f1 != null
            ? ` · objects ${b.val.objects_found} / ${b.val.objects} (F1 ${fmtPct(b.val.objects_f1)})` : ` · recall ${fmtPct(b.val.recall)}`}`}</div>` : ''}
        ${trained(m)}`;
  }

  function trained(m) {
    if (!m.total_seconds) return '';
    const b = m.best;
    return `<div class="muted small">trained ${fmtDuration(m.total_seconds)}${b && b.elapsed != null ? ` · best model after ${fmtDuration(b.elapsed)}` : ''}</div>`;
  }

  async function refreshModels() {
    MODELS = await api('/api/models');
    bus.emit('models', MODELS);
    const el = $('#model-list');
    el.innerHTML = '';
    if (!MODELS.length) { el.innerHTML = '<div class="empty">No model yet.</div>'; return; }
    for (const m of MODELS) {
      const c = document.createElement('div');
      c.className = 'card';
      c.dataset.name = m.name;
      c.innerHTML = `
        <div class="title"></div>
        ${modelDetails(m)}
        <div class="row">
          <button class="primary" data-a="test">Test</button>
          <button data-a="scores" title="Its curves and metrics, epoch by epoch, in the panel above">Scores</button>
          ${m.framework !== 'nnunet' && m.dataset && m.config
            ? '<button data-a="continue" title="Train it further, from where it is: its epochs, curves and time go on">Continue</button>' : ''}
          <a class="btn" href="/api/models/${enc(m.name)}/download" title="${m.framework === 'nnunet' ? 'A zip of the nnU-Net model folder' : ''}">Download</a>
          <span class="spacer"></span>
          <button class="danger" data-a="del">Delete</button>
        </div>`;
      $('.title', c).textContent = m.name + ' ';
      const kind = m.framework === 'nnunet' ? `3D · ${(m.config || {}).configuration || ''}` : (m.file || '').split('.').pop();
      $('.title', c).insertAdjacentHTML('beforeend', `<span class="tag">${FRAMEWORK_NAMES[m.framework] || ''} · ${kind}</span>`);
      c.addEventListener('click', async e => {
        const a = e.target.dataset.a;
        if (a === 'test') { showTab('infer'); bus.emit('use-model', m.name); }
        if (a === 'scores') showScores(m.name);
        if (a === 'continue') continueFrom(m.name, Object.assign({ dataset: m.dataset }, m.train_config || {}));
        if (a === 'del' && await askConfirm('Its file is deleted from the disk. This cannot be undone.',
          { title: `Delete the model "${m.name}"?`, ok: 'Delete', danger: true })) {
          await api(`/api/models/${enc(m.name)}`, { method: 'DELETE' });
          refreshModels();
        }
      });
      el.appendChild(c);
    }
    if (viewing && !MODELS.some(m => m.name === viewing.name)) closeView();  // deleted
    markViewed();
    fillDatasetCounts();
  }
  window.refreshModels = refreshModels;
  refreshModels();
  poll();
})();
