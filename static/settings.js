// Settings tab: theme, framework for new trainings, device, CPU threads and
// network access (this computer only, or other computers too).
// Settings live on the server (data/settings.json); the theme is also kept in
// localStorage so the page opens in the right colors without a flash.
let SETTINGS = null;

(() => {
  const media = matchMedia('(prefers-color-scheme: light)');

  function applyTheme(theme) {
    const t = theme === 'system' ? (media.matches ? 'light' : 'dark') : theme;
    document.documentElement.dataset.theme = t;
    try { localStorage.setItem('theme', theme); } catch (e) {}
    bus.emit('theme', t); // charts redraw with the new colors
  }
  media.addEventListener('change', () => { if (SETTINGS?.theme === 'system') applyTheme('system'); });

  function seg(id, value) {
    $$(`#${id} button`).forEach(b => b.classList.toggle('active', b.dataset.v === value));
  }

  async function save(changes) {
    try {
      SETTINGS = await api('/api/settings', { method: 'PUT', json: changes });
      render();
      bus.emit('settings', SETTINGS);
      toast('Saved');
    } catch (e) { toast(e.message, true); }
  }

  let frameworks = null;
  function renderFrameworks() {
    const el = $('#set-frameworks');
    if (!frameworks) { el.innerHTML = '<div class="muted small">Loading…</div>'; return; }
    el.innerHTML = '';
    for (const f of frameworks) {
      const c = document.createElement('label');
      const sel = SETTINGS.framework === f.id;
      c.className = 'fw' + (sel ? ' sel' : '') + (f.installed ? '' : ' disabled');
      let d;
      if (!f.installed) d = 'Not installed.';
      else if (f.id === 'pytorch') d = `${f.build} · runs on ${f.cuda_available ? 'GPU' : 'CPU'}`;
      else d = f.loaded ? `${f.build} · Keras ${f.keras} · runs on ${f.device_used}`
                        : (navigator.userAgent.includes('Windows') ? 'Runs on CPU (no GPU support on native Windows)' : 'Loaded on first use');
      c.innerHTML = `<div class="t"><input type="radio" name="fw" ${sel ? 'checked' : ''} ${f.installed ? '' : 'disabled'}>
        ${f.name} <span class="tag">${f.version || '—'}</span></div>
        <div class="d">${d}</div>
        <div class="d">Saves models as <b>${f.id === 'pytorch' ? '.pt' : '.keras'}</b></div>`;
      if (f.installed) c.addEventListener('click', e => { e.preventDefault(); if (!sel) save({ framework: f.id }); });
      el.appendChild(c);
    }
  }

  let network = null; // /api/network: addresses, and whether this page may change the access
  function renderNetwork() {
    seg('set-network', SETTINGS.network);
    const local = !network || network.client_is_local;
    $$('#set-network button').forEach(b => b.disabled = !local);
    const parts = [];
    if (!local)
      parts.push('<div class="note">This page is opened from another computer: the access can only be ' +
                 'changed on the computer the application runs on.</div>');
    if (SETTINGS.network === 'open') {
      parts.push('<div class="note warn">Anyone on the network can open the application, with no password: ' +
                 'see, change and delete the data and models, start trainings and quit the application. ' +
                 'Open it only on a network you trust.</div>');
      if (network && !network.listens_on_all)
        parts.push('<div class="note warn">This server was started listening on this computer only: other ' +
                   'computers cannot reach it yet. Quit, then start the application again from its icon.</div>');
      else if (network)
        parts.push('<div class="muted small">From another computer, open: ' +
                   network.urls.map(u => `<code>${u}</code>`).join(' or ') +
                   '<br>A firewall on this computer may block the port: allow it for the local network.</div>');
    } else {
      parts.push('<div class="muted small">Other computers get “access refused”.</div>');
    }
    $('#set-network-info').innerHTML = parts.join('');
  }

  async function loadNetwork() {
    try { network = await api('/api/network'); render(); } catch (e) { toast(e.message, true); }
  }

  function render() {
    if (!SETTINGS) return;
    renderNetwork();
    seg('set-theme', SETTINGS.theme);
    seg('set-device', SETTINGS.device);
    seg('set-idle-stop', String(SETTINGS.idle_stop));
    seg('set-save-optimizer', String(SETTINGS.save_optimizer !== false));
    if (document.activeElement !== $('#set-threads')) $('#set-threads').value = SETTINGS.threads;
    if (document.activeElement !== $('#set-copy-dir')) $('#set-copy-dir').value = SETTINGS.copy_dir || '';
    const local = !network || network.client_is_local;
    ['#set-copy-dir', '#set-copy-dir-save', '#set-copy-dir-clear'].forEach(s => $(s).disabled = !local);
    renderFrameworks();
  }

  $$('#set-theme button').forEach(b => b.addEventListener('click', () => { applyTheme(b.dataset.v); save({ theme: b.dataset.v }); }));
  $$('#set-device button').forEach(b => b.addEventListener('click', () => save({ device: b.dataset.v })));
  $$('#set-idle-stop button').forEach(b => b.addEventListener('click', () => save({ idle_stop: +b.dataset.v })));
  $$('#set-save-optimizer button').forEach(b => b.addEventListener('click', () => save({ save_optimizer: b.dataset.v === 'true' })));
  $$('#set-network button').forEach(b => b.addEventListener('click', async () => {
    if (b.dataset.v === SETTINGS.network) return;
    if (b.dataset.v === 'open' && !(await askConfirm('There is no password: anyone who reaches it can change or delete the data.',
        { title: 'Open the application to the other computers of the network?', ok: 'Open to the network', danger: true }))) return;
    await save({ network: b.dataset.v });
    loadNetwork();
  }));
  const saveCopyDir = v => { if (v !== (SETTINGS.copy_dir || '')) save({ copy_dir: v }); };
  $('#set-copy-dir-save').addEventListener('click', () => saveCopyDir($('#set-copy-dir').value.trim()));
  $('#set-copy-dir').addEventListener('keydown', e => { if (e.key === 'Enter') saveCopyDir(e.target.value.trim()); });
  $('#set-copy-dir-clear').addEventListener('click', () => { $('#set-copy-dir').value = ''; saveCopyDir(''); });
  $('#set-threads').addEventListener('change', e => {
    const n = Math.max(0, Math.min(256, Math.round(+e.target.value || 0)));
    save({ threads: n });
  });

  async function loadFrameworks() {
    try {
      const r = await api('/api/system');
      frameworks = r.frameworks.list;
      const cores = r.system.cpu_cores;
      $('#set-threads').max = cores;
      $('#set-threads-help').textContent = `0 = framework default. This computer has ${cores} logical cores.`;
      render();
    } catch (e) { toast(e.message, true); }
  }

  $('#set-restart-note').textContent =
    'TensorFlow reads the device and thread settings when it is first loaded: after changing them, ' +
    'restart the application for TensorFlow to follow. PyTorch follows them at once.';

  bus.on('tab', t => { if (t === 'settings') { render(); loadFrameworks(); loadNetwork(); } });
  bus.on('settings', s => { if (frameworks) renderFrameworks(); });

  api('/api/settings').then(s => {
    SETTINGS = s;
    applyTheme(s.theme);
    render();
    bus.emit('settings', s);
  }).catch(() => {});
})();
