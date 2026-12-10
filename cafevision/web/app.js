// CaféVision — Vision Core web interface (no framework, no build step).

const CLASSES = {
  cup: { label: 'Tasse', color: 'var(--c-cup)', feminine: true },
  bottle: { label: 'Bouteille', color: 'var(--c-bottle)', feminine: true },
  glass: { label: 'Verre', color: 'var(--c-glass)' },
  'wine glass': { label: 'Verre à vin', color: 'var(--c-wine)' },
};
const MODEL_CLASSES = ['cup', 'bottle', 'glass'];
const MAX_UPLOAD_BYTES = 15 * 1024 * 1024;
const KEY_STORAGE = 'cafevision.accessKey';

const ROUTES = {
  dashboard: { eyebrow: 'Module 01 · Supervision', title: 'Tableau de bord' },
  photo: { eyebrow: 'Module 02 · Analyse', title: 'Analyse photo' },
  live: { eyebrow: 'Module 03 · Temps réel', title: 'Live tracking' },
  pos: { eyebrow: 'Module 04 · Encaissement', title: 'Caisse' },
};

const $ = (selector) => document.querySelector(selector);
const number = new Intl.NumberFormat('fr-FR');
const timeFormat = new Intl.DateTimeFormat('fr-FR', { hour: '2-digit', minute: '2-digit', second: '2-digit' });
const shortTime = new Intl.DateTimeFormat('fr-FR', { hour: '2-digit', minute: '2-digit' });

function classInfo(name) {
  return CLASSES[name] ?? { label: name, color: 'var(--c-other)' };
}

function el(tag, options = {}, children = []) {
  const node = document.createElement(tag);
  if (options.className) node.className = options.className;
  if (options.text !== undefined) node.textContent = options.text;
  for (const [name, value] of Object.entries(options.attrs ?? {})) node.setAttribute(name, value);
  for (const [name, value] of Object.entries(options.vars ?? {})) node.style.setProperty(name, value);
  for (const child of [].concat(children)) if (child) node.append(child);
  return node;
}

function eventText(event) {
  const info = classInfo(event.track.class_name);
  const e = info.feminine ? 'e' : '';
  return `${info.label} #${event.track.id} ${event.type === 'enter' ? `détecté${e}` : `sorti${e} du champ`}`;
}

function swatch(name) {
  return el('span', { className: 'swatch', vars: { '--c': classInfo(name).color } });
}

function compact(value) {
  if (value === null || value === undefined) return '—';
  if (value >= 100000) return new Intl.NumberFormat('fr-FR', { notation: 'compact', maximumFractionDigits: 1 }).format(value);
  return number.format(value);
}

function percent(value) {
  return `${Math.round(value * 100)} %`;
}

function duration(seconds) {
  if (!Number.isFinite(seconds)) return '—';
  const minutes = Math.floor(seconds / 60);
  if (minutes < 1) return 'moins d’une minute';
  const hours = Math.floor(minutes / 60);
  if (hours < 1) return `${minutes} min`;
  const days = Math.floor(hours / 24);
  if (days < 1) return `${hours} h ${String(minutes % 60).padStart(2, '0')} min`;
  return `${days} j ${hours % 24} h`;
}

const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));

/* ——— Access & API ——— */

class AuthRequired extends Error {}

function accessKey() {
  return localStorage.getItem(KEY_STORAGE) ?? '';
}

async function api(path, options = {}) {
  const headers = new Headers(options.headers ?? {});
  const key = accessKey();
  if (key) headers.set('Authorization', `Bearer ${key}`);
  const response = await fetch(path, { ...options, headers });
  if (response.status === 401) {
    openGate(key ? 'Clé refusée ou expirée.' : '');
    throw new AuthRequired('Clé d’accès requise.');
  }
  if (!response.ok) {
    const payload = await response.json().catch(() => null);
    throw new Error(typeof payload?.detail === 'string' ? payload.detail : `Erreur serveur (${response.status}).`);
  }
  return response.json();
}

const gate = {
  root: $('#gate'),
  input: $('#gate-input'),
  error: $('#gate-error'),
  submit: $('#gate-submit'),
};

function openGate(message = '') {
  gate.error.hidden = !message;
  gate.error.textContent = message;
  if (!gate.root.hidden) return;
  gate.root.hidden = false;
  setStatus('warn', 'Accès verrouillé');
  setTimeout(() => gate.input.focus(), 50);
}

async function submitGate() {
  const key = gate.input.value.trim();
  if (!key) return;
  gate.submit.disabled = true;
  try {
    const response = await fetch('/api/health', { headers: { Authorization: `Bearer ${key}` } });
    if (response.status === 401) {
      gate.error.textContent = 'Clé incorrecte.';
      gate.error.hidden = false;
      return;
    }
    localStorage.setItem(KEY_STORAGE, key);
    gate.input.value = '';
    gate.root.hidden = true;
    await refreshHealth();
    refreshView();
  } catch {
    gate.error.textContent = 'Serveur injoignable.';
    gate.error.hidden = false;
  } finally {
    gate.submit.disabled = false;
  }
}

gate.submit.addEventListener('click', submitGate);
gate.input.addEventListener('keydown', (event) => {
  if (event.key === 'Enter') submitGate();
});
$('#lock-button').addEventListener('click', () => {
  localStorage.removeItem(KEY_STORAGE);
  live.stop();
  openGate();
  $('#lock-button').hidden = true;
});

/* ——— Status & clock ——— */

const health = { online: false, model: false, ready: false, protected: false };
let healthRetry = 0;

function setStatus(state, text) {
  $('#status-pill').dataset.state = state;
  $('#status-text').textContent = text;
}

function setRail(id, state, text) {
  const node = $(id);
  node.dataset.state = state;
  node.textContent = text;
}

async function refreshHealth() {
  try {
    const response = await fetch('/api/health', {
      headers: accessKey() ? { Authorization: `Bearer ${accessKey()}` } : {},
    });
    health.online = true;
    if (response.status === 401) {
      health.protected = true;
      setRail('#rail-server', 'good', 'En ligne');
      setRail('#rail-model', '', 'Inconnu');
      setRail('#rail-access', 'warn', 'Verrouillé');
      openGate(accessKey() ? 'Clé refusée ou expirée.' : '');
      return;
    }
    const data = await response.json();
    health.model = Boolean(data.model_available);
    // Older servers do not report warm-up; treat them as ready.
    health.ready = health.model && data.model_ready !== false;
    health.protected = Boolean(accessKey());
    setRail('#rail-server', 'good', 'En ligne');
    if (!health.model) setRail('#rail-model', 'bad', 'Introuvable');
    else setRail('#rail-model', health.ready ? 'good' : 'warn', health.ready ? 'Prêt' : 'Chargement…');
    setRail('#rail-access', 'good', health.protected ? 'Clé valide' : 'Local');
    $('#lock-button').hidden = !health.protected;
    if (!health.model) setStatus('warn', 'Modèle introuvable');
    else setStatus(health.ready ? 'good' : 'warn', health.ready ? 'Vision Core opérationnel' : 'Préchauffage du modèle…');
    clearTimeout(healthRetry);
    if (health.model && !health.ready) healthRetry = setTimeout(refreshHealth, 3000);
  } catch {
    health.online = false;
    setRail('#rail-server', 'bad', 'Hors ligne');
    setRail('#rail-model', '', '—');
    setStatus('bad', 'Serveur injoignable');
  }
}

function tickClock() {
  $('#clock').textContent = timeFormat.format(new Date());
}
tickClock();
setInterval(tickClock, 1000);
setInterval(refreshHealth, 20000);

/* ——— Tooltip ——— */

const tooltip = $('#tooltip');

function showTooltip(event, title, lines) {
  tooltip.replaceChildren(el('div', { className: 'tt-title', text: title }), ...lines.map((line) => el('div', { text: line })));
  tooltip.hidden = false;
  const { innerWidth, innerHeight } = window;
  const rect = tooltip.getBoundingClientRect();
  const x = Math.min(event.clientX + 14, innerWidth - rect.width - 8);
  const y = Math.min(event.clientY + 14, innerHeight - rect.height - 8);
  tooltip.style.left = `${x}px`;
  tooltip.style.top = `${y}px`;
}

function hideTooltip() {
  tooltip.hidden = true;
}

/* ——— Router ——— */

let currentRoute = '';

function route() {
  const name = location.hash.replace(/^#\/?/, '') || 'dashboard';
  const target = ROUTES[name] ? name : 'dashboard';
  if (target === currentRoute) return;
  if (currentRoute === 'live') live.stop();
  currentRoute = target;
  for (const view of document.querySelectorAll('.view')) view.hidden = view.dataset.view !== target;
  for (const link of document.querySelectorAll('.nav-item')) {
    if (link.dataset.route === target) link.setAttribute('aria-current', 'page');
    else link.removeAttribute('aria-current');
  }
  $('#view-eyebrow').textContent = ROUTES[target].eyebrow;
  $('#view-title').textContent = ROUTES[target].title;
  document.title = `${ROUTES[target].title} — CaféVision`;
  hideTooltip();
  refreshView();
}

function refreshView() {
  if (currentRoute === 'dashboard') dashboard.refresh();
  if (currentRoute === 'pos') connect.loadProviders().catch(() => {}).then(() => pos.refresh());
}

window.addEventListener('hashchange', route);

/* ——— 01 · Dashboard ——— */

const dashboard = {
  timer: null,
  widths: new Map(),

  async refresh() {
    clearTimeout(this.timer);
    if (currentRoute !== 'dashboard') return;
    try {
      this.render(await api('/api/stats'));
    } catch (error) {
      if (!(error instanceof AuthRequired)) this.renderOffline();
    }
    this.timer = setTimeout(() => this.refresh(), 5000);
  },

  render(stats) {
    const t = stats.totals;
    $('#kpi-analyses').textContent = compact(t.analyses);
    $('#kpi-analyses-sub').textContent = `${number.format(t.photo_analyses)} photo${t.photo_analyses > 1 ? 's' : ''} · ${number.format(t.live_frames)} image${t.live_frames > 1 ? 's' : ''} live`;
    $('#kpi-objects').textContent = compact(t.objects);
    $('#kpi-objects-sub').textContent = t.analyses ? `${(t.objects / t.analyses).toFixed(1).replace('.', ',')} par image en moyenne` : 'toutes sources';
    $('#kpi-latency').textContent = t.latency_p50_ms === null ? '—' : Math.round(t.latency_p50_ms);
    $('#kpi-latency-sub').textContent = t.latency_p95_ms === null ? 'médiane · p95' : `médiane · p95 ${Math.round(t.latency_p95_ms)} ms`;
    $('#kpi-confidence').textContent = t.mean_confidence === null ? '—' : Math.round(t.mean_confidence * 100);

    this.renderTimeline(stats.timeline);
    this.renderClasses(stats.classes);
    this.renderFeed(stats.recent);

    $('#core-model').textContent = health.model ? 'YOLO · beverage_v1 — prêt' : 'Checkpoint introuvable';
    $('#core-dot').dataset.state = health.model ? 'good' : 'bad';
    $('#core-uptime').textContent = duration(stats.uptime_s);
    $('#core-history').textContent = stats.persistent ? 'Persistant (30 jours)' : 'En mémoire (session serveur)';
    const legend = $('#class-legend');
    if (!legend.childElementCount) {
      legend.append(...MODEL_CLASSES.map((name) => el('li', { className: 'chip' }, [swatch(name), classInfo(name).label])));
    }
  },

  renderOffline() {
    setStatus('bad', 'Serveur injoignable');
  },

  renderTimeline(timeline) {
    const host = $('#timeline-chart');
    const width = Math.max(host.clientWidth, 280);
    const height = host.clientHeight || 230;
    const pad = { top: 10, right: 6, bottom: 24, left: 36 };
    const plotW = width - pad.left - pad.right;
    const plotH = height - pad.top - pad.bottom;
    const max = Math.max(...timeline.map((d) => d.frames), 0);
    const niceMax = niceCeil(max || 4);
    const ticks = [0, niceMax / 2, niceMax];
    const slot = plotW / timeline.length;
    const barW = Math.max(2, Math.min(24, slot - 2));
    const ns = 'http://www.w3.org/2000/svg';
    const svg = document.createElementNS(ns, 'svg');
    svg.setAttribute('viewBox', `0 0 ${width} ${height}`);
    const make = (tag, attrs) => {
      const node = document.createElementNS(ns, tag);
      for (const [name, value] of Object.entries(attrs)) node.setAttribute(name, value);
      return node;
    };
    for (const tick of ticks) {
      const y = pad.top + plotH - (tick / niceMax) * plotH;
      svg.append(make('line', { class: 'gridline', x1: pad.left, x2: width - pad.right, y1: y, y2: y }));
      const label = make('text', { class: 'axis-label', x: pad.left - 8, y: y + 3.5, 'text-anchor': 'end' });
      label.textContent = number.format(tick);
      svg.append(label);
    }
    const bars = [];
    timeline.forEach((d, i) => {
      const h = d.frames ? Math.max(2, (d.frames / niceMax) * plotH) : 2;
      const x = pad.left + i * slot + (slot - barW) / 2;
      const y = pad.top + plotH - h;
      const r = Math.min(4, barW / 2, h);
      const path = make('path', {
        class: d.frames ? 'bar' : 'bar zero',
        d: `M${x},${y + h}V${y + r}Q${x},${y} ${x + r},${y}H${x + barW - r}Q${x + barW},${y} ${x + barW},${y + r}V${y + h}Z`,
      });
      bars.push(path);
      svg.append(path);
    });
    const lastX = pad.left + (timeline.length - 0.5) * slot;
    svg.append(make('line', { class: 'now-line', x1: lastX, x2: lastX, y1: pad.top, y2: pad.top + plotH }));
    [[0, '−60 min'], [Math.floor(timeline.length / 2), '−30 min'], [timeline.length - 1, 'maintenant']].forEach(([i, text], idx) => {
      const label = make('text', {
        class: 'axis-label',
        x: pad.left + (i + 0.5) * slot,
        y: height - 6,
        'text-anchor': idx === 0 ? 'start' : idx === 2 ? 'end' : 'middle',
      });
      label.textContent = text;
      svg.append(label);
    });
    timeline.forEach((d, i) => {
      const hit = make('rect', { class: 'hit', x: pad.left + i * slot, y: pad.top, width: slot, height: plotH });
      hit.addEventListener('pointermove', (event) => {
        bars.forEach((bar, j) => bar.classList.toggle('dim', j !== i));
        showTooltip(event, shortTime.format(new Date(d.minute_ts * 1000)), [
          `${number.format(d.frames)} image${d.frames > 1 ? 's' : ''} analysée${d.frames > 1 ? 's' : ''}`,
          `${number.format(d.objects)} contenant${d.objects > 1 ? 's' : ''} détecté${d.objects > 1 ? 's' : ''}`,
        ]);
      });
      hit.addEventListener('pointerleave', () => {
        bars.forEach((bar) => bar.classList.remove('dim'));
        hideTooltip();
      });
      svg.append(hit);
    });
    host.replaceChildren(svg);

    const body = $('#timeline-table tbody');
    body.replaceChildren(
      ...timeline
        .filter((d) => d.frames)
        .reverse()
        .map((d) => el('tr', {}, [el('td', { text: shortTime.format(new Date(d.minute_ts * 1000)) }), el('td', { text: number.format(d.frames) }), el('td', { text: number.format(d.objects) })])),
    );
    if (!body.childElementCount) body.append(el('tr', {}, el('td', { text: 'Aucune activité sur la période.', attrs: { colspan: '3' } })));
  },

  barRow(key, name, ratio, valueText, tooltipLines) {
    const info = classInfo(name);
    const fill = el('div', { className: 'class-fill', vars: { '--c': info.color } });
    fill.style.width = `${(this.widths.get(key) ?? 0) * 100}%`;
    const node = el('div', { className: 'class-row' }, [
      el('span', { className: 'class-name' }, [swatch(name), info.label]),
      el('div', { className: 'class-track' }, fill),
      el('span', { className: 'class-value', text: valueText }),
    ]);
    node.addEventListener('pointermove', (event) => showTooltip(event, info.label, tooltipLines));
    node.addEventListener('pointerleave', hideTooltip);
    this.widths.set(key, ratio);
    requestAnimationFrame(() => requestAnimationFrame(() => (fill.style.width = `${ratio * 100}%`)));
    return node;
  },

  renderClasses(classes) {
    const byName = new Map(classes.map((c) => [c.class_name, c]));
    const names = [...new Set([...MODEL_CLASSES, ...classes.map((c) => c.class_name)])];
    const rows = names.map((name) => byName.get(name) ?? { class_name: name, count: 0, mean_confidence: null });
    const max = Math.max(...rows.map((r) => r.count), 1);
    const lines = (row) => [
      `${number.format(row.count)} détection${row.count > 1 ? 's' : ''}`,
      row.mean_confidence === null ? 'Aucune confiance mesurée' : `Confiance moyenne ${percent(row.mean_confidence)}`,
    ];
    $('#class-bars').replaceChildren(
      ...rows.map((row) => this.barRow(`count:${row.class_name}`, row.class_name, row.count / max, number.format(row.count), lines(row))),
    );
    $('#confidence-bars').replaceChildren(
      ...rows.map((row) =>
        this.barRow(
          `conf:${row.class_name}`,
          row.class_name,
          row.mean_confidence ?? 0,
          row.mean_confidence === null ? '—' : percent(row.mean_confidence),
          lines(row),
        ),
      ),
    );
    $('#class-table tbody').replaceChildren(
      ...rows.map((row) =>
        el('tr', {}, [
          el('td', { text: classInfo(row.class_name).label }),
          el('td', { text: number.format(row.count) }),
          el('td', { text: row.mean_confidence === null ? '—' : percent(row.mean_confidence) }),
        ]),
      ),
    );
  },

  renderFeed(recent) {
    const feed = $('#recent-feed');
    if (!recent.length) {
      feed.replaceChildren(el('li', {}, el('p', { className: 'empty', text: 'Aucune photo analysée pour l’instant. Les analyses apparaîtront ici en temps réel.' })));
      return;
    }
    feed.replaceChildren(
      ...recent.map((item) => {
        const counts = new Map();
        for (const d of item.detections) counts.set(d.class_name, (counts.get(d.class_name) ?? 0) + 1);
        const chips = counts.size
          ? [...counts].map(([name, count]) => el('span', { className: 'chip' }, [swatch(name), `${count} × ${classInfo(name).label}`]))
          : [el('span', { className: 'chip', text: 'Aucun contenant' })];
        return el('li', { className: 'feed-item' }, [
          el('span', { className: 'feed-time', text: timeFormat.format(new Date(item.ts * 1000)) }),
          el('span', { className: 'feed-chips' }, chips),
          el('span', { className: 'feed-latency', text: `${Math.round(item.latency_ms)} ms` }),
        ]);
      }),
    );
  },
};

function niceCeil(value) {
  const exponent = 10 ** Math.floor(Math.log10(value));
  const fraction = value / exponent;
  const nice = fraction <= 1 ? 1 : fraction <= 2 ? 2 : fraction <= 4 ? 4 : fraction <= 5 ? 5 : 10;
  return Math.max(2, nice * exponent);
}

let resizeTimer = 0;
window.addEventListener('resize', () => {
  clearTimeout(resizeTimer);
  resizeTimer = setTimeout(() => {
    if (currentRoute === 'dashboard') dashboard.refresh();
    if (currentRoute === 'pos' && pos.lastRecon) pos.renderChart(pos.lastRecon);
  }, 250);
});

/* ——— Shared: sliders & boxes ——— */

function bindSlider(input, output) {
  const update = () => {
    const ratio = (input.value - input.min) / (input.max - input.min);
    input.style.setProperty('--fill', `${ratio * 100}%`);
    output.textContent = percent(Number(input.value));
  };
  input.addEventListener('input', update);
  update();
}

function placeBox(node, detection, width, height) {
  const [x1, y1, x2, y2] = detection.box;
  node.style.left = `${(x1 / width) * 100}%`;
  node.style.top = `${(y1 / height) * 100}%`;
  node.style.width = `${((x2 - x1) / width) * 100}%`;
  node.style.height = `${((y2 - y1) / height) * 100}%`;
  node.classList.toggle('label-inside', y1 / height < 0.07);
  node.classList.toggle('label-right', x1 / width > 0.55);
}

function boxNode(detection, labelText) {
  const info = classInfo(detection.class_name);
  return el('div', { className: 'box', vars: { '--c': info.color } }, el('span', { className: 'box-label' }, [labelText, el('span', { className: 'conf', text: percent(detection.confidence) })]));
}

/* ——— 02 · Photo ——— */

const photo = {
  stage: $('#photo-stage'),
  input: $('#photo-input'),
  frame: $('#photo-frame'),
  image: $('#photo-image'),
  overlay: $('#photo-overlay'),
  fallback: $('#photo-fallback'),
  analyzeButton: $('#analyze-button'),
  resetButton: $('#reset-button'),
  error: $('#photo-error'),
  file: null,
  url: '',
  previewable: true,

  init() {
    bindSlider($('#photo-confidence'), $('#photo-confidence-value'));
    $('#dropzone').addEventListener('click', () => this.input.click());
    this.input.addEventListener('change', () => this.input.files[0] && this.select(this.input.files[0]));
    this.stage.addEventListener('dragover', (event) => {
      event.preventDefault();
      if (this.stage.dataset.state === 'empty') this.stage.dataset.state = 'drag';
    });
    this.stage.addEventListener('dragleave', () => {
      if (this.stage.dataset.state === 'drag') this.stage.dataset.state = 'empty';
    });
    this.stage.addEventListener('drop', (event) => {
      event.preventDefault();
      const file = event.dataTransfer?.files?.[0];
      if (this.stage.dataset.state === 'drag') this.stage.dataset.state = 'empty';
      if (file) this.select(file);
    });
    this.analyzeButton.addEventListener('click', () => this.analyze());
    this.resetButton.addEventListener('click', () => this.reset());
    this.image.addEventListener('error', () => {
      if (!this.file || this.image.src.startsWith('data:')) return;
      this.previewable = false;
      this.frame.hidden = true;
      this.fallback.hidden = false;
    });
    this.image.addEventListener('load', () => {
      if (this.image.src.startsWith('blob:')) {
        $('#file-meta').textContent = `${$('#file-meta').textContent.split(' · ').slice(0, 2).join(' · ')} · ${this.image.naturalWidth} × ${this.image.naturalHeight} px`;
      }
    });
  },

  showError(message) {
    this.error.textContent = message;
    this.error.hidden = !message;
  },

  select(file) {
    this.showError('');
    if (file.size > MAX_UPLOAD_BYTES) {
      this.showError('Cette image dépasse la limite de 15 Mo.');
      return;
    }
    if (this.url) URL.revokeObjectURL(this.url);
    this.file = file;
    this.url = URL.createObjectURL(file);
    this.previewable = true;
    this.overlay.replaceChildren();
    $('#photo-results').hidden = true;
    $('#file-name').textContent = file.name || 'Image importée';
    $('#file-meta').textContent = `${(file.type || 'format inconnu').replace('image/', '').toUpperCase()} · ${(file.size / 1024 / 1024).toFixed(2).replace('.', ',')} Mo`;
    $('#dropzone').hidden = true;
    this.fallback.hidden = true;
    this.frame.hidden = false;
    this.image.src = this.url;
    this.stage.dataset.state = 'ready';
    this.analyzeButton.disabled = false;
    this.resetButton.disabled = false;
  },

  reset() {
    if (this.url) URL.revokeObjectURL(this.url);
    this.file = null;
    this.url = '';
    this.input.value = '';
    this.image.removeAttribute('src');
    this.overlay.replaceChildren();
    this.frame.hidden = true;
    this.fallback.hidden = true;
    $('#dropzone').hidden = false;
    $('#photo-results').hidden = true;
    $('#file-name').textContent = 'Aucune image sélectionnée';
    $('#file-meta').textContent = 'L’image est analysée en mémoire, jamais enregistrée.';
    this.stage.dataset.state = 'empty';
    this.analyzeButton.disabled = true;
    this.resetButton.disabled = true;
    this.showError('');
  },

  async analyze() {
    if (!this.file) return;
    this.showError('');
    this.overlay.replaceChildren();
    $('#photo-results').hidden = true;
    this.stage.dataset.state = 'scanning';
    this.analyzeButton.disabled = true;
    const form = new FormData();
    form.append('photo', this.file, this.file.name || 'image');
    form.append('confidence', $('#photo-confidence').value);
    form.append('annotate', this.previewable ? 'false' : 'true');
    const started = performance.now();
    try {
      const result = await api('/api/detect', { method: 'POST', body: form });
      const roundTrip = performance.now() - started;
      if (!this.previewable && result.annotated_image) {
        this.image.src = `data:image/jpeg;base64,${result.annotated_image}`;
        this.fallback.hidden = true;
        this.frame.hidden = false;
      }
      this.renderResult(result, roundTrip);
      if (currentRoute === 'dashboard') dashboard.refresh();
    } catch (error) {
      if (!(error instanceof AuthRequired)) this.showError(error.message || 'L’analyse a échoué.');
    } finally {
      this.stage.dataset.state = this.file ? 'ready' : 'empty';
      this.analyzeButton.disabled = !this.file;
    }
  },

  renderResult(result, roundTrip) {
    const detections = [...result.detections].sort((a, b) => b.confidence - a.confidence);
    const boxes = [];
    if (this.previewable) {
      for (const detection of detections) {
        const node = boxNode(detection, classInfo(detection.class_name).label.toUpperCase());
        placeBox(node, detection, result.image_width, result.image_height);
        boxes.push(node);
      }
      this.overlay.replaceChildren(...boxes);
    }
    $('#photo-count').textContent = detections.length;
    $('#photo-count-label').textContent = detections.length > 1 ? 'contenants détectés' : 'contenant détecté';
    $('#photo-latency').textContent = `inférence ${Math.round(result.inference_ms ?? roundTrip)} ms · total ${Math.round(roundTrip)} ms`;
    const list = $('#photo-detections');
    if (!detections.length) {
      list.replaceChildren(el('li', { className: 'empty-line', text: 'Aucun contenant au-dessus du seuil choisi. Essayez un seuil plus bas.' }));
    } else {
      list.replaceChildren(
        ...detections.map((detection, index) => {
          const info = classInfo(detection.class_name);
          const bar = el('span', { vars: { '--c': info.color } });
          const item = el('li', { className: 'detection' }, [
            swatch(detection.class_name),
            el('span', { className: 'detection-name' }, [info.label, el('small', { text: `#${index + 1}` })]),
            el('span', { className: 'detection-conf', text: percent(detection.confidence) }),
            el('span', { className: 'detection-bar' }, bar),
          ]);
          const focus = (on) => {
            item.classList.toggle('is-active', on);
            boxes.forEach((box, j) => {
              box.classList.toggle('is-active', on && j === index);
              box.classList.toggle('is-dim', on && j !== index);
            });
          };
          item.addEventListener('pointerenter', () => focus(true));
          item.addEventListener('pointerleave', () => focus(false));
          requestAnimationFrame(() => (bar.style.width = `${detection.confidence * 100}%`));
          return item;
        }),
      );
    }
    $('#photo-results').hidden = false;
  },
};

/* ——— 03 · Live tracking ——— */

function iou(a, b) {
  const w = Math.max(0, Math.min(a[2], b[2]) - Math.max(a[0], b[0]));
  const h = Math.max(0, Math.min(a[3], b[3]) - Math.max(a[1], b[1]));
  const inter = w * h;
  const union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter;
  return union > 0 ? inter / union : 0;
}

class Tracker {
  constructor({ confirmFrames = 2, maxMisses = 2, minIou = 0.3 } = {}) {
    Object.assign(this, { confirmFrames, maxMisses, minIou });
    this.reset();
  }

  reset() {
    this.tracks = [];
    this.nextId = 1;
    this.nextKey = 1;
    this.unique = new Map();
  }

  update(detections) {
    const events = [];
    const pairs = [];
    this.tracks.forEach((track, t) =>
      detections.forEach((detection, d) => {
        if (track.class_name !== detection.class_name) return;
        const overlap = iou(track.box, detection.box);
        if (overlap >= this.minIou) pairs.push({ t, d, overlap });
      }),
    );
    pairs.sort((a, b) => b.overlap - a.overlap);
    const usedTracks = new Set();
    const usedDetections = new Set();
    for (const { t, d } of pairs) {
      if (usedTracks.has(t) || usedDetections.has(d)) continue;
      usedTracks.add(t);
      usedDetections.add(d);
      const track = this.tracks[t];
      Object.assign(track, { box: detections[d].box, confidence: detections[d].confidence, misses: 0 });
      track.hits += 1;
      this.confirm(track, events);
    }
    const survivors = [];
    this.tracks.forEach((track, t) => {
      if (!usedTracks.has(t)) track.misses += 1;
      if (track.misses > this.maxMisses) {
        if (track.id) events.push({ type: 'exit', track });
      } else {
        survivors.push(track);
      }
    });
    this.tracks = survivors;
    detections.forEach((detection, d) => {
      if (usedDetections.has(d)) return;
      const track = { key: this.nextKey++, id: 0, class_name: detection.class_name, box: detection.box, confidence: detection.confidence, hits: 1, misses: 0 };
      this.tracks.push(track);
      this.confirm(track, events);
    });
    return events;
  }

  confirm(track, events) {
    if (track.id || track.hits < this.confirmFrames) return;
    track.id = this.nextId++;
    this.unique.set(track.class_name, (this.unique.get(track.class_name) ?? 0) + 1);
    events.push({ type: 'enter', track });
  }

  visible() {
    return this.tracks.filter((track) => track.id);
  }
}

const live = {
  stage: $('#live-stage'),
  video: $('#live-video'),
  overlay: $('#live-overlay'),
  frame: $('#live-frame'),
  toggle: $('#live-toggle'),
  error: $('#live-error'),
  canvas: document.createElement('canvas'),
  tracker: new Tracker(),
  nodes: new Map(),
  stream: null,
  running: false,
  session: 0,
  controller: null,
  fps: 0,
  frames: 0,
  warmTimer: 0,
  events: [],

  init() {
    bindSlider($('#live-confidence'), $('#live-confidence-value'));
    this.toggle.addEventListener('click', () => (this.running ? this.stop() : this.start()));
    $('#live-camera').addEventListener('change', () => {
      if (this.running) this.start();
    });
    $('#live-confirm').addEventListener('change', (event) => {
      this.tracker.confirmFrames = event.target.checked ? 2 : 1;
    });
    document.addEventListener('visibilitychange', () => {
      if (document.hidden) this.stop();
    });
    this.renderSession();
  },

  showError(message) {
    this.error.textContent = message;
    this.error.hidden = !message;
  },

  // On-video banner: warming → empty / tracking, or error. Hidden while boxes are shown.
  status(kind, title = '', sub = '') {
    $('#live-status').dataset.kind = kind;
    if (title) $('#live-status-title').textContent = title;
    $('#live-status-sub').textContent = sub;
  },

  startWarmingClock(session) {
    clearInterval(this.warmTimer);
    const begun = performance.now();
    const tick = () => {
      if (session !== this.session || this.frames > 0) return clearInterval(this.warmTimer);
      const seconds = Math.round((performance.now() - begun) / 1000);
      if (health.ready) this.status('warming', 'Analyse en cours', `Première image… ${seconds} s`);
      else this.status('warming', 'Initialisation du modèle', `Premier lancement, jusqu’à 20 s… ${seconds} s`);
    };
    tick();
    this.warmTimer = setInterval(tick, 1000);
  },

  showFrameStatus(detections) {
    if (this.tracker.visible().length) return this.status('tracking');
    if (detections.length) return this.status('empty', 'Cible repérée', 'Confirmation sur l’image suivante…');
    const threshold = percent(Number($('#live-confidence').value));
    this.status('empty', 'Aucun contenant dans le champ', `Montrez une tasse, une bouteille ou un verre · seuil ${threshold}`);
  },

  async start() {
    this.stopStream();
    this.showError('');
    if (!window.isSecureContext || !navigator.mediaDevices?.getUserMedia) {
      this.showError('La caméra du navigateur exige une connexion sécurisée (HTTPS) ou localhost.');
      return;
    }
    const session = ++this.session;
    this.stage.dataset.state = 'starting';
    this.setToggle(true);
    const deviceId = $('#live-camera').value;
    try {
      this.stream = await navigator.mediaDevices.getUserMedia({
        audio: false,
        video: deviceId
          ? { deviceId: { exact: deviceId }, width: { ideal: 1280 }, height: { ideal: 720 } }
          : { facingMode: 'environment', width: { ideal: 1280 }, height: { ideal: 720 } },
      });
      if (session !== this.session) return this.stopStream();
      this.video.srcObject = this.stream;
      await this.video.play();
      await this.listCameras();
    } catch (error) {
      this.stop();
      this.showError(error?.name === 'NotAllowedError' ? 'Accès à la caméra refusé. Autorisez-la dans le navigateur.' : 'Impossible d’ouvrir la caméra.');
      return;
    }
    const vw = this.video.videoWidth || 1280;
    const vh = this.video.videoHeight || 720;
    this.stage.style.setProperty('--ar', String(vw / vh));
    this.stage.dataset.state = 'running';
    this.running = true;
    this.frames = 0;
    $('#hud-frames').textContent = '0';
    this.tracker.reset();
    this.clearBoxes();
    this.renderSession();
    this.startWarmingClock(session);
    this.loop(session);
  },

  setToggle(on) {
    this.toggle.classList.toggle('is-live', on);
    $('#live-toggle-label').textContent = on ? 'Arrêter le suivi' : 'Démarrer le suivi';
    this.toggle.querySelector('svg').innerHTML = on ? '<rect x="7" y="7" width="10" height="10" rx="2"/>' : '<path d="M8 5.5v13l10.5-6.5z"/>';
  },

  stopStream() {
    this.stream?.getTracks().forEach((track) => track.stop());
    this.stream = null;
    this.video.srcObject = null;
  },

  stop() {
    this.session += 1;
    this.running = false;
    clearInterval(this.warmTimer);
    this.controller?.abort();
    this.stopStream();
    this.stage.dataset.state = 'idle';
    this.setToggle(false);
    this.clearBoxes();
    $('#hud-fps').textContent = '0.0';
    $('#hud-tracked').textContent = '0';
  },

  async listCameras() {
    const select = $('#live-camera');
    const current = select.value;
    const devices = (await navigator.mediaDevices.enumerateDevices()).filter((d) => d.kind === 'videoinput');
    select.replaceChildren(
      el('option', { text: 'Caméra par défaut', attrs: { value: '' } }),
      ...devices.map((d, i) => el('option', { text: d.label || `Caméra ${i + 1}`, attrs: { value: d.deviceId } })),
    );
    select.value = devices.some((d) => d.deviceId === current) ? current : '';
  },

  async capture() {
    const vw = this.video.videoWidth;
    const vh = this.video.videoHeight;
    const scale = Math.min(1, 640 / Math.max(vw, vh));
    this.canvas.width = Math.round(vw * scale);
    this.canvas.height = Math.round(vh * scale);
    this.canvas.getContext('2d').drawImage(this.video, 0, 0, this.canvas.width, this.canvas.height);
    return new Promise((resolve) => this.canvas.toBlob(resolve, 'image/jpeg', 0.82));
  },

  async loop(session) {
    let first = true;
    while (this.running && session === this.session) {
      const started = performance.now();
      try {
        if (!this.video.videoWidth) {
          await sleep(100);
          continue;
        }
        const blob = await this.capture();
        const form = new FormData();
        form.append('photo', blob, 'frame.jpg');
        form.append('confidence', $('#live-confidence').value);
        form.append('annotate', 'false');
        this.controller = new AbortController();
        // A cold server imports the model on the first frame; give it time.
        const timeout = setTimeout(() => this.controller.abort(), first ? 90000 : 10000);
        let result;
        try {
          result = await api('/api/detect?live=true', { method: 'POST', body: form, signal: this.controller.signal });
        } finally {
          clearTimeout(timeout);
        }
        if (!this.running || session !== this.session) return;
        first = false;
        this.frames += 1;
        $('#hud-frames').textContent = String(this.frames);
        this.showError('');
        const events = this.tracker.update(result.detections);
        this.renderBoxes(result.image_width, result.image_height);
        this.showFrameStatus(result.detections);
        this.logEvents(events);
        const elapsed = performance.now() - started;
        this.fps = this.fps ? this.fps * 0.8 + (1000 / elapsed) * 0.2 : 1000 / elapsed;
        $('#hud-fps').textContent = this.fps.toFixed(1);
        $('#hud-latency').textContent = `${Math.round(elapsed)} ms`;
        $('#hud-inference').textContent = result.inference_ms ? `${Math.round(result.inference_ms)} ms` : '—';
        $('#hud-resolution').textContent = `${result.image_width}×${result.image_height}`;
      } catch (error) {
        if (!this.running || session !== this.session) return;
        if (error instanceof AuthRequired) return this.stop();
        const message = error.name === 'AbortError' ? 'Le serveur met trop de temps à répondre…' : error.message;
        this.showError(message);
        clearInterval(this.warmTimer);
        this.status('error', 'Analyse interrompue', `${message} Nouvel essai…`);
        await sleep(1000);
      }
      const wait = 120 - (performance.now() - started);
      if (wait > 0) await sleep(wait);
    }
  },

  renderBoxes(width, height) {
    const visible = this.tracker.visible();
    const keep = new Set();
    for (const track of visible) {
      keep.add(track.key);
      let node = this.nodes.get(track.key);
      const label = `${classInfo(track.class_name).label.toUpperCase()} #${track.id}`;
      if (!node) {
        node = boxNode(track, label);
        this.nodes.set(track.key, node);
        this.overlay.append(node);
      }
      node.querySelector('.box-label').firstChild.textContent = label;
      node.querySelector('.conf').textContent = percent(track.confidence);
      node.classList.toggle('is-stale', track.misses > 0);
      placeBox(node, track, width, height);
    }
    for (const [key, node] of this.nodes) {
      if (!keep.has(key)) {
        node.remove();
        this.nodes.delete(key);
      }
    }
    $('#hud-tracked').textContent = visible.length;
  },

  clearBoxes() {
    this.overlay.replaceChildren();
    this.nodes.clear();
  },

  logEvents(events) {
    if (!events.length) return;
    this.reportObservations(events);
    const now = timeFormat.format(new Date());
    for (const event of events) this.events.unshift({ ...event, time: now, confidence: event.track.confidence });
    this.events = this.events.slice(0, 40);
    $('#event-log').replaceChildren(
      ...this.events.map((event) =>
        el('li', { className: `event ${event.type}` }, [
          el('span', { className: 'event-time', text: event.time }),
          el('span', { className: 'event-icon', text: event.type === 'enter' ? '▲' : '▼' }),
          el('span', { className: 'event-name' }, [swatch(event.track.class_name), eventText(event)]),
          el('span', { className: 'event-conf', text: percent(event.confidence) }),
        ]),
      ),
    );
    this.renderSession();
  },

  // Each confirmed container is sent once (no image) so the register section can
  // compare drinks sold with drinks seen.
  reportObservations(events) {
    const observations = events
      .filter((event) => event.type === 'enter')
      .map((event) => ({
        class_name: event.track.class_name,
        confidence: Math.min(1, Math.max(0, event.track.confidence)),
        track: `${this.session}-${event.track.id}`,
      }));
    if (!observations.length) return;
    api('/api/observations', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ observations }),
    }).catch(() => {});
  },

  renderSession() {
    let total = 0;
    const items = MODEL_CLASSES.map((name) => {
      const count = this.tracker.unique.get(name) ?? 0;
      total += count;
      return el('li', {}, [el('span', { className: 'count', text: number.format(count) }), el('span', { className: 'label' }, [swatch(name), classInfo(name).label])]);
    });
    for (const [name, count] of this.tracker.unique) {
      if (!MODEL_CLASSES.includes(name)) total += count;
    }
    items.push(el('li', {}, [el('span', { className: 'count', text: number.format(total) }), el('span', { className: 'label', text: 'Total session' })]));
    $('#session-counts').replaceChildren(...items);
    $('#hud-unique').textContent = total;
  },
};

/* ——— 04 · Caisse ——— */

const CONTAINER_LABELS = { cup: 'Tasse', bottle: 'Bouteille', glass: 'Verre', ignore: 'Pas une boisson' };
const TIME_ZONE = Intl.DateTimeFormat().resolvedOptions().timeZone || 'UTC';
const dayFormat = new Intl.DateTimeFormat('fr-FR', { weekday: 'short', day: 'numeric', month: 'short' });
const moneyFormat = new Intl.NumberFormat('fr-FR', { minimumFractionDigits: 2, maximumFractionDigits: 2 });
const RECEIPT_ICON = '<path d="M5 21V4.5l2 1.3 2-1.3 2 1.3 2-1.3 2 1.3 2-1.3 2 1.3V21l-2-1.3-2 1.3-2-1.3-2 1.3-2-1.3-2 1.3-2-1.3z"/><path d="M8.5 9.5h7M8.5 13h7M8.5 16.5h4"/>';
const GENERIC_ICONS = {
  webhook: '<path d="M10 13a5 5 0 0 0 7.5.5l3-3a5 5 0 0 0-7-7l-1.7 1.7"/><path d="M14 11a5 5 0 0 0-7.5-.5l-3 3a5 5 0 0 0 7 7l1.7-1.7"/>',
  csv: '<path d="M14 3H7a2 2 0 0 0-2 2v14a2 2 0 0 0 2 2h10a2 2 0 0 0 2-2V8z"/><path d="M14 3v5h5M9 13h6M9 17h6"/>',
};

function staticIcon(markup) {
  // Only ever called with the constant markup above — never with server data.
  const svg = document.createElementNS('http://www.w3.org/2000/svg', 'svg');
  svg.setAttribute('viewBox', '0 0 24 24');
  svg.innerHTML = markup;
  return svg;
}

function hueOf(text) {
  let hash = 0;
  for (const char of text) hash = (hash * 31 + char.charCodeAt(0)) % 360;
  return hash;
}

function monogram(provider) {
  if (provider.kind === 'webhook' || provider.kind === 'csv') {
    return el('span', { className: 'monogram is-generic' }, staticIcon(GENERIC_ICONS[provider.kind]));
  }
  const text = (provider.name.replace(/[^A-Za-z0-9]/g, '').slice(0, 2) || '?').toUpperCase();
  return el('span', { className: 'monogram', text, vars: { '--h': String(hueOf(provider.id)) } });
}

function money(value) {
  return value === null || value === undefined ? '—' : moneyFormat.format(value);
}

function ago(ts) {
  if (!ts) return 'jamais';
  const seconds = Math.max(0, Date.now() / 1000 - ts);
  if (seconds < 60) return 'à l’instant';
  if (seconds < 3600) return `il y a ${Math.floor(seconds / 60)} min`;
  if (seconds < 86400) return `il y a ${Math.floor(seconds / 3600)} h`;
  return `le ${dayFormat.format(new Date(ts * 1000))}`;
}

function plural(count, singular, pluralForm = `${singular}s`) {
  return `${number.format(count)} ${count > 1 ? pluralForm : singular}`;
}

function animatedFill(widths, key, ratio, color) {
  const fill = el('div', { className: 'class-fill', vars: { '--c': color } });
  fill.style.width = `${(widths.get(key) ?? 0) * 100}%`;
  widths.set(key, ratio);
  requestAnimationFrame(() => requestAnimationFrame(() => (fill.style.width = `${ratio * 100}%`)));
  return fill;
}

const pos = {
  period: 'today',
  timer: null,
  providers: [],
  example: null,
  widths: new Map(),
  lastRecon: null,

  init() {
    for (const button of document.querySelectorAll('#pos-period button')) {
      button.addEventListener('click', () => {
        this.period = button.dataset.period;
        for (const other of document.querySelectorAll('#pos-period button')) other.setAttribute('aria-pressed', String(other === button));
        this.refresh();
      });
    }
    $('#pos-window').addEventListener('change', () => this.refresh());
    $('#pos-connect-open').addEventListener('click', () => connect.open());
  },

  query(extra = {}) {
    return new URLSearchParams({ period: this.period, tz: TIME_ZONE, ...extra }).toString();
  },

  async refresh() {
    clearTimeout(this.timer);
    if (currentRoute !== 'pos') return;
    try {
      const [links, summary, recon, mapping] = await Promise.all([
        api('/api/pos/connections'),
        api(`/api/pos/summary?${this.query()}`),
        api(`/api/pos/reconciliation?${this.query({ window: $('#pos-window').value })}`),
        api('/api/pos/mapping'),
      ]);
      if (currentRoute !== 'pos') return;
      this.renderLinks(links.connections);
      this.renderSummary(summary);
      this.renderRecon(recon);
      this.renderMapping(mapping);
    } catch (error) {
      if (error instanceof AuthRequired) return;
      setStatus('bad', error.message || 'Serveur injoignable');
    }
    this.timer = setTimeout(() => this.refresh(), 20000);
  },

  renderLinks(connections) {
    const host = $('#pos-links');
    if (!connections.length) {
      const button = el('button', { className: 'btn btn-primary btn-compact', text: 'Connecter une caisse', attrs: { type: 'button' } });
      button.addEventListener('click', () => connect.open());
      host.replaceChildren(el('li', { className: 'link-empty' }, [
        staticIcon(RECEIPT_ICON),
        el('p', {}, [el('b', { text: 'Aucune caisse connectée' }), 'Reliez votre caisse pour suivre vos ventes et les comparer aux boissons vues par la caméra.']),
        button,
      ]));
      $('#pos-links-note').textContent = '';
      return;
    }
    $('#pos-links-note').textContent = `${plural(connections.length, 'liaison')} · fuseau ${TIME_ZONE}`;
    host.replaceChildren(...connections.map((c) => this.linkCard(c)));
  },

  linkCard(connection) {
    const provider = this.providers.find((p) => p.id === connection.provider)
      ?? { id: connection.provider, name: connection.provider, kind: connection.provider };
    const pulls = provider.kind === 'api';
    const state = connection.last_status;
    const stateText = state === 'ok' ? 'Active' : state === 'error' ? 'En erreur' : pulls ? 'Synchronisation…' : 'En attente de ventes';
    const actions = [];
    if (pulls) {
      const sync = el('button', { className: 'btn btn-ghost btn-small', text: 'Synchroniser', attrs: { type: 'button' } });
      sync.addEventListener('click', async () => {
        sync.disabled = true;
        sync.textContent = 'Synchronisation…';
        try {
          await api(`/api/pos/connections/${encodeURIComponent(connection.id)}/sync`, { method: 'POST' });
        } catch {
          // The error is stored on the connection and shown on the card.
        }
        this.refresh();
      });
      actions.push(sync);
    }
    if (provider.kind === 'csv') {
      const again = el('button', { className: 'btn btn-ghost btn-small', text: 'Importer un fichier', attrs: { type: 'button' } });
      again.addEventListener('click', () => connect.open(provider, connection.id));
      actions.push(again);
    }
    const remove = el('button', { className: 'btn btn-ghost btn-small', text: 'Déconnecter', attrs: { type: 'button' } });
    remove.addEventListener('click', async () => {
      const question = `Déconnecter « ${connection.label} » ?\n\nSa clé et ses ventes seront effacées de CaféVision. Rien n’est modifié dans la caisse.`;
      if (!confirm(question)) return;
      await apiDelete(`/api/pos/connections/${encodeURIComponent(connection.id)}`).catch(() => {});
      this.refresh();
    });
    actions.push(remove);
    const subtitle = [provider.name !== connection.label ? provider.name : '', connection.account].filter(Boolean).join(' · ');
    return el('li', { className: 'link-card', attrs: { 'data-state': state } }, [
      monogram(provider),
      el('span', { className: 'link-title' }, [el('b', { text: connection.label }), el('small', { text: subtitle || provider.name })]),
      el('span', { className: 'link-meta' }, [
        el('span', { className: 'state', text: `● ${stateText}` }),
        el('span', { text: `${plural(connection.sales_lines, 'ligne')} de vente` }),
        el('span', { text: connection.last_sync ? `màj ${ago(connection.last_sync)}` : 'aucune vente reçue' }),
        connection.key_hint ? el('span', { text: connection.key_hint }) : null,
      ]),
      connection.last_error ? el('p', { className: 'link-error', text: connection.last_error }) : null,
      el('span', { className: 'link-actions' }, actions),
    ]);
  },

  renderSummary(summary) {
    const t = summary.totals;
    const currency = summary.currency ?? '';
    $('#pos-kpi-revenue').textContent = t.tickets ? money(t.revenue) : '—';
    $('#pos-kpi-currency').textContent = t.tickets ? currency : '';
    $('#pos-kpi-revenue-sub').textContent = t.refunded_lines
      ? `remboursements déduits (${plural(t.refunded_lines, 'ligne')})`
      : 'ventes encaissées';
    $('#pos-kpi-tickets').textContent = compact(t.tickets);
    $('#pos-kpi-tickets-sub').textContent = t.cancelled_lines
      ? `${plural(t.cancelled_lines, 'ligne annulée', 'lignes annulées')} exclue${t.cancelled_lines > 1 ? 's' : ''}`
      : 'ventes distinctes';
    $('#pos-kpi-basket').textContent = t.average_ticket === null ? '—' : money(t.average_ticket);
    $('#pos-kpi-basket-unit').textContent = t.average_ticket === null ? '' : currency;
    this.renderTickets(summary.recent_tickets, currency);
    this.renderTop(summary.top_products);
  },

  renderTickets(tickets, currency) {
    const host = $('#pos-tickets');
    if (!tickets.length) {
      host.replaceChildren(el('li', {}, el('p', { className: 'empty', text: 'Aucun ticket sur la période.' })));
      return;
    }
    host.replaceChildren(...tickets.map((ticket) => {
      const items = ticket.items.map((i) => `${number.format(i.quantity)} × ${i.product}`).join(', ');
      const status = ticket.status === 'refunded' ? ' · remboursé' : ticket.status === 'cancelled' ? ' · annulé' : ticket.status === 'open' ? ' · ouvert' : '';
      return el('li', { className: 'feed-item' }, [
        el('span', { className: 'feed-time', text: shortTime.format(new Date(ticket.ts * 1000)) }),
        el('span', { className: 'ticket-items', attrs: { title: items } }, [items, el('small', { text: `#${ticket.ticket} · ${ticket.source}${status}` })]),
        el('span', { className: `ticket-total${ticket.status === 'paid' || ticket.status === 'open' ? '' : ' refunded'}`, text: `${money(ticket.total)} ${currency}`.trim() }),
      ]);
    }));
  },

  renderTop(products) {
    const host = $('#pos-top');
    if (!products.length) {
      host.replaceChildren(el('p', { className: 'empty-line', text: 'Les meilleures ventes apparaîtront ici.' }));
      return;
    }
    const max = Math.max(...products.map((p) => p.quantity), 1);
    host.replaceChildren(...products.map((p) => {
      const color = p.container && CLASSES[p.container] ? CLASSES[p.container].color : 'var(--c-other)';
      const row = el('div', { className: 'class-row' }, [
        el('span', { className: 'class-name', text: p.product, attrs: { title: p.product } }),
        el('div', { className: 'class-track' }, animatedFill(this.widths, `top:${p.product_key}`, p.quantity / max, color)),
        el('span', { className: 'class-value', text: number.format(p.quantity) }),
      ]);
      row.addEventListener('pointermove', (event) => showTooltip(event, p.product, [
        `${number.format(p.quantity)} vendu${p.quantity > 1 ? 's' : ''}`,
        p.container ? `Servi dans : ${CONTAINER_LABELS[p.container]}` : 'Contenant à préciser',
      ]));
      row.addEventListener('pointerleave', hideTooltip);
      return row;
    }));
  },

  renderRecon(recon) {
    this.lastRecon = recon;
    const t = recon.totals;
    $('#pos-kpi-drinks').textContent = compact(t.sold_units);
    $('#pos-kpi-drinks-sub').textContent = t.unmapped_units ? `+ ${plural(t.unmapped_units, 'unité')} à classer` : 'tasses · bouteilles · verres';
    const rate = t.seen ? t.matched / t.seen : null;
    $('#recon-rate').textContent = rate === null ? '—' : percent(rate);
    $('#recon-gauge-fill').style.strokeDashoffset = String(314.16 * (1 - (rate ?? 0)));
    $('#recon-matched').textContent = number.format(t.matched);
    $('#recon-unsold').textContent = number.format(t.seen_without_sale);
    $('#recon-unseen').textContent = number.format(t.sales_without_seen);
    $('#recon-outside').textContent = number.format(t.sales_outside_camera);
    $('#recon-warning').textContent = t.seen || t.sold_units_covered
      ? recon.warning
      : 'Le rapprochement démarre dès que des ventes arrivent pendant que le live tracking filme le comptoir. Les ventes faites caméra éteinte sont comptées à part.';

    const max = Math.max(...recon.by_container.flatMap((c) => [c.sold_covered, c.seen]), 1);
    $('#recon-containers').replaceChildren(...recon.by_container.map((c) => {
      const row = el('div', { className: 'class-row' }, [
        el('span', { className: 'class-name' }, [swatch(c.container), classInfo(c.container).label]),
        el('div', { className: 'recon-pair' }, [
          el('div', { className: 'class-track' }, animatedFill(this.widths, `rs:${c.container}`, c.sold_covered / max, 'var(--s-sold)')),
          el('div', { className: 'class-track' }, animatedFill(this.widths, `rv:${c.container}`, c.seen / max, 'var(--s-seen)')),
        ]),
        el('span', { className: 'class-value', text: `${c.sold_covered} / ${c.seen}` }),
      ]);
      row.addEventListener('pointermove', (event) => showTooltip(event, classInfo(c.container).label, [
        `${plural(c.sold_covered, 'vendue')} caméra active (${number.format(c.sold)} au total)`,
        `${plural(c.seen, 'vue')} par la caméra`,
        `${plural(c.matched, 'rapprochée')}`,
      ]));
      row.addEventListener('pointerleave', hideTooltip);
      return row;
    }));

    $('#recon-review-box').hidden = !recon.review.length;
    $('#recon-review').replaceChildren(...recon.review.slice().reverse().map((r) => el('li', {}, [
      el('time', { text: shortTime.format(new Date(r.ts * 1000)) }),
      el('span', { className: 'chip' }, [swatch(r.container), classInfo(r.container).label]),
      el('span', { text: r.comment }),
    ])));
    this.renderChart(recon);
  },

  renderChart(recon) {
    const host = $('#pos-chart');
    const data = recon.timeline;
    const width = Math.max(host.clientWidth, 280);
    const height = host.clientHeight || 230;
    const pad = { top: 10, right: 6, bottom: 34, left: 32 };
    const plotW = width - pad.left - pad.right;
    const plotH = height - pad.top - pad.bottom;
    const niceMax = niceCeil(Math.max(...data.flatMap((d) => [d.sold, d.seen]), 0) || 4);
    const slot = plotW / data.length;
    const barW = Math.max(2, Math.min(14, (slot - 6) / 2));
    const bucketMinutes = recon.bucket_s / 60;
    const daily = recon.bucket_s >= 86400;
    const ns = 'http://www.w3.org/2000/svg';
    const svg = document.createElementNS(ns, 'svg');
    svg.setAttribute('viewBox', `0 0 ${width} ${height}`);
    const make = (tag, attrs) => {
      const node = document.createElementNS(ns, tag);
      for (const [name, value] of Object.entries(attrs)) node.setAttribute(name, value);
      return node;
    };
    for (const tick of [0, niceMax / 2, niceMax]) {
      const y = pad.top + plotH - (tick / niceMax) * plotH;
      svg.append(make('line', { class: 'gridline', x1: pad.left, x2: width - pad.right, y1: y, y2: y }));
      const label = make('text', { class: 'axis-label', x: pad.left - 8, y: y + 3.5, 'text-anchor': 'end' });
      label.textContent = number.format(tick);
      svg.append(label);
    }
    const bar = (x, value, cls) => {
      if (!value) return null;
      const h = Math.max(2, (value / niceMax) * plotH);
      const y = pad.top + plotH - h;
      const r = Math.min(4, barW / 2, h);
      return make('path', { class: `bar ${cls}`, d: `M${x},${y + h}V${y + r}Q${x},${y} ${x + r},${y}H${x + barW - r}Q${x + barW},${y} ${x + barW},${y + r}V${y + h}Z` });
    };
    const groups = data.map((d, i) => {
      const group = make('g', { class: 'group' });
      const center = pad.left + i * slot + slot / 2;
      // 2 px surface gap between the paired bars.
      for (const node of [bar(center - barW - 1, d.sold, 'sold'), bar(center + 1, d.seen, 'seen')]) if (node) group.append(node);
      const coverage = Math.min(1, d.camera_minutes / bucketMinutes);
      if (coverage > 0) {
        group.append(make('rect', {
          class: coverage >= 0.5 ? 'coverage full' : 'coverage',
          x: pad.left + i * slot + 1, y: pad.top + plotH + 4, width: Math.max(1, slot - 2), height: 4, rx: 2,
        }));
      }
      svg.append(group);
      return group;
    });
    const labelEvery = Math.ceil(data.length / Math.max(2, Math.floor(plotW / 56)));
    data.forEach((d, i) => {
      if (i % labelEvery) return;
      const label = make('text', { class: 'axis-label', x: pad.left + (i + 0.5) * slot, y: height - 6, 'text-anchor': 'middle' });
      const date = new Date(d.ts * 1000);
      label.textContent = daily ? dayFormat.format(date) : `${String(date.getHours()).padStart(2, '0')} h`;
      svg.append(label);
    });
    data.forEach((d, i) => {
      const hit = make('rect', { class: 'hit', x: pad.left + i * slot, y: pad.top, width: slot, height: plotH + 10 });
      const date = new Date(d.ts * 1000);
      const title = daily ? dayFormat.format(date) : `${shortTime.format(date)} – ${shortTime.format(new Date((d.ts + recon.bucket_s) * 1000))}`;
      hit.addEventListener('pointermove', (event) => {
        groups.forEach((g, j) => g.classList.toggle('dim', j !== i));
        showTooltip(event, title, [
          plural(d.sold, 'boisson vendue', 'boissons vendues'),
          plural(d.seen, 'passage filmé', 'passages filmés'),
          d.camera_minutes ? `Caméra active ${number.format(d.camera_minutes)} min` : 'Caméra éteinte',
        ]);
      });
      hit.addEventListener('pointerleave', () => {
        groups.forEach((g) => g.classList.remove('dim'));
        hideTooltip();
      });
      svg.append(hit);
    });
    host.replaceChildren(svg);

    const body = $('#pos-chart-table tbody');
    const rows = data.filter((d) => d.sold || d.seen || d.camera_minutes);
    body.replaceChildren(...rows.map((d) => {
      const date = new Date(d.ts * 1000);
      return el('tr', {}, [
        el('td', { text: daily ? dayFormat.format(date) : shortTime.format(date) }),
        el('td', { text: number.format(d.sold) }),
        el('td', { text: number.format(d.seen) }),
        el('td', { text: number.format(d.camera_minutes) }),
      ]);
    }));
    if (!rows.length) body.append(el('tr', {}, el('td', { text: 'Aucune donnée sur la période.', attrs: { colspan: '4' } })));
  },

  renderMapping(mapping) {
    const body = $('#pos-mapping tbody');
    const unmapped = mapping.products.filter((p) => !p.container).length;
    $('#mapping-note').textContent = mapping.products.length
      ? `${plural(mapping.products.length, 'produit')}${unmapped ? ` · ${unmapped} à classer` : ''}`
      : '';
    if (document.activeElement?.closest?.('#pos-mapping')) return; // Never rebuild under the user's cursor.
    if (!mapping.products.length) {
      body.replaceChildren(el('tr', {}, el('td', { text: 'Les produits vendus apparaîtront ici dès les premières ventes.', attrs: { colspan: '3' } })));
      return;
    }
    body.replaceChildren(...mapping.products.map((p) => {
      const select = el('select', { className: 'select', attrs: { 'aria-label': `Contenant pour ${p.product}` } }, [
        el('option', { text: '— À classer —', attrs: { value: '' } }),
        ...mapping.containers.map((c) => el('option', { text: CONTAINER_LABELS[c], attrs: { value: c } })),
      ]);
      select.value = p.container ?? '';
      select.addEventListener('change', async () => {
        try {
          await api('/api/pos/mapping', {
            method: 'PUT',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ product_key: p.product_key, container: select.value || null }),
          });
        } catch {
          // Refresh below restores the server value.
        }
        select.blur();
        this.refresh();
      });
      const tag = p.source === 'auto' ? el('span', { className: 'source-tag auto', text: 'auto' }) : null;
      return el('tr', { className: p.container ? '' : 'is-unmapped' }, [
        el('td', {}, [p.product, tag]),
        el('td', { text: number.format(p.quantity) }),
        el('td', {}, select),
      ]);
    }));
  },
};

async function apiDelete(path) {
  const headers = new Headers();
  if (accessKey()) headers.set('Authorization', `Bearer ${accessKey()}`);
  const response = await fetch(path, { method: 'DELETE', headers });
  if (response.status === 401) openGate('Clé refusée ou expirée.');
}

/* Connect dialog */

const connect = {
  root: $('#connect'),
  csvConnection: null,

  init() {
    $('#connect-close').addEventListener('click', () => this.close());
    $('#connect-back').addEventListener('click', () => this.showPicker());
    this.root.addEventListener('click', (event) => {
      if (event.target === this.root) this.close();
    });
    document.addEventListener('keydown', (event) => {
      if (event.key === 'Escape' && !this.root.hidden) this.close();
    });
    $('#connect-search').addEventListener('input', () => this.renderGrid());
  },

  async loadProviders() {
    if (pos.providers.length) return;
    const data = await api('/api/pos/providers');
    pos.providers = data.providers;
    pos.example = data.webhook_example;
  },

  async open(provider = null, csvConnection = null) {
    try {
      await this.loadProviders();
    } catch {
      return;
    }
    this.root.hidden = false;
    this.csvConnection = csvConnection;
    if (provider) this.showForm(provider);
    else this.showPicker();
  },

  close() {
    this.root.hidden = true;
    $('#connect-form').replaceChildren(); // Drop any typed key from the DOM.
    pos.refresh();
  },

  showPicker() {
    this.csvConnection = null;
    $('#connect-step-pick').hidden = false;
    $('#connect-step-form').hidden = true;
    $('#connect-form').replaceChildren();
    $('#connect-search').value = '';
    this.renderGrid();
    setTimeout(() => $('#connect-search').focus(), 50);
  },

  renderGrid() {
    const term = $('#connect-search').value.trim().toLowerCase();
    const list = pos.providers.filter((p) => !term || p.kind !== 'api' || p.name.toLowerCase().includes(term));
    $('#provider-grid').replaceChildren(...list.map((p) => {
      const caption = p.kind === 'api' ? 'Clé API' : p.kind === 'webhook' ? 'Universel · URL' : 'Universel · fichier';
      const tile = el('button', { className: 'provider-tile', attrs: { type: 'button' } }, [
        monogram(p),
        el('span', {}, [el('b', { text: p.name }), el('small', { text: caption })]),
      ]);
      tile.addEventListener('click', () => this.showForm(p));
      return el('li', {}, tile);
    }));
  },

  showForm(provider) {
    $('#connect-step-pick').hidden = true;
    $('#connect-step-form').hidden = false;
    const mark = monogram(provider);
    mark.id = 'connect-monogram';
    $('#connect-monogram').replaceWith(mark);
    $('#connect-name').textContent = provider.name;
    $('#connect-kind').textContent = provider.kind === 'api' ? 'Connexion par clé API' : provider.kind === 'webhook' ? 'Réception en direct' : 'Import de fichier';
    const help = $('#connect-help');
    help.replaceChildren(el('b', { text: provider.kind === 'api' ? 'Où trouver la clé ? ' : 'Comment ça marche ? ' }), provider.key_help);
    if (provider.docs_url) {
      help.append(' ', el('a', { text: 'Documentation officielle ↗', attrs: { href: provider.docs_url, target: '_blank', rel: 'noopener noreferrer' } }));
    }
    $('#connect-result').hidden = true;
    this.error('');
    if (provider.kind === 'api') this.apiForm(provider);
    else if (provider.kind === 'webhook') this.webhookForm();
    else this.csvForm();
  },

  error(message) {
    $('#connect-error').textContent = message;
    $('#connect-error').hidden = !message;
  },

  field(label, input, hint = '') {
    return el('label', { className: 'field' }, [el('span', { className: 'micro', text: label }), input, hint ? el('small', { text: hint }) : null]);
  },

  labelInput(placeholder) {
    return el('input', { className: 'input', attrs: { type: 'text', maxlength: '80', placeholder, name: 'label' } });
  },

  submitButton(text) {
    return el('button', { className: 'btn btn-primary', text, attrs: { type: 'submit' } });
  },

  apiForm(provider) {
    const form = $('#connect-form');
    const inputs = provider.fields.map((f) => ({
      f,
      input: el('input', {
        className: `input${f.secret ? ' input-secret' : ''}`,
        attrs: {
          type: f.secret ? 'password' : 'text', name: f.key, placeholder: f.placeholder || '',
          autocomplete: f.secret ? 'new-password' : 'off', spellcheck: 'false', ...(f.required ? { required: '' } : {}),
        },
      }),
    }));
    const label = this.labelInput(`${provider.name} — comptoir`);
    const submit = this.submitButton('Tester et connecter');
    form.replaceChildren(
      ...inputs.map(({ f, input }) => this.field(f.required ? f.label : `${f.label} (facultatif)`, input, f.help)),
      this.field('Nom affiché (facultatif)', label),
      submit,
    );
    form.onsubmit = async (event) => {
      event.preventDefault();
      this.error('');
      submit.disabled = true;
      submit.textContent = 'Vérification de la clé…';
      try {
        const credentials = Object.fromEntries(inputs.map(({ f, input }) => [f.key, input.value.trim()]));
        const { connection } = await api('/api/pos/connections', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ provider: provider.id, label: label.value.trim(), credentials }),
        });
        form.replaceChildren();
        this.success(
          `Connectée à ${connection.account || provider.name}`,
          'Les ventes des 7 derniers jours sont en cours d’import. Ensuite, la synchronisation se fait automatiquement.',
        );
      } catch (error) {
        if (!(error instanceof AuthRequired)) this.error(error.message);
        submit.disabled = false;
        submit.textContent = 'Tester et connecter';
      }
    };
    setTimeout(() => inputs[0]?.input.focus(), 50);
  },

  webhookForm() {
    const form = $('#connect-form');
    const label = this.labelInput('Caisse du comptoir');
    const submit = this.submitButton('Créer l’adresse de réception');
    form.replaceChildren(this.field('Nom affiché (facultatif)', label), submit);
    form.onsubmit = async (event) => {
      event.preventDefault();
      submit.disabled = true;
      try {
        const { path } = await api('/api/pos/webhooks', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ label: label.value.trim() }),
        });
        const url = `${location.origin}${path}`;
        form.replaceChildren();
        const input = el('input', { className: 'input', attrs: { type: 'text', readonly: '', value: url, 'aria-label': 'Adresse de réception' } });
        const copy = el('button', { className: 'btn btn-ghost btn-small', text: 'Copier', attrs: { type: 'button' } });
        copy.addEventListener('click', async () => {
          input.select();
          try {
            await navigator.clipboard.writeText(url);
            copy.textContent = 'Copiée ✓';
          } catch {
            copy.textContent = 'Ctrl+C';
          }
        });
        this.success(
          'Adresse de réception créée',
          'Configurez votre caisse, ou Zapier / Make, pour envoyer chaque vente en POST JSON à cette adresse. Elle contient un secret : notez-la, elle ne sera plus affichée.',
          [
            el('div', { className: 'copy-row' }, [input, copy]),
            el('p', { className: 'micro', text: 'Format attendu — un ticket, une liste, ou {"tickets": [...]}' }),
            el('pre', { className: 'code', text: JSON.stringify(pos.example, null, 2) }),
          ],
        );
      } catch (error) {
        if (!(error instanceof AuthRequired)) this.error(error.message);
        submit.disabled = false;
      }
    };
  },

  csvForm() {
    const form = $('#connect-form');
    const input = el('input', { attrs: { type: 'file', accept: '.csv,text/csv,.txt', hidden: '' } });
    const name = el('span', { text: 'Aucun fichier choisi' });
    const drop = el('div', { className: 'file-drop', attrs: { role: 'button', tabindex: '0' } }, [
      el('b', { text: 'Déposez l’export CSV de votre caisse' }),
      el('span', { text: 'ou cliquez pour parcourir · 5 Mo max · colonnes reconnues automatiquement' }),
      name,
    ]);
    const label = this.labelInput('Export caisse');
    const submit = this.submitButton('Importer les ventes');
    submit.disabled = true;
    let file = null;
    const choose = (chosen) => {
      file = chosen;
      name.textContent = chosen ? `${chosen.name} · ${Math.max(1, Math.round(chosen.size / 1024))} Ko` : 'Aucun fichier choisi';
      submit.disabled = !chosen;
    };
    drop.addEventListener('click', () => input.click());
    drop.addEventListener('keydown', (event) => {
      if (event.key === 'Enter' || event.key === ' ') {
        event.preventDefault();
        input.click();
      }
    });
    drop.addEventListener('dragover', (event) => {
      event.preventDefault();
      drop.classList.add('is-over');
    });
    drop.addEventListener('dragleave', () => drop.classList.remove('is-over'));
    drop.addEventListener('drop', (event) => {
      event.preventDefault();
      drop.classList.remove('is-over');
      choose(event.dataTransfer.files[0] ?? null);
    });
    input.addEventListener('change', () => choose(input.files[0] ?? null));
    const parts = [drop, input];
    if (!this.csvConnection) parts.push(this.field('Nom affiché (facultatif)', label));
    parts.push(el('p', { className: 'connect-foot', text: `Heures lues dans votre fuseau : ${TIME_ZONE}. Réimporter le même fichier ne crée pas de doublons.` }), submit);
    form.replaceChildren(...parts);
    form.onsubmit = async (event) => {
      event.preventDefault();
      if (!file) return;
      this.error('');
      submit.disabled = true;
      submit.textContent = 'Import en cours…';
      try {
        const body = new FormData();
        body.append('file', file, file.name);
        body.append('tz', TIME_ZONE);
        body.append('label', label.value.trim());
        if (this.csvConnection) body.append('connection_id', this.csvConnection);
        const report = await api('/api/pos/import', { method: 'POST', body });
        form.replaceChildren();
        const roles = { datetime: 'date', time: 'heure', ticket: 'ticket', product: 'produit', quantity: 'quantité', unit_price: 'prix', total: 'total', status: 'statut', currency: 'devise' };
        const columns = Object.entries(report.columns).map(([role, header]) => `${roles[role] ?? role} ← « ${header} »`).join('  ·  ');
        this.success(
          plural(report.imported, 'ligne importée', 'lignes importées'),
          report.skipped ? `${plural(report.skipped, 'ligne ignorée', 'lignes ignorées')}. ${report.errors.join(' ')}` : 'Toutes les lignes ont été lues.',
          [el('p', { className: 'micro', text: 'Colonnes reconnues' }), el('p', { text: columns })],
        );
      } catch (error) {
        if (!(error instanceof AuthRequired)) this.error(error.message);
        submit.disabled = false;
        submit.textContent = 'Importer les ventes';
      }
    };
  },

  success(title, text, extra = []) {
    const done = el('button', { className: 'btn btn-primary', text: 'Terminer', attrs: { type: 'button' } });
    done.addEventListener('click', () => this.close());
    $('#connect-result').replaceChildren(el('h3', { text: `✓ ${title}` }), el('p', { text }), ...extra, done);
    $('#connect-result').hidden = false;
  },
};

/* ——— Boot ——— */

photo.init();
live.init();
pos.init();
connect.init();
route();
refreshHealth().then(refreshView);
