/**
 * Dedicated Net Reorg PLV modal: Step 5 Pre_Trigger / Full, raw / despiked.
 * Keep this module separate from the waveform modal in net_reorg_explorer.js.
 */

const Plotly = window.Plotly;

/** @type {{
 *   patientId: string,
 *   clips: Array<{filename: string, timestamp?: string}>,
 *   index: number,
 *   onClipChange?: (index: number) => void,
 *   onClose?: (index: number) => void
 * } | null} */
let session = null;

/** @type {any} */
let loadedData = null;
let loadToken = 0;

const BANDS = [
  { id: 'theta', label: 'Theta (4-8Hz)', lo: 4, hi: 8 },
  { id: 'alpha', label: 'Alpha (8-15Hz)', lo: 8, hi: 15 },
  { id: 'beta', label: 'Beta (15-30Hz)', lo: 15, hi: 30 },
  { id: 'gamma', label: 'Gamma (30-100Hz)', lo: 30, hi: 100 },
  { id: 'lowg', label: 'LowG (30-70Hz)', lo: 30, hi: 70 },
  { id: 'highg', label: 'HighG (70-100Hz)', lo: 70, hi: 100 },
  { id: 'broadband', label: 'Broadband (4-100Hz)', lo: 4, hi: 100 },
];

const modal = document.getElementById('plv-modal');
const plotContainer = document.getElementById('plv-plotly-container');
const epochSelect = /** @type {HTMLSelectElement|null} */ (document.getElementById('plv-epoch'));
const despikedCheck = /** @type {HTMLInputElement|null} */ (document.getElementById('plv-despiked'));
const viewSelect = /** @type {HTMLSelectElement|null} */ (document.getElementById('plv-view'));
const bandWrap = document.getElementById('plv-band-wrap');
const bandSelect = /** @type {HTMLSelectElement|null} */ (document.getElementById('plv-band'));
const diagnosticsEl = document.getElementById('plv-diagnostics');
const timestampEl = document.getElementById('plv-timestamp');
const btnClose = document.getElementById('plv-close');
const btnPrev = /** @type {HTMLButtonElement|null} */ (document.getElementById('plv-prev'));
const btnNext = /** @type {HTMLButtonElement|null} */ (document.getElementById('plv-next'));

function currentClip() {
  if (!session || !session.clips || session.index < 0) return null;
  return session.clips[session.index] || null;
}

function updateNavButtons() {
  if (!session) {
    if (btnPrev) btnPrev.disabled = true;
    if (btnNext) btnNext.disabled = true;
    return;
  }
  if (btnPrev) btnPrev.disabled = session.index <= 0;
  if (btnNext) {
    btnNext.disabled =
      session.index < 0 || session.index >= session.clips.length - 1;
  }
}

function updateBandControlVisibility() {
  const isMatrix = viewSelect && viewSelect.value === 'matrix';
  if (bandWrap) {
    /** @type {HTMLElement} */ (bandWrap).style.display = isMatrix
      ? 'inline-flex'
      : 'none';
  }
}

function renderUnavailable(message) {
  if (!plotContainer) return;
  plotContainer.innerHTML = `<p style="padding: 2rem; text-align: center; color: var(--text-secondary);">${message}</p>`;
}

function formatPct(value) {
  if (value == null || !Number.isFinite(Number(value))) return '—';
  return `${(Number(value) * 100).toFixed(1)}%`;
}

/** Compact pair labels for axis ticks; full names stay in hover. */
function compactPairLabel(label) {
  const text = String(label || '');
  const parts = text.split('.');
  if (parts.length !== 2) {
    return text.replace(/\s*-\s*/g, '-');
  }
  return parts.map((part) => part.replace(/\s*-\s*/g, '-')).join(' / ');
}

function updateDiagnostics() {
  if (!diagnosticsEl) return;
  if (!loadedData || !loadedData.has_plv) {
    diagnosticsEl.textContent = '';
    diagnosticsEl.title = '';
    return;
  }
  const channels = loadedData.channel_labels || [];
  const masked = loadedData.masked_fraction_channel || [];
  const channelText = channels
    .map((name, idx) => `${name}:${formatPct(masked[idx])}`)
    .join('  ');
  const epochSec =
    loadedData.epoch_sec == null || !Number.isFinite(Number(loadedData.epoch_sec))
      ? '—'
      : `${Number(loadedData.epoch_sec).toFixed(1)} s`;
  const text =
    `Epoch ${epochSec} | n=${loadedData.n_samples ?? '—'} | ` +
    `fs=${loadedData.fs_output != null ? Number(loadedData.fs_output).toFixed(1) : '—'} Hz | ` +
    `masked ${channelText}`;
  diagnosticsEl.textContent = text;
  diagnosticsEl.title = text;
}

function populateBandOptions() {
  if (!bandSelect || !loadedData || !loadedData.has_plv) return;
  const previous = bandSelect.value;
  const freqs = loadedData.freqs || [];
  const options = [];

  BANDS.forEach((band) => {
    options.push(`<option value="band:${band.id}">${band.label}</option>`);
  });
  freqs.forEach((freq, idx) => {
    const label = `${Number(freq).toFixed(2)} Hz`;
    options.push(`<option value="freq:${idx}">${label}</option>`);
  });
  bandSelect.innerHTML = options.join('');

  const hasPrevious = Array.from(bandSelect.options).some(
    (opt) => opt.value === previous
  );
  bandSelect.value = hasPrevious ? previous : 'band:alpha';
}

/**
 * Rebuild a symmetric 4x4 matrix from upper-triangle pairs.
 * Pair order matches np.triu_indices(4, k=1).
 * @param {Array<number|null>} pairValues
 * @returns {Array<Array<number|null>>}
 */
function pairsToMatrix(pairValues) {
  const matrix = [
    [1, null, null, null],
    [null, 1, null, null],
    [null, null, 1, null],
    [null, null, null, 1],
  ];
  const triu = [
    [0, 1],
    [0, 2],
    [0, 3],
    [1, 2],
    [1, 3],
    [2, 3],
  ];
  triu.forEach(([i, j], idx) => {
    const value = pairValues[idx];
    matrix[i][j] = value;
    matrix[j][i] = value;
  });
  return matrix;
}

/**
 * @param {Array<Array<number|null>>} plv
 * @param {Array<number>} freqs
 * @returns {Array<number|null>}
 */
function selectPairVector(plv, freqs) {
  const choice = bandSelect ? bandSelect.value : 'band:alpha';
  if (choice.startsWith('freq:')) {
    const idx = parseInt(choice.slice(5), 10);
    if (!Number.isFinite(idx) || idx < 0 || idx >= plv.length) {
      return [null, null, null, null, null, null];
    }
    return plv[idx];
  }

  const bandId = choice.startsWith('band:') ? choice.slice(5) : 'alpha';
  const band = BANDS.find((item) => item.id === bandId) || BANDS[1];
  const indices = [];
  freqs.forEach((freq, idx) => {
    if (freq >= band.lo && freq < band.hi) indices.push(idx);
  });
  if (!indices.length) {
    return [null, null, null, null, null, null];
  }

  const out = [];
  for (let pair = 0; pair < 6; pair += 1) {
    let maxVal = null;
    indices.forEach((freqIdx) => {
      const value = plv[freqIdx][pair];
      if (value == null || !Number.isFinite(Number(value))) return;
      const num = Number(value);
      if (maxVal == null || num > maxVal) maxVal = num;
    });
    out.push(maxVal);
  }
  return out;
}

function renderHeatmap() {
  if (!plotContainer || !loadedData || !Plotly) return;
  const freqs = loadedData.freqs || [];
  const pairs = loadedData.pair_labels || [];
  const plv = loadedData.plv || [];
  const pairMasked = loadedData.masked_fraction_pair || [];
  if (!freqs.length || !pairs.length || !plv.length) {
    renderUnavailable('No PLV data for this clip.');
    return;
  }

  // Display frequencies ascending for readability while preserving data order.
  const ascending = freqs[0] <= freqs[freqs.length - 1];
  const y = ascending ? freqs.slice() : freqs.slice().reverse();
  const z = ascending ? plv.slice() : plv.slice().reverse();
  const xTicks = pairs.map(compactPairLabel);
  const custom = y.map(() =>
    pairs.map((pair, idx) => [pair, formatPct(pairMasked[idx])])
  );

  const traces = [
    {
      type: 'heatmap',
      x: xTicks,
      y: y,
      z: z,
      customdata: custom,
      colorscale: 'Viridis',
      zmin: 0,
      zmax: 1,
      colorbar: { title: { text: 'PLV', side: 'right' }, len: 0.7, thickness: 14 },
      hovertemplate:
        'Pair: %{customdata[0]}<br>Freq: %{y:.2f} Hz<br>PLV: %{z:.3f}<br>masked: %{customdata[1]}<extra></extra>',
    },
  ];

  const layout = {
    margin: { t: 20, r: 80, b: 110, l: 70 },
    xaxis: {
      title: { text: 'Channel pair', standoff: 18 },
      type: 'category',
      tickangle: -40,
      tickfont: { size: 11 },
      automargin: true,
      linecolor: '#cbd5e1',
      gridcolor: '#f1f5f9',
    },
    yaxis: {
      title: 'Frequency (Hz)',
      type: 'linear',
      autorange: true,
      linecolor: '#cbd5e1',
      gridcolor: '#f1f5f9',
    },
    plot_bgcolor: '#ffffff',
    paper_bgcolor: 'transparent',
  };

  Plotly.newPlot(plotContainer, traces, layout, {
    responsive: true,
    scrollZoom: false,
  });
}

function renderMatrix() {
  if (!plotContainer || !loadedData || !Plotly) return;
  const freqs = loadedData.freqs || [];
  const channels = loadedData.channel_labels || [];
  const pairValues = selectPairVector(loadedData.plv || [], freqs);
  const matrix = pairsToMatrix(pairValues);
  if (channels.length !== 4) {
    renderUnavailable('PLV channel labels are unavailable for matrix view.');
    return;
  }

  const choice = bandSelect ? bandSelect.selectedOptions[0]?.textContent : '';
  const traces = [
    {
      type: 'heatmap',
      x: channels,
      y: channels,
      z: matrix,
      colorscale: 'Viridis',
      zmin: 0,
      zmax: 1,
      colorbar: { title: { text: 'PLV', side: 'right' }, len: 0.7, thickness: 14 },
      hovertemplate: '%{y} ↔ %{x}<br>PLV: %{z:.3f}<extra></extra>',
    },
  ];
  const layout = {
    margin: { t: 40, r: 80, b: 60, l: 70 },
    title: { text: choice || 'Connectivity matrix', font: { size: 13 } },
    xaxis: {
      title: 'Channel',
      type: 'category',
      side: 'bottom',
      linecolor: '#cbd5e1',
      gridcolor: '#f1f5f9',
    },
    yaxis: {
      title: 'Channel',
      type: 'category',
      autorange: 'reversed',
      linecolor: '#cbd5e1',
      gridcolor: '#f1f5f9',
    },
    plot_bgcolor: '#ffffff',
    paper_bgcolor: 'transparent',
  };
  Plotly.newPlot(plotContainer, traces, layout, {
    responsive: true,
    scrollZoom: false,
  });
}

function renderPlot() {
  if (!loadedData || !loadedData.has_plv) {
    renderUnavailable(
      (loadedData && loadedData.message) ||
        'No PLV output for this clip. Run scripts/008_extract_plv.py.'
    );
    return;
  }
  if (viewSelect && viewSelect.value === 'matrix') {
    renderMatrix();
  } else {
    renderHeatmap();
  }
}

async function loadCurrent() {
  if (!session) return;
  const clip = currentClip();
  if (!clip) return;

  const token = ++loadToken;
  if (timestampEl) {
    const label = `${clip.filename} | ${clip.timestamp || ''}`;
    timestampEl.textContent = label;
    timestampEl.title = label;
  }
  updateNavButtons();
  updateBandControlVisibility();
  if (diagnosticsEl) {
    diagnosticsEl.textContent = '';
    diagnosticsEl.title = '';
  }

  if (plotContainer) {
    plotContainer.innerHTML =
      '<p style="padding: 2rem; text-align: center; color: var(--text-secondary);">Loading PLV...</p>';
  }

  const epoch = epochSelect ? epochSelect.value : 'pre_trigger';
  const despiked = despikedCheck ? despikedCheck.checked : false;
  try {
    const response = await fetch(
      `/api/net-reorg/patient/${encodeURIComponent(session.patientId)}/clip/${encodeURIComponent(clip.filename)}/plv?epoch=${encodeURIComponent(epoch)}&despiked=${despiked ? 'true' : 'false'}&_=${Date.now()}`
    );
    if (!response.ok) throw new Error('Failed to load PLV');
    const data = await response.json();
    if (token !== loadToken) return;
    loadedData = data;
    if (data.has_plv) {
      populateBandOptions();
    }
    updateDiagnostics();
    updateBandControlVisibility();
    renderPlot();
  } catch (err) {
    if (token !== loadToken) return;
    loadedData = null;
    updateDiagnostics();
    renderUnavailable(`Error: ${err.message || err}`);
  }
}

function closePlvModal() {
  if (modal) {
    modal.classList.remove('is-open');
    modal.setAttribute('aria-hidden', 'true');
  }
  const onClose = session && session.onClose;
  const index = session ? session.index : -1;
  session = null;
  loadedData = null;
  if (typeof onClose === 'function') onClose(index);
}

/**
 * Open the PLV modal for the current filtered clip list.
 * @param {{
 *   patientId: string,
 *   clips: Array<{filename: string, timestamp?: string}>,
 *   index: number,
 *   onClipChange?: (index: number) => void,
 *   onClose?: (index: number) => void
 * }} opts
 */
export function openPlvModal(opts) {
  if (!opts || !opts.patientId || !Array.isArray(opts.clips)) return;
  session = {
    patientId: opts.patientId,
    clips: opts.clips,
    index: Math.max(0, Math.min(opts.index || 0, opts.clips.length - 1)),
    onClipChange: opts.onClipChange,
    onClose: opts.onClose,
  };

  if (epochSelect) epochSelect.value = 'pre_trigger';
  if (despikedCheck) despikedCheck.checked = false;
  if (viewSelect) viewSelect.value = 'heatmap';
  updateBandControlVisibility();

  if (modal) {
    modal.classList.add('is-open');
    modal.setAttribute('aria-hidden', 'false');
  }
  loadCurrent();
}

if (btnClose) {
  btnClose.addEventListener('click', (e) => {
    e.preventDefault();
    e.stopPropagation();
    closePlvModal();
  });
}

if (modal) {
  modal.addEventListener('click', (e) => {
    if (e.target === modal) closePlvModal();
  });
}

if (epochSelect) {
  epochSelect.addEventListener('change', () => loadCurrent());
}

if (despikedCheck) {
  despikedCheck.addEventListener('change', () => loadCurrent());
}

if (viewSelect) {
  viewSelect.addEventListener('change', () => {
    updateBandControlVisibility();
    if (loadedData) renderPlot();
  });
}

if (bandSelect) {
  bandSelect.addEventListener('change', () => {
    if (loadedData && viewSelect && viewSelect.value === 'matrix') {
      renderMatrix();
    }
  });
}

if (btnPrev) {
  btnPrev.addEventListener('click', (e) => {
    e.preventDefault();
    if (!session || session.index <= 0) return;
    session.index -= 1;
    if (typeof session.onClipChange === 'function') {
      session.onClipChange(session.index);
    }
    loadCurrent();
  });
}

if (btnNext) {
  btnNext.addEventListener('click', (e) => {
    e.preventDefault();
    if (!session || session.index >= session.clips.length - 1) return;
    session.index += 1;
    if (typeof session.onClipChange === 'function') {
      session.onClipChange(session.index);
    }
    loadCurrent();
  });
}
