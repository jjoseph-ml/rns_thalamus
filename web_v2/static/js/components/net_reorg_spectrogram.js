/**
 * Dedicated Net Reorg spectrogram modal: Step 4 Wavelet vs Raw STFT.
 * Keep this module separate from the waveform modal in net_reorg_explorer.js.
 */

const Plotly = window.Plotly;

/** @type {{
 *   patientId: string,
 *   clips: Array<{filename: string, timestamp?: string}>,
 *   index: number,
 *   hasWavelet: boolean,
 *   onClipChange?: (index: number) => void,
 *   onClose?: () => void
 * } | null} */
let session = null;

/** @type {any} */
let loadedData = null;
let viewStart = 0;
let zoomSec = 0;
let loadToken = 0;

const modal = document.getElementById('spectrogram-modal');
const plotContainer = document.getElementById('spec-plotly-container');
const modeSelect = /** @type {HTMLSelectElement|null} */ (document.getElementById('spec-mode'));
const blankWrap = document.getElementById('spec-blank-stims-wrap');
const blankStims = /** @type {HTMLInputElement|null} */ (document.getElementById('spec-blank-stims'));
const highlightStims = /** @type {HTMLInputElement|null} */ (document.getElementById('spec-highlight-stims'));
const zoomSelect = /** @type {HTMLSelectElement|null} */ (document.getElementById('spec-zoom'));
const timestampEl = document.getElementById('spec-timestamp');
const btnClose = document.getElementById('spec-close');
const btnPrev = /** @type {HTMLButtonElement|null} */ (document.getElementById('spec-prev'));
const btnNext = /** @type {HTMLButtonElement|null} */ (document.getElementById('spec-next'));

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

function updateBlankControlVisibility() {
  const isStft = modeSelect && modeSelect.value === 'stft';
  if (blankWrap) {
    /** @type {HTMLElement} */ (blankWrap).style.display = isStft
      ? 'inline-flex'
      : 'none';
  }
}

function captureViewport() {
  if (!plotContainer) return;
  const plot = /** @type {any} */ (plotContainer);
  const range =
    (plot._fullLayout && plot._fullLayout.xaxis && plot._fullLayout.xaxis.range) ||
    (plot.layout && plot.layout.xaxis && plot.layout.xaxis.range);
  if (!Array.isArray(range) || range.length < 2) return;
  const start = Number(range[0]);
  const end = Number(range[1]);
  if (!Number.isFinite(start) || !Number.isFinite(end) || end <= start) return;
  viewStart = start;
  zoomSec = end - start;
}

function handleRelayout(eventDetails) {
  let r =
    eventDetails['xaxis.range'] ||
    (eventDetails['xaxis.range[0]'] != null && [
      eventDetails['xaxis.range[0]'],
      eventDetails['xaxis.range[1]'],
    ]);
  if (!r || !Array.isArray(r) || r.length < 2) return;
  const start = Number(r[0]);
  const end = Number(r[1]);
  if (!Number.isFinite(start) || !Number.isFinite(end) || end <= start) return;
  viewStart = start;
  zoomSec = end - start;
}

function renderUnavailable(message) {
  if (!plotContainer) return;
  plotContainer.innerHTML = `<p style="padding: 2rem; text-align: center; color: var(--text-secondary);">${message}</p>`;
}

function renderHeatmaps() {
  if (!plotContainer || !loadedData || !Plotly) return;
  captureViewport();

  const times = loadedData.times || [];
  const freqs = loadedData.freqs || [];
  const channels = loadedData.channels || [];
  const n = channels.length;
  if (!n || !times.length || !freqs.length) {
    renderUnavailable('No spectrogram data for this clip.');
    return;
  }

  const durationSec = times[times.length - 1] || 0;
  const traces = [];
  const layout = {
    margin: { t: 25, r: 70, b: 35, l: 70 },
    showlegend: false,
    plot_bgcolor: '#ffffff',
    paper_bgcolor: 'transparent',
  };

  const gap = 0.04;
  const domainMin = 0.14;
  const panelHeight = (1.0 - domainMin - (n - 1) * gap) / n;
  const colorTitle = loadedData.mode === 'stft' ? '|STFT|' : '|coeff|';

  channels.forEach((ch, idx) => {
    const yaxId = 'y' + (idx === 0 ? '' : idx + 1);
    const yaxName = 'yaxis' + (idx === 0 ? '' : idx + 1);
    const domainTop = 1.0 - idx * (panelHeight + gap);
    const domainBottom = domainTop - panelHeight;

    const yAsc =
      freqs[0] <= freqs[freqs.length - 1] ? freqs : freqs.slice().reverse();
    const zMag =
      freqs[0] <= freqs[freqs.length - 1]
        ? ch.mag
        : ch.mag.slice().reverse();

    traces.push({
      type: 'heatmap',
      x: times,
      y: yAsc,
      z: zMag,
      colorscale: 'Viridis',
      colorbar:
        idx === 0
          ? { title: { text: colorTitle, side: 'right' }, len: 0.55, y: 0.72, thickness: 14 }
          : undefined,
      showscale: idx === 0,
      xaxis: 'x',
      yaxis: yaxId,
      hoverinfo: 'x+y+z',
    });

    layout[yaxName] = {
      domain: [domainBottom, domainTop],
      title: { text: `${ch.name} (Hz)` },
      type: 'linear',
      autorange: 'reversed',
      zeroline: false,
      linecolor: '#cbd5e1',
      gridcolor: '#f1f5f9',
    };
  });

  const zoomVal = zoomSelect ? zoomSelect.value : 'full';
  const isCompleteView = zoomVal === 'full';
  let rangeStart;
  let rangeEnd;
  if (isCompleteView && durationSec > 0) {
    rangeStart = 0;
    rangeEnd = durationSec;
    zoomSec = durationSec;
  } else {
    zoomSec = parseInt(zoomVal, 10) || 30;
    rangeStart = Math.max(0, Math.min(viewStart, durationSec));
    rangeEnd =
      durationSec > 0
        ? Math.min(rangeStart + zoomSec, durationSec)
        : rangeStart + zoomSec;
  }

  layout.xaxis = {
    domain: [0, 1],
    title: '',
    anchor: 'y' + (n === 1 ? '' : n),
    range: [rangeStart, rangeEnd],
    autorange: false,
    linecolor: '#cbd5e1',
    gridcolor: '#f1f5f9',
    rangeslider: {
      visible: true,
      thickness: 0.04,
      bgcolor: '#f1f5f9',
      bordercolor: '#cbd5e1',
      borderwidth: 1,
      ...(durationSec > 0 ? { range: [0, durationSec] } : {}),
    },
  };

  const showStims = highlightStims ? highlightStims.checked : true;
  const fs = loadedData.fs || 250;
  if (showStims && loadedData.segments && loadedData.segments.length) {
    layout.shapes = loadedData.segments.map((seg) => {
      const onsetTime = seg.onset_ix / fs;
      const offsetTime = seg.offset_ix / fs;
      return {
        type: 'rect',
        xref: 'x',
        yref: 'paper',
        x0: onsetTime,
        x1: offsetTime,
        y0: 0,
        y1: 1,
        fillcolor: 'rgba(239, 68, 68, 0.18)',
        line: { width: 0 },
      };
    });
  }

  Plotly.newPlot(plotContainer, traces, layout, {
    responsive: true,
    scrollZoom: false,
  }).then((plot) => {
    if (typeof plot.removeListener === 'function') {
      plot.removeListener('plotly_relayout', handleRelayout);
    }
    if (typeof plot.on === 'function') {
      plot.on('plotly_relayout', handleRelayout);
    }
  });
  viewStart = rangeStart;
}

async function loadCurrent(preserveViewport = false) {
  if (!session) return;
  const clip = currentClip();
  if (!clip) return;

  const token = ++loadToken;
  if (preserveViewport) captureViewport();
  else {
    viewStart = 0;
    zoomSec = 0;
    if (zoomSelect) zoomSelect.value = 'full';
  }

  if (timestampEl) {
    const label = `${clip.filename} | ${clip.timestamp || ''}`;
    timestampEl.textContent = label;
    timestampEl.title = label;
  }
  updateNavButtons();
  updateBlankControlVisibility();

  if (plotContainer) {
    plotContainer.innerHTML =
      '<p style="padding: 2rem; text-align: center; color: var(--text-secondary);">Loading spectrogram...</p>';
  }

  const mode = modeSelect ? modeSelect.value : 'wavelet';
  try {
    let data;
    if (mode === 'wavelet') {
      const response = await fetch(
        `/api/net-reorg/patient/${encodeURIComponent(session.patientId)}/clip/${encodeURIComponent(clip.filename)}/wavelet?_=${Date.now()}`
      );
      if (!response.ok) throw new Error('Failed to load wavelet spectrogram');
      data = await response.json();
      if (token !== loadToken) return;
      if (!data.has_wavelet) {
        loadedData = null;
        renderUnavailable(
          data.message ||
            'Wavelet output unavailable for this clip. Switch to Raw STFT or run Step 4.'
        );
        return;
      }
      data.mode = 'wavelet';
    } else {
      const blank = blankStims ? blankStims.checked : true;
      const response = await fetch(
        `/api/net-reorg/patient/${encodeURIComponent(session.patientId)}/clip/${encodeURIComponent(clip.filename)}/stft?blank_stims=${blank ? 'true' : 'false'}&_=${Date.now()}`
      );
      if (!response.ok) throw new Error('Failed to load Raw STFT');
      data = await response.json();
      if (token !== loadToken) return;
      data.mode = 'stft';
    }
    loadedData = data;
    renderHeatmaps();
  } catch (err) {
    if (token !== loadToken) return;
    loadedData = null;
    renderUnavailable(`Error: ${err.message || err}`);
  }
}

function closeSpectrogramModal() {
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
 * Open the spectrogram modal for the current filtered clip list.
 * @param {{
 *   patientId: string,
 *   clips: Array<{filename: string, timestamp?: string}>,
 *   index: number,
 *   hasWavelet?: boolean,
 *   onClipChange?: (index: number) => void,
 *   onClose?: (index: number) => void
 * }} opts
 */
export function openSpectrogramModal(opts) {
  if (!opts || !opts.patientId || !Array.isArray(opts.clips)) return;
  session = {
    patientId: opts.patientId,
    clips: opts.clips,
    index: Math.max(0, Math.min(opts.index || 0, opts.clips.length - 1)),
    hasWavelet: !!opts.hasWavelet,
    onClipChange: opts.onClipChange,
    onClose: opts.onClose,
  };

  if (modeSelect) {
    modeSelect.value = session.hasWavelet ? 'wavelet' : 'stft';
  }
  if (blankStims) blankStims.checked = true;
  updateBlankControlVisibility();

  if (modal) {
    modal.classList.add('is-open');
    modal.setAttribute('aria-hidden', 'false');
  }
  loadCurrent(false);
}

if (btnClose) {
  btnClose.addEventListener('click', (e) => {
    e.preventDefault();
    e.stopPropagation();
    closeSpectrogramModal();
  });
}

if (modal) {
  modal.addEventListener('click', (e) => {
    if (e.target === modal) closeSpectrogramModal();
  });
}

if (modeSelect) {
  modeSelect.addEventListener('change', () => {
    updateBlankControlVisibility();
    loadCurrent(true);
  });
}

if (blankStims) {
  blankStims.addEventListener('change', () => {
    if (modeSelect && modeSelect.value === 'stft') loadCurrent(true);
  });
}

if (highlightStims) {
  highlightStims.addEventListener('change', () => {
    if (loadedData) renderHeatmaps();
  });
}

if (zoomSelect) {
  zoomSelect.addEventListener('change', () => {
    if (!loadedData) return;
    if (zoomSelect.value === 'full') {
      viewStart = 0;
    }
    renderHeatmaps();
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
    // hasWavelet for adjacent clips is unknown until fetch; default keep mode
    loadCurrent(false);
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
    loadCurrent(false);
  });
}
