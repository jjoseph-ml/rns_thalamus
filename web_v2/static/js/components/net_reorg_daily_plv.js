// @ts-check
/**
 * Net Reorg Daily PLV page: single series and Band × Metric overview.
 */

/**
 * Symmetric exponential-kernel smoother over calendar positions.
 * Each observation within floor(span/2) positions of index i is weighted by
 * exp(-|j - i| / tau), with tau = span / 6 so the cutoff sits at 3 tau. Weights
 * fade smoothly, so observations never switch in or out abruptly. Returns null
 * only when no observed value falls within the cutoff.
 * @param {Array<number|null|undefined>} values
 * @param {number} [span]
 * @returns {Array<number|null>}
 */
function movingAverage(values, span = 7) {
  const half = Math.floor(span / 2);
  const tau = span / 6;
  return (values || []).map((_, i) => {
    let weightedSum = 0;
    let weightTotal = 0;
    for (let j = Math.max(0, i - half); j <= Math.min(values.length - 1, i + half); j++) {
      const raw = values[j];
      const num = raw == null ? NaN : Number(raw);
      if (!Number.isFinite(num)) continue;
      const weight = Math.exp(-Math.abs(j - i) / tau);
      weightedSum += weight * num;
      weightTotal += weight;
    }
    return weightTotal ? weightedSum / weightTotal : null;
  });
}

/** Centered moving-average span per bin: day ±45 days (90-day span), week ±6 weeks. */
const MA_SPAN_BY_BIN = { day: 90, week: 13 };

document.addEventListener('DOMContentLoaded', () => {
  const patientSelect = /** @type {HTMLSelectElement|null} */ (
    document.getElementById('patient-select')
  );
  const overviewOpenBtn = /** @type {HTMLButtonElement|null} */ (
    document.getElementById('overview-open')
  );
  const epochSelect = /** @type {HTMLSelectElement|null} */ (
    document.getElementById('epoch-select')
  );
  const bandSelect = /** @type {HTMLSelectElement|null} */ (
    document.getElementById('band-select')
  );
  const metricSelect = /** @type {HTMLSelectElement|null} */ (
    document.getElementById('metric-select')
  );
  const despikedCheckbox = /** @type {HTMLInputElement|null} */ (
    document.getElementById('despiked-checkbox')
  );
  const epochNote = document.getElementById('epoch-note');
  const variantNote = document.getElementById('variant-note');
  const noDataMessage = document.getElementById('noDataMessage');
  const vizContainer = document.getElementById('vizContainer');
  const summaryEl = document.getElementById('daily-summary');
  const slopeSummaryEl = document.getElementById('daily-slope-summary');
  const splitNoteEl = document.getElementById('split-note');
  const trendPlotTitleEl = document.getElementById('trend-plot-title');
  const emptyEl = document.getElementById('daily-empty');
  const plotEl = document.getElementById('daily-plotly-container');
  const overviewModalEl = document.getElementById('overview-modal');
  const overviewCloseBtn = /** @type {HTMLButtonElement|null} */ (
    document.getElementById('overview-modal-close')
  );
  const overviewSummaryEl = document.getElementById('overview-summary');
  const overviewEmptyEl = document.getElementById('overview-empty');
  const overviewScrollEl = document.getElementById('overview-scroll');
  const overviewTableEl = document.getElementById('overview-table');
  const overviewMontageNote = document.getElementById('overview-montage-note');
  const downloadHtmlBtn = /** @type {HTMLButtonElement|null} */ (
    document.getElementById('overview-download-html')
  );
  const downloadPngBtn = /** @type {HTMLButtonElement|null} */ (
    document.getElementById('overview-download-png')
  );
  const zoomInput = /** @type {HTMLInputElement|null} */ (
    document.getElementById('overview-zoom')
  );
  const zoomLabel = document.getElementById('overview-zoom-label');
  const zoomFitBtn = /** @type {HTMLButtonElement|null} */ (
    document.getElementById('overview-zoom-fit')
  );
  const modalEl = document.getElementById('daily-plv-modal');
  const modalTitleEl = document.getElementById('daily-plv-modal-title');
  const modalCloseBtn = /** @type {HTMLButtonElement|null} */ (
    document.getElementById('daily-plv-modal-close')
  );
  const modalPlotEl = document.getElementById('daily-plv-modal-plot');

  /** @type {AbortController|null} */
  let singleRequest = null;
  /** @type {AbortController|null} */
  let overviewRequest = null;
  /** @type {any} */
  let overviewPayload = null;
  /** @type {HTMLElement|null} */
  let lastThumbFocus = null;
  let fitThumbW = 120;
  let fitThumbH = 70;
  let zoomFactor = 1;
  const FIT_GAP = 1;
  const FIT_LABEL_W = 110;
  const FIT_MIN_W = 40;
  const FIT_MIN_H = 24;

  function overviewFromUrl() {
    const params = new URLSearchParams(window.location.search);
    return (params.get('view') || '').toLowerCase() === 'overview';
  }

  function getBinMode() {
    const weekRadio = /** @type {HTMLInputElement|null} */ (
      document.getElementById('plv-bin-week')
    );
    return weekRadio && weekRadio.checked ? 'week' : 'day';
  }

  function getSplitMode() {
    const nightRadio = /** @type {HTMLInputElement|null} */ (
      document.getElementById('plv-split-day-night')
    );
    return nightRadio && nightRadio.checked ? 'day_night' : 'all';
  }

  function initBinSplitFromUrl() {
    const params = new URLSearchParams(window.location.search);
    const bin = (params.get('bin') || '').toLowerCase();
    const split = (params.get('split') || '').toLowerCase().replace('-', '_');
    document.querySelectorAll('input[name="plv-bin"]').forEach((input) => {
      /** @type {HTMLInputElement} */ (input).checked =
        bin === 'week' ? input.value === 'week' : input.value === 'day';
    });
    document.querySelectorAll('input[name="plv-split"]').forEach((input) => {
      /** @type {HTMLInputElement} */ (input).checked =
        split === 'day_night' ? input.value === 'day_night' : input.value === 'all';
    });
    updateSplitNote();
  }

  function syncBinSplitToUrl() {
    const url = new URL(window.location.href);
    const bin = getBinMode();
    const split = getSplitMode();
    if (bin === 'week') url.searchParams.set('bin', 'week');
    else url.searchParams.delete('bin');
    if (split === 'day_night') url.searchParams.set('split', 'day_night');
    else url.searchParams.delete('split');
    window.history.replaceState({}, '', url.pathname + url.search);
  }

  function updateSplitNote() {
    if (!splitNoteEl) return;
    splitNoteEl.style.display = getSplitMode() === 'day_night' ? 'block' : 'none';
  }

  function periodUnitLabel(data, count) {
    const unit = data && data.period_label === 'week' ? 'week' : 'day';
    return `${unit}${count === 1 ? '' : 's'}`;
  }

  /**
   * @param {number|null|undefined} m
   * @returns {string|null}
   */
  function formatSlopeLabel(m) {
    if (!Number.isFinite(m)) return null;
    const abs = Math.abs(/** @type {number} */ (m));
    if (abs === 0) return 'm = 0';
    if (abs < 0.001) return `m = ${/** @type {number} */ (m).toExponential(2)}`;
    return `m = ${/** @type {number} */ (m).toFixed(4)}`;
  }

  /**
   * @param {Array<number|null|undefined>} values
   * @param {string} [prefix]
   * @returns {string|null}
   */
  function slopeSummaryText(values, prefix) {
    const fit = fitSlope(values);
    if (!fit) return null;
    const label = formatSlopeLabel(fit.b);
    if (!label) return null;
    return prefix ? `${prefix} ${label}` : label;
  }

  /**
   * @param {any} data
   * @returns {string[]}
   */
  function buildPeriodCountParts(data) {
    const parts = [];
    if (data.n_observed_bins != null && data.n_calendar_bins != null) {
      const unit = periodUnitLabel(data, data.n_calendar_bins);
      parts.push(
        `${data.n_observed_bins} observed ${unit} of ${data.n_calendar_bins} calendar ${unit}`
      );
    } else if (data.n_observed_days != null && data.n_calendar_days != null) {
      parts.push(
        `${data.n_observed_days} observed day${data.n_observed_days === 1 ? '' : 's'} of ${data.n_calendar_days} calendar day${data.n_calendar_days === 1 ? '' : 's'}`
      );
    }
    if (data.n_unclassified_clips > 0) {
      parts.push(
        `${data.n_unclassified_clips} unclassified clip${data.n_unclassified_clips === 1 ? '' : 's'}`
      );
    }
    return parts;
  }

  function isOverviewOpen() {
    return !!(overviewModalEl && overviewModalEl.classList.contains('is-open'));
  }

  function setViewInUrl(view) {
    const url = new URL(window.location.href);
    if (view === 'overview') {
      url.searchParams.set('view', 'overview');
    } else {
      url.searchParams.delete('view');
    }
    window.history.replaceState({}, '', url.pathname + url.search);
  }

  function updateEpochNote() {
    if (!epochNote || !epochSelect) return;
    if (epochSelect.value === 'full') {
      epochNote.textContent =
        'Exploratory — clip durations and post-trigger content may differ.';
    } else {
      epochNote.textContent = 'Primary 30-second pre-trigger measure.';
    }
  }

  /**
   * @param {string[]} bands
   * @param {string} selected
   */
  function syncBandOptions(bands, selected) {
    if (!bandSelect) return;
    const list = bands && bands.length ? bands : [];
    const current = selected || bandSelect.value;
    bandSelect.innerHTML = '';
    if (!list.length) {
      const opt = document.createElement('option');
      opt.value = '';
      opt.textContent = 'No bands available';
      bandSelect.appendChild(opt);
      return;
    }
    list.forEach((band) => {
      const opt = document.createElement('option');
      opt.value = band;
      opt.textContent = band;
      if (band === current) opt.selected = true;
      bandSelect.appendChild(opt);
    });
    if (![...bandSelect.options].some((opt) => opt.selected)) {
      bandSelect.selectedIndex = 0;
    }
  }

  /**
   * @param {Array<{value: string, label: string}>|string[]} options
   * @param {string} selected
   */
  function syncMetricOptions(options, selected) {
    if (!metricSelect) return;
    const list = options && options.length ? options : [];
    if (!list.length) return;
    const current = selected || metricSelect.value;
    metricSelect.innerHTML = '';

    const summaryGroup = document.createElement('optgroup');
    summaryGroup.label = 'Summary';
    const pairGroup = document.createElement('optgroup');
    pairGroup.label = 'Channel pairs';

    list.forEach((item) => {
      const value = typeof item === 'string' ? item : item.value;
      const label =
        typeof item === 'string'
          ? item.replace(/^./, (c) => c.toUpperCase())
          : item.label;
      const opt = document.createElement('option');
      opt.value = value;
      opt.textContent = label;
      if (value === current) opt.selected = true;
      if (String(value).startsWith('pair_')) {
        pairGroup.appendChild(opt);
      } else {
        summaryGroup.appendChild(opt);
      }
    });

    if (summaryGroup.children.length) metricSelect.appendChild(summaryGroup);
    if (pairGroup.children.length) metricSelect.appendChild(pairGroup);
    if (![...metricSelect.options].some((opt) => opt.selected)) {
      metricSelect.selectedIndex = 0;
    }
  }

  /**
   * @param {boolean} plvPresent
   * @param {boolean} plvDespikedPresent
   * @param {boolean} despiked
   */
  function syncVariantNote(plvPresent, plvDespikedPresent, despiked) {
    if (!variantNote) return;
    const selectedPresent = despiked ? plvDespikedPresent : plvPresent;
    if (!plvPresent && !plvDespikedPresent) {
      variantNote.textContent = 'No daily PLV files for this epoch.';
      return;
    }
    if (!selectedPresent) {
      variantNote.textContent = despiked
        ? 'Despiked file missing for this epoch; choose raw or rerun Step 5d.'
        : 'Raw file missing for this epoch; choose despiked or rerun Step 5d.';
      return;
    }
    if (!plvPresent) {
      variantNote.textContent = 'Raw daily PLV missing for this epoch.';
      return;
    }
    if (!plvDespikedPresent) {
      variantNote.textContent = 'Despiked daily PLV missing for this epoch.';
      return;
    }
    variantNote.textContent = '';
  }

  function hidePanels() {
    if (vizContainer) vizContainer.style.display = 'none';
    setOverviewToolsEnabled(false);
    if (plotEl) {
      // @ts-ignore
      Plotly.purge(plotEl);
    }
    closeEnlargeModal();
    closeOverviewModal();
  }

  function showNoPatient() {
    if (noDataMessage) {
      noDataMessage.style.display = 'block';
      noDataMessage.textContent = 'Select a patient to load daily PLV trends.';
    }
    if (overviewOpenBtn) overviewOpenBtn.disabled = true;
    hidePanels();
  }

  /**
   * OLS of y versus calendar-day index. Missing days are ignored.
   * @param {Array<number|null|undefined>} values
   * @returns {{a: number, b: number, y0: number, y1: number}|null}
   */
  function fitSlope(values) {
    let count = 0;
    let sumX = 0;
    let sumY = 0;
    let sumXY = 0;
    let sumXX = 0;
    values.forEach((raw, i) => {
      const y = raw == null ? NaN : Number(raw);
      if (!Number.isFinite(y)) return;
      count += 1;
      sumX += i;
      sumY += y;
      sumXY += i * y;
      sumXX += i * i;
    });
    if (count < 2) return null;
    const denom = count * sumXX - sumX * sumX;
    if (denom === 0) return null;
    const b = (count * sumXY - sumX * sumY) / denom;
    const a = (sumY - b * sumX) / count;
    const last = Math.max(values.length - 1, 0);
    return { a, b, y0: a, y1: a + b * last };
  }

  /**
   * @param {string[]} dates
   * @param {Array<number|null|undefined>} values
   * @param {string} name
   * @param {string} [markerColor]
   * @param {string} [lineColor]
   * @param {number} [markerSize]
   */
  function plotlyDailyTraces(
    dates,
    values,
    name,
    markerColor = '#7c3aed',
    lineColor = '#d97706',
    markerSize = 6,
    maSpan = null
  ) {
    /** @type {any[]} */
    const traces = [
      {
        type: 'scatter',
        mode: 'markers',
        x: dates,
        y: values,
        marker: { size: markerSize, color: markerColor },
        name,
        meta: { kind: 'markers', series: 'all' },
      },
    ];
    const fit = fitSlope(values);
    if (fit && dates.length) {
      const mLabel = formatSlopeLabel(fit.b);
      traces.push({
        type: 'scatter',
        mode: 'lines',
        x: [dates[0], dates[dates.length - 1]],
        y: [fit.y0, fit.y1],
        line: { color: lineColor, width: 2 },
        name: mLabel || 'Slope',
        hoverinfo: 'skip',
        meta: { kind: 'slope' },
      });
    }
    if (maSpan && dates.length) {
      traces.push({
        type: 'scatter',
        mode: 'lines',
        x: dates,
        y: movingAverage(values, maSpan),
        line: { color: '#0284c7', width: 2 },
        connectgaps: true,
        name: `MA(${maSpan})`,
        hoverinfo: 'skip',
        meta: { kind: 'ma' },
      });
    }
    return traces;
  }

  /**
   * @param {string[]} dates
   * @param {Array<{id: string, label: string, values: Array<number|null|undefined>}>} series
   * @param {number} [markerSize]
   */
  function plotlyDayNightTraces(dates, series, markerSize = 6, maSpan = null) {
    const markerColors = { day: '#ea580c', night: '#000000' };
    const lineColors = { day: '#ea580c', night: '#000000' };
    /** @type {any[]} */
    const traces = [];
    series.forEach((item) => {
      traces.push({
        type: 'scatter',
        mode: 'markers',
        x: dates,
        y: item.values,
        marker: { size: markerSize, color: markerColors[item.id] || '#7c3aed' },
        name: item.label,
        meta: { kind: 'markers', series: item.id },
      });
      const fit = fitSlope(item.values);
      if (fit && dates.length) {
        const mLabel = formatSlopeLabel(fit.b);
        traces.push({
          type: 'scatter',
          mode: 'lines',
          x: [dates[0], dates[dates.length - 1]],
          y: [fit.y0, fit.y1],
          line: {
            color: lineColors[item.id] || '#d97706',
            width: 2,
            dash: 'dash',
          },
          name: mLabel ? `${item.label} ${mLabel}` : item.label,
          hoverinfo: 'skip',
          meta: { kind: 'slope' },
        });
      }
      if (maSpan && dates.length) {
        traces.push({
          type: 'scatter',
          mode: 'lines',
          x: dates,
          y: movingAverage(item.values, maSpan),
          line: { color: lineColors[item.id] || '#0284c7', width: 2 },
          connectgaps: true,
          name: `${item.label} MA(${maSpan})`,
          hoverinfo: 'skip',
          meta: { kind: 'ma' },
        });
      }
    });
    return traces;
  }

  /**
   * @param {string} iso
   * @param {number} days
   */
  function addDaysIso(iso, days) {
    const [y, m, d] = String(iso).slice(0, 10).split('-').map(Number);
    return new Date(Date.UTC(y, m - 1, d + days)).toISOString().slice(0, 10);
  }

  /**
   * @param {unknown} value
   * @returns {string|null}
   */
  function pointDateIso(value) {
    if (typeof value === 'number' && Number.isFinite(value)) {
      return new Date(value).toISOString().slice(0, 10);
    }
    if (value instanceof Date && !Number.isNaN(value.getTime())) {
      return value.toISOString().slice(0, 10);
    }
    const text = String(value || '').slice(0, 10);
    return /^\d{4}-\d{2}-\d{2}$/.test(text) ? text : null;
  }

  /**
   * @param {any} point
   * @param {any} data
   * @returns {string|null}
   */
  function explorerUrlForPoint(point, data) {
    const patientId = patientSelect && patientSelect.value;
    if (!patientId || !point) return null;
    const trace = point.data;
    if (!trace || !trace.meta || trace.meta.kind !== 'markers') return null;
    const y = point.y;
    if (y == null || !Number.isFinite(Number(y))) return null;
    const iso = pointDateIso(point.x);
    if (!iso) return null;

    const params = new URLSearchParams({ patient_id: patientId });
    const epoch = data && data.epoch === 'full' ? 'full' : 'pre_trigger';
    const despiked = !!(data && data.despiked);
    params.set('plv_epoch', epoch);
    params.set('plv_despiked', despiked ? 'true' : 'false');

    const series = String(trace.meta.series || 'all');
    if (series === 'day' || series === 'night') {
      params.set('analysis_date', iso);
      params.set('analysis_bin', data && data.bin === 'week' ? 'week' : 'day');
      params.set('clip_period', series);
    } else {
      params.set('date_from', iso);
      params.set('date_to', data && data.bin === 'week' ? addDaysIso(iso, 6) : iso);
    }
    return `/net-reorg-explorer?${params.toString()}`;
  }

  /**
   * @param {any} plotRoot
   * @param {any} data
   */
  function bindExplorerClick(plotRoot, data) {
    if (!plotRoot || typeof plotRoot.on !== 'function') return;
    if (typeof plotRoot.removeAllListeners === 'function') {
      plotRoot.removeAllListeners('plotly_click');
    }
    plotRoot.on('plotly_click', (ev) => {
      const point = ev && ev.points && ev.points[0];
      const url = explorerUrlForPoint(point, data);
      if (!url) return;
      window.open(url, '_blank', 'noopener,noreferrer');
    });
  }

  /**
   * @param {any} data
   * @returns {any}
   */
  function buildMainPlotTraces(data) {
    const dates = data.dates || [];
    const markerSize = data.bin === 'week' ? 9 : 6;
    const maSpan = MA_SPAN_BY_BIN[data.bin];
    if (data.split === 'day_night' && (data.series || []).length) {
      return plotlyDayNightTraces(dates, data.series, markerSize, maSpan);
    }
    return plotlyDailyTraces(
      dates,
      data.values || [],
      data.y_label || 'Daily PLV',
      '#7c3aed',
      '#d97706',
      markerSize,
      maSpan
    );
  }

  /**
   * @param {any} data
   * @returns {string}
   */
  function buildSlopeSummary(data) {
    if (data.split === 'day_night' && (data.series || []).length) {
      return (data.series || [])
        .map((item) => slopeSummaryText(item.values, item.label))
        .filter(Boolean)
        .join(' · ');
    }
    return slopeSummaryText(data.values || []) || '';
  }

  /**
   * Bucket a daily series so a thumbnail can show trend, not a barcode.
   * Empty buckets stay null so calendar gaps remain breaks.
   * @param {Array<number|null|undefined>} values
   * @param {number} maxPoints
   * @returns {Array<{x: number, y: number|null}>}
   */
  function bucketSparklineValues(values, maxPoints) {
    const n = values.length;
    /** @type {Array<{x: number, y: number|null}>} */
    const out = [];
    if (!n) return out;
    if (n <= maxPoints) {
      for (let i = 0; i < n; i++) {
        const raw = values[i];
        const num = raw == null ? NaN : Number(raw);
        out.push({ x: i, y: Number.isFinite(num) ? num : null });
      }
      return out;
    }
    for (let b = 0; b < maxPoints; b++) {
      const start = Math.round((b * n) / maxPoints);
      const end = Math.max(start + 1, Math.round(((b + 1) * n) / maxPoints));
      let sum = 0;
      let count = 0;
      for (let i = start; i < end && i < n; i++) {
        const raw = values[i];
        const num = raw == null ? NaN : Number(raw);
        if (!Number.isFinite(num)) continue;
        sum += num;
        count += 1;
      }
      out.push({
        x: (start + Math.min(end, n) - 1) / 2,
        y: count ? sum / count : null,
      });
    }
    return out;
  }

  /**
   * @param {Array<number|null|undefined>} values
   * @param {number} [width]
   * @param {number} [height]
   */
  function sparklineSvg(values, width, height) {
    const svgWidth = width || 300;
    const svgHeight = height || 156;
    const pad = 6;
    const n = values.length;
    if (!n) {
      return `<svg viewBox="0 0 ${svgWidth} ${svgHeight}" aria-hidden="true"></svg>`;
    }
    const points = bucketSparklineValues(values, 140);
    const xAt = (x) => pad + (x / Math.max(n - 1, 1)) * (svgWidth - 2 * pad);
    const yAt = (v) => pad + (1 - v) * (svgHeight - 2 * pad);

    const dots = points
      .filter((pt) => pt.y != null && Number.isFinite(pt.y))
      .map(
        (pt) =>
          `<circle cx="${xAt(pt.x).toFixed(1)}" cy="${yAt(/** @type {number} */ (pt.y)).toFixed(1)}" r="1.7" fill="#7c3aed" />`
      )
      .join('');
    const fit = fitSlope(values);
    let slope = '';
    if (fit) {
      const x0 = xAt(0);
      const x1 = xAt(Math.max(n - 1, 0));
      slope = `<line x1="${x0.toFixed(1)}" y1="${yAt(fit.y0).toFixed(1)}" x2="${x1.toFixed(1)}" y2="${yAt(fit.y1).toFixed(1)}" stroke="#d97706" stroke-width="1.8" vector-effect="non-scaling-stroke" />`;
    }
    return `<svg viewBox="0 0 ${svgWidth} ${svgHeight}" preserveAspectRatio="none" aria-hidden="true">${slope}${dots}</svg>`;
  }

  function metricLabelFromOptions(options, metricKey) {
    const match = (options || []).find(
      (item) => typeof item !== 'string' && item.value === metricKey
    );
    if (match && typeof match !== 'string') return match.label;
    return metricKey;
  }

  function closeEnlargeModal() {
    if (modalEl) {
      modalEl.classList.remove('is-open');
      modalEl.setAttribute('aria-hidden', 'true');
    }
    if (modalPlotEl) {
      // @ts-ignore
      Plotly.purge(modalPlotEl);
    }
    if (lastThumbFocus) {
      lastThumbFocus.focus();
      lastThumbFocus = null;
    }
  }

  /**
   * @param {string} band
   * @param {string} metricKey
   */
  function openEnlargeModal(band, metricKey) {
    if (!overviewPayload) return;
    const options = overviewPayload.metric_options || [];
    const metricLabel = metricLabelFromOptions(options, metricKey);
    const series =
      (((overviewPayload.values || {})[band] || {})[metricKey]) || [];
    const dates = overviewPayload.dates || [];
    const yLabel =
      overviewPayload.y_label ||
      `${overviewPayload.period_label === 'week' ? 'Weekly' : 'Daily'} PLV ${metricLabel}`;
    const markerSize = overviewPayload.bin === 'week' ? 9 : 6;
    const xTitle =
      overviewPayload.bin === 'week' ? 'Week starting (Monday)' : 'Date';
    const titleParts = [
      overviewPayload.epoch_label,
      band,
      metricLabel,
      overviewPayload.despiked ? 'Despiked' : 'Raw',
    ].filter(Boolean);
    if (modalTitleEl) modalTitleEl.textContent = titleParts.join(' · ');
    if (modalEl) {
      modalEl.classList.add('is-open');
      modalEl.setAttribute('aria-hidden', 'false');
    }
    if (modalCloseBtn) modalCloseBtn.focus();
    if (!modalPlotEl) return;
    const enlargeData = {
      ...(overviewPayload || {}),
      split: 'all',
    };
    // @ts-ignore
    Plotly.newPlot(
      modalPlotEl,
      plotlyDailyTraces(dates, series, yLabel, '#7c3aed', '#d97706', markerSize, null),
      {
        margin: { t: 30, r: 20, b: 60, l: 60 },
        hovermode: 'closest',
        yaxis: {
          title: yLabel,
          range: [0, 1],
          fixedrange: false,
        },
        xaxis: { title: xTitle },
        showlegend: true,
      },
      { responsive: true, displayModeBar: true }
    ).then((gd) => bindExplorerClick(gd, enlargeData));
  }

  /**
   * @param {string} label
   * @returns {string[]}
   */
  function splitHeaderLines(label) {
    const text = String(label || '');
    const idx = text.indexOf(' / ');
    if (idx === -1) return [text];
    return [text.slice(0, idx), text.slice(idx + 3)];
  }

  /**
   * @param {HTMLElement} el
   * @param {string} label
   */
  function setHeaderLabel(el, label) {
    const lines = splitHeaderLines(label);
    el.textContent = '';
    lines.forEach((line, i) => {
      if (i) el.appendChild(document.createElement('br'));
      el.appendChild(document.createTextNode(line));
    });
  }

  /**
   * @param {any} data
   */
  function renderOverviewGrid(data) {
    if (!overviewTableEl) return;
    overviewTableEl.innerHTML = '';
    const bands = data.bands || [];
    const metrics = data.metric_options || [];
    const values = data.values || {};
    const thead = document.createElement('thead');
    const headRow = document.createElement('tr');
    const corner = document.createElement('th');
    corner.className = 'overview-corner';
    corner.textContent = 'Band';
    headRow.appendChild(corner);
    metrics.forEach((item) => {
      const th = document.createElement('th');
      th.scope = 'col';
      setHeaderLabel(th, item.label || item.value);
      headRow.appendChild(th);
    });
    thead.appendChild(headRow);
    const tbody = document.createElement('tbody');
    bands.forEach((band) => {
      const row = document.createElement('tr');
      const th = document.createElement('th');
      th.scope = 'row';
      th.textContent = band;
      row.appendChild(th);
      metrics.forEach((item) => {
        const td = document.createElement('td');
        const button = document.createElement('button');
        button.type = 'button';
        button.className = 'thumb-card';
        button.dataset.band = band;
        button.dataset.metric = item.value;
        button.setAttribute(
          'aria-label',
          `Enlarge ${band} ${item.label || item.value}`
        );
        const series = ((values[band] || {})[item.value]) || [];
        button.innerHTML = sparklineSvg(series);
        button.addEventListener('click', () => {
          lastThumbFocus = button;
          openEnlargeModal(band, item.value);
        });
        td.appendChild(button);
        row.appendChild(td);
      });
      tbody.appendChild(row);
    });
    overviewTableEl.appendChild(thead);
    overviewTableEl.appendChild(tbody);
  }

  /**
   * @param {unknown} text
   */
  function escapeXml(text) {
    return String(text)
      .replace(/&/g, '&amp;')
      .replace(/</g, '&lt;')
      .replace(/>/g, '&gt;')
      .replace(/"/g, '&quot;');
  }

  /**
   * @param {boolean} enabled
   */
  function setOverviewToolsEnabled(enabled) {
    if (downloadHtmlBtn) downloadHtmlBtn.disabled = !enabled;
    if (downloadPngBtn) downloadPngBtn.disabled = !enabled;
    if (zoomInput) zoomInput.disabled = !enabled;
    if (zoomFitBtn) zoomFitBtn.disabled = !enabled;
  }

  function applyThumbSize() {
    if (!overviewScrollEl) return;
    const thumbW = fitThumbW * zoomFactor;
    const thumbH = fitThumbH * zoomFactor;
    overviewScrollEl.style.setProperty('--thumb-w', `${thumbW}px`);
    overviewScrollEl.style.setProperty('--thumb-h', `${thumbH}px`);
    overviewScrollEl.style.setProperty('--label-w', `${FIT_LABEL_W}px`);
    overviewScrollEl.style.setProperty('--gap', `${FIT_GAP}px`);
    const headSize = Math.min(12, Math.max(8, 8.5 + (thumbW - 40) / 70));
    const labelSize = Math.min(12, Math.max(8, 8.5 + (thumbH - 24) / 50));
    overviewScrollEl.style.setProperty('--head-size', `${headSize.toFixed(1)}px`);
    overviewScrollEl.style.setProperty('--label-size', `${labelSize.toFixed(1)}px`);
    if (zoomLabel) zoomLabel.textContent = `${zoomFactor.toFixed(1)}×`;
    if (zoomInput && Number(zoomInput.value) !== zoomFactor) {
      zoomInput.value = String(zoomFactor);
    }
  }

  function computeFitSize() {
    if (!overviewScrollEl || !overviewTableEl) return;
    const nMetrics = overviewTableEl.querySelectorAll('thead th:not(.overview-corner)').length;
    const nBands = overviewTableEl.querySelectorAll('tbody tr').length;
    if (!nMetrics || !nBands) return;
    const availW = overviewScrollEl.clientWidth;
    const availH = overviewScrollEl.clientHeight;
    if (availW < 40 || availH < 40) return;
    const headerH = 36;
    const thumbW = (availW - FIT_LABEL_W - FIT_GAP * (nMetrics + 2)) / nMetrics;
    const thumbH = (availH - headerH - FIT_GAP * (nBands + 2)) / nBands;
    fitThumbW = Math.max(FIT_MIN_W, thumbW);
    fitThumbH = Math.max(FIT_MIN_H, thumbH);
    applyThumbSize();
    if (zoomFactor !== 1) return;
    for (let i = 0; i < 2; i++) {
      const extraW = overviewScrollEl.scrollWidth - overviewScrollEl.clientWidth;
      const extraH = overviewScrollEl.scrollHeight - overviewScrollEl.clientHeight;
      if (extraW <= 1 && extraH <= 1) break;
      if (extraW > 1) {
        fitThumbW = Math.max(FIT_MIN_W, fitThumbW - extraW / nMetrics);
      }
      if (extraH > 1) {
        fitThumbH = Math.max(FIT_MIN_H, fitThumbH - extraH / nBands);
      }
      applyThumbSize();
    }
  }

  function scheduleFit() {
    requestAnimationFrame(() => {
      computeFitSize();
      requestAnimationFrame(() => computeFitSize());
    });
  }

  function setZoomFactor(value) {
    const next = Math.min(3, Math.max(1, Number(value) || 1));
    zoomFactor = Math.round(next * 10) / 10;
    applyThumbSize();
  }

  function isEnlargeOpen() {
    return !!(modalEl && modalEl.classList.contains('is-open'));
  }

  function closeOverviewModal() {
    if (overviewRequest) {
      overviewRequest.abort();
      overviewRequest = null;
    }
    closeEnlargeModal();
    if (overviewModalEl) {
      overviewModalEl.classList.remove('is-open');
      overviewModalEl.setAttribute('aria-hidden', 'true');
    }
    setViewInUrl('single');
    setOverviewToolsEnabled(false);
  }

  function openOverviewModal() {
    if (!patientSelect || !patientSelect.value) return;
    if (overviewModalEl) {
      overviewModalEl.classList.add('is-open');
      overviewModalEl.setAttribute('aria-hidden', 'false');
    }
    setViewInUrl('overview');
    zoomFactor = 1;
    applyThumbSize();
    loadOverview();
  }

  function localDateStamp() {
    const now = new Date();
    const year = now.getFullYear();
    const month = String(now.getMonth() + 1).padStart(2, '0');
    const day = String(now.getDate()).padStart(2, '0');
    return `${year}-${month}-${day}`;
  }

  function exportMetaParts() {
    const data = overviewPayload || {};
    const epochLabel =
      data.epoch_label ||
      (epochSelect && epochSelect.value === 'full'
        ? 'Full clip'
        : 'Pre-trigger (30 s)');
    const parts = [epochLabel, data.despiked ? 'Despiked' : 'Raw'];
    if (data.period_label === 'week') {
      parts.push('Weekly');
    }
    parts.push(...buildPeriodCountParts(data));
    return parts;
  }

  /**
   * @param {string} ext
   */
  function exportFilename(ext) {
    const data = overviewPayload || {};
    const epoch = data.epoch === 'full' ? 'full' : 'pre-trigger';
    const variant = data.despiked ? 'despiked' : 'raw';
    return `DailyPLV_overview_${epoch}_${variant}_${localDateStamp()}.${ext}`;
  }

  /**
   * @param {Blob} blob
   * @param {string} filename
   */
  function downloadBlob(blob, filename) {
    const url = URL.createObjectURL(blob);
    const link = document.createElement('a');
    link.href = url;
    link.download = filename;
    document.body.appendChild(link);
    link.click();
    link.remove();
    URL.revokeObjectURL(url);
  }

  function downloadOverviewHtml() {
    if (!overviewTableEl || !overviewTableEl.querySelector('tbody tr')) return;
    const clone = /** @type {HTMLTableElement} */ (overviewTableEl.cloneNode(true));
    clone.removeAttribute('id');
    clone.querySelectorAll('button').forEach((button) => {
      const box = document.createElement('div');
      box.className = 'thumb-card';
      box.innerHTML = button.innerHTML;
      button.replaceWith(box);
    });
    clone.querySelectorAll('[data-band], [data-metric]').forEach((el) => {
      el.removeAttribute('data-band');
      el.removeAttribute('data-metric');
    });
    clone.querySelectorAll('[aria-label]').forEach((el) => {
      el.removeAttribute('aria-label');
    });
    const generated = new Date().toISOString();
    const metaLine = `${exportMetaParts().join(' · ')} · Generated ${generated}`;
    const overviewTitle =
      (overviewPayload && overviewPayload.period_label === 'week')
        ? 'Weekly PLV Overview'
        : 'Daily PLV Overview';
    const css = `
body { margin: 16px; font-family: Arial, Helvetica, sans-serif; color: #1f2937; background: #ffffff; }
h1 { font-size: 1.35rem; margin: 0 0 0.4rem 0; }
.meta { margin: 0 0 1rem 0; color: #4b5563; font-size: 0.9rem; }
.scroll { overflow-x: auto; max-width: 100%; border: 1px solid #d1d5db; background: #ffffff; }
table { border-collapse: separate; border-spacing: 0.5rem; margin: 0; min-width: max-content; }
thead th { min-width: 320px; max-width: 320px; padding: 0.4rem 0.35rem; font-size: 0.72rem; color: #4b5563; text-align: center; white-space: normal; line-height: 1.2; word-break: break-word; background: #f8fafc; }
tbody th { min-width: 140px; max-width: 180px; padding: 0.4rem 0.5rem; font-size: 0.8rem; text-align: left; vertical-align: middle; background: #f8fafc; }
thead th.overview-corner { text-align: left; min-width: 140px; }
.thumb-card { display: block; width: 320px; height: 180px; padding: 0.25rem 0.3rem; border: 1px solid #d1d5db; background: #ffffff; }
.thumb-card svg { display: block; width: 100%; height: 100%; }
`.trim();
    const html = `<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>${overviewTitle}</title>
<style>${css}</style>
</head>
<body>
<h1>${overviewTitle}</h1>
<p class="meta">${escapeXml(metaLine)}</p>
<div class="scroll">${clone.outerHTML}</div>
</body>
</html>
`;
    const blob = new Blob([html], { type: 'text/html;charset=utf-8' });
    downloadBlob(blob, exportFilename('html'));
  }

  /**
   * @returns {string}
   */
  function buildOverviewExportSvg() {
    const data = overviewPayload || {};
    const bands = data.bands || [];
    const metrics = data.metric_options || [];
    const values = data.values || {};
    const cellW = 240;
    const cellH = 135;
    const gap = 10;
    const labelW = 160;
    const headerH = 52;
    const pad = 20;
    const titleH = 36;
    const metaH = 22;
    const legendH = 28;
    const top = pad + titleH + metaH + legendH;
    const width = pad * 2 + labelW + metrics.length * (cellW + gap);
    const height = top + headerH + bands.length * (cellH + gap) + pad;
    const metaLine = `${exportMetaParts().join(' · ')} · Generated ${new Date().toISOString()}`;
    const overviewTitle =
      data.period_label === 'week' ? 'Weekly PLV Overview' : 'Daily PLV Overview';
    const plvLegend =
      data.period_label === 'week' ? 'Weekly PLV' : 'Daily PLV';
    const sampleSeries =
      (((values[bands[0]] || {})[(metrics[0] || {}).value]) || []);
    const sampleFit = fitSlope(sampleSeries);
    const slopeLegend = sampleFit ? formatSlopeLabel(sampleFit.b) || 'm' : 'm';
    /** @type {string[]} */
    const parts = [];
    parts.push(
      `<svg xmlns="http://www.w3.org/2000/svg" width="${width}" height="${height}" viewBox="0 0 ${width} ${height}">`
    );
    parts.push(`<rect width="${width}" height="${height}" fill="#ffffff"/>`);
    parts.push(
      `<text x="${pad}" y="${pad + 22}" font-family="Arial, Helvetica, sans-serif" font-size="20" font-weight="700" fill="#111827">${escapeXml(overviewTitle)}</text>`
    );
    parts.push(
      `<text x="${pad}" y="${pad + titleH + 16}" font-family="Arial, Helvetica, sans-serif" font-size="12" fill="#4b5563">${escapeXml(metaLine)}</text>`
    );
    const legendY = pad + titleH + metaH + 16;
    parts.push(
      `<circle cx="${pad + 6}" cy="${legendY - 4}" r="3.2" fill="#7c3aed"/>`
    );
    parts.push(
      `<text x="${pad + 16}" y="${legendY}" font-family="Arial, Helvetica, sans-serif" font-size="12" fill="#374151">${escapeXml(plvLegend)}</text>`
    );
    parts.push(
      `<line x1="${pad + 96}" y1="${legendY - 4}" x2="${pad + 128}" y2="${legendY - 4}" stroke="#d97706" stroke-width="2"/>`
    );
    parts.push(
      `<text x="${pad + 134}" y="${legendY}" font-family="Arial, Helvetica, sans-serif" font-size="12" fill="#374151">${escapeXml(slopeLegend)}</text>`
    );
    parts.push(
      `<text x="${pad}" y="${top + 28}" font-family="Arial, Helvetica, sans-serif" font-size="12" font-weight="700" fill="#4b5563">Band</text>`
    );
    metrics.forEach((item, col) => {
      const x = pad + labelW + col * (cellW + gap) + cellW / 2;
      const lines = splitHeaderLines(item.label || item.value || '');
      if (lines.length === 1) {
        parts.push(
          `<text x="${x}" y="${top + 32}" text-anchor="middle" font-family="Arial, Helvetica, sans-serif" font-size="11" fill="#4b5563">${escapeXml(lines[0])}</text>`
        );
      } else {
        parts.push(
          `<text x="${x}" y="${top + 20}" text-anchor="middle" font-family="Arial, Helvetica, sans-serif" font-size="11" fill="#4b5563">${escapeXml(lines[0])}</text>`
        );
        parts.push(
          `<text x="${x}" y="${top + 36}" text-anchor="middle" font-family="Arial, Helvetica, sans-serif" font-size="11" fill="#4b5563">${escapeXml(lines[1])}</text>`
        );
      }
    });
    bands.forEach((band, row) => {
      const y = top + headerH + row * (cellH + gap);
      parts.push(
        `<text x="${pad}" y="${y + cellH / 2}" font-family="Arial, Helvetica, sans-serif" font-size="12" fill="#111827">${escapeXml(band)}</text>`
      );
      metrics.forEach((item, col) => {
        const x = pad + labelW + col * (cellW + gap);
        const series = ((values[band] || {})[item.value]) || [];
        parts.push(
          `<rect x="${x}" y="${y}" width="${cellW}" height="${cellH}" fill="#ffffff" stroke="#d1d5db"/>`
        );
        const spark = sparklineSvg(series, cellW, cellH).replace(
          '<svg ',
          `<svg x="${x}" y="${y}" width="${cellW}" height="${cellH}" `
        );
        parts.push(spark);
      });
    });
    parts.push('</svg>');
    return parts.join('');
  }

  function downloadOverviewPng() {
    if (!overviewPayload || !(overviewPayload.dates || []).length) return;
    const svg = buildOverviewExportSvg();
    const svgBlob = new Blob([svg], { type: 'image/svg+xml;charset=utf-8' });
    const svgUrl = URL.createObjectURL(svgBlob);
    const image = new Image();
    image.onload = () => {
      const scale = 2;
      const canvas = document.createElement('canvas');
      const rootW = svg.match(/width="(\d+(?:\.\d+)?)"/);
      const rootH = svg.match(/height="(\d+(?:\.\d+)?)"/);
      const width = image.width || (rootW ? Number(rootW[1]) : 1);
      const height = image.height || (rootH ? Number(rootH[1]) : 1);
      canvas.width = Math.max(1, width) * scale;
      canvas.height = Math.max(1, height) * scale;
      const ctx = canvas.getContext('2d');
      if (!ctx) {
        URL.revokeObjectURL(svgUrl);
        return;
      }
      ctx.fillStyle = '#ffffff';
      ctx.fillRect(0, 0, canvas.width, canvas.height);
      ctx.drawImage(image, 0, 0, canvas.width, canvas.height);
      canvas.toBlob((pngBlob) => {
        URL.revokeObjectURL(svgUrl);
        if (pngBlob) downloadBlob(pngBlob, exportFilename('png'));
      }, 'image/png');
    };
    image.onerror = () => {
      URL.revokeObjectURL(svgUrl);
    };
    image.src = svgUrl;
  }

  async function loadSingle() {
    if (!patientSelect || !patientSelect.value) {
      showNoPatient();
      return;
    }
    if (overviewOpenBtn) overviewOpenBtn.disabled = false;
    if (singleRequest) singleRequest.abort();
    singleRequest = new AbortController();
    const signal = singleRequest.signal;

    const patientId = patientSelect.value;
    const epoch = epochSelect ? epochSelect.value : 'pre_trigger';
    const band = bandSelect ? bandSelect.value : 'Alpha (8-15Hz)';
    const metric = metricSelect ? metricSelect.value : 'global';
    const despiked = !!(despikedCheckbox && despikedCheckbox.checked);
    const bin = getBinMode();
    const split = getSplitMode();

    if (trendPlotTitleEl) {
      trendPlotTitleEl.textContent =
        bin === 'week' ? 'Weekly PLV over time' : 'Daily PLV over time';
    }
    if (summaryEl) summaryEl.textContent = 'Loading…';
    if (slopeSummaryEl) slopeSummaryEl.textContent = '';
    if (emptyEl) emptyEl.style.display = 'none';
    if (plotEl) {
      plotEl.style.display = 'block';
      // @ts-ignore
      Plotly.purge(plotEl);
    }

    const params = new URLSearchParams({
      epoch,
      band,
      metric,
      despiked: despiked ? 'true' : 'false',
      bin,
      split,
    });
    const url =
      `/api/net-reorg/patient/${encodeURIComponent(patientId)}/daily-plv-features?` +
      params.toString();

    try {
      const response = await fetch(url, { signal });
      const data = await response.json();
      if (!response.ok) {
        throw new Error(data.detail || `HTTP ${response.status}`);
      }

      syncBandOptions(data.available_bands || [], data.band || band);
      if (bandSelect && data.band && bandSelect.value !== data.band) {
        bandSelect.value = data.band;
      }
      syncMetricOptions(data.metric_options || [], data.metric || metric);
      if (metricSelect && data.metric && metricSelect.value !== data.metric) {
        metricSelect.value = data.metric;
      }
      syncVariantNote(
        !!data.plv_present,
        !!data.plv_despiked_present,
        !!data.despiked
      );

      if (noDataMessage) noDataMessage.style.display = 'none';
      if (vizContainer) vizContainer.style.display = 'block';

      const parts = [];
      parts.push(data.epoch_label || (epoch === 'full' ? 'Full clip' : 'Pre-trigger'));
      parts.push(data.band || band);
      parts.push(data.metric_label || (data.metric || metric).toString());
      parts.push(data.despiked ? 'Despiked' : 'Raw');
      if (data.split === 'day_night') {
        parts.push('Day / Night');
      }
      parts.push(...buildPeriodCountParts(data));
      if (summaryEl) summaryEl.textContent = parts.join(' · ');

      const plotTitle =
        data.bin === 'week' ? 'Weekly PLV over time' : 'Daily PLV over time';
      if (trendPlotTitleEl) trendPlotTitleEl.textContent = plotTitle;

      const dates = data.dates || [];
      if (!dates.length) {
        if (emptyEl) {
          emptyEl.style.display = 'block';
          emptyEl.textContent =
            data.message ||
            'No patient-level PLV NPZ found. Run Step 5c (scripts/009_aggregate_plv.py) for this patient.';
        }
        if (plotEl) {
          plotEl.style.display = 'none';
          // @ts-ignore
          Plotly.purge(plotEl);
        }
        return;
      }

      if (emptyEl) emptyEl.style.display = 'none';
      if (plotEl) plotEl.style.display = 'block';
      if (slopeSummaryEl) {
        slopeSummaryEl.textContent = buildSlopeSummary(data);
      }

      // @ts-ignore
      Plotly.newPlot(
        plotEl,
        buildMainPlotTraces(data),
        {
          margin: { t: 30, r: 20, b: 60, l: 60 },
          hovermode: 'closest',
          yaxis: {
            title: data.y_label || 'Daily PLV',
            range: [0, 1],
            fixedrange: false,
          },
          xaxis: {
            title:
              data.bin === 'week' ? 'Week starting (Monday)' : 'Date',
          },
          showlegend: true,
          datarevision: `${data.bin || 'day'}-${data.split || 'all'}-${dates.length}`,
        },
        { responsive: true, displayModeBar: true }
      ).then((gd) => bindExplorerClick(gd, data));
    } catch (err) {
      if (err && /** @type {any} */ (err).name === 'AbortError') return;
      if (noDataMessage) noDataMessage.style.display = 'none';
      if (vizContainer) vizContainer.style.display = 'block';
      if (emptyEl) {
        emptyEl.style.display = 'block';
        emptyEl.textContent =
          err instanceof Error ? err.message : 'Failed to load daily PLV features.';
      }
      if (plotEl) {
        plotEl.style.display = 'none';
        // @ts-ignore
        Plotly.purge(plotEl);
      }
      if (slopeSummaryEl) slopeSummaryEl.textContent = '';
    }
  }

  async function loadOverview() {
    if (!patientSelect || !patientSelect.value) {
      showNoPatient();
      return;
    }
    setOverviewToolsEnabled(false);
    if (overviewRequest) overviewRequest.abort();
    overviewRequest = new AbortController();
    const signal = overviewRequest.signal;

    const patientId = patientSelect.value;
    const epoch = epochSelect ? epochSelect.value : 'pre_trigger';
    const despiked = !!(despikedCheckbox && despikedCheckbox.checked);
    const bin = getBinMode();
    const params = new URLSearchParams({
      epoch,
      despiked: despiked ? 'true' : 'false',
      bin,
    });
    const url =
      `/api/net-reorg/patient/${encodeURIComponent(patientId)}/daily-plv-grid?` +
      params.toString();

    try {
      const response = await fetch(url, { signal });
      const data = await response.json();
      if (!response.ok) {
        throw new Error(data.detail || `HTTP ${response.status}`);
      }
      overviewPayload = data;
      syncVariantNote(
        !!data.plv_present,
        !!data.plv_despiked_present,
        !!data.despiked
      );
      if (data.metric_options) {
        syncMetricOptions(data.metric_options, metricSelect ? metricSelect.value : 'global');
      }
      if (data.available_bands) {
        syncBandOptions(data.available_bands, bandSelect ? bandSelect.value : '');
      }

      const parts = [];
      parts.push(data.epoch_label || (epoch === 'full' ? 'Full clip' : 'Pre-trigger'));
      parts.push(data.despiked ? 'Despiked' : 'Raw');
      if (data.period_label === 'week') {
        parts.push('Weekly');
      }
      parts.push(...buildPeriodCountParts(data));
      if (overviewSummaryEl) overviewSummaryEl.textContent = parts.join(' · ');

      if (overviewMontageNote) {
        if (data.montage_note) {
          overviewMontageNote.style.display = 'block';
          overviewMontageNote.textContent = data.montage_note;
        } else {
          overviewMontageNote.style.display = 'none';
          overviewMontageNote.textContent = '';
        }
      }

      const dates = data.dates || [];
      if (!dates.length) {
        if (overviewEmptyEl) {
          overviewEmptyEl.style.display = 'block';
          overviewEmptyEl.textContent =
            data.message ||
            'No patient-level PLV NPZ found. Run Step 5c (scripts/009_aggregate_plv.py) for this patient.';
        }
        if (overviewTableEl) overviewTableEl.innerHTML = '';
        setOverviewToolsEnabled(false);
        return;
      }

      if (overviewEmptyEl) overviewEmptyEl.style.display = 'none';
      renderOverviewGrid(data);
      setOverviewToolsEnabled(true);
      scheduleFit();
    } catch (err) {
      if (err && /** @type {any} */ (err).name === 'AbortError') return;
      overviewPayload = null;
      if (overviewEmptyEl) {
        overviewEmptyEl.style.display = 'block';
        overviewEmptyEl.textContent =
          err instanceof Error ? err.message : 'Failed to load daily PLV overview.';
      }
      if (overviewTableEl) overviewTableEl.innerHTML = '';
      setOverviewToolsEnabled(false);
    }
  }

  function loadPage() {
    loadSingle();
    if (isOverviewOpen()) {
      loadOverview();
    }
  }

  if (patientSelect) {
    patientSelect.addEventListener('change', () => {
      const pid = patientSelect.value;
      const url = new URL(window.location.href);
      if (pid) {
        url.searchParams.set('patient_id', pid);
      } else {
        url.searchParams.delete('patient_id');
      }
      window.location.href = url.pathname + url.search;
    });
  }

  if (overviewOpenBtn) {
    overviewOpenBtn.addEventListener('click', () => openOverviewModal());
  }
  if (overviewCloseBtn) {
    overviewCloseBtn.addEventListener('click', () => closeOverviewModal());
  }
  if (overviewModalEl) {
    overviewModalEl.addEventListener('click', (event) => {
      if (event.target === overviewModalEl) closeOverviewModal();
    });
  }
  if (epochSelect) {
    epochSelect.addEventListener('change', () => {
      updateEpochNote();
      loadPage();
    });
  }
  if (bandSelect) {
    bandSelect.addEventListener('change', () => loadSingle());
  }
  if (metricSelect) {
    metricSelect.addEventListener('change', () => loadSingle());
  }
  if (despikedCheckbox) {
    despikedCheckbox.addEventListener('change', () => loadPage());
  }

  document.querySelectorAll('input[name="plv-bin"]').forEach((input) => {
    input.addEventListener('change', () => {
      syncBinSplitToUrl();
      loadPage();
    });
  });
  document.querySelectorAll('input[name="plv-split"]').forEach((input) => {
    input.addEventListener('change', () => {
      updateSplitNote();
      syncBinSplitToUrl();
      loadSingle();
    });
  });

  if (zoomInput) {
    zoomInput.addEventListener('input', () => setZoomFactor(zoomInput.value));
  }
  if (zoomFitBtn) {
    zoomFitBtn.addEventListener('click', () => {
      zoomFactor = 1;
      computeFitSize();
      setZoomFactor(1);
    });
  }

  if (downloadHtmlBtn) {
    downloadHtmlBtn.addEventListener('click', () => downloadOverviewHtml());
  }
  if (downloadPngBtn) {
    downloadPngBtn.addEventListener('click', () => downloadOverviewPng());
  }

  if (modalCloseBtn) {
    modalCloseBtn.addEventListener('click', () => closeEnlargeModal());
  }
  if (modalEl) {
    modalEl.addEventListener('click', (event) => {
      if (event.target === modalEl) closeEnlargeModal();
    });
  }
  document.addEventListener('keydown', (event) => {
    if (event.key !== 'Escape') return;
    if (isEnlargeOpen()) {
      closeEnlargeModal();
      return;
    }
    if (isOverviewOpen()) closeOverviewModal();
  });
  window.addEventListener('resize', () => {
    if (isOverviewOpen()) {
      computeFitSize();
    }
  });

  updateEpochNote();
  initBinSplitFromUrl();
  loadSingle();
  if (overviewFromUrl()) openOverviewModal();
});
