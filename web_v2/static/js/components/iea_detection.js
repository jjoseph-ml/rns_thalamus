// @ts-check

/** @typedef {import('../vendor/plotly.min.js')} PlotlyType */
// @ts-ignore
const Plotly = window.Plotly;

(function() {
  const btn = /** @type {HTMLButtonElement} */ (document.getElementById('iea-detect-btn'));
  const patientSelect = /** @type {HTMLSelectElement} */ (document.getElementById('iea-patient'));
  const windowSelect = /** @type {HTMLSelectElement} */ (document.getElementById('iea-window'));
  const triggerTypeSelect = /** @type {HTMLSelectElement} */ (document.getElementById('iea-trigger-type'));
  const zWindowSelect = /** @type {HTMLSelectElement} */ (document.getElementById('iea-z-window'));
  const excludeStimCheckbox = /** @type {HTMLInputElement} */ (document.getElementById('iea-exclude-stim'));
  const zDistBtn = /** @type {HTMLButtonElement} */ (document.getElementById('iea-z-distribution-btn'));
  
  const statusEl = document.getElementById('iea-status');
  const resultsWrap = document.getElementById('iea-results-wrap');
  const tbody = document.getElementById('iea-results-tbody');
  const ieaTable = /** @type {HTMLTableElement} */ (document.getElementById('iea-results-table'));

  const zDistOverlay = document.getElementById('iea-z-distribution-overlay');
  const zDistModal = document.getElementById('iea-z-distribution-modal');
  const zDistCloseBtn = document.getElementById('iea-z-distribution-close-btn');
  const zDistPlotContainer = document.getElementById('iea-z-distribution-plot-container');
  const zDistLoading = document.getElementById('iea-z-distribution-loading');
  const zDistError = document.getElementById('iea-z-distribution-error');
  const zDistModalTitle = document.getElementById('iea-z-distribution-modal-title');
  const zDistSummary = document.getElementById('iea-z-distribution-summary');
  
  const zDistViewFullRadio = /** @type {HTMLInputElement} */ (document.getElementById('iea-z-dist-view-full'));
  const zDistViewTailRadio = /** @type {HTMLInputElement} */ (document.getElementById('iea-z-dist-view-tail'));

  let triggerTypesAbortController = null;
  let triggerTypesReqSeq = 0;
  let sortCol = -1;
  let sortDir = 1;
  let zDistHistogramData = null;
  let zDistView = 'full'; // 'full' | 'tail'

  if (zDistViewTailRadio && zDistViewTailRadio.checked) {
      zDistView = 'tail';
  }

  function openZDistributionModal() {
    if (zDistOverlay) zDistOverlay.classList.add('is-open');
    if (zDistModal) zDistModal.classList.add('is-open');
    if (zDistOverlay) zDistOverlay.setAttribute('aria-hidden', 'false');
  }

  function closeZDistributionModal() {
    if (zDistOverlay) zDistOverlay.classList.remove('is-open');
    if (zDistModal) zDistModal.classList.remove('is-open');
    if (zDistOverlay) zDistOverlay.setAttribute('aria-hidden', 'true');
  }

  function renderZHistogram(data) {
    if (!zDistPlotContainer || typeof Plotly === 'undefined' || !data.bin_edges || !data.counts) return;
    const edges = data.bin_edges;
    const counts = data.counts;

    const fmtEdge = (x) => {
      if (typeof x !== 'number') return String(x);
      const s = x.toString();
      return s.endsWith('.0') ? s.slice(0, -2) : s;
    };
    const formatBinLabel = (lo, hi) => {
      if (hi >= 1e9) return fmtEdge(lo) + '+';
      return fmtEdge(lo) + ' – ' + fmtEdge(hi);
    };
    const formatCountShort = (n) => {
      if (n == null || !isFinite(n)) return '—';
      if (n >= 1e9) return (n / 1e9).toFixed(2) + 'B';
      if (n >= 1e6) return (n / 1e6).toFixed(2) + 'M';
      if (n >= 1e3) return (n / 1e3).toFixed(1) + 'k';
      return String(Math.round(n));
    };

    let z99BinIdx = null;
    let z99ZCenter = null;
    const z99CcdfTarget = 1e-4;

    const indices = [];
    for (let i = 0; i < counts.length; i++) {
      const lo = edges[i];
      if (zDistView === 'tail' && lo < 3) continue;
      indices.push(i);
    }

    const labels = [];
    const yRaw = [];
    const binIndexToLabel = {};
    for (let j = 0; j < indices.length; j++) {
      const idx = indices[j];
      const lo = edges[idx];
      const hi = edges[idx + 1];
      const label = formatBinLabel(lo, hi);
      labels.push(label);
      yRaw.push(counts[idx]);
      binIndexToLabel[idx] = label;
    }

    let anyPositive = false;
    for (let k = 0; k < yRaw.length; k++) {
      if (yRaw[k] > 0) { anyPositive = true; break; }
    }
    const y = [];
    for (let m = 0; m < yRaw.length; m++) {
      if (!anyPositive) y.push(yRaw[m] || 0);
      else y.push(yRaw[m] > 0 ? yRaw[m] : null);
    }

    const total = counts.reduce((a, b) => a + (b || 0), 0);

    let kneeBinIdx = null;
    let kneeZCenter = null;
    if (total > 0) {
      const centers = [];
      for (let ci = 0; ci < edges.length - 1; ci++) {
        centers.push((edges[ci] + edges[ci + 1]) / 2);
      }
      const ccdfFromEnd = new Array(counts.length);
      let running = 0;
      for (let ri = counts.length - 1; ri >= 0; ri--) {
        running += (counts[ri] || 0);
        ccdfFromEnd[ri] = running / total;
      }

      for (let zi = 0; zi < counts.length; zi++) {
        const hiZ = edges[zi + 1];
        if (hiZ >= 1e9) continue;
        if (ccdfFromEnd[zi] <= z99CcdfTarget) {
          z99BinIdx = zi;
          z99ZCenter = centers[zi];
          break;
        }
      }

      const tailPoints = [];
      for (let pi = 0; pi < counts.length; pi++) {
        const lo = edges[pi];
        const hi = edges[pi + 1];
        if (lo < 3) continue;
        if (hi >= 1e9) continue;
        const ccdf = ccdfFromEnd[pi];
        if (ccdf <= 0) continue;
        const yLog = Math.log(ccdf) / Math.LN10;
        tailPoints.push({ binIdx: pi, x: centers[pi], y: yLog });
      }
      if (tailPoints.length >= 3) {
        const p0 = tailPoints[0];
        const p1 = tailPoints[tailPoints.length - 1];
        const x0 = p0.x, y0 = p0.y;
        const x1 = p1.x, y1 = p1.y;

        let den = Math.sqrt(Math.pow(y1 - y0, 2) + Math.pow(x1 - x0, 2));
        if (den === 0) den = 1e-12;

        let bestDist = -1;
        let bestPt = tailPoints[0];
        for (let tj = 0; tj < tailPoints.length; tj++) {
          const pt = tailPoints[tj];
          const num = Math.abs((y1 - y0) * pt.x - (x1 - x0) * pt.y + x1 * y0 - y1 * x0);
          const dist = num / den;
          if (dist > bestDist) {
            bestDist = dist;
            bestPt = pt;
          }
        }
        kneeBinIdx = bestPt.binIdx;
        kneeZCenter = bestPt.x;
      }
    }

    if (zDistSummary) {
      if (total > 0) {
        const sumAbove = (th) => {
          let s = 0;
          for (let i2 = 0; i2 < counts.length; i2++) {
            if (edges[i2] >= th) s += (counts[i2] || 0);
          }
          return s;
        };
        const s3 = sumAbove(3);
        const s5 = sumAbove(5);
        const s10 = sumAbove(10);
        const p3 = 100 * s3 / total;
        const p5 = 100 * s5 / total;
        const p10 = 100 * s10 / total;
        zDistSummary.style.display = 'block';
        zDistSummary.textContent =
          `Share of z(t) with z>=3: ${p3.toFixed(2)}% (${formatCountShort(s3)}); ` +
          `z>=5: ${p5.toFixed(2)}% (${formatCountShort(s5)}); ` +
          `z>=10: ${p10.toFixed(2)}% (${formatCountShort(s10)}).`;
      } else {
        zDistSummary.style.display = 'none';
      }
    }

    const shapes = [];
    const annotations = [];
    const kneeLabel = kneeBinIdx != null ? binIndexToLabel[kneeBinIdx] : null;
    if (kneeLabel) {
      shapes.push({
        type: 'line', xref: 'x', yref: 'paper', x0: kneeLabel, x1: kneeLabel, y0: 0, y1: 1,
        line: { color: '#ef4444', width: 2, dash: 'dash' }
      });
      annotations.push({
        xref: 'x', yref: 'paper', x: kneeLabel, y: 1.05, xanchor: 'left', showarrow: false,
        text: 'Knee (events of interest) ~ ' + (kneeZCenter != null ? kneeZCenter.toFixed(2) : '—'),
        font: { size: 10, color: '#ef4444' }
      });
    }
    const z99Label = z99BinIdx != null ? binIndexToLabel[z99BinIdx] : null;
    if (z99Label) {
      shapes.push({
        type: 'line', xref: 'x', yref: 'paper', x0: z99Label, x1: z99Label, y0: 0, y1: 1,
        line: { color: '#10b981', width: 2, dash: 'dot' }
      });
      annotations.push({
        xref: 'x', yref: 'paper', x: z99Label, y: 1.01, xanchor: 'right', showarrow: false,
        text: 'z99.99 ~ ' + (z99ZCenter != null ? z99ZCenter.toFixed(2) : '—'),
        font: { size: 10, color: '#10b981' }
      });
    }

    const trace = { x: labels, y: y, type: 'bar', marker: { color: '#0284c7' } };
    const layout = {
      xaxis: { title: 'z (bin range)', automargin: true, linecolor: '#cbd5e1' },
      yaxis: { title: 'Count', type: anyPositive ? 'log' : 'linear', linecolor: '#cbd5e1', gridcolor: '#f1f5f9' },
      margin: { t: 30, b: 60, l: 60, r: 20 },
      showlegend: false,
      shapes: shapes,
      annotations: annotations,
      plot_bgcolor: '#ffffff',
      paper_bgcolor: 'transparent'
    };
    Plotly.newPlot(zDistPlotContainer, [trace], layout, { responsive: true });
  }

  function loadZDistribution() {
    const patientId = patientSelect ? patientSelect.value.trim() : '';
    if (!patientId) return;
    
    if (zDistLoading) zDistLoading.style.display = 'block';
    if (zDistError) zDistError.style.display = 'none';
    if (zDistPlotContainer) zDistPlotContainer.innerHTML = '';
    if (zDistModalTitle) zDistModalTitle.textContent = `Z Distribution Histogram - Patient ${patientId}`;
    
    openZDistributionModal();
    
    const windowSec = windowSelect ? windowSelect.value : '0.04';
    const zWindowSec = zWindowSelect ? zWindowSelect.value : '0';
    const triggerType = triggerTypeSelect ? triggerTypeSelect.value.trim() : '';
    const excludeStim = excludeStimCheckbox && excludeStimCheckbox.checked;
    
    let url = `/api/iea-detection/z-histogram?patient_id=${encodeURIComponent(patientId)}&window_sec=${encodeURIComponent(windowSec)}&z_window_sec=${encodeURIComponent(zWindowSec)}`;
    if (triggerType) url += `&trigger_type=${encodeURIComponent(triggerType)}`;
    if (excludeStim) url += '&exclude_stim=1';
    
    fetch(url)
      .then(res => {
        if (!res.ok) throw new Error('Request failed');
        return res.json();
      })
      .then(data => {
        if (zDistLoading) zDistLoading.style.display = 'none';
        zDistHistogramData = data;
        renderZHistogram(data);
      })
      .catch(() => {
        if (zDistLoading) zDistLoading.style.display = 'none';
        if (zDistError) zDistError.style.display = 'block';
      });
  }

  if (zDistBtn) zDistBtn.addEventListener('click', loadZDistribution);
  if (zDistCloseBtn) zDistCloseBtn.addEventListener('click', closeZDistributionModal);
  if (zDistOverlay) zDistOverlay.addEventListener('click', (e) => { if (e.target === zDistOverlay) closeZDistributionModal(); });

  function handleZDistViewChange() {
    if (zDistViewTailRadio && zDistViewTailRadio.checked) zDistView = 'tail';
    else zDistView = 'full';
    if (zDistHistogramData) renderZHistogram(zDistHistogramData);
  }
  if (zDistViewFullRadio) zDistViewFullRadio.addEventListener('change', handleZDistViewChange);
  if (zDistViewTailRadio) zDistViewTailRadio.addEventListener('change', handleZDistViewChange);

  // Table sorting helpers
  function getCellSortValue(row, colIndex) {
    const cell = row.cells[colIndex];
    if (!cell) return '';
    if (colIndex === 11) { // Link col
      const a = cell.querySelector('a');
      return a ? (a.getAttribute('href') || a.textContent || '').trim() : (cell.textContent || '').trim();
    }
    const text = (cell.textContent || '').trim();
    // Channels is string, index is 0, rest are numeric floats/counts
    if ((colIndex >= 3 && colIndex <= 10 && colIndex !== 4)) {
      const num = parseFloat(text.replace(/\s*s$/, ''));
      return isNaN(num) ? null : num;
    }
    return text;
  }

  function sortTableByColumn(colIndex, dir) {
    if (!tbody) return;
    const rows = Array.from(tbody.querySelectorAll('tr'));
    if (rows.length === 0) return;
    const numeric = (colIndex >= 3 && colIndex <= 10 && colIndex !== 4);
    
    rows.sort((a, b) => {
      let va = getCellSortValue(a, colIndex);
      let vb = getCellSortValue(b, colIndex);
      let c;
      if (numeric) {
        if (va == null && vb == null) c = 0;
        else if (va == null) c = 1;
        else if (vb == null) c = -1;
        else c = va < vb ? -1 : va > vb ? 1 : 0;
      } else {
        c = String(va).localeCompare(String(vb));
      }
      return c * dir;
    });
    
    rows.forEach((tr, i) => {
      tr.className = 'iea-row-group-' + (i % 2);
      if (tr.cells[0]) tr.cells[0].textContent = String(i + 1);
      tbody.appendChild(tr);
    });
  }

  function updateSortIndicators() {
    const headers = ieaTable ? ieaTable.querySelectorAll('thead th.iea-th-sortable') : [];
    headers.forEach((th) => {
      const span = th.querySelector('.iea-sort-indicator');
      if (!span) return;
      const dc = parseInt(th.getAttribute('data-col') || '', 10);
      if (dc === sortCol) {
        span.textContent = sortDir === 1 ? '▲' : '▼';
        span.style.visibility = 'visible';
      } else {
        span.textContent = '';
        span.style.visibility = 'hidden';
      }
    });
  }

  if (ieaTable) {
    ieaTable.addEventListener('click', (ev) => {
      // @ts-ignore
      const th = ev.target && ev.target.closest && ev.target.closest('th.iea-th-sortable');
      if (!th) return;
      const col = parseInt(th.getAttribute('data-col'), 10);
      if (isNaN(col) || col < 0) return;
      if (sortCol === col) sortDir = -sortDir;
      else { sortCol = col; sortDir = 1; }
      sortTableByColumn(sortCol, sortDir);
      updateSortIndicators();
    });
  }

  function setStatus(text) {
    if (!statusEl) return;
    statusEl.textContent = text;
    statusEl.style.display = text ? 'block' : 'none';
  }

  function loadTriggerTypes() {
    triggerTypesReqSeq += 1;
    const seq = triggerTypesReqSeq;
    if (triggerTypesAbortController) {
      // @ts-ignore
      triggerTypesAbortController.abort();
      triggerTypesAbortController = null;
    }
    const patientId = (patientSelect.value || '').trim();
    triggerTypeSelect.innerHTML = '<option value="">All Triggers</option>';
    if (!patientId) {
      triggerTypeSelect.disabled = false;
      triggerTypeSelect.removeAttribute('aria-busy');
      return;
    }
    
    triggerTypesAbortController = new AbortController();
    triggerTypeSelect.disabled = true;
    triggerTypeSelect.setAttribute('aria-busy', 'true');
    
    fetch(`/api/iea-detection/trigger-types?patient_id=${encodeURIComponent(patientId)}`, {
      signal: triggerTypesAbortController.signal
    })
      .then(res => res.ok ? res.json() : [])
      .then(types => {
        types.forEach(t => {
          const opt = document.createElement('option');
          opt.value = t;
          opt.textContent = t;
          triggerTypeSelect.appendChild(opt);
        });
        const options = triggerTypeSelect.querySelectorAll('option');
        let scheduledOption = null;
        options.forEach(opt => {
          if (scheduledOption) return;
          const valueText = (opt.value || '').trim().toLowerCase();
          const labelText = (opt.textContent || '').trim().toLowerCase();
          if (valueText === 'scheduled' || labelText === 'scheduled') {
            scheduledOption = opt;
          }
        });
        if (scheduledOption) triggerTypeSelect.value = scheduledOption.value;
      })
      .catch((err) => {
        if (err && err.name === 'AbortError') return;
      })
      .finally(() => {
        if (seq !== triggerTypesReqSeq) return;
        triggerTypeSelect.disabled = false;
        triggerTypeSelect.removeAttribute('aria-busy');
        triggerTypesAbortController = null;
      });
  }

  if (patientSelect) {
    patientSelect.addEventListener('change', () => {
      loadTriggerTypes();
    });
    if (patientSelect.value) {
      loadTriggerTypes();
    }
  }

  if (btn) {
    btn.addEventListener('click', () => {
      const patientId = (patientSelect.value || '').trim();
      if (!patientId) {
        setStatus('Please select a patient.');
        return;
      }
      const windowSec = windowSelect.value || '0.04';
      const triggerType = (triggerTypeSelect.value || '').trim();
      
      btn.disabled = true;
      if (zDistBtn) zDistBtn.disabled = true;
      setStatus('Running line envelope scans on active sessions...');
      
      if (resultsWrap) resultsWrap.style.display = 'none';
      if (tbody) tbody.innerHTML = '';
      
      const countEl = document.getElementById('iea-results-count');
      if (countEl) countEl.textContent = '';

      const zWindow = zWindowSelect ? zWindowSelect.value : '0';
      const excludeStim = excludeStimCheckbox && excludeStimCheckbox.checked;
      
      let url = `/api/iea-detection/run?patient_id=${encodeURIComponent(patientId)}&window_sec=${encodeURIComponent(windowSec)}&z_window_sec=${encodeURIComponent(zWindow)}`;
      if (triggerType) url += `&trigger_type=${encodeURIComponent(triggerType)}`;
      if (excludeStim) url += '&exclude_stim=1';
      
      fetch(url)
        .then(res => {
          if (!res.ok) throw new Error('Request failed');
          return res.json();
        })
        .then(results => {
          setStatus('');
          if (!results || results.length === 0) {
            setStatus('No sessions processed matching selected filters.');
            return;
          }
          let rowIndex = 1;
          results.forEach(session => {
            let sessionLabel = session.session_id;
            if (session.filename) sessionLabel += ' – ' + session.filename;
            const trigger = session.trigger != null ? String(session.trigger) : '—';
            const dur = session.duration_sec;
            const durationStr = (dur != null && !isNaN(Number(dur))) ? Number(dur).toFixed(1) + ' s' : '—';
            const lineLengthBase = `/patient/${encodeURIComponent(patientId)}/session/${session.session_id}/line-length`;
            
            const channels = session.channels || [];
            if (!channels.length) return;
            
            let representative = channels[0];
            let bestMaxZ = representative != null && representative.max_z != null && isFinite(representative.max_z)
              ? Number(representative.max_z)
              : Number.NEGATIVE_INFINITY;
              
            channels.forEach(ch => {
              if (ch == null || ch.max_z == null || !isFinite(ch.max_z)) return;
              const z = Number(ch.max_z);
              if (z > bestMaxZ) {
                representative = ch;
                bestMaxZ = z;
              }
            });
            
            const ch = representative;
            let linkPath = lineLengthBase;
            if (ch.max_z_time != null && isFinite(ch.max_z_time)) {
              linkPath += `?channel=${encodeURIComponent(ch.channel_name || '')}&max_z_time=${encodeURIComponent(String(ch.max_z_time))}`;
            }
            
            const tr = document.createElement('tr');
            tr.className = 'iea-row-group-' + (rowIndex % 2);
            const baseLl = ch.base_ll != null ? Number(ch.base_ll).toFixed(4) : '—';
            const baseStd = ch.base_std != null && isFinite(ch.base_std) ? Number(ch.base_std).toFixed(4) : '—';
            const maxLl = ch.max_ll != null ? Number(ch.max_ll).toFixed(4) : '—';
            const maxZ = ch.max_z != null && isFinite(ch.max_z) ? Number(ch.max_z).toFixed(3) : '—';
            const maxZTime = ch.max_z_time != null && isFinite(ch.max_z_time) ? Number(ch.max_z_time).toFixed(2) + ' s' : '—';
            const bm = session.bookmark_event_count;
            const bmNum = bm != null && isFinite(Number(bm)) ? Math.max(0, Math.floor(Number(bm))) : 0;
            const ev10 = session.events_above_10_count;
            const ev10Num = ev10 != null && isFinite(Number(ev10)) ? Math.max(0, Math.floor(Number(ev10))) : 0;
            const bmStr = `${bmNum} / ${ev10Num}`;
            
            tr.innerHTML =
              `<td>${rowIndex}</td>` +
              `<td>${escapeHtml(String(sessionLabel))}</td>` +
              `<td>${escapeHtml(trigger)}</td>` +
              `<td>${escapeHtml(durationStr)}</td>` +
              `<td>${escapeHtml(String(ch.channel_name || '—'))}</td>` +
              `<td>${escapeHtml(String(baseLl))}</td>` +
              `<td>${escapeHtml(String(baseStd))}</td>` +
              `<td>${escapeHtml(String(maxLl))}</td>` +
              `<td>${escapeHtml(String(maxZ))}</td>` +
              `<td>${escapeHtml(String(maxZTime))}</td>` +
              `<td>${escapeHtml(bmStr)}</td>` +
              `<td><a href="${escapeAttr(linkPath)}" target="_blank" class="btn btn-secondary" style="padding: 0.15rem 0.45rem; font-size: 0.75rem;">Plotter</a></td>`;
              
            if (tbody) tbody.appendChild(tr);
            rowIndex++;
          });
          
          sortCol = 8;
          sortDir = -1;
          sortTableByColumn(8, -1);
          updateSortIndicators();
          
          const rowCount = tbody ? tbody.querySelectorAll('tr').length : 0;
          const countEl = document.getElementById('iea-results-count');
          if (countEl) {
            countEl.textContent = `Processed Sessions (${rowCount} total)`;
          }
          if (resultsWrap) resultsWrap.style.display = 'block';
        })
        .catch(err => {
          console.error(err);
          setStatus('IEA detection process run failed.');
        })
        .finally(() => {
          btn.disabled = false;
          if (zDistBtn) zDistBtn.disabled = false;
        });
    });
  }

  function escapeHtml(s) {
    const div = document.createElement('div');
    div.textContent = s;
    return div.innerHTML;
  }
  
  function escapeAttr(s) {
    return s.replace(/&/g, '&amp;').replace(/"/g, '&quot;').replace(/'/g, '&#39;').replace(/</g, '&lt;').replace(/>/g, '&gt;');
  }
})();
