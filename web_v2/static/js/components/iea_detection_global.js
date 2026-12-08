// @ts-check
/**
 * Global IEA Detection client code.
 */

document.addEventListener('DOMContentLoaded', () => {
  const btn = /** @type {HTMLButtonElement} */ (document.getElementById('iea-global-detect-btn'));
  const patientSelect = /** @type {HTMLSelectElement} */ (document.getElementById('iea-global-patient'));
  const windowSelect = /** @type {HTMLSelectElement} */ (document.getElementById('iea-global-window'));
  const triggerTypeSelect = /** @type {HTMLSelectElement} */ (document.getElementById('iea-global-trigger-type'));
  let triggerTypesAbortController = null;
  let triggerTypesReqSeq = 0;
  const statusEl = document.getElementById('iea-global-status');
  const resultsWrap = document.getElementById('iea-global-results-wrap');
  const tbody = document.getElementById('iea-global-results-tbody');
  const ieaTable = document.getElementById('iea-global-results-table');
  let sortCol = -1;
  let sortDir = 1;

  const _ieaSelectMeasure = document.createElement('span');
  
  /**
   * @param {HTMLSelectElement} sel
   */
  function fitIeaControlSelectWidth(sel) {
    if (!sel || sel.tagName !== 'SELECT') return;
    const opt = sel.options[sel.selectedIndex];
    let text = opt ? String(opt.textContent || opt.text || '').trim() : '';
    if (!text) text = '\u00a0';
    const cs = window.getComputedStyle(sel);
    _ieaSelectMeasure.style.cssText = 'position:absolute;left:-9999px;top:-9999px;white-space:nowrap;pointer-events:none;visibility:hidden;margin:0;border:0;padding:0';
    _ieaSelectMeasure.style.font = cs.font;
    _ieaSelectMeasure.style.fontSize = cs.fontSize;
    _ieaSelectMeasure.style.fontFamily = cs.fontFamily;
    _ieaSelectMeasure.style.fontWeight = cs.fontWeight;
    _ieaSelectMeasure.style.letterSpacing = cs.letterSpacing;
    _ieaSelectMeasure.textContent = text;
    if (!_ieaSelectMeasure.parentNode) document.body.appendChild(_ieaSelectMeasure);
    const textW = _ieaSelectMeasure.getBoundingClientRect().width;
    const pl = parseFloat(cs.paddingLeft) || 0;
    const pr = parseFloat(cs.paddingRight) || 0;
    const bl = parseFloat(cs.borderLeftWidth) || 0;
    const br = parseFloat(cs.borderRightWidth) || 0;
    const nativeChrome = 40;
    const minW = 48;
    const w = Math.max(minW, Math.ceil(textW + pl + pr + bl + br + nativeChrome));
    sel.style.width = w + 'px';
    sel.style.maxWidth = '100%';
    function bumpToScrollWidth() {
      const sw = sel.scrollWidth;
      const cw = sel.clientWidth;
      if (sw > cw + 1) {
        const cur = parseFloat(sel.style.width) || cw;
        sel.style.width = Math.ceil(cur + (sw - cw) + 4) + 'px';
      }
    }
    requestAnimationFrame(function() {
      bumpToScrollWidth();
      requestAnimationFrame(bumpToScrollWidth);
    });
  }
  
  function fitAllIeaControlSelects() {
    fitIeaControlSelectWidth(patientSelect);
    fitIeaControlSelectWidth(windowSelect);
    fitIeaControlSelectWidth(triggerTypeSelect);
  }

  /**
   * @param {HTMLTableRowElement} row
   * @param {number} colIndex
   */
  function getCellSortValue(row, colIndex) {
    const cell = row.cells[colIndex];
    if (!cell) return '';
    if (colIndex === 9) { // Link column in global v2 layout (column index 9 is "Link" when z columns are hidden, else 12 in legacy)
      const a = cell.querySelector('a');
      return a ? (a.getAttribute('href') || a.textContent || '').trim() : (cell.textContent || '').trim();
    }
    const text = (cell.textContent || '').trim();
    if (colIndex >= 2 && colIndex <= 8) {
      const num = parseFloat(text.replace(/\s*s$/, ''));
      return isNaN(num) ? null : num;
    }
    return text;
  }

  /**
   * @param {number} colIndex
   * @param {number} dir
   */
  function sortTableByColumn(colIndex, dir) {
    if (!tbody) return;
    const rows = Array.prototype.slice.call(tbody.querySelectorAll('tr'));
    if (rows.length === 0) return;
    const numeric = colIndex >= 2 && colIndex <= 8;
    rows.sort(function(a, b) {
      const va = getCellSortValue(a, colIndex);
      const vb = getCellSortValue(b, colIndex);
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
    rows.forEach(function(tr, i) {
      tr.className = 'iea-row-group-' + (Math.floor(i / 4) % 2);
      tbody.appendChild(tr);
    });
  }

  function updateSortIndicators() {
    const headers = ieaTable ? ieaTable.querySelectorAll('thead th.iea-th-sortable') : [];
    headers.forEach(function(th) {
      const col = parseInt(th.getAttribute('data-col') || '-1', 10);
      const span = th.querySelector('.iea-sort-indicator');
      if (!span) return;
      if (col === sortCol) {
        span.textContent = sortDir === 1 ? '\u25b2' : '\u25bc';
        span.style.visibility = 'visible';
      } else {
        span.textContent = '';
        span.style.visibility = 'hidden';
      }
    });
  }

  if (ieaTable) {
    ieaTable.addEventListener('click', function(ev) {
      const target = /** @type {HTMLElement} */ (ev.target);
      const th = target && target.closest && target.closest('th.iea-th-sortable');
      if (!th) return;
      const col = parseInt(th.getAttribute('data-col') || '-1', 10);
      if (isNaN(col) || col < 0) return;
      if (sortCol === col) sortDir = -sortDir;
      else { sortCol = col; sortDir = 1; }
      sortTableByColumn(sortCol, sortDir);
      updateSortIndicators();
    });
  }

  /**
   * @param {string} text
   */
  function setStatus(text) {
    if (statusEl) {
      statusEl.textContent = text;
      statusEl.style.display = text ? 'block' : 'none';
    }
  }

  function loadTriggerTypes() {
    triggerTypesReqSeq += 1;
    const seq = triggerTypesReqSeq;
    if (triggerTypesAbortController) {
      triggerTypesAbortController.abort();
      triggerTypesAbortController = null;
    }
    const patientId = (patientSelect.value || '').trim();
    triggerTypeSelect.innerHTML = '<option value="">All Triggers</option>';
    if (!patientId) {
      triggerTypeSelect.disabled = false;
      triggerTypeSelect.removeAttribute('aria-busy');
      fitAllIeaControlSelects();
      return;
    }
    triggerTypesAbortController = new AbortController();
    triggerTypeSelect.disabled = true;
    triggerTypeSelect.setAttribute('aria-busy', 'true');
    fetch('/api/iea-detection/trigger-types?patient_id=' + encodeURIComponent(patientId), {
      signal: triggerTypesAbortController.signal
    })
      .then(function(res) { return res.ok ? res.json() : []; })
      .then(function(types) {
        types.forEach(function(t) {
          const opt = document.createElement('option');
          opt.value = t;
          opt.textContent = t;
          triggerTypeSelect.appendChild(opt);
        });
      })
      .catch(function(err) {
        if (err && err.name === 'AbortError') return;
      })
      .finally(function() {
        if (seq !== triggerTypesReqSeq) return;
        triggerTypeSelect.disabled = false;
        triggerTypeSelect.removeAttribute('aria-busy');
        triggerTypesAbortController = null;
        fitAllIeaControlSelects();
      });
  }

  if (patientSelect) {
    patientSelect.addEventListener('change', function() {
      fitIeaControlSelectWidth(patientSelect);
      loadTriggerTypes();
    });
  }
  if (windowSelect) {
    windowSelect.addEventListener('change', function() { fitIeaControlSelectWidth(windowSelect); });
  }
  if (triggerTypeSelect) {
    triggerTypeSelect.addEventListener('change', function() { fitIeaControlSelectWidth(triggerTypeSelect); });
  }
  fitAllIeaControlSelects();
  if (patientSelect && (patientSelect.value || '').trim()) loadTriggerTypes();

  if (btn) {
    btn.addEventListener('click', function() {
      const patientId = (patientSelect.value || '').trim();
      if (!patientId) {
        setStatus('Please select a patient.');
        return;
      }
      const windowSec = windowSelect.value || '0.04';
      const triggerType = (triggerTypeSelect.value || '').trim();
      btn.disabled = true;
      setStatus('Running global patient-level detection...');
      if (resultsWrap) resultsWrap.style.display = 'none';
      if (tbody) tbody.innerHTML = '';
      const countEl = document.getElementById('iea-global-results-count');
      if (countEl) countEl.textContent = '';

      let url = '/iea-detection-global/run?patient_id=' + encodeURIComponent(patientId) + '&window_sec=' + encodeURIComponent(windowSec);
      if (triggerType) url += '&trigger_type=' + encodeURIComponent(triggerType);
      
      const excludeStimEl = /** @type {HTMLInputElement} */ (document.getElementById('iea-global-exclude-stim'));
      if (excludeStimEl && excludeStimEl.checked) url += '&exclude_stim=1';
      
      fetch(url)
        .then(function(res) {
          if (!res.ok) throw new Error('Request failed');
          return res.json();
        })
        .then(function(results) {
          setStatus('');
          if (!results || results.length === 0) {
            setStatus('No sessions processed.');
            return;
          }
          let rowIndex = 0;
          results.forEach(function(session) {
            let sessionLabel = session.session_id;
            if (session.filename) sessionLabel += ' – ' + session.filename;
            const trigger = session.trigger != null ? String(session.trigger) : '—';
            const dur = session.duration_sec;
            const durationStr = (dur != null && !isNaN(Number(dur))) ? Number(dur).toFixed(1) + ' s' : '—';
            const lineLengthBase = '/patient/' + encodeURIComponent(patientId) + '/session/' + session.session_id + '/line-length';
            
            (session.channels || []).forEach(function(ch) {
              let linkPath;
              if (ch.max_z_time != null && isFinite(ch.max_z_time)) {
                linkPath = lineLengthBase + '?channel=' + encodeURIComponent(ch.channel_name || '') + '&max_z_time=' + encodeURIComponent(String(ch.max_z_time)) + '&source=global';
              } else {
                linkPath = lineLengthBase + '?source=global';
              }
              const tr = document.createElement('tr');
              tr.className = 'iea-row-group-' + (Math.floor(rowIndex / 4) % 2);
              rowIndex++;
              const baseLl = ch.base_ll != null ? Number(ch.base_ll).toFixed(4) : '—';
              const baseStd = ch.base_std != null && isFinite(ch.base_std) ? Number(ch.base_std).toFixed(4) : '—';
              const maxLl = ch.max_ll != null ? Number(ch.max_ll).toFixed(4) : '—';
              const maxZ = ch.max_z != null && isFinite(ch.max_z) ? Number(ch.max_z).toFixed(3) : '—';
              const maxZTime = ch.max_z_time != null && isFinite(ch.max_z_time) ? Number(ch.max_z_time).toFixed(2) + ' s' : '—';
              
              tr.innerHTML =
                '<td>' + escapeHtml(String(sessionLabel)) + '</td>' +
                '<td>' + escapeHtml(trigger) + '</td>' +
                '<td>' + escapeHtml(durationStr) + '</td>' +
                '<td>' + escapeHtml(String(ch.channel_name || '—')) + '</td>' +
                '<td>' + escapeHtml(String(baseLl)) + '</td>' +
                '<td>' + escapeHtml(String(baseStd)) + '</td>' +
                '<td>' + escapeHtml(String(maxLl)) + '</td>' +
                '<td>' + escapeHtml(String(maxZ)) + '</td>' +
                '<td>' + escapeHtml(String(maxZTime)) + '</td>' +
                '<td><a href="' + escapeAttr(linkPath) + '" target="_blank" rel="noopener noreferrer">Line length</a></td>';
              if (tbody) tbody.appendChild(tr);
            });
          });
          sortCol = -1;
          updateSortIndicators();
          if (tbody) {
            const rowCount = tbody.querySelectorAll('tr').length;
            if (document.getElementById('iea-global-results-count')) {
              document.getElementById('iea-global-results-count').textContent = 'Showing ' + rowCount + ' records';
            }
          }
          if (resultsWrap) resultsWrap.style.display = 'block';
        })
        .catch(function() {
          setStatus('Error loading results.');
        })
        .finally(function() {
          btn.disabled = false;
        });
    });
  }

  /**
   * @param {string} s
   */
  function escapeHtml(s) {
    const div = document.createElement('div');
    div.textContent = s;
    return div.innerHTML;
  }
  
  /**
   * @param {string} s
   */
  function escapeAttr(s) {
    return s.replace(/&/g, '&amp;').replace(/"/g, '&quot;').replace(/'/g, '&#39;').replace(/</g, '&lt;').replace(/>/g, '&gt;');
  }
});
