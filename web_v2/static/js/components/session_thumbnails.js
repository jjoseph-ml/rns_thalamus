// @ts-check

/** @typedef {import('../vendor/plotly.min.js')} PlotlyType */
// @ts-ignore
const Plotly = window.Plotly;

(function() {
  const modal = document.getElementById('ecog-modal');
  const modalClose = document.getElementById('modal-close');
  const modalGain = /** @type {HTMLSelectElement} */ (document.getElementById('modal-gain'));
  const modalZoom = /** @type {HTMLSelectElement} */ (document.getElementById('modal-zoom'));
  const modalFullPageLink = /** @type {HTMLAnchorElement} */ (document.getElementById('modal-full-page-link'));
  const modalPrev = /** @type {HTMLButtonElement} */ (document.getElementById('modal-prev'));
  const modalNext = /** @type {HTMLButtonElement} */ (document.getElementById('modal-next'));
  const modalPlotlyContainer = document.getElementById('modal-plotly-container');
  const thumbLinks = Array.from(document.querySelectorAll('.thumb-link'));
  
  let currentThumbIndex = -1;
  let currentPatientId = '';
  let currentSessionId = '';
  let plotlyData = null;
  let viewStart = 0;
  let zoomSec = 30;

  function closeModal() {
    if (modal) {
      modal.classList.remove('is-open');
      modal.setAttribute('aria-hidden', 'true');
    }
  }

  if (modalClose) {
    modalClose.addEventListener('click', (e) => {
      e.preventDefault();
      e.stopPropagation();
      closeModal();
    });
  }

  if (modal) {
    modal.addEventListener('click', (e) => {
      if (e.target === modal) closeModal();
    });
  }

  function updateNavButtons() {
    if (modalPrev) modalPrev.disabled = currentThumbIndex <= 0;
    if (modalNext) modalNext.disabled = currentThumbIndex < 0 || currentThumbIndex >= thumbLinks.length - 1;
  }

  /**
   * @param {Element} link 
   * @param {number} index 
   */
  function openSessionFromLink(link, index) {
    currentThumbIndex = index;
    currentPatientId = link.getAttribute('data-patient-id') || '';
    currentSessionId = link.getAttribute('data-session-id') || '';
    const timestamp = link.getAttribute('data-timestamp');
    const modalTimestamp = document.getElementById('modal-timestamp');
    if (modalTimestamp) {
      modalTimestamp.textContent = timestamp || '';
    }
    viewStart = 0;
    zoomSec = 0;
    if (modalZoom) modalZoom.value = '';
    if (modalFullPageLink) modalFullPageLink.href = link.getAttribute('data-href') || '';
    updateNavButtons();
    loadAndPlotPlotly();
  }

  // Lazy loading image handler using IntersectionObserver
  const lazyThumbs = document.querySelectorAll('.lazy-thumb');
  if (lazyThumbs.length > 0) {
    const observer = new IntersectionObserver((entries) => {
      entries.forEach((entry) => {
        if (!entry.isIntersecting) return;
        const img = /** @type {HTMLImageElement} */ (entry.target);
        const src = img.getAttribute('data-src');
        if (src) {
          img.src = src;
          img.removeAttribute('data-src');
        }
        observer.unobserve(img);
      });
    }, { root: null, rootMargin: '100px', threshold: 0.01 });
    
    lazyThumbs.forEach((img) => observer.observe(img));
  }

  function getYHalf() {
    const g = modalGain ? parseFloat(modalGain.value) : 1.0;
    const gain = isNaN(g) || g <= 0 ? 1.0 : g;
    return 300 / gain;
  }

  function escapeHtml(s) {
    const div = document.createElement('div');
    div.textContent = s;
    return div.innerHTML;
  }

  function loadAndPlotPlotly() {
    if (!currentPatientId || !currentSessionId || !modalPlotlyContainer) return;
    const url = `/api/patient/${encodeURIComponent(currentPatientId)}/session/${currentSessionId}/ecog/data?max_points=5000`;
    modalPlotlyContainer.innerHTML = '<p style="padding: 1.5rem; text-align: center; color: var(--text-secondary);">Loading ECoG data waves...</p>';
    
    fetch(url)
      .then(r => r.ok ? r.json() : Promise.reject(r))
      .then(data => {
        plotlyData = data;
        renderPlotly(data);
      })
      .catch(err => {
        console.error("Plotly loading error:", err);
        if (modalPlotlyContainer) {
            modalPlotlyContainer.innerHTML = '<p style="padding: 1.5rem; text-align: center; color: var(--color-danger-text);">Failed to load ECoG session raw data.</p>';
        }
      });
  }

  /**
   * @param {any} data 
   */
  function renderPlotly(data) {
    if (!data || !data.channels || !data.times || !modalPlotlyContainer) return;
    const times = data.times;
    const channels = data.channels;
    const n = channels.length;
    const durationSec = data.duration_sec != null ? data.duration_sec : (times.length ? times[times.length - 1] - times[0] : 0);
    const yHalf = getYHalf();
    const traces = [];
    
    for (let i = 0; i < n; i++) {
      const y = channels[i].data.map((/** @type {number} */ v) => (v / yHalf) * 100);
      traces.push({
        x: times,
        y: y,
        type: 'scatter',
        mode: 'lines',
        name: channels[i].name,
        line: { width: 0.9, color: '#0284c7' },
        xaxis: 'x',
        yaxis: 'y' + (i === 0 ? '' : (i + 1))
      });
    }
    
    const layout = { 
      margin: { t: 20, r: 40, b: 35, l: 70 }, 
      showlegend: false,
      plot_bgcolor: '#ffffff',
      paper_bgcolor: 'transparent'
    };

    const sliderLabelsCount = 5;
    const annotations = [];
    if (durationSec > 0) {
      for (let i = 0; i < sliderLabelsCount; i++) {
        const fraction = i / (sliderLabelsCount - 1);
        const secVal = fraction * durationSec;
        annotations.push({
          xref: 'paper',
          yref: 'paper',
          x: fraction,
          y: -0.01, // position below rangeslider
          text: secVal.toFixed(0) + 's',
          showarrow: false,
          xanchor: i === 0 ? 'left' : (i === sliderLabelsCount - 1 ? 'right' : 'center'),
          yanchor: 'top',
          font: { size: 10, color: '#475569', weight: 'bold' }
        });
      }
    }
    layout.annotations = annotations;
    
    const gap = 0.04;
    const domainMin = 0.14;
    const panelHeight = (1.0 - domainMin - (n - 1) * gap) / n;
    for (let i = 1; i <= n; i++) {
      const yax = 'yaxis' + (i === 1 ? '' : i);
      const domainTop = 1.0 - (i - 1) * (panelHeight + gap);
      const domainBottom = domainTop - panelHeight;
      layout[yax] = { 
        range: [-100, 100], 
        domain: [domainBottom, domainTop], 
        title: { text: channels[i - 1].name }, 
        tickvals: [-100, -50, 0, 50, 100], 
        ticktext: ['-100%', '-50%', '0%', '50%', '100%'], 
        zeroline: false,
        linecolor: '#cbd5e1',
        gridcolor: '#f1f5f9'
      };
    }
    
    const zoomVal = modalZoom ? modalZoom.value : '';
    const isCompleteView = zoomVal === '' || zoomVal === 'full';
    let rangeStart, rangeEnd;
    if (isCompleteView && durationSec > 0) {
      rangeStart = 0;
      rangeEnd = durationSec;
    } else {
      rangeStart = Math.max(0, Math.min(viewStart, durationSec));
      rangeEnd = durationSec > 0 ? Math.min(rangeStart + zoomSec, durationSec) : rangeStart + zoomSec;
    }
    
    layout.xaxis = {
      domain: [0, 1],
      title: '',
      anchor: 'y' + (n === 1 ? '' : n),
      range: [rangeStart, rangeEnd],
      linecolor: '#cbd5e1',
      gridcolor: '#f1f5f9',
      rangeslider: { visible: true, thickness: 0.04, bgcolor: '#f1f5f9', bordercolor: '#cbd5e1', borderwidth: 1 }
    };
    
    for (let i = 0; i < n; i++) {
      traces[i].xaxis = 'x';
      traces[i].yaxis = 'y' + (i === 0 ? '' : (i + 1));
    }
    
    Plotly.newPlot(modalPlotlyContainer, traces, layout, { responsive: true, scrollZoom: false });
    viewStart = 0;
    zoomSec = isCompleteView && durationSec > 0 ? durationSec : (parseInt(modalZoom.value, 10) || 30);
  }

  function updatePlotlyGain() {
    if (!plotlyData || !modalPlotlyContainer) return;
    const yHalf = getYHalf();
    const channels = plotlyData.channels;
    const yArrays = [];
    for (let i = 0; i < channels.length; i++) {
      yArrays.push(channels[i].data.map((/** @type {number} */ v) => (v / yHalf) * 100));
    }
    Plotly.restyle(modalPlotlyContainer, { y: yArrays });
  }

  function applyZoomFromDropdown() {
    if (!plotlyData || !modalPlotlyContainer) return;
    const durationSec = plotlyData.duration_sec != null ? plotlyData.duration_sec : 0;
    const zoomVal = modalZoom.value;
    const isCompleteView = zoomVal === '' || zoomVal === 'full';
    let start, end;
    if (isCompleteView && durationSec > 0) {
      start = 0;
      end = durationSec;
      zoomSec = durationSec;
    } else {
      zoomSec = parseInt(modalZoom.value, 10) || 30;
      start = viewStart;
      end = durationSec > 0 ? Math.min(viewStart + zoomSec, durationSec) : viewStart + zoomSec;
    }
    Plotly.relayout(modalPlotlyContainer, { 'xaxis.range': [start, end] });
  }

  // Bind click elements
  thumbLinks.forEach((link, index) => {
    link.addEventListener('click', (e) => {
      // Allow raw click on links if it's clicking on child elements that are buttons or anchor tags (like line length)
      if (e.target instanceof HTMLAnchorElement && e.target.classList.contains('btn')) {
          return;
      }
      e.preventDefault();
      if (modal) {
        modal.classList.add('is-open');
        modal.setAttribute('aria-hidden', 'false');
      }
      openSessionFromLink(link, index);
    });
  });

  if (modalPrev) {
    modalPrev.addEventListener('click', (e) => {
      e.preventDefault();
      if (currentThumbIndex > 0) {
        openSessionFromLink(thumbLinks[currentThumbIndex - 1], currentThumbIndex - 1);
      }
    });
  }

  if (modalNext) {
    modalNext.addEventListener('click', (e) => {
      e.preventDefault();
      if (currentThumbIndex >= 0 && currentThumbIndex < thumbLinks.length - 1) {
        openSessionFromLink(thumbLinks[currentThumbIndex + 1], currentThumbIndex + 1);
      }
    });
  }

  if (modalGain) modalGain.addEventListener('change', updatePlotlyGain);
  if (modalZoom) modalZoom.addEventListener('change', applyZoomFromDropdown);

  if (modalPlotlyContainer) {
    modalPlotlyContainer.addEventListener('plotly_relayout', (ev) => {
      // @ts-ignore
      const eventDetails = ev.detail || ev;
      let r = eventDetails['xaxis.range'] || (eventDetails['xaxis.range[0]'] != null && [eventDetails['xaxis.range[0]'], eventDetails['xaxis.range[1]']]);
      if (!r || !Array.isArray(r) || r.length < 2) return;
      
      let durationSec = (plotlyData && plotlyData.duration_sec != null) ? plotlyData.duration_sec : 0;
      if (durationSec <= 0 && plotlyData && plotlyData.times && plotlyData.times.length > 0) {
        durationSec = plotlyData.times[plotlyData.times.length - 1] - plotlyData.times[0];
      }
      
      const zoomVal = modalZoom ? modalZoom.value : '';
      let minSpan = (zoomVal && zoomVal !== '' && zoomVal !== 'full') ? (parseInt(zoomVal, 10) || 10) : 10;
      minSpan = Math.max(1, minSpan);
      if (durationSec > 0 && durationSec < minSpan) minSpan = durationSec;
      
      const span = r[1] - r[0];
      let start = r[0];
      let end = r[1];
      
      if (span < minSpan) {
        if (durationSec <= 0) {
          end = start + minSpan;
        } else {
          if (r[0] < minSpan) {
            start = 0;
            end = Math.min(minSpan, durationSec);
          } else if (r[1] > durationSec - minSpan) {
            end = durationSec;
            start = Math.max(0, durationSec - minSpan);
          } else {
            const half = (minSpan - span) / 2;
            start = Math.max(0, r[0] - half);
            end = start + minSpan;
            if (end > durationSec) {
              end = durationSec;
              start = Math.max(0, durationSec - minSpan);
            }
          }
        }
        viewStart = start;
        zoomSec = end - start;
        setTimeout(() => {
          Plotly.relayout(modalPlotlyContainer, { 'xaxis.range': [start, end] });
        }, 0);
      } else {
        viewStart = r[0];
        zoomSec = span;
      }
    });
  }

  document.addEventListener('keydown', (e) => {
    if (!modal || !modal.classList.contains('is-open')) return;
    
    // Ignore keypresses inside text inputs or dropdowns
    if (e.target instanceof HTMLInputElement || 
        e.target instanceof HTMLSelectElement || 
        e.target instanceof HTMLTextAreaElement) {
      return;
    }
    
    if (e.key === 'ArrowLeft' || e.key === 'ArrowRight') {
      if (!plotlyData || !modalPlotlyContainer) return;
      let durationSec = plotlyData.duration_sec != null ? plotlyData.duration_sec : 0;
      if (durationSec <= 0 && plotlyData.times && plotlyData.times.length > 0) {
        durationSec = plotlyData.times[plotlyData.times.length - 1] - plotlyData.times[0];
      }
      if (durationSec <= 0) return;
      
      // If we are showing the full width, we can't slide the window
      if (zoomSec <= 0 || zoomSec >= durationSec) return;
      
      e.preventDefault();
      const step = zoomSec * 0.2; // slide by 20% of the visible window
      let start;
      if (e.key === 'ArrowLeft') {
        start = Math.max(0, viewStart - step);
      } else {
        start = Math.min(durationSec - zoomSec, viewStart + step);
      }
      const end = start + zoomSec;
      
      viewStart = start;
      Plotly.relayout(modalPlotlyContainer, { 'xaxis.range': [start, end] });
    }
  });
})();
