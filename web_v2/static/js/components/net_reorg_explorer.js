// @ts-check

import { openSpectrogramModal } from './net_reorg_spectrogram.js';
import { openPlvModal } from './net_reorg_plv.js?v=2';

// @ts-ignore
const Plotly = window.Plotly;

(function() {
  const patientId = window.NET_REORG_PATIENT_ID;
  const withStimulation = window.NET_REORG_WITH_STIMULATION;
  const spikeBookmarkedFilter = window.NET_REORG_SPIKE_BOOKMARKED;
  const filenameFilter = (window.NET_REORG_FILENAME || '').trim();
  const dateFromFilter = (window.NET_REORG_DATE_FROM || '').trim();
  const dateToFilter = (window.NET_REORG_DATE_TO || '').trim();
  const analysisDateFilter = (window.NET_REORG_ANALYSIS_DATE || '').trim();
  const analysisBinFilter = (window.NET_REORG_ANALYSIS_BIN || '').trim();
  const clipPeriodFilter = (window.NET_REORG_CLIP_PERIOD || '').trim();
  const plvEpochFilter = (window.NET_REORG_PLV_EPOCH || '').trim();
  const plvDespikedFilter = (window.NET_REORG_PLV_DESPIKED || '').trim();
  const analysisLabel = (window.NET_REORG_ANALYSIS_LABEL || '').trim();
  
  if (!patientId) return;

  // DOM Elements
  const clipsGrid = document.getElementById('clipsGrid');
  const noClipsAlert = document.getElementById('noClipsAlert');
  const paginationPanel = document.getElementById('paginationPanel');
  const paginationInfo = document.getElementById('paginationInfo');
  const paginationNav = document.getElementById('paginationNav');
  const pageLabel = document.getElementById('pageLabel');
  
  const btnFirst = /** @type {HTMLButtonElement} */ (document.getElementById('btnFirst'));
  const btnPrev = /** @type {HTMLButtonElement} */ (document.getElementById('btnPrev'));
  const btnNext = /** @type {HTMLButtonElement} */ (document.getElementById('btnNext'));
  const btnLast = /** @type {HTMLButtonElement} */ (document.getElementById('btnLast'));

  // Modal DOM Elements
  const modal = document.getElementById('net-reorg-modal');
  const modalClose = document.getElementById('modal-close');
  const modalGain = /** @type {HTMLSelectElement} */ (document.getElementById('modal-gain'));
  const modalZoom = /** @type {HTMLSelectElement} */ (document.getElementById('modal-zoom'));
  const modalShowRaw = /** @type {HTMLInputElement} */ (document.getElementById('modal-show-raw'));
  const modalShowBlanked = /** @type {HTMLInputElement} */ (document.getElementById('modal-show-blanked'));
  const modalHighlightStims = /** @type {HTMLInputElement} */ (document.getElementById('modal-highlight-stims'));
  const modalShowLL = /** @type {HTMLInputElement} */ (document.getElementById('modal-show-ll'));
  const modalShowLLSpikes = /** @type {HTMLInputElement} */ (document.getElementById('modal-show-ll-spikes'));
  const modalShowDesaiSpikes = /** @type {HTMLInputElement} */ (document.getElementById('modal-show-desai-spikes'));
  const modalGainLL = /** @type {HTMLSelectElement} */ (document.getElementById('modal-gain-ll'));
  // LL_DUR_EXPLORE
  const modalLlWindow = /** @type {HTMLSelectElement} */ (document.getElementById('modal-ll-window'));
  // PATIENT_WIDE_EXPLORE
  const modalZScale = /** @type {HTMLSelectElement} */ (document.getElementById('modal-z-scale'));
  const modalLlZThreshold = /** @type {HTMLSelectElement} */ (document.getElementById('modal-ll-z-threshold'));
  const modalDesaiZThreshold = /** @type {HTMLSelectElement} */ (document.getElementById('modal-desai-z-threshold'));
  const modalTimestamp = document.getElementById('modal-timestamp');
  const modalSpikeBookmark = /** @type {HTMLButtonElement} */ (document.getElementById('modal-spike-bookmark'));
  const modalPrev = /** @type {HTMLButtonElement} */ (document.getElementById('modal-prev'));
  const modalNext = /** @type {HTMLButtonElement} */ (document.getElementById('modal-next'));
  const modalPlotlyContainer = document.getElementById('modal-plotly-container');
  const btnViewSpectrogram = /** @type {HTMLButtonElement|null} */ (document.getElementById('btn-view-spectrogram'));
  const btnViewPlv = /** @type {HTMLButtonElement|null} */ (document.getElementById('btn-view-plv'));

  // State
  let currentPage = 1;
  let totalPages = 1;
  let currentClipsList = [];
  let currentClipIndex = -1;
  let loadedClipData = null;
  let viewStart = 0;
  let zoomSec = 0;

  function setSpectrogramButtonVisible(visible) {
    if (!btnViewSpectrogram) return;
    btnViewSpectrogram.style.display = visible ? 'inline-flex' : 'none';
  }

  function setPlvButtonVisible(visible) {
    if (!btnViewPlv) return;
    btnViewPlv.style.display = visible ? 'inline-flex' : 'none';
  }

  // Fetch catalog page
  async function fetchCatalog(page) {
    if (clipsGrid) clipsGrid.innerHTML = '<p style="padding: 2rem; grid-column: span 5; text-align: center; color: var(--text-secondary);">Loading catalog...</p>';
    if (noClipsAlert) noClipsAlert.style.display = 'none';
    
    let url = `/api/net-reorg/patient/${encodeURIComponent(patientId)}/catalog?page=${page}&per_page=25&with_stimulation=${withStimulation}&spike_bookmarked=${spikeBookmarkedFilter}`;
    if (filenameFilter) {
      url += `&filename=${encodeURIComponent(filenameFilter)}`;
    }
    if (dateFromFilter && dateToFilter) {
      url += `&date_from=${encodeURIComponent(dateFromFilter)}&date_to=${encodeURIComponent(dateToFilter)}`;
    }
    if (analysisDateFilter && analysisBinFilter && clipPeriodFilter) {
      url += `&analysis_date=${encodeURIComponent(analysisDateFilter)}&analysis_bin=${encodeURIComponent(analysisBinFilter)}&clip_period=${encodeURIComponent(clipPeriodFilter)}`;
    }
    if (plvEpochFilter && plvDespikedFilter) {
      url += `&plv_epoch=${encodeURIComponent(plvEpochFilter)}&plv_despiked=${encodeURIComponent(plvDespikedFilter)}`;
    }
    try {
      const response = await fetch(url);
      if (!response.ok) throw new Error('Failed to load patient catalog');
      const data = await response.json();
      
      currentClipsList = data.clips || [];
      currentPage = data.page;
      totalPages = data.total_pages;
      
      renderPagination(data);
      renderGrid();
    } catch (err) {
      if (clipsGrid) {
        clipsGrid.innerHTML = `<p style="padding: 2rem; grid-column: span 5; text-align: center; color: var(--color-danger-text);">Error loading catalog: ${err.message}</p>`;
      }
    }
  }

  // Render pagination info & update navigation buttons
  function renderPagination(data) {
    if (!paginationPanel) return;
    
    const totalClips = data.total_clips;
    const perPage = data.per_page;
    const page = data.page;
    
    if (totalClips === 0) {
      if (paginationInfo) paginationInfo.textContent = 'No Scheduled clips found matching filters.';
      if (paginationNav) paginationNav.style.display = 'none';
      return;
    }
    
    const showStart = (page - 1) * perPage + 1;
    const showEnd = Math.min(page * perPage, totalClips);
    
    if (paginationInfo) {
      let rangeNote = '';
      if (dateFromFilter && dateToFilter) {
        rangeNote = dateFromFilter === dateToFilter
          ? ` Central date ${dateFromFilter}`
          : ` Central dates ${dateFromFilter} to ${dateToFilter}`;
      } else if (analysisLabel) {
        rangeNote = ` (${analysisLabel})`;
      }
      paginationInfo.innerHTML = `Showing <strong>${showStart} &ndash; ${showEnd}</strong> of <strong>${totalClips}</strong> Scheduled clips${rangeNote}.`;
    }
    
    if (totalPages > 1) {
      if (paginationNav) paginationNav.style.display = 'flex';
      if (pageLabel) pageLabel.textContent = `Page ${page} of ${totalPages}`;
      
      if (btnFirst) btnFirst.disabled = page <= 1;
      if (btnPrev) btnPrev.disabled = page <= 1;
      if (btnNext) btnNext.disabled = page >= totalPages;
      if (btnLast) btnLast.disabled = page >= totalPages;
    } else {
      if (paginationNav) paginationNav.style.display = 'none';
    }
  }

  // Render cards in the 5-column grid
  function renderGrid() {
    if (!clipsGrid) return;
    clipsGrid.innerHTML = '';
    
    if (currentClipsList.length === 0) {
      if (noClipsAlert) noClipsAlert.style.display = 'block';
      return;
    }
    
    currentClipsList.forEach((clip, index) => {
      const card = document.createElement('div');
      card.className = 'thumb-card';
      card.title = `Clip: ${clip.filename}`;
      
      const dateStr = clip.timestamp || 'Unknown date';
      
      const badgeStyle = clip.stim_count > 0 
        ? 'background-color: #fee2e2; color: #ef4444; border: 1px solid #fecaca;' 
        : 'background-color: #dcfce7; color: #15803d; border: 1px solid #bbf7d0;';
      const badgeText = clip.stim_count > 0 ? `${clip.stim_count} Stims` : 'No Stims';
      const spikeBadge = clip.spike_bookmarked
        ? '<span class="badge spike-bookmark-badge" style="background-color: #ccfbf1; color: #115e59; border: 1px solid #5eead4;">★ Spike</span>'
        : '';

      card.setAttribute('data-spike-bookmarked', clip.spike_bookmarked ? 'true' : 'false');
      
      card.innerHTML = `
        <div class="thumb-img-wrap">
          <img class="clip-thumb" 
               src="/api/net-reorg/patient/${encodeURIComponent(patientId)}/session/${clip.original_index}/plot/raw?thumbnail=1" 
               alt="Clip ${clip.original_index}" />
        </div>
        <div class="thumb-info">
          <div class="thumb-header" style="display: flex; justify-content: space-between; align-items: center;">
            <span>${dateStr}</span>
            <span style="font-weight: 500; color: var(--text-secondary);">${clip.duration.toFixed(1)}s</span>
          </div>
          <div class="thumb-footer">
            <div style="display: flex; gap: var(--space-xs); align-items: center;">
              <span class="badge badge-primary">Scheduled</span>
              <span class="badge" style="${badgeStyle}">${badgeText}</span>
            </div>
            ${spikeBadge}
          </div>
        </div>
      `;
      
      card.addEventListener('click', (e) => {
        e.preventDefault();
        openClipModal(index);
      });
      
      clipsGrid.appendChild(card);
    });
  }

  // Modal Open & Close logic
  function openClipModal(index) {
    currentClipIndex = index;
    if (modal) {
      modal.classList.add('is-open');
      modal.setAttribute('aria-hidden', 'false');
    }
    loadClipModalData();
  }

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

  // Update modal navigation button states
  function updateModalNavButtons() {
    if (modalPrev) modalPrev.disabled = currentClipIndex <= 0;
    if (modalNext) modalNext.disabled = currentClipIndex < 0 || currentClipIndex >= currentClipsList.length - 1;
  }

  function updateSpikeBookmarkButton(isSaving = false) {
    if (!modalSpikeBookmark) return;
    const clip = currentClipsList[currentClipIndex];
    const bookmarked = !!(clip && clip.spike_bookmarked);
    modalSpikeBookmark.classList.toggle('is-bookmarked', bookmarked);
    modalSpikeBookmark.setAttribute('aria-pressed', bookmarked ? 'true' : 'false');
    modalSpikeBookmark.textContent = isSaving
      ? 'Saving…'
      : (bookmarked ? '★ Spike identified' : '☆ Mark spike');
    modalSpikeBookmark.disabled = isSaving || !clip || !loadedClipData;
  }

  function captureCurrentViewport() {
    if (!modalPlotlyContainer) return;
    const plot = /** @type {any} */ (modalPlotlyContainer);
    const range = (plot._fullLayout && plot._fullLayout.xaxis && plot._fullLayout.xaxis.range)
      || (plot.layout && plot.layout.xaxis && plot.layout.xaxis.range);
    if (!Array.isArray(range) || range.length < 2) return;

    const start = Number(range[0]);
    const end = Number(range[1]);
    if (!Number.isFinite(start) || !Number.isFinite(end) || end <= start) return;

    viewStart = start;
    zoomSec = end - start;
  }

  // Fetch Plotly data for active clip
  async function loadClipModalData(preserveViewport = false) {
    if (currentClipIndex < 0 || currentClipIndex >= currentClipsList.length) return;
    const clip = currentClipsList[currentClipIndex];

    if (preserveViewport) captureCurrentViewport();
    
    if (modalTimestamp) {
      const dateStr = clip.timestamp || '';
      const label = `${clip.filename} | ${dateStr}`;
      modalTimestamp.textContent = label;
      modalTimestamp.title = label;
    }
    
    if (!preserveViewport) {
      viewStart = 0;
      zoomSec = 0;
      if (modalZoom) modalZoom.value = 'full';
    }
    loadedClipData = null;
    
    updateModalNavButtons();
    updateSpikeBookmarkButton();
    setSpectrogramButtonVisible(false);
    setPlvButtonVisible(false);
    
    if (modalPlotlyContainer) {
      modalPlotlyContainer.innerHTML = '<p style="padding: 2rem; text-align: center; color: var(--text-secondary);">Loading waveform data...</p>';
    }
    
    try {
      // LL_DUR_EXPLORE — reload the matching LL/SpikeTimes pair only by window.
      const llDur = modalLlWindow ? modalLlWindow.value : '0.04';
      const response = await fetch(`/api/net-reorg/patient/${encodeURIComponent(patientId)}/clip/${clip.filename}/data?ll_dur=${encodeURIComponent(llDur)}&_=${Date.now()}`);
      if (!response.ok) throw new Error('Failed to load clip details');
      const data = await response.json();
      
      loadedClipData = data;
      updateSpikeBookmarkButton();
      // Plan: show View spectrogram whenever raw clip data loaded (NPZ not required).
      setSpectrogramButtonVisible(true);
      setPlvButtonVisible(!!data.has_plv);

      // Keep checkbox / Z selections across Previous/Next; only clear layers missing on this clip
      const hasLL = !!data.has_line_length;
      const hasSpikes = !!data.has_spikes;
      const hasDesaiSpikes = !!data.has_desai_spikes;
      // PATIENT_WIDE_EXPLORE
      const hasSpikesPw = !!data.has_spikes_patient_wide;
      const hasDesaiPw = !!data.has_desai_spikes_patient_wide;
      const usePatientWide = modalZScale && modalZScale.value === 'patient_wide';
      const llSpikesAvailable = usePatientWide ? hasSpikesPw : hasSpikes;
      const desaiSpikesAvailable = usePatientWide ? hasDesaiPw : hasDesaiSpikes;

      document.querySelectorAll('.modal-ll-control').forEach(el => {
        /** @type {HTMLElement} */ (el).style.display = hasLL ? 'inline-flex' : 'none';
      });
      document.querySelectorAll('.modal-spike-control').forEach(el => {
        /** @type {HTMLElement} */ (el).style.display = llSpikesAvailable ? 'inline-flex' : 'none';
      });
      document.querySelectorAll('.modal-desai-control').forEach(el => {
        /** @type {HTMLElement} */ (el).style.display = desaiSpikesAvailable ? 'inline-flex' : 'none';
      });
      document.querySelectorAll('.modal-ll-z-control').forEach(el => {
        /** @type {HTMLElement} */ (el).style.display = llSpikesAvailable ? 'inline-flex' : 'none';
      });
      document.querySelectorAll('.modal-desai-z-control').forEach(el => {
        /** @type {HTMLElement} */ (el).style.display = desaiSpikesAvailable ? 'inline-flex' : 'none';
      });
      // PATIENT_WIDE_EXPLORE — show toggle whenever spike UI is available; disable patient-wide if not computed
      document.querySelectorAll('.modal-z-scale-control').forEach(el => {
        /** @type {HTMLElement} */ (el).style.display =
          (hasSpikes || hasDesaiSpikes || hasSpikesPw || hasDesaiPw) ? 'inline-flex' : 'none';
      });
      if (modalZScale) {
        const pwOpt = /** @type {HTMLOptionElement|null} */ (modalZScale.querySelector('option[value="patient_wide"]'));
        if (pwOpt) {
          pwOpt.disabled = !(hasSpikesPw || hasDesaiPw);
        }
        if (!(hasSpikesPw || hasDesaiPw) && modalZScale.value === 'patient_wide') {
          modalZScale.value = 'per_clip';
        }
      }
      if (!hasLL && modalShowLL) modalShowLL.checked = false;
      if (!llSpikesAvailable && modalShowLLSpikes) modalShowLLSpikes.checked = false;
      if (!desaiSpikesAvailable && modalShowDesaiSpikes) modalShowDesaiSpikes.checked = false;

      renderPlotly();
    } catch (err) {
      loadedClipData = null;
      updateSpikeBookmarkButton();
      setSpectrogramButtonVisible(false);
      setPlvButtonVisible(false);
      if (modalPlotlyContainer) {
        modalPlotlyContainer.innerHTML = `<p style="padding: 2rem; text-align: center; color: var(--color-danger-text);">Error: ${err.message}</p>`;
      }
    }
  }

  // Calculate ECoG trace scaling (Gain)
  function getYHalf() {
    const val = parseFloat(modalGain ? modalGain.value : '1');
    const gain = isNaN(val) || val <= 0 ? 1.0 : val;
    return 300.0 / gain;
  }

  // Render Plotly stacked plots
  function renderPlotly() {
    if (!loadedClipData || !modalPlotlyContainer) return;

    // Preserve a rangeslider position that Plotly has not yet copied to viewStart.
    captureCurrentViewport();
    
    const times = loadedClipData.times;
    const channels = loadedClipData.channels;
    const n = channels.length;
    const durationSec = times[times.length - 1];
    
    const traces = [];
    const yHalf = getYHalf();
    
    const showRaw = modalShowRaw ? modalShowRaw.checked : true;
    const showBlanked = modalShowBlanked ? modalShowBlanked.checked : true;
    const showLL = modalShowLL ? modalShowLL.checked : true;
    const showLLSpikes = modalShowLLSpikes ? modalShowLLSpikes.checked : true;
    const showDesaiSpikes = modalShowDesaiSpikes ? modalShowDesaiSpikes.checked : true;
    
    channels.forEach((ch, idx) => {
      // Determine left and right Y-axes names and IDs
      const yaxLeftId = 'y' + (idx === 0 ? '' : (2 * idx + 1));
      const yaxRightId = 'y' + (2 * idx + 2);
      
      // Add Raw trace if checked
      if (showRaw) {
        const rawY = ch.raw.map(v => v === null ? null : (v / yHalf) * 100);
        traces.push({
          x: times,
          y: rawY,
          type: 'scatter',
          mode: 'lines',
          name: `${ch.name} (Raw)`,
          line: { width: 0.8, color: '#94a3b8' },
          xaxis: 'x',
          yaxis: yaxLeftId,
          hoverinfo: 'x+y+name'
        });
      }
      
      // Add Blanked trace if checked
      if (showBlanked) {
        const blankedY = ch.blanked.map(v => v === null ? null : (v / yHalf) * 100);
        traces.push({
          x: times,
          y: blankedY,
          type: 'scatter',
          mode: 'lines',
          name: `${ch.name} (Blanked)`,
          line: { width: 1.0, color: '#0284c7' },
          xaxis: 'x',
          yaxis: yaxLeftId,
          hoverinfo: 'x+y+name'
        });
      }
      
      // Add Line-Length trace if checked
      if (showLL && loadedClipData.has_line_length && ch.line_length) {
        const gainLL = (modalGainLL ? parseFloat(modalGainLL.value) : 0.5) * 0.5;
        const validVals = ch.line_length.filter(v => v !== null && isFinite(v));
        const maxLL = validVals.length > 0 ? Math.max(...validVals) : 1.0;
        const normLL = maxLL > 0 ? maxLL : 1.0;
        
        const llY = ch.line_length.map(v => v === null ? null : (v / normLL) * 100 * gainLL);
        
        traces.push({
          x: loadedClipData.line_length_times || times,
          y: llY,
          type: 'scatter',
          mode: 'lines',
          name: `${ch.name} (LL)`,
          line: { width: 1.2, color: '#f97316' }, // orange
          xaxis: 'x',
          yaxis: yaxRightId,
          hoverinfo: 'x+y+name'
        });
      }
      
      // PATIENT_WIDE_EXPLORE — pick clip vs patient-wide spike dicts
      const usePatientWide = modalZScale && modalZScale.value === 'patient_wide';
      const llSpikeSource = usePatientWide ? ch.spikes_patient_wide : ch.spikes;
      const desaiSpikeSource = usePatientWide ? ch.desai_spikes_patient_wide : ch.desai_spikes;
      const hasLlSpikeSource = usePatientWide
        ? !!loadedClipData.has_spikes_patient_wide
        : !!loadedClipData.has_spikes;
      const hasDesaiSpikeSource = usePatientWide
        ? !!loadedClipData.has_desai_spikes_patient_wide
        : !!loadedClipData.has_desai_spikes;

      // Add LL Spike Ticks if checked
      if (showLLSpikes && hasLlSpikeSource && llSpikeSource) {
        const thresholdVal = modalLlZThreshold ? modalLlZThreshold.value : '10';
        const spikeTimes = llSpikeSource[thresholdVal] || [];
        if (spikeTimes.length > 0) {
          const spikeY = spikeTimes.map(() => 90);
          traces.push({
            x: spikeTimes,
            y: spikeY,
            type: 'scatter',
            mode: 'markers',
            name: `${ch.name} (LL Spikes)`,
            marker: { symbol: 'star', size: 10, color: '#ef4444' },
            xaxis: 'x',
            yaxis: yaxLeftId,
            hoverinfo: 'x+name'
          });
        }
      }
      
      // Add Desai Spike Ticks if checked
      if (showDesaiSpikes && hasDesaiSpikeSource && desaiSpikeSource) {
        const thresholdVal = modalDesaiZThreshold ? modalDesaiZThreshold.value : '10';
        const desaiKey = parseFloat(thresholdVal).toFixed(1);
        const desaiTimes = desaiSpikeSource[desaiKey] || [];
        if (desaiTimes.length > 0) {
          const desaiY = desaiTimes.map(() => 75);
          traces.push({
            x: desaiTimes,
            y: desaiY,
            type: 'scatter',
            mode: 'markers',
            name: `${ch.name} (Desai Spikes)`,
            marker: { symbol: 'star', size: 10, color: '#10b981' },
            xaxis: 'x',
            yaxis: yaxLeftId,
            hoverinfo: 'x+name'
          });
        }
      }
    });
    
    const layout = {
      margin: { t: 25, r: 55, b: 35, l: 70 },
      showlegend: false,
      plot_bgcolor: '#ffffff',
      paper_bgcolor: 'transparent'
    };
    
    // Configure stacked domains for multiple subplots
    const gap = 0.04;
    const domainMin = 0.14;
    const panelHeight = (1.0 - domainMin - (n - 1) * gap) / n;
    
    for (let i = 0; i < n; i++) {
      const yaxLeftName = 'yaxis' + (i === 0 ? '' : (2 * i + 1));
      const yaxLeftId = 'y' + (i === 0 ? '' : (2 * i + 1));
      const yaxRightName = 'yaxis' + (2 * i + 2);
      
      const domainTop = 1.0 - i * (panelHeight + gap);
      const domainBottom = domainTop - panelHeight;
      
      layout[yaxLeftName] = {
        range: [-100, 100],
        domain: [domainBottom, domainTop],
        title: { text: channels[i].name },
        tickvals: [-100, -50, 0, 50, 100],
        ticktext: ['-100%', '-50%', '0%', '50%', '100%'],
        zeroline: false,
        linecolor: '#cbd5e1',
        gridcolor: '#f1f5f9'
      };
      
      if (showLL && loadedClipData.has_line_length) {
        layout[yaxRightName] = {
          range: [0, 100],
          domain: [domainBottom, domainTop],
          overlaying: yaxLeftId === 'y' ? 'y' : yaxLeftId,
          side: 'right',
          title: { text: 'LL (%)', font: { color: '#f97316' } },
          tickvals: [0, 25, 50, 75, 100],
          ticktext: ['0%', '25%', '50%', '75%', '100%'],
          tickfont: { color: '#f97316' },
          zeroline: false,
          linecolor: '#cbd5e1',
          gridcolor: 'transparent'
        };
      }
    }
    
    // Zoom range configuration
    const zoomVal = modalZoom ? modalZoom.value : 'full';
    const isCompleteView = zoomVal === 'full';
    let rangeStart, rangeEnd;
    if (isCompleteView && durationSec > 0) {
      rangeStart = 0;
      rangeEnd = durationSec;
      zoomSec = durationSec;
    } else {
      zoomSec = parseInt(zoomVal, 10) || 30;
      rangeStart = Math.max(0, Math.min(viewStart, durationSec));
      rangeEnd = durationSec > 0 ? Math.min(rangeStart + zoomSec, durationSec) : rangeStart + zoomSec;
    }
    
    layout.xaxis = {
      domain: [0, 1],
      title: '',
      anchor: 'y' + (n === 1 ? '' : (2 * n - 1)),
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
        ...(durationSec > 0 ? { range: [0, durationSec] } : {})
      }
    };
    
    // Add stimulation region highlighting
    const highlightStims = modalHighlightStims ? modalHighlightStims.checked : true;
    if (highlightStims && loadedClipData.segments) {
      layout.shapes = loadedClipData.segments.map(seg => {
        const onsetTime = seg.onset_ix / loadedClipData.fs;
        const offsetTime = seg.offset_ix / loadedClipData.fs;
        return {
          type: 'rect',
          xref: 'x',
          yref: 'paper',
          x0: onsetTime,
          x1: offsetTime,
          y0: 0,
          y1: 1,
          fillcolor: 'rgba(239, 68, 68, 0.18)',
          line: { width: 0 }
        };
      });
    }
    
    Plotly.newPlot(
      modalPlotlyContainer,
      traces,
      layout,
      { responsive: true, scrollZoom: false }
    ).then((plot) => {
      // Plotly interactions use its EventEmitter, not DOM addEventListener.
      if (typeof plot.removeListener === 'function') {
        plot.removeListener('plotly_relayout', handlePlotlyRelayout);
      }
      if (typeof plot.on === 'function') {
        plot.on('plotly_relayout', handlePlotlyRelayout);
      }
    });
    viewStart = rangeStart;
  }

  function applyZoomFromDropdown() {
    if (!loadedClipData || !modalPlotlyContainer) return;
    const durationSec = loadedClipData.times[loadedClipData.times.length - 1];
    const zoomVal = modalZoom.value;
    const isCompleteView = zoomVal === 'full';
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

  // Event Listeners for controls
  if (modalGain) modalGain.addEventListener('change', renderPlotly);
  if (modalZoom) modalZoom.addEventListener('change', applyZoomFromDropdown);
  if (modalShowRaw) modalShowRaw.addEventListener('change', renderPlotly);
  if (modalShowBlanked) modalShowBlanked.addEventListener('change', renderPlotly);
  if (modalHighlightStims) modalHighlightStims.addEventListener('change', renderPlotly);
  if (modalShowLL) modalShowLL.addEventListener('change', renderPlotly);
  if (modalShowLLSpikes) modalShowLLSpikes.addEventListener('change', renderPlotly);
  if (modalShowDesaiSpikes) modalShowDesaiSpikes.addEventListener('change', renderPlotly);
  if (modalGainLL) modalGainLL.addEventListener('change', renderPlotly);
  // LL_DUR_EXPLORE
  if (modalLlWindow) {
    modalLlWindow.addEventListener('change', () => loadClipModalData(true));
  }
  // PATIENT_WIDE_EXPLORE
  if (modalLlZThreshold) modalLlZThreshold.addEventListener('change', renderPlotly);
  if (modalDesaiZThreshold) modalDesaiZThreshold.addEventListener('change', renderPlotly);
  if (modalZScale) {
    modalZScale.addEventListener('change', () => {
      if (!loadedClipData) return;
      const hasSpikes = !!loadedClipData.has_spikes;
      const hasDesaiSpikes = !!loadedClipData.has_desai_spikes;
      const hasSpikesPw = !!loadedClipData.has_spikes_patient_wide;
      const hasDesaiPw = !!loadedClipData.has_desai_spikes_patient_wide;
      const usePatientWide = modalZScale.value === 'patient_wide';
      const llSpikesAvailable = usePatientWide ? hasSpikesPw : hasSpikes;
      const desaiSpikesAvailable = usePatientWide ? hasDesaiPw : hasDesaiSpikes;
      document.querySelectorAll('.modal-spike-control').forEach(el => {
        /** @type {HTMLElement} */ (el).style.display = llSpikesAvailable ? 'inline-flex' : 'none';
      });
      document.querySelectorAll('.modal-desai-control').forEach(el => {
        /** @type {HTMLElement} */ (el).style.display = desaiSpikesAvailable ? 'inline-flex' : 'none';
      });
      document.querySelectorAll('.modal-ll-z-control').forEach(el => {
        /** @type {HTMLElement} */ (el).style.display = llSpikesAvailable ? 'inline-flex' : 'none';
      });
      document.querySelectorAll('.modal-desai-z-control').forEach(el => {
        /** @type {HTMLElement} */ (el).style.display = desaiSpikesAvailable ? 'inline-flex' : 'none';
      });
      if (!llSpikesAvailable && modalShowLLSpikes) modalShowLLSpikes.checked = false;
      if (!desaiSpikesAvailable && modalShowDesaiSpikes) modalShowDesaiSpikes.checked = false;
      renderPlotly();
    });
  }

  if (modalSpikeBookmark) {
    modalSpikeBookmark.addEventListener('click', async () => {
      const clip = currentClipsList[currentClipIndex];
      if (!clip || !loadedClipData) return;

      const identified = !clip.spike_bookmarked;
      const usePatientWide = modalZScale && modalZScale.value === 'patient_wide';
      const llAvailable = usePatientWide
        ? !!loadedClipData.has_spikes_patient_wide
        : !!loadedClipData.has_spikes;
      const desaiAvailable = usePatientWide
        ? !!loadedClipData.has_desai_spikes_patient_wide
        : !!loadedClipData.has_desai_spikes;
      const payload = {
        identified,
        z_scale: modalZScale ? modalZScale.value : 'per_clip',
        ll_z_threshold: modalLlZThreshold ? Number(modalLlZThreshold.value) : 10,
        desai_z_threshold: modalDesaiZThreshold ? Number(modalDesaiZThreshold.value) : 10,
        ll_spikes_visible: !!(modalShowLLSpikes && modalShowLLSpikes.checked && llAvailable),
        desai_spikes_visible: !!(modalShowDesaiSpikes && modalShowDesaiSpikes.checked && desaiAvailable)
      };

      updateSpikeBookmarkButton(true);
      try {
        const response = await fetch(
          `/api/net-reorg/patient/${encodeURIComponent(patientId)}/clip/${encodeURIComponent(clip.filename)}/identified-spike`,
          {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(payload)
          }
        );
        if (!response.ok) throw new Error('Failed to save spike bookmark');
        const data = await response.json();
        clip.spike_bookmarked = !!data.spike_bookmarked;

        if (spikeBookmarkedFilter && !clip.spike_bookmarked) {
          closeModal();
          loadedClipData = null;
          await fetchCatalog(currentPage);
          return;
        }

        renderGrid();
      } catch (err) {
        console.error('Spike bookmark error:', err);
        alert('Could not save the spike bookmark.');
      } finally {
        updateSpikeBookmarkButton();
      }
    });
  }

  // Modal navigation click binds
  if (modalPrev) {
    modalPrev.addEventListener('click', (e) => {
      e.preventDefault();
      if (currentClipIndex > 0) {
        openClipModal(currentClipIndex - 1);
      }
    });
  }

  if (modalNext) {
    modalNext.addEventListener('click', (e) => {
      e.preventDefault();
      if (currentClipIndex >= 0 && currentClipIndex < currentClipsList.length - 1) {
        openClipModal(currentClipIndex + 1);
      }
    });
  }

  // Thin launch hook into dedicated spectrogram module.
  if (btnViewSpectrogram) {
    btnViewSpectrogram.addEventListener('click', (e) => {
      e.preventDefault();
      e.stopPropagation();
      if (currentClipIndex < 0 || !loadedClipData) return;
      openSpectrogramModal({
        patientId,
        clips: currentClipsList,
        index: currentClipIndex,
        hasWavelet: !!loadedClipData.has_wavelet,
        onClipChange: (index) => {
          currentClipIndex = index;
        },
        onClose: (index) => {
          if (typeof index === 'number' && index >= 0 && index < currentClipsList.length) {
            openClipModal(index);
          }
        },
      });
    });
  }

  // Thin launch hook into dedicated PLV module.
  if (btnViewPlv) {
    btnViewPlv.addEventListener('click', (e) => {
      e.preventDefault();
      e.stopPropagation();
      if (currentClipIndex < 0 || !loadedClipData || !loadedClipData.has_plv) return;
      openPlvModal({
        patientId,
        clips: currentClipsList,
        index: currentClipIndex,
        onClipChange: (index) => {
          currentClipIndex = index;
        },
        onClose: (index) => {
          if (typeof index === 'number' && index >= 0 && index < currentClipsList.length) {
            openClipModal(index);
          }
        },
      });
    });
  }

  // Pagination navigation click binds
  if (btnFirst) btnFirst.addEventListener('click', () => fetchCatalog(1));
  if (btnPrev) btnPrev.addEventListener('click', () => fetchCatalog(currentPage - 1));
  if (btnNext) btnNext.addEventListener('click', () => fetchCatalog(currentPage + 1));
  if (btnLast) btnLast.addEventListener('click', () => fetchCatalog(totalPages));

  const filterForm = /** @type {HTMLFormElement|null} */ (document.getElementById('filterForm'));
  if (filterForm) {
    filterForm.addEventListener('submit', () => {
      const fromEl = /** @type {HTMLInputElement|null} */ (document.getElementById('date_from'));
      const toEl = /** @type {HTMLInputElement|null} */ (document.getElementById('date_to'));
      if (fromEl && toEl) {
        if (fromEl.value && !toEl.value) toEl.value = fromEl.value;
        else if (toEl.value && !fromEl.value) fromEl.value = toEl.value;
      }
    });
  }
  const clearDateBtn = document.getElementById('clear-date-filters');
  if (clearDateBtn) {
    clearDateBtn.addEventListener('click', (e) => {
      e.preventDefault();
      if (!filterForm) return;
      ['date_from', 'date_to'].forEach((id) => {
        const el = /** @type {HTMLInputElement|null} */ (document.getElementById(id));
        if (el) el.value = '';
      });
      ['analysis_date', 'analysis_bin', 'clip_period', 'plv_epoch', 'plv_despiked'].forEach((name) => {
        filterForm.querySelectorAll(`input[name="${name}"]`).forEach((el) => el.remove());
      });
      const label = document.getElementById('analysis-filter-label');
      if (label) label.remove();
      filterForm.submit();
    });
  }

  // Plotly relayout listener to track viewport limits
  function handlePlotlyRelayout(eventDetails) {
    let r = eventDetails['xaxis.range'] || (eventDetails['xaxis.range[0]'] != null && [eventDetails['xaxis.range[0]'], eventDetails['xaxis.range[1]']]);
    if (!r || !Array.isArray(r) || r.length < 2) return;

    const durationSec = (loadedClipData && loadedClipData.times) ? loadedClipData.times[loadedClipData.times.length - 1] : 0;

    const zoomVal = modalZoom ? modalZoom.value : 'full';
    let minSpan = (zoomVal && zoomVal !== 'full') ? (parseInt(zoomVal, 10) || 10) : 10;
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
  }

  // Keyboard navigation inside modal
  document.addEventListener('keydown', (e) => {
    if (!modal || !modal.classList.contains('is-open')) return;
    
    if (e.target instanceof HTMLInputElement || 
        e.target instanceof HTMLSelectElement || 
        e.target instanceof HTMLTextAreaElement) {
      return;
    }
    
    if (e.key === 'ArrowLeft' || e.key === 'ArrowRight') {
      if (!loadedClipData || !modalPlotlyContainer) return;
      const durationSec = loadedClipData.times[loadedClipData.times.length - 1];
      if (durationSec <= 0) return;
      
      if (zoomSec <= 0 || zoomSec >= durationSec) return;
      
      e.preventDefault();
      const step = zoomSec * 0.2; // Slide by 20%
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

  // Initial catalog load
  fetchCatalog(1);

  // --- Pre-trigger features modal (Step 3d) ---
  const pretriggerBtn = document.getElementById('btn-pretrigger-features');
  const pretriggerModal = document.getElementById('pretrigger-modal');
  const pretriggerClose = document.getElementById('pretrigger-modal-close');
  const pretriggerFeature = /** @type {HTMLSelectElement} */ (document.getElementById('pretrigger-feature'));
  const pretriggerThreshold = /** @type {HTMLSelectElement} */ (document.getElementById('pretrigger-threshold'));
  const pretriggerSummary = document.getElementById('pretrigger-summary');
  const pretriggerEmpty = document.getElementById('pretrigger-empty');
  const pretriggerPlot = document.getElementById('pretrigger-plotly-container');
  const FEATURE_LABELS = {
    ll_mean: 'LL mean',
    ll_variance: 'LL variance',
    ll_spike_rate: 'LL spike rate',
    desai_rate: 'Desai rate',
  };

  function closePretriggerModal() {
    if (!pretriggerModal) return;
    pretriggerModal.classList.remove('is-open');
    pretriggerModal.setAttribute('aria-hidden', 'true');
  }

  function openPretriggerModal() {
    if (!pretriggerModal) return;
    pretriggerModal.classList.add('is-open');
    pretriggerModal.setAttribute('aria-hidden', 'false');
    loadPretriggerFeatures();
  }

  function syncPretriggerFeatureOptions(available) {
    if (!pretriggerFeature) return;
    const set = new Set(available || []);
    Array.from(pretriggerFeature.options).forEach((opt) => {
      opt.disabled = set.size > 0 && !set.has(opt.value);
    });
    if (set.size > 0 && !set.has(pretriggerFeature.value)) {
      pretriggerFeature.value = available[0];
    }
  }

  function syncPretriggerThresholdOptions(thresholds, selected) {
    if (!pretriggerThreshold) return;
    const needsThreshold = pretriggerFeature &&
      (pretriggerFeature.value === 'll_spike_rate' || pretriggerFeature.value === 'desai_rate');
    pretriggerThreshold.disabled = !needsThreshold || !thresholds || thresholds.length === 0;
    pretriggerThreshold.innerHTML = '';
    if (!needsThreshold || !thresholds || thresholds.length === 0) {
      const opt = document.createElement('option');
      opt.value = '';
      opt.textContent = '—';
      pretriggerThreshold.appendChild(opt);
      return;
    }
    thresholds.forEach((thr) => {
      const opt = document.createElement('option');
      opt.value = String(thr);
      opt.textContent = `Z = ${thr}`;
      if (selected != null && Number(thr) === Number(selected)) opt.selected = true;
      pretriggerThreshold.appendChild(opt);
    });
  }

  async function loadPretriggerFeatures() {
    if (!patientId) return;
    const feature = pretriggerFeature ? pretriggerFeature.value : 'll_mean';
    const needsThreshold = feature === 'll_spike_rate' || feature === 'desai_rate';
    let url = `/api/net-reorg/patient/${encodeURIComponent(patientId)}/pretrigger-features?feature=${encodeURIComponent(feature)}`;
    if (needsThreshold && pretriggerThreshold && pretriggerThreshold.value) {
      url += `&threshold=${encodeURIComponent(pretriggerThreshold.value)}`;
    }
    try {
      const response = await fetch(url);
      const data = await response.json();
      syncPretriggerFeatureOptions(data.available_features || []);
      if (pretriggerFeature && data.feature && pretriggerFeature.value !== data.feature) {
        pretriggerFeature.value = data.feature;
      }
      syncPretriggerThresholdOptions(data.available_thresholds || [], data.threshold);

      const parts = [];
      if (data.included) parts.push(`Included ${data.included}`);
      if (data.epoch_sec != null) parts.push(`Epoch ${data.epoch_sec} s`);
      if (data.ll_duration != null) parts.push(`LL window ${Math.round(Number(data.ll_duration) * 1000)} ms`);
      const presence = [];
      if (data.ll_present) presence.push('LL');
      if (data.desai_present) presence.push('Desai');
      if (presence.length) parts.push(presence.join(' + ') + ' loaded');
      if (pretriggerSummary) pretriggerSummary.textContent = parts.join(' · ');

      if (!data.ll_present && !data.desai_present) {
        if (pretriggerEmpty) {
          pretriggerEmpty.style.display = 'block';
          pretriggerEmpty.textContent = data.message ||
            'No Pre_Trigger feature files found. Run scripts/006_aggregate_pretrigger_features.py for this patient.';
        }
        if (pretriggerPlot) {
          pretriggerPlot.style.display = 'none';
          Plotly.purge(pretriggerPlot);
        }
        return;
      }

      if (pretriggerEmpty) pretriggerEmpty.style.display = 'none';
      if (pretriggerPlot) pretriggerPlot.style.display = 'block';

      const featureLabel = FEATURE_LABELS[data.feature] || data.feature;
      const thrLabel = data.threshold != null ? ` (Z=${data.threshold})` : '';
      Plotly.newPlot(
        pretriggerPlot,
        [{
          type: 'bar',
          x: data.channels || [],
          y: data.values_by_channel || [],
          marker: { color: '#2563eb' },
        }],
        {
          margin: { t: 40, r: 20, b: 80, l: 60 },
          title: { text: `Mean across clips · ${featureLabel}${thrLabel}`, font: { size: 14 } },
          yaxis: { title: data.y_label || '' },
          xaxis: { tickangle: -20 },
        },
        { responsive: true, displayModeBar: false }
      );
    } catch (err) {
      if (pretriggerEmpty) {
        pretriggerEmpty.style.display = 'block';
        pretriggerEmpty.textContent = 'Failed to load Pre_Trigger features.';
      }
      if (pretriggerPlot) {
        pretriggerPlot.style.display = 'none';
        Plotly.purge(pretriggerPlot);
      }
    }
  }

  if (pretriggerBtn) {
    pretriggerBtn.addEventListener('click', (e) => {
      e.preventDefault();
      openPretriggerModal();
    });
  }
  if (pretriggerClose) {
    pretriggerClose.addEventListener('click', (e) => {
      e.preventDefault();
      closePretriggerModal();
    });
  }
  if (pretriggerModal) {
    pretriggerModal.addEventListener('click', (e) => {
      if (e.target === pretriggerModal) closePretriggerModal();
    });
  }
  if (pretriggerFeature) {
    pretriggerFeature.addEventListener('change', () => {
      if (pretriggerThreshold) pretriggerThreshold.value = '';
      loadPretriggerFeatures();
    });
  }
  if (pretriggerThreshold) {
    pretriggerThreshold.addEventListener('change', () => loadPretriggerFeatures());
  }
})();
