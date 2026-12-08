// @ts-check

/** @typedef {import('../vendor/plotly.min.js')} PlotlyType */
// @ts-ignore
const Plotly = window.Plotly;

(function() {
  const container = document.getElementById('line-length-plotly-container');
  if (!container) return;

  const patientId = container.getAttribute('data-patient-id') || '';
  const sessionId = container.getAttribute('data-session-id') || '';
  
  // Base URLs
  const dataUrl = `/api/patient/${encodeURIComponent(patientId)}/session/${sessionId}/ecog/data?max_points=0`;
  const bookmarkListUrl = `/api/patient/${encodeURIComponent(patientId)}/session/${sessionId}/bookmark?bookmark_type=event_list`;
  const bookmarkUrl = `/api/patient/${encodeURIComponent(patientId)}/session/${sessionId}/bookmark`;
  const detectUrl = `/api/patient/${encodeURIComponent(patientId)}/session/${sessionId}/stims/detect`;
  const saveUrl = `/api/patient/${encodeURIComponent(patientId)}/session/${sessionId}/stims/save`;
  const zSeriesUrl = `/api/patient/${encodeURIComponent(patientId)}/session/${sessionId}/ecog/z-series`;

  // Plot variables
  let plotlyData = null;
  let lastStims = null;
  let viewStart = 0;
  let zoomSec = 30;
  let showZIndicators = true;
  let bookmarkedEventsByKey = {};
  
  const highlightFromIea = {
    channel: container.getAttribute('data-highlight-channel') || '',
    time: container.getAttribute('data-highlight-time') ? parseFloat(container.getAttribute('data-highlight-time')) : null,
    source: container.getAttribute('data-highlight-source') || ''
  };

  // HTML Controls
  const gainEcogSelect = /** @type {HTMLSelectElement} */ (document.getElementById('llPlGainEcog'));
  const zoomSelect = /** @type {HTMLSelectElement} */ (document.getElementById('llPlZoom'));
  const gainLlSelect = /** @type {HTMLSelectElement} */ (document.getElementById('llPlYAxisLL'));
  const windowSelect = /** @type {HTMLSelectElement} */ (document.getElementById('llPlWindow'));
  const maskStimCheckbox = /** @type {HTMLInputElement} */ (document.getElementById('llPlMaskStim'));
  const zThresholdInput = /** @type {HTMLInputElement} */ (document.getElementById('llPlZThreshold'));
  const showMaxZCheckbox = /** @type {HTMLInputElement} */ (document.getElementById('llPlShowMaxZIndicator'));
  const stimsDetectBtn = /** @type {HTMLButtonElement} */ (document.getElementById('llPlStimsDetect'));
  const stimsSaveBtn = /** @type {HTMLButtonElement} */ (document.getElementById('llPlStimsSave'));

  function normalizeEventTimeKey(timeSec) {
    const t = Number(timeSec);
    if (!isFinite(t)) return null;
    return t.toFixed(3);
  }

  function makeEventKey(channel, timeSec) {
    const tKey = normalizeEventTimeKey(timeSec);
    if (!channel || tKey == null) return '';
    return `${channel}|${tKey}`;
  }

  function isSelectedBookmarkEventKey(key) {
    if (!key || highlightFromIea.source !== 'bookmark') return false;
    const selectedKey = makeEventKey(highlightFromIea.channel, highlightFromIea.time);
    return !!selectedKey && key === selectedKey;
  }

  function setBookmarkedEventKeysFromList(events) {
    bookmarkedEventsByKey = {};
    if (!Array.isArray(events)) return;
    for (let i = 0; i < events.length; i++) {
      const e = events[i] || {};
      const key = makeEventKey(e.channel, e.time_sec);
      if (key) {
        bookmarkedEventsByKey[key] = {
          waveform: e.waveform || '',
          status: e.status || 'UnVerified',
          comment: e.comment || ''
        };
      }
    }
  }

  function getBookmarkedEventMeta(key) {
    return key ? bookmarkedEventsByKey[key] || null : null;
  }

  function getBookmarkedEventWaveform(key) {
    const meta = getBookmarkedEventMeta(key);
    return meta && meta.waveform ? String(meta.waveform) : '';
  }

  function getBookmarkedEventStatus(key) {
    const meta = getBookmarkedEventMeta(key);
    return meta && meta.status ? String(meta.status) : 'UnVerified';
  }

  // Expose bookmark marker updater locally
  // @ts-ignore
  window.__llMarkEventBookmarked = function(channel, timeSec, isBookmarked, meta) {
    const key = makeEventKey(channel, timeSec);
    if (!key) return;
    if (isBookmarked) {
      bookmarkedEventsByKey[key] = {
        waveform: meta && meta.waveform ? meta.waveform : '',
        status: meta && meta.status ? meta.status : 'UnVerified',
        comment: meta && typeof meta.comment === 'string' ? meta.comment : ''
      };
    } else {
      delete bookmarkedEventsByKey[key];
    }
    renderPlot();
  };

  function getDurationSec() {
    if (!plotlyData) return 0;
    if (plotlyData.duration_sec != null) return plotlyData.duration_sec;
    const times = plotlyData.times;
    if (times && times.length > 0) return times[times.length - 1] - times[0];
    return 0;
  }

  function setLoadingStep(text) {
    if (container) {
      container.innerHTML = `<p style="padding: 2rem; text-align: center; color: var(--text-muted); font-weight: 500;">${text}</p>`;
    }
  }

  // Client-Side DSP: Line Length Calculation
  function computeLineLengthOneChannel(data, windowSamples) {
    const n = data.length;
    const ll = new Array(n);
    for (let i = 0; i < n; i++) ll[i] = null;
    if (n < 2 || windowSamples < 1) return ll;
    
    const diffsLen = n - 1;
    const prefix = new Array(diffsLen + 1);
    prefix[0] = 0;
    for (let i = 0; i < diffsLen; i++) {
      prefix[i + 1] = prefix[i] + Math.abs(data[i + 1] - data[i]);
    }
    for (let start = 0; start <= n - windowSamples; start++) {
      const diffEndExclusive = start + windowSamples - 1;
      const sum = prefix[diffEndExclusive] - prefix[start];
      ll[start + windowSamples - 1] = sum / windowSamples;
    }
    return ll;
  }

  function computeZWholeDurationForLl(ll) {
    let sum = 0;
    let count = 0;
    for (let i = 0; i < ll.length; i++) {
      if (ll[i] != null && isFinite(ll[i])) {
        sum += ll[i];
        count++;
      }
    }
    if (!count) return ll.map(() => null);
    
    const mean = sum / count;
    let varSum = 0;
    for (let i = 0; i < ll.length; i++) {
      if (ll[i] != null && isFinite(ll[i])) {
        const d = ll[i] - mean;
        varSum += d * d;
      }
    }
    let std = Math.sqrt(varSum / count);
    if (!isFinite(std) || std < 1e-10) std = 1e-10;
    
    return ll.map(v => {
      if (v == null || !isFinite(v)) return null;
      return (v - mean) / std;
    });
  }

  function indicesOfClusterPeaksAboveThreshold(zArr, llArr, threshold, nTimes) {
    const peaks = [];
    let mj = 0;
    while (mj < nTimes) {
      const zVal = zArr[mj];
      const llVal = llArr[mj];
      if (zVal == null || !isFinite(zVal) || zVal < threshold || llVal == null || !isFinite(llVal)) {
        mj++;
        continue;
      }
      const runStart = mj;
      while (mj < nTimes) {
        const zv = zArr[mj];
        const lv = llArr[mj];
        if (zv == null || !isFinite(zv) || zv < threshold || lv == null || !isFinite(lv)) break;
        mj++;
      }
      const runEnd = mj - 1;
      let bestJ = runStart;
      let bestZ = zArr[runStart];
      for (let k = runStart + 1; k <= runEnd; k++) {
        if (zArr[k] > bestZ) {
          bestZ = zArr[k];
          bestJ = k;
        }
      }
      peaks.push(bestJ);
    }
    return peaks;
  }

  function mergeNearbyPeakIndices(peakIdxs, times, zArr, llArr, mergeWindowSec) {
    if (!Array.isArray(peakIdxs) || peakIdxs.length <= 1) {
      return Array.isArray(peakIdxs) ? peakIdxs.slice() : [];
    }
    const tol = Number(mergeWindowSec);
    if (!isFinite(tol) || tol < 0) return peakIdxs.slice();

    const groups = [];
    let current = [peakIdxs[0]];
    for (let i = 1; i < peakIdxs.length; i++) {
      const prevIdx = peakIdxs[i - 1];
      const curIdx = peakIdxs[i];
      const prevT = times[prevIdx];
      const curT = times[curIdx];
      if (isFinite(prevT) && isFinite(curT) && Math.abs(curT - prevT) <= tol) {
        current.push(curIdx);
      } else {
        groups.push(current);
        current = [curIdx];
      }
    }
    groups.push(current);

    const merged = [];
    for (let g = 0; g < groups.length; g++) {
      const group = groups[g];
      let bestIdx = group[0];
      let bestZ = Number(zArr[bestIdx]);
      let bestLl = Number(llArr[bestIdx]);
      let bestT = Number(times[bestIdx]);
      
      if (!isFinite(bestZ)) bestZ = -Infinity;
      if (!isFinite(bestLl)) bestLl = -Infinity;
      if (!isFinite(bestT)) bestT = Infinity;
      
      for (let k = 1; k < group.length; k++) {
        const idx = group[k];
        let zVal = Number(zArr[idx]);
        let llVal = Number(llArr[idx]);
        let tVal = Number(times[idx]);
        
        if (!isFinite(zVal)) zVal = -Infinity;
        if (!isFinite(llVal)) llVal = -Infinity;
        if (!isFinite(tVal)) tVal = Infinity;
        
        if (zVal > bestZ || (zVal === bestZ && (llVal > bestLl || (llVal === bestLl && tVal < bestT)))) {
          bestIdx = idx;
          bestZ = zVal;
          bestLl = llVal;
          bestT = tVal;
        }
      }
      merged.push(bestIdx);
    }
    return merged;
  }

  function applyStimMask(llArrays, times, segments) {
    if (!segments || !segments.length) return;
    for (let ch = 0; ch < llArrays.length; ch++) {
      for (let j = 0; j < times.length; j++) {
        const t = times[j];
        for (let s = 0; s < segments.length; s++) {
          const seg = segments[s];
          const startSec = typeof seg.start_sec !== 'undefined' ? seg.start_sec : seg[0];
          const endSec = typeof seg.end_sec !== 'undefined' ? seg.end_sec : seg[1];
          if (t >= startSec && t < endSec) {
            llArrays[ch][j] = null;
            break;
          }
        }
      }
    }
  }

  function buildTracesAndLayout() {
    if (!plotlyData || !plotlyData.channels || !plotlyData.times) return { traces: [], layout: {} };
    const times = plotlyData.times;
    const channels = plotlyData.channels;
    const n = channels.length;
    const durationSec = getDurationSec();
    const sfreq = plotlyData.sfreq || 250;
    
    let windowSec = windowSelect ? parseFloat(windowSelect.value) : 0.04;
    windowSec = Math.max(0.01, Math.min(60, windowSec));
    const windowSamples = Math.max(1, Math.floor(windowSec * sfreq));

    const llArrays = [];
    for (let i = 0; i < n; i++) {
      llArrays.push(computeLineLengthOneChannel(channels[i].data, windowSamples));
    }
    
    if (maskStimCheckbox && maskStimCheckbox.checked && lastStims && lastStims.segments && lastStims.segments.length) {
      applyStimMask(llArrays, times, lastStims.segments);
    }

    const baseLL = [];
    const maxLL = [];
    for (let i = 0; i < n; i++) {
      const arr = llArrays[i];
      let sum = 0, count = 0, maxVal = -Infinity;
      for (let j = 0; j < arr.length; j++) {
        if (arr[j] != null && isFinite(arr[j])) {
          sum += arr[j];
          count++;
          if (arr[j] > maxVal) maxVal = arr[j];
        }
      }
      baseLL.push(count > 0 ? sum / count : null);
      maxLL.push(count > 0 ? maxVal : null);
    }

    const gain = gainEcogSelect ? parseFloat(gainEcogSelect.value) : 0.25;
    const yHalf = 300 / gain;
    const rawScaled = [];
    for (let i = 0; i < n; i++) {
      rawScaled.push(channels[i].data.map((/** @type {number} */ v) => (v / yHalf) * 100));
    }
    
    const gainLL = gainLlSelect ? parseFloat(gainLlSelect.value) : 1;
    const llBaseRef = 10;
    const llScaleDown = 20;
    const rawColor = '#0284c7';
    const llColor = '#94a3b8';

    const traces = [];
    for (let i = 0; i < n; i++) {
      const yRaw = rawScaled[i];
      const yLLRaw = llArrays[i];
      const yLL = yLLRaw.map(v => v != null && llScaleDown > 0 ? (v * gainLL / (llBaseRef * llScaleDown)) * 100 : v);
      const yaxisLeft = 'y' + (i === 0 ? '' : (2 * i + 1));
      const yaxisRight = 'y' + (2 * i + 2);
      
      traces.push({
        x: times,
        y: yLL,
        type: 'scatter',
        mode: 'lines',
        name: channels[i].name + ' (LL)',
        line: { width: 0.8, color: llColor },
        xaxis: 'x',
        yaxis: yaxisRight
      });
      traces.push({
        x: times,
        y: yRaw,
        type: 'scatter',
        mode: 'lines',
        name: channels[i].name,
        line: { width: 1.2, color: rawColor },
        xaxis: 'x',
        yaxis: yaxisLeft
      });
    }

    const layout = { 
      margin: { t: 25, r: 55, b: 35, l: 70 }, 
      showlegend: false,
      plot_bgcolor: '#ffffff',
      paper_bgcolor: 'transparent'
    };
    
    const gap = 0.04;
    const domainMin = 0.14;
    const panelHeight = (1.0 - domainMin - (n - 1) * gap) / n;
    const annotations = [];
    
    const sliderLabelsCount = 5;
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
    
    for (let i = 0; i < n; i++) {
      const domainTop = 1.0 - i * (panelHeight + gap);
      const domainBottom = domainTop - panelHeight;
      const yaxLeft = 'yaxis' + (i === 0 ? '' : (2 * i + 1));
      const yaxRight = 'yaxis' + (2 * i + 2);
      const yIdLeft = 'y' + (i === 0 ? '' : (2 * i + 1));
      
      layout[yaxLeft] = {
        range: [-100, 100],
        domain: [domainBottom, domainTop],
        title: { text: channels[i].name },
        tickvals: [-100, -50, 0, 50, 100],
        ticktext: ['-100%', '-50%', '0%', '50%', '100%'],
        zeroline: false,
        linecolor: '#e2e8f0',
        gridcolor: '#f8fafc'
      };
      
      layout[yaxRight] = {
        range: [0, 100],
        domain: [domainBottom, domainTop],
        overlaying: yIdLeft,
        side: 'right',
        title: { text: 'LL (%)', font: { color: llColor } },
        tickvals: [0, 25, 50, 75, 100],
        ticktext: ['0%', '25%', '50%', '75%', '100%'],
        tickfont: { color: llColor },
        zeroline: false,
        linecolor: '#e2e8f0',
        gridcolor: '#f8fafc'
      };
      
      const baseStr = baseLL[i] != null && isFinite(baseLL[i]) ? baseLL[i].toFixed(2) : '\u2014';
      const maxStr = maxLL[i] != null && isFinite(maxLL[i]) ? maxLL[i].toFixed(2) : '\u2014';
      annotations.push({
        xref: 'paper',
        yref: 'paper',
        x: 0.98,
        y: domainTop - 0.02,
        text: 'Baseline: ' + baseStr + '  Max LL: ' + maxStr,
        showarrow: false,
        xanchor: 'right',
        font: { size: 10, color: '#64748b' }
      });
    }
    
    layout.annotations = annotations;
    
    const zArrays = [];
    for (let zi = 0; zi < n; zi++) {
      zArrays.push(computeZWholeDurationForLl(llArrays[zi]));
    }
    
    const shapes = [];
    if (showZIndicators) {
      const threshold = zThresholdInput ? parseFloat(zThresholdInput.value) : 10;
      const mergeWindowSec = 0.5;
      
      for (let mi = 0; mi < n; mi++) {
        const zArr = zArrays[mi];
        const llCh = llArrays[mi];
        const channelName = channels[mi] && channels[mi].name ? channels[mi].name : ('Ch' + (mi + 1));
        const yRefLeftMarker = 'y' + (mi === 0 ? '' : (2 * mi + 1));
        
        let peakIdxs = indicesOfClusterPeaksAboveThreshold(zArr, llCh, threshold, times.length);
        peakIdxs = mergeNearbyPeakIndices(peakIdxs, times, zArr, llCh, mergeWindowSec);
        
        const markerXs = [];
        const markerCustom = [];
        const epiStarXs = [];
        const epiStarYs = [];
        const epiStarCustom = [];
        const artStarXs = [];
        const artStarYs = [];
        const artStarCustom = [];
        const epiSelectedStarXs = [];
        const epiSelectedStarYs = [];
        const epiSelectedStarCustom = [];
        const artSelectedStarXs = [];
        const artSelectedStarYs = [];
        const artSelectedStarCustom = [];
        const unbookmarkedStarXs = [];
        const unbookmarkedStarYs = [];
        const unbookmarkedStarCustom = [];
        const statusLetterXs = [];
        const statusLetterYs = [];
        const statusLetterText = [];
        const statusLetterCustom = [];
        
        for (let pk = 0; pk < peakIdxs.length; pk++) {
          const mj = peakIdxs[pk];
          const zVal = zArr[mj];
          const llVal = llCh[mj];
          const markT = times[mj];
          const markerRadiusTime = 1.5;
          const markerRadiusY = 50;
          
          shapes.push({
            type: 'circle',
            x0: markT - markerRadiusTime, x1: markT + markerRadiusTime, y0: -markerRadiusY, y1: markerRadiusY,
            xref: 'x', yref: yRefLeftMarker,
            line: { color: '#8b5cf6', width: 0.8 }
          });
          
          layout.annotations.push({
            xref: 'x',
            yref: yRefLeftMarker,
            x: markT,
            y: 20,
            text: 't=' + markT.toFixed(2) + 's, z=' + zVal.toFixed(2),
            showarrow: false,
            xanchor: 'left',
            yanchor: 'bottom',
            font: { size: 9, color: '#7c3aed' },
            bgcolor: 'rgba(255,255,255,0.85)'
          });
          
          markerXs.push(markT);
          markerCustom.push([
            String(patientId),
            String(sessionId),
            String(channelName),
            Number(markT),
            Number(zVal),
            Number(llVal),
            Number(threshold),
            Number(windowSec)
          ]);
          
          const eKey = makeEventKey(channelName, markT);
          const starX = markT - 1.9;
          const starY = 58;
          
          if (eKey && getBookmarkedEventMeta(eKey)) {
            const starWaveform = getBookmarkedEventWaveform(eKey);
            const starStatus = getBookmarkedEventStatus(eKey);
            const starCustom = markerCustom[markerCustom.length - 1].slice();
            starCustom.push(starStatus);
            
            const isArtifact = String(starWaveform).toLowerCase() === 'artifacts';
            
            if (isSelectedBookmarkEventKey(eKey) && isArtifact) {
              artSelectedStarXs.push(starX);
              artSelectedStarYs.push(starY);
              artSelectedStarCustom.push(starCustom);
            } else if (isSelectedBookmarkEventKey(eKey)) {
              epiSelectedStarXs.push(starX);
              epiSelectedStarYs.push(starY);
              epiSelectedStarCustom.push(starCustom);
            } else if (isArtifact) {
              artStarXs.push(starX);
              artStarYs.push(starY);
              artStarCustom.push(starCustom);
            } else {
              epiStarXs.push(starX);
              epiStarYs.push(starY);
              epiStarCustom.push(starCustom);
            }
            
            if (starStatus === 'Verified') {
              statusLetterXs.push(starX);
              statusLetterYs.push(starY);
              statusLetterText.push('V');
              statusLetterCustom.push(starCustom);
            }
          } else {
            const unbookmarkedCustom = markerCustom[markerCustom.length - 1].slice();
            unbookmarkedCustom.push('UnVerified');
            unbookmarkedStarXs.push(starX);
            unbookmarkedStarYs.push(starY);
            unbookmarkedStarCustom.push(unbookmarkedCustom);
          }
        }
        
        if (epiStarXs.length) {
          traces.push({
            x: epiStarXs, y: epiStarYs, customdata: epiStarCustom,
            type: 'scatter', mode: 'markers', xaxis: 'x', yaxis: yRefLeftMarker,
            name: '__bookmarked_event_stars__', showlegend: false,
            hovertemplate: 'Channel: %{customdata[2]}<br>Time: %{customdata[3]:.2f}s<br>z: %{customdata[4]:.2f}<br>Status: %{customdata[8]}<extra></extra>',
            marker: { symbol: 'star', size: 18, color: '#10b981', line: { width: 1, color: '#047857' } },
            meta: { isBookmarkStar: true }
          });
        }
        if (unbookmarkedStarXs.length) {
          traces.push({
            x: unbookmarkedStarXs, y: unbookmarkedStarYs, customdata: unbookmarkedStarCustom,
            type: 'scatter', mode: 'markers', xaxis: 'x', yaxis: yRefLeftMarker,
            name: '__unbookmarked_event_stars__', showlegend: false,
            hovertemplate: 'Channel: %{customdata[2]}<br>Time: %{customdata[3]:.2f}s<br>z: %{customdata[4]:.2f}<extra></extra>',
            marker: { symbol: 'star', size: 18, color: 'rgba(255,255,255,0.7)', line: { width: 2, color: '#475569' } },
            meta: { isBookmarkStar: true, isUnbookmarkedStar: true }
          });
        }
        if (artStarXs.length) {
          traces.push({
            x: artStarXs, y: artStarYs, customdata: artStarCustom,
            type: 'scatter', mode: 'markers', xaxis: 'x', yaxis: yRefLeftMarker,
            name: '__bookmarked_event_stars_artifacts__', showlegend: false,
            hovertemplate: 'Channel: %{customdata[2]}<br>Time: %{customdata[3]:.2f}s<br>z: %{customdata[4]:.2f}<br>Status: %{customdata[8]} (Artifact)<extra></extra>',
            marker: { symbol: 'star', size: 18, color: '#f87171', line: { width: 1, color: '#b91c1c' } },
            meta: { isBookmarkStar: true }
          });
        }
        if (statusLetterXs.length) {
          traces.push({
            x: statusLetterXs, y: statusLetterYs, text: statusLetterText, customdata: statusLetterCustom,
            type: 'scatter', mode: 'text', xaxis: 'x', yaxis: yRefLeftMarker,
            name: '__bookmark_status_letters__', showlegend: false, hoverinfo: 'skip',
            textposition: 'middle center', textfont: { color: '#ffffff', size: 9, family: 'sans-serif', weight: 'bold' },
            meta: { isBookmarkStar: true, isBookmarkStatusLetter: true }
          });
        }
      }
    }
    
    if (showZIndicators && highlightFromIea.time != null && isFinite(highlightFromIea.time)) {
      const ht = highlightFromIea.time;
      const highlightCh = highlightFromIea.channel;
      if (highlightCh) {
        for (let hi = 0; hi < n; hi++) {
          if (channels[hi].name === highlightCh) {
            let tIdx = 0;
            for (let ti = 0; ti < times.length; ti++) {
              if (Math.abs(times[ti] - ht) < Math.abs(times[tIdx] - ht)) tIdx = ti;
            }
            if (highlightFromIea.source !== 'bookmark') {
              const rTime = 1.5;
              const rY = 50;
              const yRefLeft = 'y' + (hi === 0 ? '' : (2 * hi + 1));
              shapes.push({
                type: 'circle',
                x0: ht - rTime, x1: ht + rTime, y0: -rY, y1: rY,
                xref: 'x', yref: yRefLeft,
                line: { color: '#ef4444', width: 1 }
              });
            }
            layout.annotations.push({
              xref: 'paper', yref: 'paper', x: 0.5, y: 1.02,
              text: 'Highlighted event at ' + ht.toFixed(2) + ' s (' + highlightCh + ')',
              showarrow: false, xanchor: 'middle', font: { size: 11, color: '#ef4444' }
            });
            break;
          }
        }
      }
    }
    
    if (shapes.length) layout.shapes = shapes;
    
    const zoomVal = zoomSelect ? zoomSelect.value : '';
    const isCompleteView = zoomVal === '' || zoomVal === 'full';
    let rangeStart, rangeEnd;
    if (isCompleteView && durationSec > 0) {
      rangeStart = 0;
      rangeEnd = durationSec;
      viewStart = 0;
      zoomSec = durationSec;
    } else {
      zoomSec = zoomSelect ? (parseInt(zoomSelect.value, 10) || 30) : 30;
      rangeStart = viewStart;
      rangeEnd = durationSec > 0 ? Math.min(viewStart + zoomSec, durationSec) : viewStart + zoomSec;
    }
    if (rangeEnd <= rangeStart) {
      rangeEnd = rangeStart + (durationSec > 0 ? Math.min(1, durationSec) : 1);
    }
    
    layout.xaxis = {
      domain: [0, 1],
      title: { text: '' },
      anchor: 'y' + (n === 1 ? '' : (2 * n - 1)),
      range: [rangeStart, rangeEnd],
      linecolor: '#e2e8f0',
      gridcolor: '#f8fafc',
      rangeslider: { visible: true, thickness: 0.04, bgcolor: '#f1f5f9', bordercolor: '#cbd5e1', borderwidth: 1 }
    };
    
    return { traces: traces, layout: layout };
  }

  function applyZoomFromDropdown() {
    if (!plotlyData || typeof Plotly === 'undefined') return;
    const durationSec = getDurationSec();
    const zoomVal = zoomSelect ? zoomSelect.value : '';
    const isCompleteView = zoomVal === '' || zoomVal === 'full';
    let start, end;
    if (isCompleteView && durationSec > 0) {
      start = 0;
      end = durationSec;
      viewStart = 0;
      zoomSec = durationSec;
    } else {
      zoomSec = zoomSelect ? (parseInt(zoomSelect.value, 10) || 30) : 30;
      start = viewStart;
      end = durationSec > 0 ? Math.min(viewStart + zoomSec, durationSec) : viewStart + zoomSec;
    }
    Plotly.relayout(container, { 'xaxis.range': [start, end] });
    viewStart = start;
    zoomSec = end - start;
  }

  function renderPlot() {
    if (typeof Plotly === 'undefined') return;
    const built = buildTracesAndLayout();
    if (built.traces.length === 0) return;
    
    if (plotlyData && container.dataset.plotted === '1') {
      Plotly.react(container, built.traces, built.layout, { responsive: true });
    } else {
      container.dataset.plotted = '1';
      Plotly.newPlot(container, built.traces, built.layout, { responsive: true });
    }
    
    // Attach peak marker triggers
    // @ts-ignore
    if (typeof window.__llAttachEventBookmarkClicks === 'function') {
      // @ts-ignore
      window.__llAttachEventBookmarkClicks();
    }
  }

  function loadAndPlot() {
    setLoadingStep('Fetching ECoG signal streams...');
    Promise.all([
      fetch(dataUrl).then(r => r.ok ? r.json() : Promise.reject(r)),
      fetch(bookmarkListUrl).then(r => r.ok ? r.json() : { ok: false, events: [] }).catch(() => ({ ok: false, events: [] }))
    ])
    .then(results => {
      const data = results[0];
      const bookmarkPayload = results[1] || {};
      setBookmarkedEventKeysFromList(bookmarkPayload.events || []);
      setLoadingStep('Plotting waveforms...');
      return data;
    })
    .then(data => {
      plotlyData = data;
      const built = buildTracesAndLayout();
      if (built.traces.length === 0) {
        container.innerHTML = '<p style="padding: 2rem; text-align: center; color: var(--color-danger-text);">No channels found in catalog.</p>';
        return;
      }
      container.innerHTML = '';
      container.dataset.plotted = '1';
      Plotly.newPlot(container, built.traces, built.layout, { responsive: true });
      attachRelayoutListener();
      // @ts-ignore
      if (typeof window.__llAttachEventBookmarkClicks === 'function') {
        // @ts-ignore
        window.__llAttachEventBookmarkClicks();
      }
    })
    .catch(err => {
      console.error(err);
      container.innerHTML = '<p style="padding: 2rem; text-align: center; color: var(--color-danger-text);">Failed to load ECoG data waves from server.</p>';
    });
  }

  if (gainEcogSelect) gainEcogSelect.addEventListener('change', renderPlot);
  if (zoomSelect) zoomSelect.addEventListener('change', applyZoomFromDropdown);
  if (gainLlSelect) gainLlSelect.addEventListener('change', renderPlot);
  if (windowSelect) windowSelect.addEventListener('change', renderPlot);
  if (maskStimCheckbox) maskStimCheckbox.addEventListener('change', renderPlot);
  if (zThresholdInput) zThresholdInput.addEventListener('change', renderPlot);
  if (showMaxZCheckbox) {
    showMaxZCheckbox.addEventListener('change', function() {
      showZIndicators = this.checked;
      renderPlot();
    });
  }

  function attachRelayoutListener() {
    if (typeof Plotly === 'undefined' || container.dataset.relayoutAttached === '1') return;
    container.dataset.relayoutAttached = '1';
    
    const callback = (ev) => {
      if (!plotlyData) return;
      const eventDetails = ev.detail || ev;
      let r = eventDetails['xaxis.range'] || (eventDetails['xaxis.range[0]'] != null && [eventDetails['xaxis.range[0]'], eventDetails['xaxis.range[1]']]);
      if (!r || !Array.isArray(r) || r.length < 2) return;
      
      const durationSec = getDurationSec();
      const zoomVal = zoomSelect ? zoomSelect.value : '';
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
          Plotly.relayout(container, { 'xaxis.range': [start, end] });
        }, 0);
      } else {
        viewStart = r[0];
        zoomSec = span;
      }
    };
    
    // Attach listener
    if (typeof Plotly.addListener === 'function') {
      Plotly.addListener(container, 'plotly_relayout', callback);
    } else {
      let gd = container;
      // @ts-ignore
      if (typeof gd.on !== 'function') {
        const plotlyRoot = container.querySelector('.js-plotly-plot') || container.querySelector('.plotly');
        if (plotlyRoot) gd = /** @type {HTMLDivElement} */ (plotlyRoot);
      }
      // @ts-ignore
      if (typeof gd.on === 'function') gd.on('plotly_relayout', callback);
    }
  }

  // Stimulation detection event listener
  if (stimsDetectBtn) {
    stimsDetectBtn.addEventListener('click', () => {
        stimsDetectBtn.disabled = true;
        fetch(detectUrl)
          .then(r => r.json())
          .then(data => {
            lastStims = data;
            const summaryEl = document.getElementById('llPlStimsSummary');
            if (summaryEl) {
                summaryEl.style.display = 'block';
                if (data.segments && data.segments.length) {
                  const s = data.summary || {};
                  summaryEl.textContent = `Stims: ${s.n_segments || data.segments.length} segments detected. Click "Mask Stim" to exclude them.`;
                } else {
                  summaryEl.textContent = 'No stimulation artifacts detected.';
                }
            }
            if (stimsSaveBtn) stimsSaveBtn.disabled = !(data.segments && data.segments.length);
            if (maskStimCheckbox) maskStimCheckbox.checked = !!(data.segments && data.segments.length);
            renderPlot();
          })
          .catch(() => {
            const summaryEl = document.getElementById('llPlStimsSummary');
            if (summaryEl) {
                summaryEl.style.display = 'block';
                summaryEl.textContent = 'Stimulation scan failed.';
            }
          })
          .then(() => { stimsDetectBtn.disabled = false; });
    });
  }

  // Save stim settings
  if (stimsSaveBtn) {
    stimsSaveBtn.addEventListener('click', () => {
        if (!lastStims || !lastStims.segments) return;
        stimsSaveBtn.disabled = true;
        fetch(saveUrl, {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ segments: lastStims.segments, summary: lastStims.summary || {} })
        })
          .then(r => r.json())
          .then(res => {
            const summaryEl = document.getElementById('llPlStimsSummary');
            if (summaryEl) {
                if (res.ok) {
                  summaryEl.textContent = 'Stimulation exclusion index saved successfully.';
                } else {
                  summaryEl.textContent = 'Failed to save stim indices: ' + (res.error || 'unknown');
                }
            }
          })
          .catch(() => {
            const summaryEl = document.getElementById('llPlStimsSummary');
            if (summaryEl) summaryEl.textContent = 'Failed to save stim indices.';
          })
          .then(() => {
            stimsSaveBtn.disabled = !(lastStims && lastStims.segments && lastStims.segments.length);
          });
    });
  }

  // --- Z-Series Modal Block ---
  (function zSeriesModal() {
    const zOverlay = document.getElementById('zSeriesOverlay');
    const zModal = document.getElementById('zSeriesModal');
    const zPlotContainer = document.getElementById('z-series-plotly-container');
    const zLoading = document.getElementById('zSeriesLoading');
    const zCloseBtn = document.getElementById('zSeriesCloseBtn');
    const zRefreshBtn = document.getElementById('zSeriesRefresh');

    function buildZSeriesTracesAndLayout(data) {
      if (!data || !data.times || !data.channels || !data.channels.length) return { traces: [], layout: {} };
      const times = data.times;
      const channels = data.channels;
      const n = channels.length;
      const traces = [];
      const layout = { 
        margin: { t: 20, r: 50, b: 40, l: 70 }, 
        showlegend: false,
        plot_bgcolor: '#ffffff',
        paper_bgcolor: 'transparent'
      };
      
      const gap = 0.04;
      const panelHeight = (1 - (n - 1) * gap) / n;
      for (let i = 0; i < n; i++) {
        const yax = 'yaxis' + (i === 0 ? '' : (i + 1));
        const yId = 'y' + (i === 0 ? '' : (i + 1));
        const domainTop = 1 - i * (panelHeight + gap);
        const domainBottom = 1 - (i + 1) * panelHeight - i * gap;
        const zArr = (channels[i] && channels[i].z) ? channels[i].z : [];
        
        traces.push({
          x: times,
          y: zArr,
          type: 'scatter',
          mode: 'lines',
          name: (channels[i] && channels[i].name) ? channels[i].name : 'Ch' + (i + 1),
          line: { width: 0.8, color: '#334155' },
          xaxis: 'x',
          yaxis: yId
        });
        
        layout[yax] = {
          range: [-2, 8],
          domain: [domainBottom, domainTop],
          title: { text: (channels[i] && channels[i].name) ? channels[i].name : 'Ch' + (i + 1) },
          zeroline: false,
          linecolor: '#e2e8f0',
          gridcolor: '#f8fafc'
        };
      }
      const durationSec = data.duration_sec != null ? data.duration_sec : (times.length ? times[times.length - 1] - times[0] : 60);
      layout.xaxis = {
        domain: [0, 1],
        title: { text: 'Time (seconds)' },
        anchor: 'y' + (n === 1 ? '' : n),
        range: [0, durationSec],
        linecolor: '#e2e8f0',
        gridcolor: '#f8fafc'
      };
      return { traces: traces, layout: layout };
    }

    function renderZSeriesInModal() {
      if (!zPlotContainer || typeof Plotly === 'undefined' || !zLoading) return;
      zLoading.style.display = 'block';
      zLoading.textContent = 'Loading z-series waveforms...';
      zPlotContainer.style.display = 'none';
      
      const windowSec = windowSelect ? parseFloat(windowSelect.value) : 0.04;
      const url = `${zSeriesUrl}?window_sec=${encodeURIComponent(String(windowSec))}&z_window_sec=0&max_points=5000`;
      
      fetch(url)
        .then(r => {
          if (!r.ok) return r.text().then(t => Promise.reject(new Error(t || 'Failed to load z-series')));
          return r.json();
        })
        .then(data => {
          if (zLoading) zLoading.style.display = 'none';
          zPlotContainer.style.display = 'block';
          const built = buildZSeriesTracesAndLayout(data);
          if (built.traces.length === 0) {
            if (zLoading) {
                zLoading.style.display = 'block';
                zLoading.textContent = 'No z-series data available.';
            }
            return;
          }
          Plotly.newPlot(zPlotContainer, built.traces, built.layout, { responsive: true });
        })
        .catch(err => {
          if (zLoading) {
              zLoading.style.display = 'block';
              zLoading.textContent = 'Failed to load z-series. ' + (err && err.message ? err.message : '');
          }
        });
    }

    function openZSeriesModal() {
      if (zOverlay) zOverlay.classList.add('is-open');
      if (zModal) zModal.classList.add('is-open');
      renderZSeriesInModal();
    }

    function closeZSeriesModal() {
      if (zOverlay) zOverlay.classList.remove('is-open');
      if (zModal) zModal.classList.remove('is-open');
    }

    const showBtn = document.getElementById('llPlShowZSeries');
    if (showBtn) showBtn.addEventListener('click', openZSeriesModal);
    if (zOverlay) zOverlay.addEventListener('click', (e) => { if (e.target === zOverlay) closeZSeriesModal(); });
    if (zCloseBtn) zCloseBtn.addEventListener('click', closeZSeriesModal);
    if (zRefreshBtn) zRefreshBtn.addEventListener('click', renderZSeriesInModal);
  })();

  // --- Bookmark Editor Modal Block ---
  (function bookmarkModal() {
    const trigger = document.getElementById('llPlBookmarkTrigger');
    if (!trigger) return;
    
    const overlay = document.getElementById('bookmarkOverlay');
    const modal = document.getElementById('bookmarkModal');
    const modalTitle = document.getElementById('bookmarkModalTitle');
    const formState = document.getElementById('bookmarkFormState');
    const commentInput = /** @type {HTMLTextAreaElement} */ (document.getElementById('bookmarkCommentInput'));
    const saveBtn = document.getElementById('bookmarkSaveBtn');
    const removeInlineBtn = document.getElementById('bookmarkRemoveInlineBtn');
    const cancelBtn = document.getElementById('bookmarkCancelBtn');
    const eventFields = document.getElementById('bookmarkEventFields');
    const statusSelect = /** @type {HTMLSelectElement} */ (document.getElementById('bookmarkStatusSelect'));
    const waveformInputs = document.querySelectorAll('input[name="bookmarkWaveform"]');
    const eventDetailsDisplay = document.getElementById('bookmarkEventDetails');
    
    let bookmarked = trigger.getAttribute('data-initial-bookmarked') === 'true';
    let comment = trigger.getAttribute('data-initial-comment') || '';
    let bookmarkMode = 'session';
    let eventBookmarked = false;
    let eventComment = '';
    let eventStatus = 'UnVerified';
    let eventWaveform = '';
    let activeEvent = null;

    function eventText(evt) {
      if (!evt) return '';
      return `Patient ${evt.patient_id} · Session ${evt.session_id} · ${evt.channel} · t=${Number(evt.time_sec).toFixed(2)}s · z=${Number(evt.z_value).toFixed(2)}`;
    }

    function updateTrigger() {
      trigger.textContent = bookmarked ? 'Bookmarked' : 'Bookmark';
      trigger.setAttribute('data-initial-bookmarked', bookmarked ? 'true' : 'false');
      trigger.setAttribute('data-initial-comment', comment);
      trigger.className = bookmarked ? 'btn btn-secondary' : 'btn btn-primary';
    }

    function getSelectedWaveform() {
      for (let i = 0; i < waveformInputs.length; i++) {
        // @ts-ignore
        if (waveformInputs[i].checked) return waveformInputs[i].value;
      }
      return '';
    }

    function setSelectedWaveform(value) {
      for (let i = 0; i < waveformInputs.length; i++) {
        // @ts-ignore
        waveformInputs[i].checked = waveformInputs[i].value === value;
      }
    }

    function fetchEventBookmarkState(evt) {
      if (!evt || !evt.channel || evt.time_sec == null) return Promise.resolve(null);
      const url = `${bookmarkUrl}?bookmark_type=event&channel=${encodeURIComponent(evt.channel)}&time_sec=${encodeURIComponent(String(evt.time_sec))}`;
      return fetch(url)
        .then(r => r.json())
        .catch(() => null);
    }

    function showModal(mode, evt) {
      bookmarkMode = mode || 'session';
      if (bookmarkMode === 'event') activeEvent = evt || null;
      const isExisting = (bookmarkMode === 'session' && bookmarked) || (bookmarkMode === 'event' && eventBookmarked);
      
      if (overlay) overlay.classList.add('is-open');
      if (modal) modal.classList.add('is-open');
      if (formState) formState.style.display = 'block';
      
      if (bookmarkMode === 'event') {
        if (modalTitle) modalTitle.textContent = isExisting ? 'Edit Event Bookmark' : 'Bookmark Event';
        if (commentInput) commentInput.value = eventComment;
        if (eventFields) eventFields.style.display = 'block';
        if (statusSelect) statusSelect.value = eventStatus || 'UnVerified';
        setSelectedWaveform(eventWaveform || '');
        if (eventDetailsDisplay) {
          eventDetailsDisplay.textContent = eventText(activeEvent);
          eventDetailsDisplay.style.display = 'block';
        }
      } else {
        if (modalTitle) modalTitle.textContent = isExisting ? 'Edit Session Bookmark' : 'Bookmark Session';
        if (commentInput) commentInput.value = comment;
        if (eventFields) eventFields.style.display = 'none';
        if (eventDetailsDisplay) { eventDetailsDisplay.textContent = ''; eventDetailsDisplay.style.display = 'none'; }
      }
      
      if (saveBtn) saveBtn.textContent = isExisting ? 'Save Changes' : 'Save Bookmark';
      if (removeInlineBtn) removeInlineBtn.style.display = isExisting ? 'inline-block' : 'none';
      if (cancelBtn) cancelBtn.textContent = isExisting ? 'Close' : 'Cancel';
    }

    function closeModal() {
      if (overlay) overlay.classList.remove('is-open');
      if (modal) modal.classList.remove('is-open');
    }

    trigger.addEventListener('click', () => { showModal('session'); });
    if (overlay) overlay.addEventListener('click', (e) => { if (e.target === overlay) closeModal(); });
    if (cancelBtn) cancelBtn.addEventListener('click', closeModal);
    
    if (saveBtn) {
        saveBtn.addEventListener('click', () => {
            const newComment = commentInput ? commentInput.value.trim() : '';
            const payload = { comment: newComment };
            if (bookmarkMode === 'event' && activeEvent) {
              // @ts-ignore
              payload.bookmark_type = 'event';
              // @ts-ignore
              payload.channel = activeEvent.channel;
              // @ts-ignore
              payload.time_sec = activeEvent.time_sec;
              // @ts-ignore
              payload.z_value = activeEvent.z_value;
              // @ts-ignore
              payload.ll_value = activeEvent.ll_value;
              // @ts-ignore
              payload.threshold = activeEvent.threshold;
              // @ts-ignore
              payload.ll_window_sec = activeEvent.ll_window_sec;
              // @ts-ignore
              payload.status = statusSelect ? statusSelect.value : 'UnVerified';
              // @ts-ignore
              payload.waveform = getSelectedWaveform();
            }
            
            fetch(bookmarkUrl, {
              method: 'POST',
              headers: { 'Content-Type': 'application/json' },
              body: JSON.stringify(payload)
            })
              .then(r => r.json())
              .then(res => {
                if (res.ok && res.bookmarked) {
                  if (bookmarkMode === 'event') {
                    eventBookmarked = true;
                    eventComment = res.comment || '';
                    eventStatus = res.status || 'UnVerified';
                    eventWaveform = res.waveform || '';
                    // @ts-ignore
                    if (typeof window.__llMarkEventBookmarked === 'function' && activeEvent) {
                      // @ts-ignore
                      window.__llMarkEventBookmarked(activeEvent.channel, activeEvent.time_sec, true, {
                        waveform: eventWaveform,
                        status: eventStatus,
                        comment: eventComment
                      });
                    }
                  } else {
                    bookmarked = true;
                    comment = res.comment || '';
                    updateTrigger();
                  }
                  closeModal();
                }
              });
        });
    }

    if (removeInlineBtn) {
        removeInlineBtn.addEventListener('click', () => {
            const payload = { remove: true };
            if (bookmarkMode === 'event' && activeEvent) {
              // @ts-ignore
              payload.bookmark_type = 'event';
              // @ts-ignore
              payload.channel = activeEvent.channel;
              // @ts-ignore
              payload.time_sec = activeEvent.time_sec;
            }
            
            fetch(bookmarkUrl, {
              method: 'POST',
              headers: { 'Content-Type': 'application/json' },
              body: JSON.stringify(payload)
            })
              .then(r => r.json())
              .then(res => {
                if (res.ok && !res.bookmarked) {
                  if (bookmarkMode === 'event') {
                    // @ts-ignore
                    if (typeof window.__llMarkEventBookmarked === 'function' && activeEvent) {
                      // @ts-ignore
                      window.__llMarkEventBookmarked(activeEvent.channel, activeEvent.time_sec, false);
                    }
                    eventBookmarked = false;
                    eventComment = '';
                    eventStatus = 'UnVerified';
                    eventWaveform = '';
                  } else {
                    bookmarked = false;
                    comment = '';
                    updateTrigger();
                  }
                  closeModal();
                }
              });
        });
    }

    // Expose star clicks listeners hook
    // @ts-ignore
    window.__llAttachEventBookmarkClicks = function() {
      // @ts-ignore
      const plotRoot = container && typeof container.on === 'function' ? container : (container && container.querySelector ? container.querySelector('.js-plotly-plot') : null);
      if (!plotRoot || typeof plotRoot.on !== 'function' || plotRoot.dataset.eventBookmarkAttached === '1') return;
      plotRoot.dataset.eventBookmarkAttached = '1';
      
      plotRoot.on('plotly_click', (/** @type {any} */ ev) => {
        const pt = ev && ev.points && ev.points[0];
        if (!pt || !pt.data || !pt.data.meta || (!pt.data.meta.isEventMarker && !pt.data.meta.isBookmarkStar)) return;
        const cd = pt.customdata || [];
        const evt = {
          patient_id: cd[0],
          session_id: cd[1],
          channel: cd[2],
          time_sec: Number(cd[3]),
          z_value: Number(cd[4]),
          ll_value: Number(cd[5]),
          threshold: Number(cd[6]),
          ll_window_sec: Number(cd[7])
        };
        activeEvent = evt;
        fetchEventBookmarkState(evt).then(res => {
          eventBookmarked = !!(res && res.bookmarked);
          eventComment = (res && typeof res.comment === 'string') ? res.comment : '';
          eventStatus = (res && res.status) ? res.status : 'UnVerified';
          eventWaveform = (res && res.waveform) ? res.waveform : '';
          showModal('event', evt);
        });
      });
    };
  })();

  document.addEventListener('keydown', (e) => {
    // Ignore keypresses inside text inputs or dropdowns
    if (e.target instanceof HTMLInputElement || 
        e.target instanceof HTMLSelectElement || 
        e.target instanceof HTMLTextAreaElement) {
      return;
    }
    
    // Ignore if modal overlay is open (like bookmark or z-series modal)
    const bookmarkOverlay = document.getElementById('bookmarkOverlay');
    const zSeriesOverlay = document.getElementById('zSeriesOverlay');
    if ((bookmarkOverlay && bookmarkOverlay.classList.contains('is-open')) || 
        (zSeriesOverlay && zSeriesOverlay.classList.contains('is-open'))) {
      return;
    }
    
    if (e.key === 'ArrowLeft' || e.key === 'ArrowRight') {
      if (!plotlyData || typeof Plotly === 'undefined') return;
      const durationSec = getDurationSec();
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
      Plotly.relayout(container, { 'xaxis.range': [start, end] });
    }
  });

  // Run on start
  loadAndPlot();
})();
