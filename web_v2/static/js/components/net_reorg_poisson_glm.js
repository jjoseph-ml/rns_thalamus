// @ts-check
/**
 * Net Reorg Poisson GLM page: WCE windows, KPIs, and Step 7 plots.
 */

document.addEventListener('DOMContentLoaded', () => {
  const patientSelect = /** @type {HTMLSelectElement|null} */ (
    document.getElementById('patient-select')
  );
  const noPatientMessage = document.getElementById('noPatientMessage');
  const unavailableMessage = document.getElementById('unavailableMessage');
  const vizContainer = document.getElementById('vizContainer');
  const pillsContainer = document.getElementById('window-pills');
  const guideOpen = document.getElementById('guide-open');
  const guideClose = document.getElementById('guide-close');
  const drawer = document.getElementById('guide-drawer');
  const backdrop = document.getElementById('drawer-backdrop');

  /** @type {any} */
  let appData = null;
  let activeWindow = 0;
  let r2ClickBound = false;
  /** @type {AbortController|null} */
  let request = null;

  const COLORS = {
    teal: '#14b8a6',
    blue: '#38bdf8',
    amber: '#fbbf24',
    purple: '#c084fc',
    orange: '#f97316',
    rose: '#fb7185',
    slate: '#64748b',
    grid: '#e2e8f0',
  };

  const axisFont = { size: 10, color: '#64748b' };
  const titleFont = { size: 10, color: '#334155' };
  const hoverlabel = {
    bgcolor: '#ffffff',
    bordercolor: '#cbd5e1',
    font: {
      family: '-apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif',
      size: 11,
      color: '#0f172a',
    },
  };

  function plotLayout(extra) {
    return Object.assign(
      {
        paper_bgcolor: '#ffffff',
        plot_bgcolor: '#ffffff',
        font: { color: '#334155' },
        hoverlabel,
        showlegend: false,
        autosize: true,
      },
      extra || {}
    );
  }

  function plotOpts() {
    return { responsive: true, displayModeBar: false };
  }

  function setText(id, value) {
    const el = document.getElementById(id);
    if (el) el.textContent = value == null ? '' : String(value);
  }

  function setHtml(id, value) {
    const el = document.getElementById(id);
    if (el) el.innerHTML = value == null ? '' : String(value);
  }

  function toggleGuide(forceClose) {
    if (!drawer || !backdrop) return;
    const open = forceClose ? false : !drawer.classList.contains('open');
    drawer.classList.toggle('open', open);
    backdrop.classList.toggle('open', open);
  }

  function showNoPatient() {
    if (noPatientMessage) noPatientMessage.style.display = 'block';
    if (unavailableMessage) unavailableMessage.style.display = 'none';
    if (vizContainer) vizContainer.style.display = 'none';
    if (guideOpen instanceof HTMLButtonElement) guideOpen.disabled = true;
  }

  function showUnavailable(message) {
    if (noPatientMessage) noPatientMessage.style.display = 'none';
    if (unavailableMessage) {
      unavailableMessage.style.display = 'block';
      unavailableMessage.textContent = message;
    }
    if (vizContainer) vizContainer.style.display = 'none';
    if (guideOpen instanceof HTMLButtonElement) guideOpen.disabled = false;
    purgePlots();
  }

  function showViz() {
    if (noPatientMessage) noPatientMessage.style.display = 'none';
    if (unavailableMessage) unavailableMessage.style.display = 'none';
    if (vizContainer) vizContainer.style.display = 'flex';
    if (guideOpen instanceof HTMLButtonElement) guideOpen.disabled = false;
  }

  const PLOT_IDS = [
    'plot-kernel',
    'plot-permutation',
    'plot-timeline',
    'plot-trajectory-r2',
    'plot-trajectory-betas',
    'plot-betas-bar',
    'plot-obs-fit',
  ];

  function purgePlots() {
    PLOT_IDS.forEach((id) => {
      const el = document.getElementById(id);
      if (el && window.Plotly) {
        window.Plotly.purge(el);
      }
    });
    r2ClickBound = false;
  }

  function fmt(value, digits) {
    if (value == null || Number.isNaN(Number(value))) return '—';
    return Number(value).toFixed(digits);
  }

  function windowLabel(windowDays) {
    return windowDays === 0 ? '0d (Raw)' : `${windowDays}d`;
  }

  function initPills() {
    if (!pillsContainer || !appData) return;
    pillsContainer.innerHTML = '';
    (appData.metadata.windows || []).forEach((windowDays) => {
      const btn = document.createElement('button');
      btn.type = 'button';
      btn.className = `pill-btn${windowDays === activeWindow ? ' active' : ''}`;
      btn.dataset.window = String(windowDays);
      btn.textContent = windowLabel(windowDays);
      btn.addEventListener('click', () => setWindow(windowDays));
      pillsContainer.appendChild(btn);
    });
  }

  function setWindow(windowDays) {
    if (!appData) return;
    activeWindow = Number(windowDays);
    document.querySelectorAll('.pill-btn').forEach((btn) => {
      const match = Number(btn.getAttribute('data-window')) === activeWindow;
      btn.classList.toggle('active', match);
    });
    updateDashboard();
  }

  function currentWindowData() {
    if (!appData) return null;
    return appData.windows_data[String(activeWindow)] || null;
  }

  function peakWindow() {
    const tr = appData && appData.trajectories;
    if (!tr) return appData.metadata.default_window;
    let best = appData.metadata.default_window;
    let bestR2 = -Infinity;
    (tr.windows || []).forEach((windowDays, i) => {
      const r2 = tr.true_r2[i];
      if (r2 != null && r2 > bestR2) {
        bestR2 = r2;
        best = windowDays;
      }
    });
    return best;
  }

  function updateDashboard() {
    const wData = currentWindowData();
    const meta = appData.metadata;
    if (!wData) return;
    const kData = wData.kernel || {};
    const fData = wData.fitted;
    const nValid = wData.n_permutations_valid;
    const nTotal = wData.n_permutations_total;
    const half = kData.half_life;
    setText(
      'header-window-span',
      `Window: ${activeWindow} days${
        half > 0 ? ` (t½ = ${fmt(half, 1)}d)` : ' (instantaneous)'
      }`
    );
    setText('header-nobs-span', `Complete days: ${wData.nobs == null ? '—' : wData.nobs}`);
    const followup = [];
    if (meta.n_days != null) followup.push(`${meta.n_days} implant days`);
    if (meta.start_date && meta.end_date) {
      followup.push(`${meta.start_date} to ${meta.end_date}`);
    }
    setText('header-followup-span', followup.join(' • '));
    setText('kernel-badge', `W = ${activeWindow}d`);
    setText('kpi-window-badge', `Active: ${activeWindow}d`);
    setText('perm-badge', `W = ${activeWindow}d`);
    setText('effect-window-badge', `W = ${activeWindow}d`);
    setText('legend-wce-label', `WCE dose (${activeWindow}d)`);
    setText(
      'timeline-badge',
      meta.start_date && meta.end_date
        ? `${meta.start_date} to ${meta.end_date}`
        : `${meta.n_days} days`
    );

    if (activeWindow === 0) {
      setText(
        'kernel-desc',
        'W = 0 uses today’s stims only. There is no fade into the past.'
      );
    } else {
      setText(
        'kernel-desc',
        `W = ${activeWindow} controls the fade, not a hard cutoff. A stim from ${activeWindow} days ago still counts about one-third as much as today. Half of the total weight is in the last ${fmt(half, 1)} days; 90% is in the last ${fmt(kData.ninety_pct, 1)} days.`
      );
    }

    const r2Pct = wData.r2 == null ? null : wData.r2 * 100;
    setText('kpi-r2', fmt(wData.r2, 4));
    setText('kpi-r2-sub', r2Pct == null ? '' : `${r2Pct.toFixed(1)}% deviance explained`);
    const pText =
      wData.p_val == null ? '—' : `p = ${fmt(wData.p_val, 4)}`;
    setText('kpi-pval', pText);
    setText(
      'kpi-pval-sub',
      nValid == null ? '' : `${nValid} of ${nTotal} valid shuffles`
    );
    setText('kpi-dev-red', r2Pct == null ? '—' : `−${r2Pct.toFixed(1)}%`);
    setText(
      'kpi-corr',
      fData && fData.corr_r != null ? `r = ${fmt(fData.corr_r, 2)}` : '—'
    );
    setText(
      'kpi-corr-sub',
      fData && fData.aic != null ? `AIC: ${Math.round(fData.aic).toLocaleString()}` : ''
    );
    setText(
      'kpi-dev-model',
      wData.deviance_model == null ? '—' : Math.round(wData.deviance_model).toLocaleString()
    );
    setText(
      'kpi-dev-null',
      wData.deviance_null == null ? '—' : Math.round(wData.deviance_null).toLocaleString()
    );
    setText('kpi-converged', wData.converged ? 'Yes' : 'No');

    if (wData.r2 == null) {
      const reason = wData.failure_reason ? `: ${wData.failure_reason}` : '.';
      setText(
        'kpi-explainer',
        `The model could not be fitted for this window${reason}`
      );
      setText(
        'perm-explainer',
        'Permutation comparison is withheld because the true model could not be fitted for this window.'
      );
      setText(
        'effect-explainer',
        'Effects and fit are withheld because the true model could not be fitted for this window.'
      );
    } else if (!wData.available) {
      setHtml(
        'kpi-explainer',
        'This lookback has no valid permutation statistics, so p-values and null intervals are withheld.'
      );
      setHtml(
        'perm-explainer',
        'No finite null R² values are available for this window.'
      );
      setHtml('effect-explainer', 'Effects and fit are withheld until permutation statistics are valid.');
    } else {
      setHtml(
        'kpi-explainer',
        `Network features explain <b>${r2Pct.toFixed(1)}%</b> of in-sample WCE-dose deviance at this window (${pText}; ${nValid} valid permutations).`
      );
      if (wData.r2 > wData.perm_r2_max) {
        setHtml(
          'perm-explainer',
          `True R² (<b>${fmt(wData.r2, 4)}</b>) exceeds every valid null (max ${fmt(wData.perm_r2_max, 4)}).`
        );
      } else if (wData.r2 > wData.perm_r2_p95) {
        setHtml(
          'perm-explainer',
          `True R² (<b>${fmt(wData.r2, 4)}</b>) exceeds the 95th percentile of valid nulls (${fmt(wData.perm_r2_p95, 4)}).`
        );
      } else {
        setHtml(
          'perm-explainer',
          `True R² (<b>${fmt(wData.r2, 4)}</b>) falls inside the valid-null envelope at this lookback.`
        );
      }
      setHtml(
        'effect-explainer',
        `Top: standardized effects. Bottom: fitted expected dose vs observed WCE dose on ${wData.nobs} complete days (r = ${fmt(fData && fData.corr_r, 2)}).`
      );
    }

    const peak = peakWindow();
    const peakR2 = appData.windows_data[String(peak)] && appData.windows_data[String(peak)].r2;
    setHtml(
      'traj-r2-explainer',
      `Largest finite true R² is at <b>${peak}d</b>${
        peakR2 == null ? '' : ` (${(peakR2 * 100).toFixed(1)}%)`
      }. Click a point to inspect that lookback.`
    );
    setHtml(
      'timeline-explainer',
      `Daily stimulations, WCE overlay at ${activeWindow}d, NTF factors, and line-length CoVR across ${meta.n_days} implant-relative days.`
    );

    setText('perm-null-p95', fmt(wData.perm_r2_p95, 4));
    setText('perm-null-max', fmt(wData.perm_r2_max, 4));
    setText('perm-true-r2', fmt(wData.r2, 4));

    renderKernelPlot(kData);
    renderPermutationPlot(wData);
    renderTimelinePlot();
    renderTrajectoryR2Plot();
    renderTrajectoryBetasPlot();
    renderBetasBarPlot(wData);
    renderObsFitPlot(fData);
  }

  function renderKernelPlot(kData) {
    const el = document.getElementById('plot-kernel');
    if (!el || !window.Plotly) return;
    const weights = kData.k_weights || [];
    const days = kData.k_days || [];
    const shapes = [];
    if (kData.half_life > 0 && days.length) {
      const maxX = Math.max(...days);
      if (kData.half_life <= maxX) {
        shapes.push({
          type: 'line',
          x0: kData.half_life,
          x1: kData.half_life,
          y0: 0,
          y1: Math.max(...weights, 0),
          line: { color: COLORS.amber, width: 1.5, dash: 'dot' },
        });
      }
    }
    window.Plotly.react(
      el,
      [
        {
          x: days,
          y: weights,
          type: 'scatter',
          mode: 'lines',
          line: { color: COLORS.teal, width: 2.5 },
          fill: 'tozeroy',
          fillcolor: 'rgba(20, 184, 166, 0.15)',
          name: 'Kernel weight',
        },
      ],
      plotLayout({
        margin: { t: 10, r: 15, b: 35, l: 40 },
        xaxis: {
          title: { text: 'Days lookback (τ)', font: titleFont },
          tickfont: axisFont,
          gridcolor: COLORS.grid,
          zeroline: false,
        },
        yaxis: { tickfont: axisFont, gridcolor: COLORS.grid, zeroline: false },
        shapes,
      }),
      plotOpts()
    );
  }

  function renderPermutationPlot(wData) {
    const el = document.getElementById('plot-permutation');
    if (!el || !window.Plotly) return;
    const values = wData.perm_r2_values || [];
    if (!values.length || wData.r2 == null) {
      window.Plotly.purge(el);
      return;
    }
    const maxHist = Math.max(...values);
    const xUpper = Math.max((wData.r2 || 0) * 1.2, maxHist * 1.25, 0.06);
    window.Plotly.react(
      el,
      [
        {
          x: values,
          type: 'histogram',
          nbinsx: 18,
          marker: { color: 'rgba(148, 163, 184, 0.45)', line: { color: COLORS.slate, width: 1 } },
          name: 'Permuted null',
        },
      ],
      plotLayout({
        margin: { t: 30, r: 25, b: 35, l: 35 },
        xaxis: {
          range: [-0.002, xUpper],
          title: { text: 'Deviance R²', font: titleFont },
          tickfont: axisFont,
          gridcolor: COLORS.grid,
          zeroline: false,
        },
        yaxis: { tickfont: axisFont, gridcolor: COLORS.grid, zeroline: false },
        shapes: [
          {
            type: 'line',
            x0: wData.r2,
            x1: wData.r2,
            y0: 0,
            y1: 1,
            yref: 'paper',
            line: { color: COLORS.teal, width: 2.5, dash: 'dash' },
          },
          {
            type: 'line',
            x0: wData.perm_r2_p95,
            x1: wData.perm_r2_p95,
            y0: 0,
            y1: 1,
            yref: 'paper',
            line: { color: COLORS.amber, width: 1.5, dash: 'dot' },
          },
        ],
        annotations: [
          {
            x: wData.r2,
            y: 0.88,
            yref: 'paper',
            text: `True R²: ${fmt(wData.r2, 4)}`,
            showarrow: true,
            arrowhead: 2,
            arrowcolor: COLORS.teal,
            ax: wData.r2 > xUpper * 0.72 ? -45 : 0,
            ay: -22,
            font: { size: 10, color: COLORS.teal },
            bgcolor: 'rgba(255,255,255,0.95)',
            bordercolor: COLORS.teal,
            borderwidth: 1,
          },
        ],
      }),
      plotOpts()
    );
  }

  function renderTimelinePlot() {
    const el = document.getElementById('plot-timeline');
    const tl = appData && appData.timeline;
    if (!el || !tl || !window.Plotly) return;
    const wce = (tl.wce_smoothed || {})[String(activeWindow)] || [];
    const traces = [
      {
        x: tl.dates,
        y: tl.tx_dose,
        type: 'bar',
        name: 'Daily stims',
        marker: { color: 'rgba(148, 163, 184, 0.45)' },
        yaxis: 'y',
      },
      {
        x: tl.dates,
        y: wce,
        type: 'scatter',
        mode: 'lines',
        name: `WCE dose (${activeWindow}d)`,
        line: { color: COLORS.teal, width: 2.5 },
        yaxis: 'y',
      },
      {
        x: tl.dates,
        y: (tl.dx_le || []).map((v) => (v > 0 ? v : null)),
        type: 'scatter',
        mode: 'markers',
        name: 'Long episodes',
        marker: { color: COLORS.rose, size: 6, symbol: 'diamond' },
        yaxis: 'y',
      },
      {
        x: tl.dates,
        y: tl.fac_0,
        type: 'scatter',
        mode: 'lines+markers',
        name: 'NTF Fac_0',
        line: { color: COLORS.blue, width: 1.8 },
        marker: { size: 3 },
        yaxis: 'y2',
        connectgaps: true,
      },
      {
        x: tl.dates,
        y: tl.fac_1,
        type: 'scatter',
        mode: 'lines+markers',
        name: 'NTF Fac_1',
        line: { color: COLORS.amber, width: 1.8 },
        marker: { size: 3 },
        yaxis: 'y2',
        connectgaps: true,
      },
      {
        x: tl.dates,
        y: tl.fac_2,
        type: 'scatter',
        mode: 'lines+markers',
        name: 'NTF Fac_2',
        line: { color: COLORS.purple, width: 1.8 },
        marker: { size: 3 },
        yaxis: 'y2',
        connectgaps: true,
      },
      {
        x: tl.dates,
        y: tl.ll_covr,
        type: 'scatter',
        mode: 'lines+markers',
        name: 'LL CoVR',
        line: { color: COLORS.orange, width: 2 },
        marker: { size: 3.5 },
        yaxis: 'y3',
        connectgaps: true,
      },
    ];
    window.Plotly.react(
      el,
      traces,
      plotLayout({
        margin: { t: 20, r: 20, b: 40, l: 70 },
        hovermode: 'x unified',
        xaxis: {
          type: 'date',
          showgrid: true,
          gridcolor: COLORS.grid,
          tickfont: axisFont,
        },
        yaxis: {
          domain: [0.58, 1.0],
          title: { text: 'Therapy dose', font: { size: 11, color: COLORS.teal } },
          tickfont: axisFont,
          gridcolor: COLORS.grid,
          zeroline: false,
        },
        yaxis2: {
          domain: [0.26, 0.52],
          title: { text: 'NTF factors', font: { size: 11, color: COLORS.blue } },
          tickfont: axisFont,
          gridcolor: COLORS.grid,
          zeroline: false,
        },
        yaxis3: {
          domain: [0.0, 0.2],
          title: { text: 'Line-length CoVR', font: { size: 11, color: COLORS.orange } },
          tickfont: axisFont,
          gridcolor: COLORS.grid,
          zeroline: false,
        },
      }),
      { responsive: true }
    );
  }

  function logWindows(windows) {
    return (windows || []).map((w) => (w === 0 ? 0.1 : w));
  }

  function renderTrajectoryR2Plot() {
    const el = document.getElementById('plot-trajectory-r2');
    const tr = appData && appData.trajectories;
    if (!el || !tr || !window.Plotly) return;
    const xs = logWindows(tr.windows);
    const ribbonX = [...xs, ...[...xs].reverse()];
    const ribbonY = [...(tr.null_p95 || []), ...[...(tr.null_p05 || [])].reverse()];
    window.Plotly.react(
      el,
      [
        {
          x: ribbonX,
          y: ribbonY,
          fill: 'toself',
          fillcolor: 'rgba(148, 163, 184, 0.18)',
          line: { color: 'transparent' },
          name: 'Permuted null (95% CI)',
          hoverinfo: 'none',
        },
        {
          x: xs,
          y: tr.null_max,
          mode: 'lines',
          line: { color: 'rgba(100, 116, 139, 0.6)', width: 1.5, dash: 'dot' },
          name: 'Max null',
        },
        {
          x: xs,
          y: tr.true_r2,
          mode: 'lines+markers',
          line: { color: COLORS.teal, width: 2.5 },
          marker: {
            size: (tr.windows || []).map((w) => (w === activeWindow ? 10 : 6)),
            color: (tr.windows || []).map((w) => (w === activeWindow ? COLORS.amber : COLORS.teal)),
            line: { color: '#0f172a', width: 1 },
          },
          name: 'True model R²',
        },
      ],
      plotLayout({
        margin: { t: 15, r: 15, b: 45, l: 50 },
        xaxis: {
          type: 'log',
          title: { text: 'WCE lookback (days, log)', font: titleFont },
          tickvals: [0.1, 1, 2, 4, 7, 14, 30, 90, 180, 360, 720],
          ticktext: ['0', '1', '2', '4', '7', '14', '30', '90', '180', '360', '720'],
          tickfont: axisFont,
          gridcolor: COLORS.grid,
        },
        yaxis: {
          title: { text: 'Deviance explained (R²)', font: titleFont },
          tickfont: axisFont,
          gridcolor: COLORS.grid,
        },
      }),
      plotOpts()
    );
    if (!r2ClickBound) {
      el.on('plotly_click', (data) => {
        if (!data.points || !data.points.length || !appData) return;
        const clicked = data.points[0].x <= 0.1 ? 0 : Math.round(data.points[0].x);
        let closest = appData.metadata.windows[0];
        let minDiff = Infinity;
        appData.metadata.windows.forEach((w) => {
          const diff = Math.abs(w - clicked);
          if (diff < minDiff) {
            minDiff = diff;
            closest = w;
          }
        });
        setWindow(closest);
      });
      r2ClickBound = true;
    }
  }

  function renderTrajectoryBetasPlot() {
    const el = document.getElementById('plot-trajectory-betas');
    const tr = appData && appData.trajectories;
    if (!el || !tr || !window.Plotly) return;
    const xs = logWindows(tr.windows);
    const series = [
      { key: 'Fac_0', color: COLORS.blue, name: 'Fac_0' },
      { key: 'Fac_1', color: COLORS.amber, name: 'Fac_1' },
      { key: 'Fac_2', color: COLORS.purple, name: 'Fac_2' },
      { key: 'LL_CoVR', color: COLORS.orange, name: 'LL CoVR' },
    ];
    window.Plotly.react(
      el,
      series.map((item) => ({
        x: xs,
        y: (tr.betas || {})[item.key] || [],
        mode: 'lines+markers',
        name: item.name,
        line: { color: item.color, width: 2 },
        marker: { size: 5 },
      })),
      plotLayout({
        margin: { t: 30, r: 15, b: 45, l: 50 },
        showlegend: true,
        legend: { font: { size: 10, color: '#64748b' }, orientation: 'h', x: 0, y: 1.18 },
        xaxis: {
          type: 'log',
          title: { text: 'WCE lookback (days, log)', font: titleFont },
          tickvals: [0.1, 1, 2, 4, 7, 14, 30, 90, 180, 360, 720],
          ticktext: ['0', '1', '2', '4', '7', '14', '30', '90', '180', '360', '720'],
          tickfont: axisFont,
          gridcolor: COLORS.grid,
        },
        yaxis: {
          title: { text: 'Standardized beta (β)', font: titleFont },
          tickfont: axisFont,
          gridcolor: COLORS.grid,
          zeroline: true,
          zerolinecolor: '#cbd5e1',
        },
      }),
      plotOpts()
    );
  }

  function renderBetasBarPlot(wData) {
    const el = document.getElementById('plot-betas-bar');
    if (!el || !window.Plotly) return;
    if (!wData.available || !wData.betas) {
      window.Plotly.purge(el);
      return;
    }
    const keys = ['LL_CoVR', 'Fac_0', 'Fac_1', 'Fac_2'];
    const labels = ['LL CoVR', 'NTF Fac_0', 'NTF Fac_1', 'NTF Fac_2'];
    const colors = [COLORS.orange, COLORS.blue, COLORS.amber, COLORS.purple];
    const vals = keys.map((k) => wData.betas[k]);
    const hover = keys.map((k) => {
      const ci = (wData.perm_betas_ci || {})[k] || {};
      const rr = (wData.rate_ratios || {})[k];
      return `β: ${fmt(wData.betas[k], 4)}<br>Rate ratio: ${fmt(rr, 3)}x<br>Null 95% CI: [${fmt(ci.p05, 3)}, ${fmt(ci.p95, 3)}]`;
    });
    window.Plotly.react(
      el,
      [
        {
          y: labels,
          x: vals,
          type: 'bar',
          orientation: 'h',
          marker: { color: colors },
          text: vals.map((v) => (v > 0 ? `+${fmt(v, 3)}` : fmt(v, 3))),
          textposition: 'auto',
          hovertext: hover,
          hoverinfo: 'text',
        },
      ],
      plotLayout({
        margin: { t: 5, r: 15, b: 30, l: 80 },
        xaxis: {
          title: { text: 'Standardized beta (effect per 1 SD)', font: titleFont },
          tickfont: axisFont,
          gridcolor: COLORS.grid,
          zeroline: true,
          zerolinecolor: '#94a3b8',
        },
        yaxis: { tickfont: { size: 10, color: '#334155' } },
      }),
      plotOpts()
    );
  }

  function renderObsFitPlot(fData) {
    const el = document.getElementById('plot-obs-fit');
    if (!el || !window.Plotly) return;
    if (!fData || !fData.observed || !fData.predicted) {
      window.Plotly.purge(el);
      return;
    }
    const maxVal = Math.max(...fData.observed, ...fData.predicted, 0);
    window.Plotly.react(
      el,
      [
        {
          x: fData.predicted,
          y: fData.observed,
          mode: 'markers',
          type: 'scatter',
          marker: { color: COLORS.teal, size: 4.5, opacity: 0.65 },
          hovertext: (fData.comp_dates || []).map(
            (d, i) => `${d}<br>Fitted: ${fData.predicted[i]}<br>Observed: ${fData.observed[i]}`
          ),
          hoverinfo: 'text',
          name: 'Complete day',
        },
        {
          x: [0, maxVal],
          y: [0, maxVal],
          mode: 'lines',
          line: { color: COLORS.slate, width: 1.5, dash: 'dot' },
          hoverinfo: 'none',
          name: 'Identity',
        },
      ],
      plotLayout({
        margin: { t: 5, r: 15, b: 35, l: 80 },
        xaxis: {
          title: { text: 'Fitted expected dose E[Y]', font: titleFont },
          tickfont: axisFont,
          gridcolor: COLORS.grid,
        },
        yaxis: {
          title: { text: 'Observed WCE dose', font: titleFont },
          tickfont: axisFont,
          gridcolor: COLORS.grid,
        },
      }),
      plotOpts()
    );
  }

  async function loadPatient() {
    if (!patientSelect || !patientSelect.value) {
      showNoPatient();
      return;
    }
    if (request) request.abort();
    request = new AbortController();
    try {
      const response = await fetch(
        `/api/net-reorg/patient/${encodeURIComponent(patientSelect.value)}/poisson-glm`,
        { signal: request.signal }
      );
      const data = await response.json();
      if (!response.ok) {
        const detail = data && data.detail ? data.detail : 'Failed to load Poisson GLM artifacts.';
        showUnavailable(typeof detail === 'string' ? detail : JSON.stringify(detail));
        return;
      }
      if (!data || data.available === false) {
        showUnavailable(data && data.message ? data.message : 'Poisson GLM results are not available.');
        return;
      }
      appData = data;
      activeWindow = Number(data.metadata.default_window);
      showViz();
      initPills();
      updateDashboard();
    } catch (err) {
      if (err && /** @type {any} */ (err).name === 'AbortError') return;
      showUnavailable(err instanceof Error ? err.message : 'Failed to load Poisson GLM results.');
    }
  }

  function closeHelpPopovers(except) {
    document.querySelectorAll('.help-tooltip.is-open').forEach((tip) => {
      if (except && tip === except) return;
      tip.classList.remove('is-open');
      const btn = tip.querySelector('.help-btn');
      if (btn) btn.setAttribute('aria-expanded', 'false');
    });
  }

  document.querySelectorAll('.help-btn').forEach((btn) => {
    btn.addEventListener('click', (event) => {
      event.preventDefault();
      event.stopPropagation();
      const tip = btn.closest('.help-tooltip');
      if (!tip) return;
      const willOpen = !tip.classList.contains('is-open');
      closeHelpPopovers();
      if (willOpen) {
        tip.classList.add('is-open');
        btn.setAttribute('aria-expanded', 'true');
      }
    });
  });
  document.querySelectorAll('.help-popover').forEach((popover) => {
    popover.addEventListener('click', (event) => event.stopPropagation());
  });
  document.addEventListener('click', () => closeHelpPopovers());
  document.addEventListener('keydown', (event) => {
    if (event.key === 'Escape') closeHelpPopovers();
  });

  if (patientSelect) {
    patientSelect.addEventListener('change', () => {
      const pid = patientSelect.value;
      const url = new URL(window.location.href);
      if (pid) url.searchParams.set('patient_id', pid);
      else url.searchParams.delete('patient_id');
      window.location.assign(`${url.pathname}${url.search}`);
    });
  }
  if (guideOpen) guideOpen.addEventListener('click', () => toggleGuide(false));
  if (guideClose) guideClose.addEventListener('click', () => toggleGuide(true));
  if (backdrop) backdrop.addEventListener('click', () => toggleGuide(true));

  loadPatient();
});
