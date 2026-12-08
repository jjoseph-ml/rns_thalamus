document.addEventListener("DOMContentLoaded", () => {
  loadFig1d();
  loadFig2();
  bindFig2OverlayClose("fig2-patients");
  bindFig2OverlayClose("fig2-rawplv");
  bindFig2OverlayClose("fig2-expand");
  const fig2Horizon = document.getElementById("fig2-horizon");
  if (fig2Horizon) {
    fig2Horizon.addEventListener("change", loadFig2);
  }
  const fig2Fill = document.getElementById("fig2-fill");
  if (fig2Fill) {
    fig2Fill.addEventListener("change", loadFig2);
  }
  const fig2Baseline = document.getElementById("fig2-baseline");
  if (fig2Baseline) {
    fig2Baseline.addEventListener("change", loadFig2);
  }
  const fig2Method = document.getElementById("fig2-method");
  if (fig2Method) {
    fig2Method.addEventListener("change", loadFig2);
  }
  const fig2RawPlvView = document.getElementById("fig2-rawplv-view");
  if (fig2RawPlvView) {
    fig2RawPlvView.addEventListener("change", renderFig2RawPlv);
  }
  loadFig3();
  const fig3Horizon = document.getElementById("fig3-horizon");
  if (fig3Horizon) fig3Horizon.addEventListener("change", loadFig3);
  loadFig4();
  bindHelpModal("fig2");
  bindHelpModal("fig3");
  bindHelpModal("fig4");
  const patientSelect = document.getElementById("fig4-patient");
  if (patientSelect) {
    patientSelect.addEventListener("change", () => {
      loadFig4(patientSelect.value || undefined);
    });
  }
});

function bindHelpModal(prefix) {
  const overlay = document.getElementById(prefix + "-help-modal");
  const openBtn = document.getElementById(prefix + "-help-open");
  const closeBtn = document.getElementById(prefix + "-help-close");
  if (!overlay || !openBtn) return;
  function openModal() {
    overlay.classList.add("is-open");
    overlay.setAttribute("aria-hidden", "false");
  }
  function closeModal() {
    overlay.classList.remove("is-open");
    overlay.setAttribute("aria-hidden", "true");
  }
  openBtn.addEventListener("click", openModal);
  if (closeBtn) closeBtn.addEventListener("click", closeModal);
  overlay.addEventListener("click", (event) => {
    if (event.target === overlay) closeModal();
  });
  document.addEventListener("keydown", (event) => {
    if (event.key === "Escape" && overlay.classList.contains("is-open")) closeModal();
  });
}

function renderFig1dPanel(panel, showYTitle) {
  const month = panel.horizon_months;
  const plotEl = document.getElementById("fig1d-plot-" + month);
  const summaryEl = document.getElementById("fig1d-summary-" + month);
  const missingEl = document.getElementById("fig1d-missing-" + month);
  if (!plotEl) return;
  const traces = (panel.groups || [])
    .filter((group) => group.key === "Responders" || group.key === "Non Responders")
    .filter((group) => group.n_plotted > 0)
    .map((group) => ({
      type: "box",
      name: group.label,
      x: group.y.map(() => group.label),
      y: group.y,
      boxpoints: "all",
      jitter: 0.35,
      pointpos: 0,
      marker: { color: group.color, size: 8 },
      line: { color: group.color },
      fillcolor: "rgba(255,255,255,0)",
      hoverinfo: "y+name",
    }));
  const pText =
    panel.welch_p == null
      ? "Welch P n/a"
      : "Welch P=" + Number(panel.welch_p).toExponential(2);
  if (summaryEl) {
    summaryEl.textContent =
      "n=" + panel.n_plotted + "/" + panel.n_total +
      ". mean=" + (panel.mean_pct == null ? "n/a" : Number(panel.mean_pct).toFixed(1) + "%") +
      ". off-scale (beyond ±" + panel.y_cap + "%)=" + panel.n_off_scale +
      ". " + pText;
  }
  if (missingEl) {
    const skipped = panel.skipped || [];
    missingEl.textContent = skipped.length ? skipped.length + " excluded" : "";
  }
  Plotly.newPlot(
    plotEl,
    traces,
    {
      margin: { t: 8, r: 8, b: 44, l: showYTitle ? 48 : 36 },
      yaxis: {
        title: showYTitle ? "Seizure rate change (%, 0 = no change)" : "",
        range: [-panel.y_cap, panel.y_cap],
        zeroline: true,
      },
      xaxis: { title: "" },
      showlegend: showYTitle,
      legend: { font: { size: 10 } },
      paper_bgcolor: "#ffffff",
      plot_bgcolor: "#ffffff",
    },
    { responsive: true, displayModeBar: false }
  );
}

function loadFig1d() {
  const firstPlot = document.getElementById("fig1d-plot-6");
  if (!firstPlot) return;
  fetch("/api/paper_viz/fig1d")
    .then(async (response) => {
      const data = await response.json();
      if (!response.ok) throw new Error(data.detail || "Fig 1D data unavailable");
      return data;
    })
    .then((data) => {
      (data.panels || []).forEach((panel, index) => renderFig1dPanel(panel, index === 0));
    })
    .catch((err) => {
      [6, 12, 18].forEach((month) => {
        const summaryEl = document.getElementById("fig1d-summary-" + month);
        if (summaryEl) summaryEl.textContent = err.message || "Fig 1D failed to load.";
      });
    });
}

function fig2Fill(hex, alpha = 0.22) {
  const h = String(hex || "#888888").replace("#", "");
  const r = parseInt(h.slice(0, 2), 16);
  const g = parseInt(h.slice(2, 4), 16);
  const b = parseInt(h.slice(4, 6), 16);
  return "rgba(" + r + "," + g + "," + b + "," + alpha + ")";
}

const fig2ModalTriggers = {};

function bindFig2OverlayClose(prefix) {
  const overlay = document.getElementById(prefix + "-modal");
  const closeBtn = document.getElementById(prefix + "-close");
  if (!overlay) return;
  function close() {
    overlay.classList.remove("is-open");
    overlay.setAttribute("aria-hidden", "true");
    const trigger = fig2ModalTriggers[prefix];
    delete fig2ModalTriggers[prefix];
    if (trigger && document.contains(trigger)) trigger.focus();
  }
  if (closeBtn) closeBtn.addEventListener("click", close);
  overlay.addEventListener("click", (event) => {
    if (event.target === overlay) close();
  });
  document.addEventListener("keydown", (event) => {
    if (event.key === "Escape" && overlay.classList.contains("is-open")) close();
  });
}

const FIG2_PATIENT_COLORS = [
  "#e41a1c", "#377eb8", "#4daf4a", "#984ea3", "#ff7f00",
  "#a65628", "#f781bf", "#999999", "#66c2a5", "#fc8d62",
  "#8da0cb", "#e78ac3", "#a6d854", "#ffd92f", "#e5c494",
  "#b3b3b3", "#1b9e77", "#d95f02", "#7570b3", "#e7298a",
  "#66a61e", "#e6ab02", "#a6761d", "#666666",
];

const FIG2_BASELINE_STEP_LABELS = {
  first_90_recording_days: "90 days from first recording",
  month: "first month",
  three_months: "first 3 months",
  best_fit: "best fit",
  first_recorded_month: "first recorded month (best-fit guard)",
};

// The window steps average recorded days; best fit has none in its window.
function fig2BaselineStepText(patient) {
  const label = FIG2_BASELINE_STEP_LABELS[patient.baseline_step] || patient.baseline_step;
  return patient.baseline_step === "best_fit"
    ? label
    : label + ", " + patient.baseline_n_days + " recorded days";
}

function fig2BaselineTitle(data) {
  return data.baseline_label ? " · Baseline: " + data.baseline_label : "";
}

// One patient's baseline window as a translucent flat bar at height y. A line only
// reports hover at its vertices, so vertices are spaced along the bar.
// The window end is exclusive, so the hover names its last day as end - 1.
// Returns null when the window starts past the plotted range.
function fig2BaselineBar(patient, index, y, baselineWindows, xMax) {
  const [start, end] = baselineWindows[patient.patient_id];
  if (start >= xMax) return null;
  const stop = Math.min(end, xMax);
  const xs = [];
  for (let day = start; day < stop; day += 15) xs.push(day);
  xs.push(stop);
  const color = FIG2_PATIENT_COLORS[index % FIG2_PATIENT_COLORS.length];
  const hover =
    patient.patient_id +
    "<br>Baseline PLV " + patient.baseline_plv.toFixed(3) +
    ", window d" + start + " to d" + (end - 1) +
    "<br>" + fig2BaselineStepText(patient);
  return {
    type: "scatter",
    mode: "lines",
    x: xs,
    y: xs.map(() => y),
    line: { color: fig2Fill(color, 0.4), width: 8 },
    text: xs.map(() => hover),
    hoverinfo: "text",
    showlegend: false,
    legendgroup: patient.patient_id,
  };
}

// A window past the plotted range gets no bar, so name it in a note instead.
function fig2SetBeyondPlotNote(id, band, data) {
  const el = document.getElementById(id);
  if (!el) return;
  const xMax = data.x_max || 720;
  el.textContent = Object.entries(band.baseline_windows)
    .filter(([, [start]]) => start >= xMax)
    .map(([pid, [start, end]]) => pid + " baseline d" + start + " to d" + (end - 1) + " (beyond plot)")
    .join("; ");
  el.hidden = !el.textContent;
}

function fig2RawPlvGroupTraces(band) {
  const traces = [];
  Object.keys(band.raw_plv || {}).forEach((key) => {
    const series = (band.raw_plv || {})[key] || {};
    const xs = series.x || [];
    const ys = series.y || [];
    if (!xs.length) return;
    const groupInfo = (band.groups || {})[key] || {};
    const color = groupInfo.color || "#888888";
    const nFilled = series.n_filled || xs.map(() => 0);
    const nRecorded = series.n_recorded || xs.map(() => 0);
    const hi = ys.map((v, i) => v + ((series.sem || [])[i] || 0));
    const lo = ys.map((v, i) => v - ((series.sem || [])[i] || 0));
    traces.push({
      type: "scatter",
      x: xs.concat(xs.slice().reverse()),
      y: hi.concat(lo.slice().reverse()),
      fill: "toself",
      fillcolor: fig2Fill(color),
      line: { width: 0 },
      hoverinfo: "skip",
      showlegend: false,
    });
    traces.push({
      type: "scatter",
      mode: "lines+markers",
      name: (groupInfo.label || key) + " (n=" + (groupInfo.n_patients != null ? groupInfo.n_patients : 0) + ")",
      x: xs,
      y: ys,
      marker: {
        size: 5,
        symbol: nFilled.map((f) => (f > 0 ? "triangle-up" : "circle")),
      },
      customdata: nRecorded.map(
        (n, i) => n + " recorded, " + (nFilled[i] || 0) + " filled"
      ),
      hovertemplate:
        "%{y:.3f}<br>%{x} d<br>%{customdata} patients<extra>" +
        (groupInfo.label || key) +
        "</extra>",
      line: { color: color, width: 2 },
    });
  });
  return traces;
}

function fig2RawPlvPatientTraces(band, data) {
  const fillOn = Boolean(data.fill_gaps);
  const xMax = data.x_max || 720;
  const traces = [];
  (band.patients || []).forEach((patient, index) => {
    const color = FIG2_PATIENT_COLORS[index % FIG2_PATIENT_COLORS.length];
    const imputed = patient.imputed || patient.x.map(() => false);
    const allFilled = fillOn && imputed.length > 0 && imputed.every(Boolean);
    const slope = patient.fit_slope_per_year;
    const slopeText = slope == null ? "" :
      ' <span style="color:' + (slope >= 0 ? "#15803d" : "#dc2626") + '">' +
      (slope >= 0 ? "+" : "") + slope.toFixed(3) + "/yr</span>";
    traces.push({
      type: "scatter",
      mode: "lines",
      name: patient.patient_id + " (" + patient.group + ")" + slopeText,
      legendgroup: patient.patient_id,
      x: patient.x,
      y: patient.raw_y,
      customdata: imputed.map((flag) => (flag ? "filled" : "recorded")),
      line: { color: color, width: 1.5, dash: allFilled ? "dash" : "solid" },
      hovertemplate:
        patient.patient_id +
        " (" + patient.group + ")<br>%{x} d<br>%{y:.3f} (%{customdata})" +
        (slopeText ? "<br>Linear fit slope" + slopeText + " PLV" : "") +
        "<extra></extra>",
      hoverlabel: { bgcolor: "#ffffff", bordercolor: color, font: { color: "#111827" } },
    });
    traces.push({
      type: "scatter",
      mode: "lines",
      x: [0, xMax],
      y: [patient.baseline_plv, patient.baseline_plv],
      line: { color: fig2Fill(color, 0.45), width: 1, dash: "dot" },
      hoverinfo: "skip",
      showlegend: false,
      legendgroup: patient.patient_id,
    });
    const bar = fig2BaselineBar(patient, index, patient.baseline_plv, band.baseline_windows, xMax);
    if (bar) traces.push(bar);
  });
  return traces;
}

// Set by openFig2RawPlv so the Groups | Patients select, bound once in init, can redraw.
let fig2RawPlvCurrent = null;

function openFig2RawPlv(panel, band, data) {
  const overlay = document.getElementById("fig2-rawplv-modal");
  const plotEl = document.getElementById("fig2-rawplv-plot");
  if (!overlay || !plotEl) return;
  fig2RawPlvCurrent = { panel, band, data };
  const viewEl = document.getElementById("fig2-rawplv-view");
  if (viewEl) viewEl.value = "groups";
  overlay.classList.add("is-open");
  overlay.setAttribute("aria-hidden", "false");
  const rawCloseBtn = document.getElementById("fig2-rawplv-close");
  if (rawCloseBtn) rawCloseBtn.focus();
  renderFig2RawPlv();
}

function renderFig2RawPlv() {
  const { panel, band, data } = fig2RawPlvCurrent;
  const titleEl = document.getElementById("fig2-rawplv-title");
  const plotEl = document.getElementById("fig2-rawplv-plot");
  const viewEl = document.getElementById("fig2-rawplv-view");
  const byPatient = Boolean(viewEl) && viewEl.value === "patients";
  const label = panel.label.split(" (")[0] + " · " + band.band;
  const fillLabels = { off: "recorded only", ma: "MA (90 d)", line: "Best fit", locf: "LOCF" };
  if (titleEl) {
    titleEl.textContent =
      "Raw PLV" + (byPatient ? " by patient" : "") + " — " + label +
      " (" + (fillLabels[data.fill_mode] || data.fill_mode) + ")" + fig2BaselineTitle(data);
  }
  const groupsNote = document.getElementById("fig2-rawplv-note");
  if (groupsNote) groupsNote.hidden = byPatient;
  const patientsNote = document.getElementById("fig2-rawplv-note-patients");
  if (patientsNote) patientsNote.hidden = !byPatient;
  const beyondEl = document.getElementById("fig2-rawplv-beyond");
  if (byPatient) {
    fig2SetBeyondPlotNote("fig2-rawplv-beyond", band, data);
  } else if (beyondEl) {
    beyondEl.hidden = true;
  }
  const traces = byPatient
    ? fig2RawPlvPatientTraces(band, data)
    : fig2RawPlvGroupTraces(band);
  Plotly.newPlot(
    plotEl,
    traces,
    {
      margin: { t: 8, r: 8, b: 48, l: 56 },
      xaxis: {
        title: "Days post-implant",
        range: [0, data.x_max || 720],
        dtick: 180,
      },
      yaxis: {
        title: "PLV (raw)",
        autorange: true,
        zeroline: true,
      },
      legend: byPatient
        ? { orientation: "v", font: { size: 10 } }
        : { orientation: "h", y: 1.15, font: { size: 10 } },
      paper_bgcolor: "#ffffff",
      plot_bgcolor: "#ffffff",
    },
    { responsive: true, displayModeBar: false }
  ).then(() => Plotly.Plots.resize(plotEl));
}

function openFig2Patients(panel, band, data) {
  const overlay = document.getElementById("fig2-patients-modal");
  const titleEl = document.getElementById("fig2-patients-title");
  const plotEl = document.getElementById("fig2-patients-plot");
  if (!overlay || !plotEl) return;
  const label = panel.label.split(" (")[0] + " · " + band.band;
  if (titleEl) titleEl.textContent = label + fig2BaselineTitle(data);
  overlay.classList.add("is-open");
  overlay.setAttribute("aria-hidden", "false");
  const patientsCloseBtn = document.getElementById("fig2-patients-close");
  if (patientsCloseBtn) patientsCloseBtn.focus();
  fig2SetBeyondPlotNote("fig2-patients-beyond", band, data);
  const fillOn = Boolean(data.fill_gaps);
  const xMax = data.x_max || 720;
  const traces = (band.patients || []).map((patient, index) => {
    const imputed = patient.imputed || patient.x.map(() => false);
    const allFilled = fillOn && imputed.length > 0 && imputed.every(Boolean);
    return {
      type: "scatter",
      mode: "lines",
      name: patient.patient_id + " (" + patient.group + ")",
      legendgroup: patient.patient_id,
      x: patient.x,
      y: patient.y,
      customdata: imputed.map((flag) => (flag ? "filled" : "recorded")),
      line: {
        color: FIG2_PATIENT_COLORS[index % FIG2_PATIENT_COLORS.length],
        width: 1.5,
        dash: allFilled ? "dash" : "solid",
      },
      hovertemplate:
        patient.patient_id +
        " (" + patient.group + ")<br>%{x} d<br>%{y:.1f}% (%{customdata})<extra></extra>",
    };
  });
  (band.patients || []).forEach((patient, index) => {
    const bar = fig2BaselineBar(patient, index, 0, band.baseline_windows, xMax);
    if (bar) traces.push(bar);
  });
  const yRange = panel.y_range || [-100, 100];
  Plotly.newPlot(
    plotEl,
    traces,
    {
      margin: { t: 8, r: 8, b: 48, l: 56 },
      xaxis: {
        title: "Days post-implant",
        range: [0, data.x_max || 720],
        dtick: 180,
      },
      yaxis: {
        title: "% Change in connectivity",
        range: yRange,
        zeroline: true,
      },
      legend: { orientation: "v", font: { size: 10 } },
      annotations: [
        {
          x: 1,
          y: 0,
          xref: "paper",
          yref: "y",
          text: "0% = own baseline",
          showarrow: false,
          xanchor: "right",
          yanchor: "bottom",
          font: { size: 10, color: "#6b7280" },
        },
      ],
      paper_bgcolor: "#ffffff",
      plot_bgcolor: "#ffffff",
    },
    { responsive: true, displayModeBar: false }
  ).then(() => Plotly.Plots.resize(plotEl));
}

function fig2GroupFigure(panel, band, data, options) {
  const showLegend = Boolean(options && options.showLegend);
  const annotationSize = options && options.annotationSize != null ? options.annotationSize : 10;
  const nByGroup = data.n_by_group || {};
  const traces = [];
  Object.keys(band.groups || {}).forEach((key) => {
    const series = (band.groups || {})[key] || {
      x: [], y: [], sem: [], color: "#000", label: key,
    };
    const nGroup = nByGroup[key] != null ? nByGroup[key] : (series.n_patients || 0);
    const hi = series.y.map((v, i) => v + (series.sem[i] || 0));
    const lo = series.y.map((v, i) => v - (series.sem[i] || 0));
    traces.push({
      type: "scatter",
      x: series.x.concat(series.x.slice().reverse()),
      y: hi.concat(lo.slice().reverse()),
      fill: "toself",
      fillcolor: fig2Fill(series.color),
      line: { width: 0 },
      hoverinfo: "skip",
      showlegend: false,
    });
    const lineTrace = {
      type: "scatter",
      mode: "lines",
      name: series.label + " (n=" + nGroup + ")",
      x: series.x,
      y: series.y,
      line: { color: series.color, width: 2 },
      showlegend: showLegend,
    };
    if (data.fill_gaps && series.n_real) {
      lineTrace.customdata = series.n_real;
      lineTrace.hovertemplate =
        "%{y:.1f}%<br>%{x} d<br>recorded %{customdata} of this week's patients<extra>" +
        series.label +
        "</extra>";
    }
    traces.push(lineTrace);
  });
  const sigDays = band.sig_days || [];
  if (sigDays.length) {
    const ySpan = panel.y_range || [-100, 100];
    const yDot = ySpan[0] + (ySpan[1] - ySpan[0]) * 0.06;
    const groups = band.groups || {};
    const plottedAt = (key, day) => {
      const series = groups[key];
      const i = series ? series.x.indexOf(day) : -1;
      return i < 0 ? null : series.y[i];
    };
    const onTop = sigDays.map((day) => {
      const top = plottedAt("Responders", day);
      const bottom = plottedAt("Non Responders", day);
      if (top == null || bottom == null || top === bottom) return null;
      return top > bottom ? "Responders" : "Non Responders";
    });
    traces.push({
      type: "scatter",
      mode: "markers",
      x: sigDays,
      y: sigDays.map(() => yDot),
      marker: {
        color: onTop.map((key) => (key ? groups[key].color : "#6b7280")),
        size: 6,
        symbol: "circle",
      },
      customdata: onTop.map((key) => (key ? key + " line on top" : "lines level or not both plotted")),
      hovertemplate:
        (data.test_scope === "cluster"
          ? "%{x} d member of a significant cluster"
          : "%{x} d flagged at uncorrected p < 0.05") + "<br>%{customdata}<extra></extra>",
      showlegend: false,
    });
  }
  const shapes = [];
  if (band.first_sig_day != null) {
    shapes.push({
      type: "line",
      x0: band.first_sig_day,
      x1: band.first_sig_day,
      y0: 0,
      y1: 1,
      yref: "paper",
      line: { color: "#dc2626", width: 1.5 },
    });
  }
  const pShow = band.fda_p;
  const annotations = [];
  if (pShow != null) {
    annotations.push({
      x: 1,
      y: 0,
      xref: "paper",
      yref: "paper",
      text: "P = " + Number(pShow).toFixed(3),
      showarrow: false,
      xanchor: "right",
      yanchor: "bottom",
      font: {
        size: annotationSize,
        color: "#111827",
        weight: Number(pShow) < 0.05 ? 700 : 400,
      },
    });
  }
  const xMax = data.x_max || 720;
  return {
    traces,
    shapes,
    annotations,
    yRange: panel.y_range || [-100, 100],
    xRange: [band.first_sig_day === 0 ? -24 : 0, xMax],
  };
}

function openFig2Expand(panel, band, data) {
  const overlay = document.getElementById("fig2-expand-modal");
  const titleEl = document.getElementById("fig2-expand-title");
  const plotEl = document.getElementById("fig2-expand-plot");
  if (!overlay || !plotEl) return;
  const label = panel.label.split(" (")[0] + " · " + band.band;
  if (titleEl) titleEl.textContent = label + fig2BaselineTitle(data);
  const methodEl = document.getElementById("fig2-expand-method");
  if (methodEl) methodEl.textContent = fig2MethodText(data);
  overlay.classList.add("is-open");
  overlay.setAttribute("aria-hidden", "false");
  const closeBtn = document.getElementById("fig2-expand-close");
  if (closeBtn) closeBtn.focus();
  const figure = fig2GroupFigure(panel, band, data, { showLegend: true, annotationSize: 14 });
  Plotly.newPlot(
    plotEl,
    figure.traces,
    {
      margin: { t: 40, r: 16, b: 56, l: 64 },
      xaxis: {
        title: { text: "Days post-implant", font: { size: 14 } },
        range: figure.xRange,
        dtick: 180,
      },
      yaxis: {
        title: { text: "% Change in connectivity", font: { size: 14 } },
        range: figure.yRange,
        zeroline: true,
      },
      shapes: figure.shapes,
      annotations: figure.annotations,
      legend: { orientation: "h", yanchor: "bottom", y: 1.02, font: { size: 12 } },
      paper_bgcolor: "#ffffff",
      plot_bgcolor: "#ffffff",
    },
    { responsive: true, displayModeBar: false }
  ).then(() => Plotly.Plots.resize(plotEl));
}

// The per-step counts only say something for the implant options; the default has one step.
function fig2BaselineText(data) {
  const label = data.baseline_label || data.baseline_mode;
  if (data.baseline_mode === "first_90_recording_days") return "Baseline: " + label + ".";
  const totals = {};
  Object.values(data.baseline_step_counts || {}).forEach((counts) => {
    Object.entries(counts).forEach(([step, n]) => {
      totals[step] = (totals[step] || 0) + n;
    });
  });
  const parts = ["month", "three_months", "best_fit"]
    .filter((step) => totals[step])
    .map((step) => totals[step] + " " + FIG2_BASELINE_STEP_LABELS[step]);
  return "Baseline: " + label + (parts.length ? " (" + parts.join(", ") + ")" : "") + ".";
}

function fig2MethodText(data) {
  const warningEl = document.getElementById("fig2-method-warning");
  const warning = data.test_scope === "weekly" && warningEl ? " " + warningEl.textContent : "";
  return "Red line and dots: " + data.test_method_label + "." + warning;
}

let fig2LoadSeq = 0;

function loadFig2() {
  const grid = document.getElementById("fig2-grid");
  const statusEl = document.getElementById("fig2-status");
  const summaryEl = document.getElementById("fig2-summary");
  const skippedEl = document.getElementById("fig2-skipped");
  const horizonEl = document.getElementById("fig2-horizon");
  if (!grid) return;
  const setStatus = (text) => {
    if (!statusEl) return;
    statusEl.textContent = text;
    statusEl.hidden = !text;
  };

  const seq = ++fig2LoadSeq;
  const hadPlots = grid.childElementCount > 0;
  grid.classList.add("is-loading");
  grid.setAttribute("aria-busy", "true");
  ["fig2-patients-modal", "fig2-rawplv-modal", "fig2-expand-modal"].forEach((id) => {
    const overlay = document.getElementById(id);
    if (overlay && overlay.classList.contains("is-open")) {
      overlay.classList.remove("is-open");
      overlay.setAttribute("aria-hidden", "true");
    }
  });
  setStatus(
    hadPlots ? "Loading plots. The charts below are still the previous result." : "Loading plots…"
  );

  const horizon = horizonEl ? horizonEl.value || "12" : "12";
  const fillEl = document.getElementById("fig2-fill");
  const fillMode = fillEl ? fillEl.value || "0" : "0";
  const methodEl = document.getElementById("fig2-method");
  const method = methodEl ? methodEl.value || "weekly_rank_sum" : "weekly_rank_sum";
  const baselineEl = document.getElementById("fig2-baseline");
  const baseline = baselineEl ? baselineEl.value || "first_90_recording_days" : "first_90_recording_days";
  fetch(
    "/api/paper_viz/fig2?horizon=" +
      encodeURIComponent(horizon) +
      "&fill=" +
      encodeURIComponent(fillMode) +
      "&method=" +
      encodeURIComponent(method) +
      "&baseline=" +
      encodeURIComponent(baseline)
  )
    .then(async (response) => {
      if (response.ok) return response.json();
      // A 500 can carry a plain-text body; fall back to the generic message.
      const body = await response.json().catch(() => ({}));
      throw new Error(body.detail || "Fig 2 data unavailable");
    })
    .then((data) => {
      if (seq !== fig2LoadSeq) return;
      grid.classList.remove("is-loading");
      grid.removeAttribute("aria-busy");
      setStatus("");
      const warningEl = document.getElementById("fig2-method-warning");
      if (warningEl) warningEl.hidden = data.test_scope !== "weekly";
      const nByGroup = data.n_by_group || {};
      if (summaryEl) {
        const nResponders = nByGroup["Responders"] || 0;
        const nNonResponders = nByGroup["Non Responders"] || 0;
        summaryEl.textContent =
          `${data.horizon_months}-month status: ${(data.included_patients || []).length} patients plotted out of ${data.n_reference_patients} reference patients ` +
          `(${nResponders} Responders, ${nNonResponders} Non Responders). ` +
          `Only patients with a Responders or Non Responders label, PLV data, and a usable implant date are included. ` +
          `Each point summarizes ${data.bin_days} days; the timeline shows 0–${data.x_max || 720} days after implant. ` +
          `Display limits: intra-lead ±100%, inter-lead ±50%; values outside these ranges are hidden, not changed.` +
          (data.fill_mode === "ma"
            ? " Fill gaps is MA (90 d): missing days use each patient's Daily PLV exponential-kernel average. The P and the red markers use those filled weeks too; the markers skip each patient's baseline weeks."
            : data.fill_mode === "line"
            ? " Fill gaps is best fit: missing weeks use each patient's straight line through their own PLV, including before their first clip and after their last. The P and the red markers use those filled weeks too; the markers skip each patient's baseline weeks."
            : data.fill_mode === "locf"
            ? " Fill gaps is LOCF: missing weeks repeat each patient's last recorded week, forward only, never before their first clip, and carried through day 714. The P and the red markers use those filled weeks too; the markers skip each patient's baseline weeks."
            : "") +
          " " +
          fig2BaselineText(data) +
          " " +
          fig2MethodText(data);
      }
      if (skippedEl) {
        const skipped = data.skipped || [];
        skippedEl.textContent = skipped.length
          ? "Skipped: " + skipped.map((s) => s.patient_id + " (" + s.reason + ")").join("; ") + "."
          : "";
      }
      grid.innerHTML = "";
      (data.panels || []).forEach((panel) => {
        (panel.bands || []).forEach((band, bandIdx) => {
          const cell = document.createElement("div");
          const head = document.createElement("div");
          head.style.display = "flex";
          head.style.alignItems = "center";
          head.style.gap = "0.25rem";
          const title = document.createElement("div");
          title.style.fontSize = "0.8rem";
          title.style.fontWeight = "600";
          title.style.flex = "1";
          title.style.minWidth = "0";
          title.textContent = panel.label.split(" (")[0] + " · " + band.band;
          const expand = document.createElement("button");
          expand.type = "button";
          expand.className = "fig2-expand-btn";
          expand.textContent = "\u2922";
          expand.setAttribute("aria-label", "Show each patient for " + title.textContent);
          expand.addEventListener("click", (event) => {
            fig2ModalTriggers["fig2-patients"] = event.currentTarget;
            openFig2Patients(panel, band, data);
          });
          const rawBtn = document.createElement("button");
          rawBtn.type = "button";
          rawBtn.className = "fig2-expand-btn fig2-rawplv-btn";
          rawBtn.textContent = "PLV";
          rawBtn.setAttribute(
            "aria-label",
            "Show raw PLV group averages for " + title.textContent
          );
          rawBtn.addEventListener("click", (event) => {
            fig2ModalTriggers["fig2-rawplv"] = event.currentTarget;
            openFig2RawPlv(panel, band, data);
          });
          head.appendChild(title);
          head.appendChild(rawBtn);
          head.appendChild(expand);
          const plot = document.createElement("div");
          plot.style.height = "220px";
          plot.style.cursor = "pointer";
          plot.tabIndex = 0;
          plot.setAttribute("role", "button");
          plot.setAttribute("aria-label", "Enlarge " + title.textContent);
          function openEnlarge() {
            fig2ModalTriggers["fig2-expand"] = plot;
            openFig2Expand(panel, band, data);
          }
          plot.addEventListener("click", openEnlarge);
          plot.addEventListener("keydown", (event) => {
            if (event.key === "Enter" || event.key === " ") {
              event.preventDefault();
              openEnlarge();
            }
          });
          cell.appendChild(head);
          cell.appendChild(plot);
          grid.appendChild(cell);
          const figure = fig2GroupFigure(panel, band, data, {
            showLegend: bandIdx === 0 && panel.metric === "PLV_Intra",
          });
          Plotly.newPlot(
            plot,
            figure.traces,
            {
              margin: { t: 8, r: 8, b: 36, l: 40 },
              xaxis: {
                title: { text: "Days post-implant", font: { size: 10 } },
                range: figure.xRange,
                dtick: 180,
              },
              yaxis: {
                title: { text: "% Change in connectivity", font: { size: 9 } },
                range: figure.yRange,
                zeroline: true,
              },
              shapes: figure.shapes,
              annotations: figure.annotations,
              legend: { orientation: "h", y: 1.15, font: { size: 9 } },
              paper_bgcolor: "#ffffff",
              plot_bgcolor: "#ffffff",
            },
            { responsive: true, displayModeBar: false }
          );
        });
      });
    })
    .catch((err) => {
      if (seq !== fig2LoadSeq) return;
      grid.classList.remove("is-loading");
      grid.removeAttribute("aria-busy");
      setStatus(err.message || "Fig 2 failed to load.");
      if (summaryEl) summaryEl.textContent = "";
      if (skippedEl) skippedEl.textContent = "";
    });
}

function loadFig3() {
  const scatterEl = document.getElementById("fig3-scatter");
  const coefEl = document.getElementById("fig3-coefs");
  const r2El = document.getElementById("fig3-r2");
  const summaryEl = document.getElementById("fig3-summary");
  const notesEl = document.getElementById("fig3-notes");
  if (!scatterEl) return;
  const horizon = document.getElementById("fig3-horizon")?.value || "12";
  fetch("/api/paper_viz/fig3?horizon_months=" + encodeURIComponent(horizon))
    .then(async (response) => {
      const data = await response.json();
      if (!response.ok) throw new Error(data.detail || "Fig 3 data unavailable");
      return data;
    })
    .then((data) => {
      if ((document.getElementById("fig3-horizon")?.value || "12") !== horizon) return;
      if (summaryEl) {
        summaryEl.textContent =
          "Pooled " + (data.model_group || "All") +
          ". Outcome month " + data.horizon_months + " (" + data.analysis_designation + "). " +
          (data.outcome_note || "");
      }
      if (notesEl) notesEl.textContent = (data.notes || []).join(" ") + " " + (data.transform_note || "");
      const scatterTraces = (data.scatters || []).map((s) => ({
        type: "scatter",
        mode: "markers",
        name: s.label,
        x: s.observed_pct,
        y: s.predicted_pct,
        marker: { color: "#111827", size: 9 },
        text: s.patient_ids,
        showlegend: false,
      }));
      scatterTraces.push({
        type: "scatter",
        mode: "lines",
        name: "y = x",
        x: [0, 100],
        y: [0, 100],
        line: { color: "#94a3b8", dash: "dash" },
        hoverinfo: "skip",
        showlegend: false,
      });
      const s0 = (data.scatters || [])[0];
      const scatterAnnot = [];
      if (s0 && s0.r2 != null) {
        scatterAnnot.push({
          x: 0.05,
          y: 0.95,
          xref: "paper",
          yref: "paper",
          showarrow: false,
          align: "left",
          text:
            "R² = " +
            Number(s0.r2).toFixed(2) +
            (s0.p_r2 != null ? "<br>P = " + Number(s0.p_r2).toFixed(3) : "") +
            "<br>month " +
            s0.month +
            (s0.is_endpoint ? " (endpoint)" : " (exploratory peak)") +
            (s0.exploratory && s0.p_r2_fwer != null ? "<br>FWER P = " + Number(s0.p_r2_fwer).toFixed(3) : ""),
        });
      }
      Plotly.newPlot(
        scatterEl,
        scatterTraces,
        {
          margin: { t: 8, r: 8, b: 44, l: 48 },
          xaxis: { title: "Observed reduction (%, clipped)", range: [-5, 105] },
          yaxis: { title: "Predicted reduction (%, clipped)", range: [-5, 105] },
          annotations: scatterAnnot,
          paper_bgcolor: "#fff",
          plot_bgcolor: "#fff",
        },
        { responsive: true, displayModeBar: false }
      );
      const coefTraces = [];
      (data.coefs || []).forEach((panel) => {
        (panel.weights || []).forEach((w) => {
          if (w.z_display == null) return;
          const color = w.significant ? "#e11d48" : "#111827";
          coefTraces.push({
            type: "scatter",
            mode: "lines+markers",
            name: w.significant ? "P < 0.05" : "P ≥ 0.05",
            x: [w.parameter, w.parameter],
            y: [0, w.z_display],
            line: { color: color, width: 3 },
            marker: { color: color, size: 8, symbol: "line-ew-open" },
            error_y: { type: "constant", value: 1, visible: true, color: color, width: 1 },
            legendgroup: w.significant ? "sig" : "ns",
            showlegend: false,
          });
        });
      });
      Plotly.newPlot(
        coefEl,
        coefTraces,
        {
          margin: { t: 24, r: 8, b: 40, l: 36 },
          yaxis: {
            title: "",
            range: [-4.2, 4.2],
            zeroline: true,
            automargin: true,
          },
          xaxis: { title: "" },
          annotations: [
            {
              x: 0.02,
              y: 1,
              xref: "paper",
              yref: "paper",
              text: "Increase",
              showarrow: false,
              font: { size: 9 },
            },
            {
              x: 0.02,
              y: 0,
              xref: "paper",
              yref: "paper",
              text: "Decrease",
              showarrow: false,
              yanchor: "bottom",
              font: { size: 9 },
            },
          ],
          paper_bgcolor: "#fff",
          plot_bgcolor: "#fff",
        },
        { responsive: true, displayModeBar: false }
      );
      const r2Traces = [];
      (data.r2_series || []).forEach((s) => {
        const lo = s.null_lo || [];
        const hi = s.null_hi || [];
        const canFill = lo.length && lo.every((v) => v != null) && hi.every((v) => v != null);
        if (canFill) {
          r2Traces.push({
            type: "scatter",
            x: s.months.concat(s.months.slice().reverse()),
            y: s.null_hi.concat(s.null_lo.slice().reverse()),
            fill: "toself",
            fillcolor: "rgba(148,163,184,0.45)",
            line: { width: 0 },
            hoverinfo: "skip",
            showlegend: true,
            name: "Permuted",
          });
        }
        r2Traces.push({
          type: "scatter",
          mode: "lines",
          name: s.label,
          x: s.months,
          y: s.r2,
          line: { color: s.color, width: 2 },
        });
      });
      Plotly.newPlot(
        r2El,
        r2Traces,
        {
          margin: { t: 8, r: 8, b: 28, l: 48 },
          xaxis: {
            title: "",
            range: [3, data.horizon_months],
            automargin: true,
          },
          yaxis: { title: "In-sample association (R²)", autorange: true },
          legend: { font: { size: 9 } },
          paper_bgcolor: "#fff",
          plot_bgcolor: "#fff",
        },
        { responsive: true, displayModeBar: false }
      );
    })
    .catch((err) => {
      if ((document.getElementById("fig3-horizon")?.value || "12") !== horizon) return;
      [scatterEl, coefEl, r2El].filter(Boolean).forEach((el) => { Plotly.purge(el); el.replaceChildren(); });
      if (notesEl) notesEl.textContent = "";
      if (summaryEl) summaryEl.textContent = err.message || "Fig 3 failed to load.";
    });
}

function fig4Band(color) {
  const h = String(color || "#888888").replace("#", "");
  const r = parseInt(h.slice(0, 2), 16);
  const g = parseInt(h.slice(2, 4), 16);
  const b = parseInt(h.slice(4, 6), 16);
  return "rgba(" + r + "," + g + "," + b + ",0.22)";
}

function fig4SeriesTrace(group, logX) {
  const mean = group.mean || [];
  const sem = group.sem || [];
  const hi = mean.map((v, i) => (v == null ? null : v + (sem[i] || 0)));
  const lo = mean.map((v, i) => (v == null ? null : v - (sem[i] || 0)));
  const band = {
    type: "scatter",
    x: logX.concat(logX.slice().reverse()),
    y: hi.concat(lo.slice().reverse()),
    fill: "toself",
    fillcolor: fig4Band(group.color),
    line: { width: 0 },
    hoverinfo: "skip",
    showlegend: false,
  };
  const line = {
    type: "scatter",
    mode: "lines+markers",
    name: group.label,
    x: logX,
    y: mean,
    line: { color: group.color, width: 2 },
    marker: { color: group.color, size: 5 },
  };
  return [band, line];
}

function loadFig4(patientId) {
  const doseEl = document.getElementById("fig4-dose");
  const facEl = document.getElementById("fig4-factors");
  const r2El = document.getElementById("fig4-r2");
  const heatEl = document.getElementById("fig4-heatmap");
  const summaryEl = document.getElementById("fig4-summary");
  const notesEl = document.getElementById("fig4-notes");
  const patientSelect = document.getElementById("fig4-patient");
  if (!doseEl) return;
  const url = patientId
    ? "/api/paper_viz/fig4?patient_id=" + encodeURIComponent(patientId)
    : "/api/paper_viz/fig4";
  fetch(url)
    .then((response) => {
      if (!response.ok) throw new Error("Fig 4 data unavailable");
      return response.json();
    })
    .then((data) => {
      if (patientSelect && Array.isArray(data.patients_4b)) {
        const current = data.selected_patient_id || patientId || "";
        patientSelect.innerHTML = "";
        data.patients_4b.forEach((p) => {
          const opt = document.createElement("option");
          opt.value = p.patient_id;
          opt.textContent = p.patient_id + " (" + p.responder_type + ")";
          if (p.patient_id === current) opt.selected = true;
          patientSelect.appendChild(opt);
        });
      }
      const panelB = data.panel_b || null;
      const panelC = data.panel_c || null;
      const panelD = data.panel_d || null;
      if (summaryEl) {
        const fda = (panelC || {}).fda || {};
        const fdaText =
          fda.p_value == null ? "FDA P=n/a" : "FDA P=" + Number(fda.p_value).toFixed(3);
        summaryEl.textContent =
          "Example patient " +
          (data.selected_patient_id || "n/a") +
          " (n=" +
          ((panelB || {}).n_days || 0) +
          " d). Cohort R² n=" +
          ((panelC || {}).n_patients || 0) +
          " patients. " +
          fdaText +
          " (SR vs PR, 1000 row-label shuffles, seed 0).";
      }
      if (notesEl) notesEl.textContent = (data.notes || []).join(" ");
      if (panelB) {
        const days = panelB.days || [];
        const doseTrace = {
          type: "scatter",
          mode: "lines",
          name: "Daily therapy",
          x: days,
          y: panelB.tx_dose,
          line: { color: "#000000", width: 1 },
        };
        const wceTrace = {
          type: "scatter",
          mode: "lines",
          name: "180 d WCE (unnormalized)",
          x: days,
          y: panelB.tx_wce,
          yaxis: "y2",
          line: { color: "#7e3ff2", width: 1 },
        };
        Plotly.newPlot(
          doseEl,
          [doseTrace, wceTrace],
          {
            margin: { t: 8, r: 56, b: 36, l: 48 },
            xaxis: { title: "Days since implant", range: [0, panelB.x_max || 1000] },
            yaxis: { title: "Daily therapy", zeroline: true },
            yaxis2: {
              title: "Cumulative exposure",
              overlaying: "y",
              side: "right",
            },
            legend: { orientation: "h", y: 1.12, font: { size: 9 } },
            paper_bgcolor: "#fff",
            plot_bgcolor: "#fff",
          },
          { responsive: true, displayModeBar: false }
        );
        const facTraces = ["fac_0", "fac_1", "fac_2"].map((key, i) => ({
          type: "scatter",
          mode: "lines",
          name: "Fac_" + i,
          x: days,
          y: panelB[key],
          line: { width: 1 },
        }));
        facTraces.push({
          type: "scatter",
          mode: "lines",
          name: "LL CoVR",
          x: days,
          y: panelB.ll_mean,
          line: { width: 1, dash: "dot" },
        });
        Plotly.newPlot(
          facEl,
          facTraces,
          {
            margin: { t: 8, r: 16, b: 36, l: 48 },
            xaxis: { title: "Days since implant", range: [0, panelB.x_max || 1000] },
            yaxis: { title: "Expression (360 d roll, min-max)", range: [0, 1] },
            legend: { orientation: "h", y: 1.12, font: { size: 9 } },
            paper_bgcolor: "#fff",
            plot_bgcolor: "#fff",
          },
          { responsive: true, displayModeBar: false }
        );
      }
      if (panelC) {
        const logX = panelC.log_x || [];
        const traces = [];
        ["SR", "PR", "chance"].forEach((key) => {
          const group = ((panelC.groups || {})[key] || {});
          fig4SeriesTrace(group, logX).forEach((t) => traces.push(t));
        });
        const shapes = [];
        const annotations = [];
        (panelC.wilcoxon || []).forEach((w) => {
          if (w.starred) {
            annotations.push({
              x: w.log_x,
              y: w.star_y,
              text: "*",
              showarrow: false,
              font: { size: 14 },
            });
          }
        });
        const tickText = (panelC.windows || []).map((w) => String(w));
        Plotly.newPlot(
          r2El,
          traces,
          {
            margin: { t: 8, r: 8, b: 48, l: 48 },
            xaxis: {
              title: "",
              tickvals: logX,
              ticktext: tickText,
            },
            yaxis: {
              title: "Poisson R²",
              range: (panelC.y_range || [0, 0.5]),
              zeroline: true,
            },
            shapes,
            annotations,
            legend: { font: { size: 9 } },
            paper_bgcolor: "#fff",
            plot_bgcolor: "#fff",
          },
          { responsive: true, displayModeBar: false }
        );
      }
      if (panelD) {
        Plotly.newPlot(
          heatEl,
          [
            {
              type: "heatmap",
              z: panelD.values,
              x: panelD.windows,
              y: panelD.row_labels,
              colorscale: "Magma",
              zmin: panelD.vmin,
              zmax: panelD.vmax,
              colorbar: { title: "|z|" },
            },
          ],
          {
            margin: { t: 8, r: 64, b: 48, l: 96 },
            xaxis: { title: "" },
            paper_bgcolor: "#fff",
            plot_bgcolor: "#fff",
          },
          { responsive: true, displayModeBar: false }
        );
      }
    })
    .catch((err) => {
      if (summaryEl) summaryEl.textContent = err.message || "Fig 4 failed to load.";
    });
}
