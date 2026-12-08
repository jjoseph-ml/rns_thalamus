let lastGapsData = null;

document.addEventListener("DOMContentLoaded", () => {
  if (!document.getElementById("gaps-plot")) return;
  document.querySelectorAll("#gaps-hide-phi, .gaps-filter").forEach((box) => {
    box.addEventListener("change", () => {
      if (lastGapsData) renderGapsPlot(lastGapsData);
    });
  });
  loadRecordingGaps();
});

function filterOptions() {
  const picked = Array.from(document.querySelectorAll(".gaps-filter:checked")).map((box) => box.value);
  return {
    horizons: picked.filter((v) => v !== "first90").map(Number),
    first90: picked.includes("first90"),
  };
}

// Keep patients with a clip within ±90 days of each checked horizon target, and
// (if first90) at least one clip on days 0–90. Criteria are ANDed.
function filterPatients(patients, options) {
  const horizons = (options && options.horizons) || [];
  const first90 = !!(options && options.first90);
  return patients.filter((patient) => {
    if (first90 && !patient.covered.some((run) => run.start <= 90)) return false;
    return horizons.every((months) => {
      const target = horizonDay(patient, months);
      return patient.covered.some((run) => run.end >= target - 90 && run.start <= target + 90);
    });
  });
}

function hidePhi() {
  const box = document.getElementById("gaps-hide-phi");
  return !!(box && box.checked);
}

function selectedTriggers() {
  const boxes = document.querySelectorAll("#gaps-triggers input[type=checkbox]");
  if (!boxes.length) return [];
  const picked = Array.from(boxes)
    .filter((box) => box.checked)
    .map((box) => box.value);
  if (!picked.length || picked.length === boxes.length) return [];
  return picked;
}

function renderTriggerBoxes(types) {
  const host = document.getElementById("gaps-triggers");
  if (!host) return;
  const previous = {};
  host.querySelectorAll("input[type=checkbox]").forEach((box) => {
    previous[box.value] = box.checked;
  });
  const hadBoxes = Object.keys(previous).length > 0;
  host.innerHTML = "";
  (types || []).forEach((name) => {
    const label = document.createElement("label");
    const box = document.createElement("input");
    box.type = "checkbox";
    box.value = name;
    box.checked = hadBoxes ? previous[name] !== false : true;
    box.addEventListener("change", loadRecordingGaps);
    label.appendChild(box);
    label.appendChild(document.createTextNode(" " + name));
    host.appendChild(label);
  });
}

function addDays(iso, n) {
  const parts = String(iso).split("-").map(Number);
  const dt = new Date(Date.UTC(parts[0], parts[1] - 1, parts[2] + n));
  return dt.toISOString().slice(0, 10);
}

function addMonthsIso(iso, months) {
  const parts = String(iso).split("-").map(Number);
  const monthIndex = parts[0] * 12 + (parts[1] - 1) + months;
  const year = Math.floor(monthIndex / 12);
  const month = monthIndex % 12;
  const lastDay = new Date(Date.UTC(year, month + 1, 0)).getUTCDate();
  const day = Math.min(parts[2], lastDay);
  return new Date(Date.UTC(year, month, day)).toISOString().slice(0, 10);
}

function horizonDay(patient, months) {
  const target = addMonthsIso(patient.implant_date, months);
  return Math.round((Date.parse(target) - Date.parse(patient.implant_date)) / 86400000);
}

function horizonTrace(patients, months) {
  const x = [];
  const y = [];
  const custom = [];
  const masked = hidePhi();
  patients.forEach((patient, index) => {
    const label = patientLabel(patient, index);
    const day = horizonDay(patient, months);
    if (day > patient.last_day) return;
    x.push(day);
    y.push(label);
    custom.push(masked ? [months] : [months, addMonthsIso(patient.implant_date, months)]);
  });
  return {
    type: "scatter",
    mode: "markers",
    name: months + " mo",
    showlegend: false,
    x,
    y,
    customdata: custom,
    marker: { symbol: "line-ns-open", size: 22, color: "#2563eb", opacity: 0.9, line: { width: 2 } },
    hovertemplate: masked
      ? "%{y}<br>" + months + " mo marker<extra></extra>"
      : "%{y}<br>" + months + " mo (%{customdata[1]})<extra></extra>",
  };
}

function horizonAxisTicks(patients, xMax) {
  const vals = [];
  const text = [];
  [6, 12, 18].forEach((months) => {
    const days = patients
      .filter((p) => horizonDay(p, months) <= p.last_day)
      .map((p) => horizonDay(p, months))
      .sort((a, b) => a - b);
    if (!days.length) return;
    vals.push(days[Math.floor(days.length / 2)]);
    text.push(months + " mo");
  });
  const extra = [1000, 2000].filter((d) => d <= xMax);
  return {
    tickvals: vals.concat([0], extra),
    ticktext: text.concat(["0"], extra.map(String)),
  };
}

function patientLabel(patient, index) {
  if (hidePhi()) return "P" + (index + 1);
  return patient.patient_id + " (" + patient.implant_date + ")";
}

function spanTrace(patients, kind, color) {
  const y = [];
  const base = [];
  const width = [];
  const custom = [];
  const masked = hidePhi();
  patients.forEach((patient, index) => {
    const label = patientLabel(patient, index);
    (patient[kind] || []).forEach((run) => {
      const start = run.start;
      const end = run.end;
      y.push(label);
      base.push(start);
      width.push(end - start + 1);
      if (masked) {
        custom.push([kind === "gaps" ? "gap" : "recorded", start, end]);
      } else {
        custom.push([
          kind === "gaps" ? "gap" : "recorded",
          start,
          end,
          addDays(patient.implant_date, start),
          addDays(patient.implant_date, end),
          patient.implant_date,
          patient.n_clips,
          patient.n_covered_days,
          patient.n_gap_days,
        ]);
      }
    });
  });
  return {
    type: "bar",
    name: kind === "gaps" ? "Gap" : "Recorded",
    orientation: "h",
    y,
    base,
    x: width,
    customdata: custom,
    marker: { color },
    hovertemplate: masked
      ? "%{y}<br>%{customdata[0]}  Day %{customdata[1]}–%{customdata[2]}<extra></extra>"
      : "%{y}<br>%{customdata[0]}  Day %{customdata[1]}–%{customdata[2]}" +
        " (%{customdata[3]} to %{customdata[4]})<br>implant %{customdata[5]}" +
        "<br>%{customdata[8]} gap days / %{customdata[7]} covered" +
        "<extra></extra>",
  };
}

function renderGapsPlot(data) {
  lastGapsData = data;
  const plotEl = document.getElementById("gaps-plot");
  const summaryEl = document.getElementById("gaps-summary");
  const skippedEl = document.getElementById("gaps-skipped");
  if (!plotEl) return;
  const all = (data.patients || []).slice().sort((a, b) => b.last_day - a.last_day);
  const patients = filterPatients(all, filterOptions());
  const xMax = patients.reduce((m, p) => Math.max(m, p.last_day), 0);
  const skipped = data.skipped || [];
  const masked = hidePhi();
  if (summaryEl) {
    summaryEl.textContent =
      "showing " + patients.length + " of " + all.length + " patients" +
      ". skipped=" + skipped.length +
      ". x max=" + xMax + " days since implant.";
  }
  if (skippedEl) {
    if (!skipped.length) {
      skippedEl.textContent = "";
    } else if (masked) {
      const counts = {};
      skipped.forEach((row) => {
        counts[row.reason] = (counts[row.reason] || 0) + 1;
      });
      skippedEl.textContent = Object.keys(counts)
        .map((reason) => counts[reason] + " skipped: " + reason)
        .join("; ");
    } else {
      skippedEl.textContent = skipped
        .map((row) => row.patient_id + "  " + row.reason)
        .join("; ");
    }
  }
  const traces = [
    spanTrace(patients, "covered", "#16a34a"),
    spanTrace(patients, "gaps", "#dc2626"),
    horizonTrace(patients, 6),
    horizonTrace(patients, 12),
    horizonTrace(patients, 18),
  ];
  const height = Math.max(360, patients.length * 28 + 80);
  plotEl.style.height = height + "px";
  Plotly.newPlot(
    plotEl,
    traces,
    {
      barmode: "overlay",
      margin: { t: 12, r: 16, b: 48, l: masked ? 56 : 210 },
      xaxis: {
        title: "Days since implant",
        range: [0, Math.max(1, xMax)],
        zeroline: false,
        ...horizonAxisTicks(patients, xMax),
      },
      yaxis: {
        autorange: "reversed",
        type: "category",
      },
      showlegend: true,
      legend: { orientation: "h", y: 1.08, font: { size: 11 } },
      shapes: [
        {
          type: "line",
          x0: 0,
          x1: 0,
          yref: "paper",
          y0: 0,
          y1: 1,
          line: { color: "#0f172a", width: 1, dash: "dot" },
        },
      ],
      paper_bgcolor: "#ffffff",
      plot_bgcolor: "#ffffff",
    },
    { responsive: true, displayModeBar: false }
  );
}

function loadRecordingGaps() {
  const plotEl = document.getElementById("gaps-plot");
  const summaryEl = document.getElementById("gaps-summary");
  if (!plotEl) return;
  const params = new URLSearchParams();
  selectedTriggers().forEach((name) => params.append("trigger", name));
  const query = params.toString();
  const url = "/api/eda/recording-gaps" + (query ? "?" + query : "");
  fetch(url)
    .then(async (response) => {
      const data = await response.json();
      if (!response.ok) throw new Error(data.detail || "Recording gap data unavailable");
      return data;
    })
    .then((data) => {
      renderTriggerBoxes(data.trigger_types || []);
      renderGapsPlot(data);
    })
    .catch((err) => {
      if (summaryEl) summaryEl.textContent = err.message || "Recording gaps failed to load.";
    });
}
