(function () {
  "use strict";

  const DAY_MS = 86400000;
  const MONTH_DAYS = 365.25 / 12;
  const COLORS = {
    db: "#2563eb",
    notes: "#b45309",
    baseline: "#15803d",
    fit: "#7c3aed",
    guide: "rgba(100,116,139,0.8)",
    implant: "#0f172a",
    target: "#334155",
    missing: "#64748b",
    dropped: "#db2777",
    bin: "rgba(21,128,61,0.16)",
  };
  const PCT_AXIS = { min: -112, max: 212, cap: 200, missing: -106 };
  const VIEW_SPECS = {
    baseline: {
      label: "Baseline fit",
      kind: "absolute",
      range: [-6, 24],
      ticks: [-6, 0, 6, 12, 18, 24],
      axis: "Each patient uses the -6 to +24 month window.",
      fitNote: "Where data ends before 18 months this is extrapolation.",
    },
    baseline_full: {
      label: "Baseline fit (full timeline)",
      kind: "absolute",
      axis: "Each patient's full timeline, earliest to latest encounter, always covering implant through +18 mo. Y-axis is shared across patients.",
      fitNote: "The line starts at the first data point after +3 months. Where data ends before 18 months it is extended there (extrapolation).",
    },
    aligned: {
      label: "Aligned % change (-12 to +24 mo)",
      kind: "percent",
      range: [-12, 24],
      axis: "Every patient uses the same -12 to +24 month window. Implant zeros and months-per-pixel align across patients. Missing observations remain empty.",
    },
    aligned_balanced: {
      label: "Aligned % change (balanced)",
      kind: "percent",
      axis: "Every patient uses the same -50 month through last post-implant encounter window. Implant zeros and months-per-pixel align across patients. Missing observations remain empty.",
    },
    aligned_full: {
      label: "Aligned % change (full timeline)",
      kind: "percent",
      axis: "One shared cohort-wide full timeline includes dated encounters with missing rates. Implant zeros and months-per-pixel align across patients. Missing observations remain empty.",
    },
    slope_fit: {
      label: "Slope fit",
      kind: "percent",
      zeroAtMonth0: true,
      zeroLegend: "month-0 fit value = 0%",
      axis: "Same -50 month through last post-implant encounter window as balanced. 0% is the fit line's month-0 value. Responders are the 30% with the lowest fit slope; Non Responders the 30% with the highest. Patients whose first kept fit point is after +24 mo are Excluded. Table lists slope, month-0 value, and % change at 6, 12, and 18 mo.",
      fitNote: "The fit line is drawn from month 0.",
    },
  };

  function monthsFrom(origin, iso) {
    return (Date.parse(iso + "T00:00:00Z") - Date.parse(origin + "T00:00:00Z")) / DAY_MS / MONTH_DAYS;
  }

  function fmt(value) {
    return Number(value).toLocaleString("en-US", { maximumFractionDigits: 3 });
  }

  function pctNumber(value, baseline) {
    if (value === null || value === undefined || !(baseline > 0) || !Number.isFinite(Number(value))) return null;
    return ((Number(value) - baseline) / baseline) * 100;
  }

  function formatPctChange(percent) {
    if (percent === null || percent === undefined || !Number.isFinite(Number(percent))) return "N/A";
    return (percent >= 0 ? "+" : "") + fmt(percent) + "%";
  }

  function responderLabels(rows) {
    const byPatient = {};
    rows.forEach((row) => {
      byPatient[row.patient.patient_id] = { 6: "", 12: "", 18: "" };
    });
    [6, 12, 18].forEach((month) => {
      const ranked = rows
        .map((row) => ({
          id: row.patient.patient_id,
          pct: pctNumber(row.analysis["v" + month], row.analysis.baseline),
        }))
        .filter((entry) => entry.pct !== null && Number.isFinite(entry.pct))
        .sort((a, b) => (a.pct - b.pct) || (a.id < b.id ? -1 : a.id > b.id ? 1 : 0));
      const k = Math.floor(0.3 * ranked.length);
      if (!k) return;
      ranked.slice(0, k).forEach((entry) => {
        byPatient[entry.id][month] = "Responders";
      });
      ranked.slice(-k).forEach((entry) => {
        byPatient[entry.id][month] = "Non Responders";
      });
    });
    return byPatient;
  }

  function combinedSeries(patient) {
    const byDate = new Map();
    function add(date, rate) {
      if (!date || rate === null || rate === undefined) return;
      if (!byDate.has(date)) byDate.set(date, []);
      byDate.get(date).push(rate);
    }
    patient.db.forEach((entry) => add(entry.date, entry.rate));
    patient.notes.forEach((entry) => add(entry.date, entry.rate));
    return Array.from(byDate.entries())
      .sort((left, right) => (left[0] < right[0] ? -1 : 1))
      .map(([date, rates]) => ({
        date,
        value: rates.reduce((sum, rate) => sum + rate, 0) / rates.length,
      }));
  }

  function quantile(sorted, q) {
    const position = (sorted.length - 1) * q;
    const low = Math.floor(position);
    const high = Math.ceil(position);
    return sorted[low] + (sorted[high] - sorted[low]) * (position - low);
  }

  function outlierFence(points) {
    if (points.length < 5) return null;
    const sorted = points.map((point) => point.value).sort((a, b) => a - b);
    const q1 = quantile(sorted, 0.25);
    const q3 = quantile(sorted, 0.75);
    return q3 + 1.5 * (q3 - q1);
  }

  function linearFit(points) {
    const meanX = points.reduce((sum, point) => sum + point.x, 0) / points.length;
    const meanY = points.reduce((sum, point) => sum + point.y, 0) / points.length;
    let numerator = 0;
    let denominator = 0;
    points.forEach((point) => {
      numerator += (point.x - meanX) * (point.y - meanY);
      denominator += (point.x - meanX) ** 2;
    });
    if (denominator === 0) return null;
    const slope = numerator / denominator;
    return { slope, intercept: meanY - slope * meanX };
  }

  function analyze(patient) {
    const points = combinedSeries(patient);
    const fence = outlierFence(points);
    const kept = [];
    const dropped = [];
    points.forEach((point) => ((fence !== null && point.value > fence) ? dropped : kept).push(point));
    const baselinePoints = kept.filter((point) => {
      const month = monthsFrom(patient.implant, point.date);
      return month >= -3 && month <= 3;
    });
    const baseline = baselinePoints.length
      ? baselinePoints.reduce((sum, point) => sum + point.value, 0) / baselinePoints.length
      : null;
    const fitPoints = kept
      .filter((point) => monthsFrom(patient.implant, point.date) > 3)
      .map((point) => ({ x: monthsFrom(patient.implant, point.date), y: point.value }));
    const fit = fitPoints.length >= 2 ? linearFit(fitPoints) : null;
    const at = (month) => (fit ? fit.slope * month + fit.intercept : null);
    return {
      origin: patient.implant,
      kept,
      dropped,
      baseline,
      baseN: baselinePoints.length,
      fit,
      fitN: fitPoints.length,
      fitInWindow: fitPoints.some((point) => point.x <= 24),
      v6: at(6),
      v12: at(12),
      v18: at(18),
    };
  }

  function guideShapes(patient, origin, range) {
    const shapes = [];
    const dates = new Set();
    patient.db.forEach((entry) => entry.date && dates.add(entry.date));
    patient.notes.forEach((entry) => entry.date && dates.add(entry.date));
    dates.forEach((date) => {
      const month = monthsFrom(origin, date);
      if (month < range[0] || month > range[1]) return;
      shapes.push({
        type: "line",
        xref: "x",
        yref: "paper",
        x0: month,
        x1: month,
        y0: 0,
        y1: 1,
        line: { color: COLORS.guide, width: 1, dash: "dash" },
      });
    });
    [0, 6, 12, 18].forEach((month) => {
      shapes.push({
        type: "line",
        xref: "x",
        yref: "paper",
        x0: month,
        x1: month,
        y0: 0,
        y1: 1,
        line: {
          color: month === 0 ? COLORS.implant : COLORS.target,
          width: month === 0 ? 2.5 : 1.5,
        },
      });
    });
    return shapes;
  }

  function ringTrace(patient, analysis, predicate, transform, color, name) {
    const dates = new Set(
      analysis.kept
        .filter((point) => predicate(monthsFrom(analysis.origin, point.date)))
        .map((point) => point.date)
    );
    const points = [];
    patient.db.forEach((entry) => {
      if (entry.date && entry.rate !== null && dates.has(entry.date)) {
        points.push([monthsFrom(analysis.origin, entry.date), transform(entry.rate)]);
      }
    });
    patient.notes.forEach((entry) => {
      if (entry.date && dates.has(entry.date)) {
        points.push([monthsFrom(analysis.origin, entry.date), transform(entry.rate)]);
      }
    });
    if (!points.length) return null;
    return {
      type: "scatter",
      mode: "markers",
      x: points.map((point) => point[0]),
      y: points.map((point) => point[1]),
      marker: { symbol: "circle-open", size: 14, color, width: 2 },
      hoverinfo: "skip",
      name,
    };
  }

  function patientMonthSpan(patient, origin) {
    const month = (date) => monthsFrom(origin, date);
    const months = patient.db.concat(patient.notes)
      .filter((entry) => entry.date)
      .map((entry) => month(entry.date))
      .filter(Number.isFinite);
    const xMin = Math.min(0, ...(months.length ? months : [0]));
    const xMax = Math.max(18, ...(months.length ? months : [18]));
    const padX = Math.max(2, (xMax - xMin) * 0.03);
    return { dataRange: [xMin, xMax], axisRange: [xMin - padX, xMax + padX] };
  }

  function absoluteFigure(patient, analysis, hidePhi, spec) {
    const month = (date) => monthsFrom(analysis.origin, date);
    const span = spec.range
      ? { dataRange: spec.range, axisRange: spec.range }
      : patientMonthSpan(patient, analysis.origin);
    const dataRange = span.dataRange;
    const yMax = 20;
    const pad = yMax * 0.08;
    const inRange = (entry) => entry.date && month(entry.date) >= dataRange[0] && month(entry.date) <= dataRange[1];
    const dbDots = patient.db.filter((entry) => inRange(entry) && entry.rate !== null);
    const dbMissing = patient.db.filter((entry) => inRange(entry) && entry.rate === null);
    const noteDots = patient.notes.filter(inRange);
    const traces = [];
    const annotations = [];
    const shapes = guideShapes(patient, analysis.origin, dataRange);
    shapes.push({
      type: "rect",
      xref: "x",
      yref: "y",
      x0: -3,
      x1: 3,
      y0: 0,
      y1: yMax,
      fillcolor: COLORS.bin,
      line: { width: 0 },
    });

    if (analysis.baseline !== null) {
      traces.push({
        type: "scatter",
        mode: "lines",
        x: dataRange,
        y: [analysis.baseline, analysis.baseline],
        line: { color: COLORS.baseline, width: 2.5 },
        hoverinfo: "skip",
        name: "Baseline",
      });
    }
    if (analysis.fit && analysis.fitInWindow) {
      const fitMonths = analysis.kept
        .filter((point) => month(point.date) > 3)
        .map((point) => month(point.date));
      const start = spec.range ? 3 : Math.max(3, Math.min(...fitMonths));
      const end = spec.range
        ? Math.min(24, Math.max(Math.max(...fitMonths), 18))
        : Math.max(Math.max(...fitMonths), 18);
      traces.push({
        type: "scatter",
        mode: "lines",
        x: [start, end],
        y: [
          analysis.fit.intercept + analysis.fit.slope * start,
          analysis.fit.intercept + analysis.fit.slope * end,
        ],
        line: { color: COLORS.fit, width: 2.5 },
        hoverinfo: "skip",
        name: "Fit",
      });
      [[6, analysis.v6], [12, analysis.v12], [18, analysis.v18]].forEach(([target, value]) => {
        traces.push({
          type: "scatter",
          mode: "markers",
          x: [target],
          y: [value],
          marker: { symbol: "diamond", size: 10, color: COLORS.fit, line: { color: "#fff", width: 1 } },
          hovertext: target + " mo fit value " + fmt(value) + " / month" + (value < 0 ? " (negative)" : ""),
          hoverinfo: "text",
          name: "Fit at " + target + " mo",
        });
      });
    }
    if (analysis.dropped.length) {
      traces.push({
        type: "scatter",
        mode: "markers",
        x: analysis.dropped.map((point) => month(point.date)),
        y: analysis.dropped.map((point) => point.value),
        marker: { symbol: "x", color: COLORS.dropped, size: 10 },
        hovertext: analysis.dropped.map((point) =>
          (hidePhi ? "" : point.date + " | ") + fmt(point.value) + " / month | outlier dropped (above Q3+1.5xIQR)"
        ),
        hoverinfo: "text",
        name: "Outliers dropped",
      });
    }
    if (dbDots.length) {
      traces.push({
        type: "scatter",
        mode: "markers",
        x: dbDots.map((entry) => month(entry.date)),
        y: dbDots.map((entry) => entry.rate),
        marker: { color: COLORS.db, size: 9, line: { color: "#fff", width: 1 } },
        hovertext: dbDots.map((entry) =>
          "DB | " + (hidePhi ? "" : entry.date + " | ") + fmt(entry.rate) + " / 30 d"
        ),
        hoverinfo: "text",
        name: "DB encounters",
      });
    }
    if (dbMissing.length) {
      traces.push({
        type: "scatter",
        mode: "markers",
        x: dbMissing.map((entry) => month(entry.date)),
        y: dbMissing.map(() => -pad / 2),
        marker: { symbol: "x", color: COLORS.missing, size: 9 },
        hovertext: dbMissing.map((entry) =>
          "DB | " + (hidePhi ? "" : entry.date + " | ") + "no rate (missing, not zero)"
        ),
        hoverinfo: "text",
        name: "DB missing",
      });
    }
    if (noteDots.length) {
      traces.push({
        type: "scatter",
        mode: "markers",
        x: noteDots.map((entry) => month(entry.date)),
        y: noteDots.map((entry) => entry.rate),
        marker: { color: COLORS.notes, size: 9, line: { color: "#fff", width: 1 } },
        hovertext: noteDots.map((entry) =>
          "Notes | " + (hidePhi ? "" : entry.date + " | ") + fmt(entry.rate) + " / month"
        ),
        hoverinfo: "text",
        name: "Notes encounters",
      });
    }
    const baselineRings = ringTrace(
      patient, analysis, (value) => value >= -3 && value <= 3, (value) => value, COLORS.baseline, "Baseline points"
    );
    if (analysis.baseline !== null && baselineRings) traces.push(baselineRings);
    const fitRings = ringTrace(
      patient, analysis, (value) => value > 3, (value) => value, "#dc2626", "Fit points"
    );
    if (analysis.fit && analysis.fitInWindow && fitRings) traces.push(fitRings);

    const offScale = [];
    if (analysis.baseline !== null && analysis.baseline > yMax) {
      offScale.push("baseline " + fmt(analysis.baseline));
    }
    [[6, analysis.v6], [12, analysis.v12], [18, analysis.v18]].forEach(([target, value]) => {
      if (analysis.fitInWindow && value > yMax) offScale.push("fit " + target + " mo " + fmt(value));
    });
    if (offScale.length) {
      annotations.push({
        xref: "paper",
        yref: "paper",
        x: 1,
        y: 1,
        xanchor: "right",
        yanchor: "top",
        showarrow: false,
        text: "Above scale | " + offScale.join(" | "),
        font: { size: 11, color: "#334155" },
        bgcolor: "rgba(255,255,255,0.85)",
      });
    }
    const highReadings = dbDots.concat(noteDots).filter((entry) => entry.rate > yMax);
    if (highReadings.length) {
      traces.push({
        type: "scatter",
        mode: "markers",
        x: highReadings.map((entry) => month(entry.date)),
        y: highReadings.map(() => yMax),
        marker: { symbol: "triangle-up", color: "#334155", size: 10 },
        hovertext: highReadings.map((entry) =>
          (hidePhi ? "" : entry.date + " | ") + fmt(entry.rate) + " / month (off scale)"
        ),
        hoverinfo: "text",
        name: "Above scale",
      });
    }
    if (!patient.db.length && !patient.notes.length) {
      annotations.push({
        xref: "paper",
        yref: "paper",
        x: 0.5,
        y: 0.5,
        showarrow: false,
        text: "No DB or notes evidence for this patient",
        font: { size: 13 },
      });
    }
    return {
      traces,
      layout: {
        height: 240,
        margin: { l: 58, r: 16, t: 24, b: 40 },
        showlegend: false,
        hovermode: "closest",
        xaxis: {
          title: { text: "Months since implant" },
          zeroline: false,
          range: span.axisRange,
          autorange: false,
          ...(spec.ticks ? { tickvals: spec.ticks } : {}),
        },
        yaxis: {
          title: { text: "Seizures / month" },
          type: "linear",
          range: [-pad, yMax],
          zeroline: false,
        },
        shapes,
        annotations,
      },
    };
  }

  function percentFigure(patient, analysis, hidePhi, range, month0) {
    const month = (date) => monthsFrom(analysis.origin, date);
    const inRange = (entry) => entry.date && month(entry.date) >= range[0] && month(entry.date) <= range[1];
    const zeroName = month0 ? "month-0 fit value" : "baseline";
    const baseline = month0 ? (analysis.fit ? analysis.fit.intercept : null) : analysis.baseline;
    const hasPercent = baseline !== null && baseline > 0;
    const percent = (value) => ((value - baseline) / baseline) * 100;
    const pinned = (value) => Math.min(percent(value), PCT_AXIS.cap);
    const percentText = (value) => (percent(value) >= 0 ? "+" : "") + fmt(percent(value)) + "%";
    const dbDots = patient.db.filter((entry) => inRange(entry) && entry.rate !== null);
    const dbMissing = patient.db.filter((entry) => inRange(entry) && entry.rate === null);
    const noteDots = patient.notes.filter(inRange);
    const traces = [];
    const annotations = [];
    const shapes = guideShapes(patient, analysis.origin, range);
    shapes.push({
      type: "rect",
      xref: "x",
      yref: "y",
      x0: -3,
      x1: 3,
      y0: PCT_AXIS.min,
      y1: PCT_AXIS.max,
      fillcolor: COLORS.bin,
      line: { width: 0 },
    });

    if (!hasPercent) {
      annotations.push({
        xref: "paper",
        yref: "paper",
        x: 0.5,
        y: 0.5,
        showarrow: false,
        text: baseline === null ? "No " + zeroName + ". % change is not defined." : (month0 ? "Month-0 fit value is 0 or below." : "Baseline is 0.") + " % change is not defined.",
        font: { size: 13 },
      });
    } else {
      traces.push({
        type: "scatter",
        mode: "lines",
        x: range,
        y: [0, 0],
        line: { color: COLORS.baseline, width: 2.5 },
        hoverinfo: "skip",
        name: month0 ? "Month-0 fit value" : "Baseline",
      });
      if (analysis.fit && analysis.fitInWindow) {
        const fitValue = (value) => analysis.fit.intercept + analysis.fit.slope * value;
        const fitMonths = analysis.kept
          .filter((point) => month(point.date) > 3)
          .map((point) => month(point.date));
        const start = month0 ? 0 : Math.max(3, Math.min(...fitMonths));
        const end = Math.min(range[1], Math.max(Math.max(...fitMonths), 18));
        traces.push({
          type: "scatter",
          mode: "lines",
          x: [start, end],
          y: [percent(fitValue(start)), percent(fitValue(end))],
          line: { color: COLORS.fit, width: 2.5 },
          hoverinfo: "skip",
          name: "Fit",
        });
        [[6, analysis.v6], [12, analysis.v12], [18, analysis.v18]].forEach(([target, value]) => {
          traces.push({
            type: "scatter",
            mode: "markers",
            x: [target],
            y: [Math.min(percent(value), PCT_AXIS.cap)],
            marker: { symbol: "diamond", size: 10, color: COLORS.fit, line: { color: "#fff", width: 1 } },
            hovertext: target + " mo fit " + fmt(value) + " / month | " + percentText(value),
            hoverinfo: "text",
            name: "Fit at " + target + " mo",
          });
        });
      }
      if (analysis.dropped.length) {
        traces.push({
          type: "scatter",
          mode: "markers",
          x: analysis.dropped.map((point) => month(point.date)),
          y: analysis.dropped.map((point) => Math.min(percent(point.value), PCT_AXIS.cap)),
          marker: { symbol: "x", color: COLORS.dropped, size: 10 },
          hovertext: analysis.dropped.map((point) =>
            (hidePhi ? "" : point.date + " | ") + fmt(point.value) + " / month | " +
            percentText(point.value) + " | outlier dropped"
          ),
          hoverinfo: "text",
          name: "Outliers dropped",
        });
      }
      function addDots(points, color, name, prefix) {
        if (!points.length) return;
        traces.push({
          type: "scatter",
          mode: "markers",
          x: points.map((entry) => month(entry.date)),
          y: points.map((entry) => pinned(entry.rate)),
          marker: {
            color,
            size: 9,
            line: { color: "#fff", width: 1 },
            symbol: points.map((entry) => (percent(entry.rate) > PCT_AXIS.cap ? "triangle-up" : "circle")),
          },
          hovertext: points.map((entry) =>
            prefix + (hidePhi ? "" : entry.date + " | ") + fmt(entry.rate) + " / month | " + percentText(entry.rate)
          ),
          hoverinfo: "text",
          name,
        });
      }
      addDots(dbDots, COLORS.db, "DB encounters", "DB | ");
      addDots(noteDots, COLORS.notes, "Notes encounters", "Notes | ");
      if (dbDots.concat(noteDots).some((entry) => percent(entry.rate) > PCT_AXIS.cap)) {
        annotations.push({
          xref: "paper",
          yref: "paper",
          x: 1,
          y: 1,
          xanchor: "right",
          yanchor: "top",
          showarrow: false,
          text: "Above +200% (hover for value)",
          font: { size: 11, color: "#334155" },
          bgcolor: "rgba(255,255,255,0.85)",
        });
      }
      const baselineRings = ringTrace(
        patient, analysis, (value) => value >= -3 && value <= 3, pinned, COLORS.baseline, "Baseline points"
      );
      if (baselineRings) traces.push(baselineRings);
      const fitRings = ringTrace(
        patient, analysis, (value) => value > 3, pinned, "#dc2626", "Fit points"
      );
      if (analysis.fit && analysis.fitInWindow && fitRings) traces.push(fitRings);
    }
    if (dbMissing.length) {
      traces.push({
        type: "scatter",
        mode: "markers",
        x: dbMissing.map((entry) => month(entry.date)),
        y: dbMissing.map(() => PCT_AXIS.missing),
        marker: { symbol: "x", color: COLORS.missing, size: 9 },
        hovertext: dbMissing.map((entry) =>
          "DB | " + (hidePhi ? "" : entry.date + " | ") + "no rate (missing, not zero)"
        ),
        hoverinfo: "text",
        name: "DB missing",
      });
    }
    if (!patient.db.length && !patient.notes.length) {
      annotations.push({
        xref: "paper",
        yref: "paper",
        x: 0.5,
        y: 0.5,
        showarrow: false,
        text: "No DB or notes evidence for this patient",
        font: { size: 13 },
      });
    }
    return {
      traces,
      layout: {
        height: 240,
        margin: { l: 58, r: 16, t: 24, b: 40 },
        showlegend: false,
        hovermode: "closest",
        xaxis: {
          title: { text: "Months since implant" },
          zeroline: false,
          range,
          autorange: false,
          tickvals: range[0] === -12 && range[1] === 24 ? [-12, -6, 0, 6, 12, 18, 24] : undefined,
        },
        yaxis: {
          title: { text: month0 ? "Change from month-0 value" : "Change from baseline" },
          range: [PCT_AXIS.min, PCT_AXIS.max],
          zeroline: false,
          tickvals: [-100, 0, 100, 200],
          ticktext: ["-100%", "0%", "+100%", "+200%"],
        },
        shapes,
        annotations,
      },
    };
  }

  function fullRange(rows) {
    const months = rows.flatMap(({ patient }) => {
      if (!patient.implant) return [];
      return patient.db.concat(patient.notes)
        .filter((entry) => entry.date)
        .map((entry) => monthsFrom(patient.implant, entry.date))
        .filter(Number.isFinite);
    });
    if (!months.length) return [-12, 24];
    const low = Math.min(0, ...months);
    const high = Math.max(18, ...months);
    const padding = Math.max(2, (high - low) * 0.03);
    return [low - padding, high + padding];
  }

  function balancedRange(rows) {
    const months = rows.flatMap(({ patient }) => {
      if (!patient.implant) return [];
      return patient.db.concat(patient.notes)
        .filter((entry) => entry.date)
        .map((entry) => monthsFrom(patient.implant, entry.date))
        .filter(Number.isFinite);
    });
    if (!months.length) return [-50, 24];
    const high = Math.max(18, ...months);
    const padding = Math.max(2, (high - (-50)) * 0.03);
    return [-50, high + padding];
  }

  function statusText(analysis) {
    const parts = [];
    parts.push(
      analysis.baseline !== null
        ? "baseline " + fmt(analysis.baseline) + " /mo (n=" + analysis.baseN + ")"
        : "no baseline (0 pts in +/-3 mo)"
    );
    if (analysis.fit) {
      parts.push(
        "fit slope " + (analysis.fit.slope >= 0 ? "+" : "") + fmt(analysis.fit.slope) +
        " /mo | 6 mo " + fmt(analysis.v6) + " | 12 mo " + fmt(analysis.v12) + " | 18 mo " + fmt(analysis.v18)
      );
      if (!analysis.fitInWindow) parts.push("no fit support <=24 mo, values extrapolated and not drawn");
    } else {
      parts.push("no fit (" + analysis.fitN + " pts after +3 mo, need >=2)");
    }
    if (analysis.dropped.length) {
      parts.push(analysis.dropped.length + " outlier" + (analysis.dropped.length > 1 ? "s" : "") + " dropped");
    }
    return parts.join(" | ");
  }

  function flagsFor(analysis) {
    const flags = [];
    if (analysis.baseline === null) flags.push("no baseline");
    if (!analysis.fit) flags.push("no fit (<2 pts after +3 mo)");
    if (analysis.fit && !analysis.fitInWindow) flags.push("fit outside window");
    [[6, analysis.v6], [12, analysis.v12], [18, analysis.v18]].forEach(([month, value]) => {
      if (value !== null && value < 0) flags.push("negative @" + month);
    });
    return flags.length ? flags : ["ok"];
  }

  function addCell(row, text, className) {
    const cell = document.createElement("td");
    cell.textContent = text;
    if (className) cell.className = className;
    row.appendChild(cell);
  }

  function mount(host, data) {
    const rows = (data.patients || []).map((patient) => ({
      patient,
      analysis: analyze(patient),
      hasData: patient.db.length > 0 || patient.notes.length > 0,
    }));
    const responders = responderLabels(rows);
    const cohortRange = fullRange(rows);
    const balancedCohortRange = balancedRange(rows);
    let hidePhi = false;

    const controls = document.createElement("div");
    controls.className = "so-controls";
    const viewLabel = document.createElement("label");
    viewLabel.appendChild(document.createTextNode("View "));
    const viewSelect = document.createElement("select");
    Object.entries(VIEW_SPECS).forEach(([value, spec]) => {
      const option = document.createElement("option");
      option.value = value;
      option.textContent = spec.label;
      viewSelect.appendChild(option);
    });
    viewLabel.appendChild(viewSelect);
    const phiLabel = document.createElement("label");
    const phiCheckbox = document.createElement("input");
    phiCheckbox.type = "checkbox";
    phiLabel.append(phiCheckbox, document.createTextNode(" Hide PHI"));
    const snapshot = document.createElement("span");
    snapshot.textContent = "Snapshot " + data.snapshot_utc + " | " + rows.length + " patients";
    const saveButton = document.createElement("button");
    saveButton.type = "button";
    saveButton.textContent = "Save to NP reference";
    const saveNote = document.createElement("span");
    saveNote.textContent = "Writes fit rates, sets each stored baseline to its month-0 fit value, and recomputes percent change and responder ranks for every NP reference row. Replaced baselines keep the previous value in their comment.";
    const saveStatus = document.createElement("span");
    saveButton.addEventListener("click", () => {
      if (!window.confirm(
        "This writes the 6/12/18 month fit rates, sets stored baselines to each patient's month-0 fit value, and recomputes percent change and responder ranks for every NP reference row."
      )) return;
      saveButton.disabled = true;
      saveStatus.textContent = "Saving...";
      fetch("/api/eda/seizure-outcomes/pct-changes", { method: "POST", cache: "no-store" })
        .then(async (response) => {
          const body = await response.json();
          if (!response.ok) throw new Error(body.detail || "Save failed");
          saveStatus.textContent = "Saved " + body.updated + " rows.";
        })
        .catch((error) => {
          saveStatus.textContent = error.message || "Save failed.";
        })
        .finally(() => {
          saveButton.disabled = false;
        });
    });
    controls.append(viewLabel, phiLabel, snapshot, saveButton, saveNote, saveStatus);

    const method = document.createElement("ul");
    method.className = "so-method";
    [
      "Percent change and responder labels are EDA-calculated, not the stored CSV values, until Save.",
      "One point per date. DB and notes frequencies are combined by date. Their mean is used when both exist on the same date.",
      "Baseline is the average of points within +/-3 months of implant.",
      "A reading above Q3 + 1.5xIQR is excluded from baseline and fit when the patient has at least 5 readings.",
      "Responders are the best 30% of finite percent changes at that horizon; Non Responders are the worst 30%. Rank only.",
    ].forEach((text) => {
      const item = document.createElement("li");
      item.textContent = text;
      method.appendChild(item);
    });
    const fitItem = document.createElement("li");
    method.appendChild(fitItem);
    [
      "Zero is a value. A missing rate is never plotted as zero.",
      "Solid vertical lines mark implant and 6, 12, and 18 months. Dashed lines mark encounter dates.",
    ].forEach((text) => {
      const item = document.createElement("li");
      item.textContent = text;
      method.appendChild(item);
    });
    const axisItem = document.createElement("li");
    method.appendChild(axisItem);

    const table = document.createElement("table");
    table.className = "so-summary";
    table.setAttribute("aria-label", "Per-patient summary");
    const thead = document.createElement("thead");
    const header = document.createElement("tr");
    ["Patient", "Implant", "n pts", "Baseline (n)", "6 mo", "12 mo", "18 mo",
      "% change 6 mo", "% change 12 mo", "% change 18 mo",
      "Responder 6 mo", "Responder 12 mo", "Responder 18 mo", "Flags"].forEach((text) => {
      const cell = document.createElement("th");
      cell.textContent = text;
      header.appendChild(cell);
    });
    thead.appendChild(header);
    const tbody = document.createElement("tbody");
    table.append(thead, tbody);

    const slopeTable = document.createElement("table");
    slopeTable.className = "so-summary";
    slopeTable.setAttribute("aria-label", "Slope fit summary");
    slopeTable.hidden = true;
    const slopeHead = document.createElement("thead");
    const slopeHeader = document.createElement("tr");
    ["Patient", "Implant", "n pts", "Baseline (month-0 fit, /mo)", "Slope (/mo per mo)",
      "6 mo (/mo)", "12 mo (/mo)", "18 mo (/mo)",
      "% change 6 mo", "% change 12 mo", "% change 18 mo", "Responder"].forEach((text) => {
      const cell = document.createElement("th");
      cell.textContent = text;
      slopeHeader.appendChild(cell);
    });
    slopeHead.appendChild(slopeHeader);
    const slopeBody = document.createElement("tbody");
    slopeTable.append(slopeHead, slopeBody);

    const legend = document.createElement("div");
    legend.className = "so-legend";
    legend.setAttribute("aria-label", "Legend");
    const stack = document.createElement("div");
    stack.id = "so-stack";
    host.append(controls, method, table, slopeTable, legend, stack);

    function patientLabel(patient, index) {
      return hidePhi ? "P" + (index + 1) : "Patient " + patient.patient_id;
    }

    function renderSlopeTable() {
      slopeBody.replaceChildren();
      rows.forEach(({ patient, analysis }, index) => {
        const month0 = analysis.fit ? analysis.fit.intercept : null;
        const row = document.createElement("tr");
        addCell(row, patientLabel(patient, index));
        addCell(row, hidePhi ? "Hidden" : patient.implant || "N/A");
        addCell(row, String(analysis.kept.length));
        addCell(row, month0 !== null ? fmt(month0) : "N/A");
        addCell(row, analysis.fit ? fmt(analysis.fit.slope) : "N/A");
        [analysis.v6, analysis.v12, analysis.v18].forEach((value) => {
          addCell(row, value !== null ? fmt(value) : "N/A");
        });
        [analysis.v6, analysis.v12, analysis.v18].forEach((value) => {
          addCell(row, formatPctChange(pctNumber(value, month0)));
        });
        addCell(row, patient.slope_excluded ? "Excluded" : (patient.slope_label || ""));
        slopeBody.appendChild(row);
      });
    }

    function renderLegend(kind, zeroLegend) {
      const items = [
        ["#2563eb", "DB encounter"],
        ["#b45309", "notes encounter"],
        ["#15803d", kind === "absolute" ? "baseline (+/-3 mo average)" : (zeroLegend || "baseline = 0%")],
        ["#7c3aed", "fit after +3 mo"],
        ["#15803d", "baseline points (+/-3 mo)"],
        ["#dc2626", "fit points (>+3 mo)"],
        ["#7c3aed", "fit at 6 / 12 / 18 mo"],
        ["#db2777", "outlier dropped (Tukey)"],
        ["#64748b", "missing rate (not zero)"],
        ["#0f172a", "encounter and target date guides"],
      ];
      legend.replaceChildren();
      items.forEach(([color, text]) => {
        const item = document.createElement("span");
        item.style.color = color;
        item.textContent = text;
        legend.appendChild(item);
      });
    }

    function render() {
      const spec = VIEW_SPECS[viewSelect.value];
      axisItem.textContent = spec.axis;
      fitItem.textContent =
        "The fit is ordinary least squares on remaining combined points after +3 months. It is evaluated at 6, 12, and 18 months. " +
        (spec.fitNote || "");
      renderLegend(spec.kind, spec.zeroLegend);
      const isSlope = Boolean(spec.zeroAtMonth0);
      table.hidden = isSlope;
      slopeTable.hidden = !isSlope;
      if (isSlope) renderSlopeTable();
      tbody.replaceChildren();
      stack.replaceChildren();
      rows.forEach(({ patient, analysis, hasData }, index) => {
        const label = patientLabel(patient, index);
        const row = document.createElement("tr");
        addCell(row, label);
        addCell(row, hidePhi ? "Hidden" : patient.implant || "N/A");
        addCell(row, String(analysis.kept.length));
        addCell(row, analysis.baseline !== null ? fmt(analysis.baseline) + " (" + analysis.baseN + ")" : "N/A");
        addCell(row, analysis.v6 !== null ? fmt(analysis.v6) : "N/A");
        addCell(row, analysis.v12 !== null ? fmt(analysis.v12) : "N/A");
        addCell(row, analysis.v18 !== null ? fmt(analysis.v18) : "N/A");
        addCell(row, formatPctChange(pctNumber(analysis.v6, analysis.baseline)));
        addCell(row, formatPctChange(pctNumber(analysis.v12, analysis.baseline)));
        addCell(row, formatPctChange(pctNumber(analysis.v18, analysis.baseline)));
        addCell(row, responders[patient.patient_id][6]);
        addCell(row, responders[patient.patient_id][12]);
        addCell(row, responders[patient.patient_id][18]);
        const flags = hasData ? flagsFor(analysis) : ["no data"];
        addCell(row, flags.join(", "), flags[0] === "ok" ? "so-ok" : "so-flag");
        tbody.appendChild(row);

        const section = document.createElement("section");
        section.className = "so-patient";
        const head = document.createElement("div");
        head.className = "so-patient-head";
        const title = document.createElement("strong");
        title.textContent = label;
        const availability = document.createElement("span");
        availability.className = "so-avail";
        availability.textContent =
          (patient.db.length ? "DB yes" : "DB no") + "  " +
          (patient.notes.length ? "Notes yes" : "Notes no");
        const status = document.createElement("span");
        status.className = "so-patient-status";
        status.textContent = hasData ? statusText(analysis) : "No DB or notes evidence for this patient";
        head.append(title, availability, status);
        const plot = document.createElement("div");
        section.append(head, plot);
        stack.appendChild(section);
        const figure = spec.kind === "absolute"
          ? absoluteFigure(patient, analysis, hidePhi, spec)
          : percentFigure(patient, analysis, hidePhi, spec.range || (spec === VIEW_SPECS.aligned_balanced || isSlope ? balancedCohortRange : cohortRange), isSlope);
        Plotly.react(plot, figure.traces, figure.layout, { displayModeBar: false, responsive: true });
      });
    }

    viewSelect.addEventListener("change", render);
    phiCheckbox.addEventListener("change", () => {
      hidePhi = phiCheckbox.checked;
      render();
    });
    render();
  }

  document.addEventListener("DOMContentLoaded", () => {
    const host = document.getElementById("seizure-outcomes");
    if (!host) return;
    host.textContent = "Loading seizure outcomes...";
    fetch("/api/eda/seizure-outcomes", { cache: "no-store" })
      .then(async (response) => {
        const data = await response.json();
        if (!response.ok) throw new Error(data.detail || "Seizure outcome data unavailable");
        return data;
      })
      .then((data) => {
        host.replaceChildren();
        mount(host, data);
      })
      .catch((error) => {
        host.textContent = error.message || "Seizure outcome data unavailable.";
      });
  });
})();
