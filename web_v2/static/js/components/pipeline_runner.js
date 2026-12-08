// @ts-check

const POLL_MS = 1000;

document.addEventListener("DOMContentLoaded", () => {
  const patientSelect = /** @type {HTMLSelectElement} */ (document.getElementById("pipeline-patient"));
  const overwriteBox = /** @type {HTMLInputElement} */ (document.getElementById("pipeline-overwrite"));
  const allowBox = /** @type {HTMLInputElement} */ (document.getElementById("pipeline-allow-non-thalamic"));
  const statusEl = document.getElementById("pipeline-status");
  const pythonEl = document.getElementById("pipeline-python");
  const condaEl = document.getElementById("pipeline-conda");
  const jobSummaryEl = document.getElementById("pipeline-job-summary");
  const runAllBtn = /** @type {HTMLButtonElement} */ (document.getElementById("pipeline-run-all"));
  const runStep8Btn = /** @type {HTMLButtonElement} */ (document.getElementById("pipeline-run-step8"));
  const cancelBtn = /** @type {HTMLButtonElement} */ (document.getElementById("pipeline-cancel"));
  const logEl = document.getElementById("pipeline-log");
  const stepButtons = /** @type {NodeListOf<HTMLButtonElement>} */ (
    document.querySelectorAll(".pipeline-run-step")
  );

  let logOffset = 0;
  let pollTimer = 0;
  let running = false;
  let logInitialized = false;

  function selectedPatient() {
    return (patientSelect && patientSelect.value) || "";
  }

  function setStatus(status) {
    if (!statusEl) return;
    const value = status || "idle";
    statusEl.textContent = value;
    statusEl.className = "badge pipeline-status-badge";
    if (value === "succeeded") statusEl.classList.add("badge-success");
    else if (value === "failed" || value === "cancelled") statusEl.classList.add("badge-danger");
    else if (value === "running") statusEl.classList.add("badge-warning");
    else statusEl.classList.add("badge-primary");
  }

  function setRunningUi(isRunning) {
    running = isRunning;
    const hasPatient = Boolean(selectedPatient());
    if (runAllBtn) runAllBtn.disabled = isRunning || !hasPatient;
    if (runStep8Btn) runStep8Btn.disabled = isRunning;
    stepButtons.forEach((btn) => {
      btn.disabled = isRunning || !hasPatient;
    });
    if (cancelBtn) cancelBtn.disabled = !isRunning;
  }

  function updateJobSummary(job) {
    if (!jobSummaryEl) return;
    if (!job) {
      jobSummaryEl.textContent = "";
      return;
    }
    const parts = [];
    if (job.label) parts.push(job.label);
    if (job.patient_id) parts.push(`patient ${job.patient_id}`);
    if (job.pid) parts.push(`pid ${job.pid}`);
    jobSummaryEl.textContent = parts.join(" · ");
  }

  function applyPythonInfo(payload) {
    if (pythonEl && payload && payload.python) pythonEl.textContent = payload.python;
    if (condaEl) condaEl.textContent = (payload && payload.conda_env) || "—";
  }

  function applyOutputs(steps) {
    if (!Array.isArray(steps)) return;
    for (const row of steps) {
      const cell = document.querySelector(`tr[data-step-id="${row.id}"] .step-output`);
      if (!cell) continue;
      const kind = row.kind === "success" ? "badge-success" : row.kind === "warning" ? "badge-warning" : "badge-primary";
      cell.innerHTML = `<span class="badge ${kind}">${row.badge || "—"}</span>`;
    }
  }

  async function refreshOutputs() {
    const patientId = selectedPatient();
    if (!patientId) return;
    try {
      const resp = await fetch(`/api/pipeline/outputs?patient_id=${encodeURIComponent(patientId)}`);
      if (!resp.ok) return;
      const data = await resp.json();
      applyOutputs(data.steps || []);
    } catch (_err) {
      // Keep last badges if the status request fails.
    }
  }

  async function pollLogs() {
    try {
      const resp = await fetch(`/api/pipeline/logs?since=${logOffset}`);
      if (!resp.ok) return;
      const data = await resp.json();
      applyPythonInfo(data);
      setStatus(data.status);
      updateJobSummary(data.job);
      const isRunning = data.status === "running";
      setRunningUi(isRunning);

      if (logEl && typeof data.text === "string" && data.text.length) {
        if (!logInitialized) {
          logEl.textContent = data.text;
          logInitialized = true;
        } else {
          logEl.textContent += data.text;
        }
        logEl.scrollTop = logEl.scrollHeight;
      } else if (logEl && !logInitialized && data.status && data.status !== "idle") {
        logEl.textContent = "";
        logInitialized = true;
      }
      if (typeof data.next === "number") logOffset = data.next;

      if (!isRunning) {
        stopPolling();
        refreshOutputs();
      }
    } catch (_err) {
      // Retry on the next tick while a job may still be running.
    }
  }

  function startPolling() {
    if (pollTimer) return;
    pollLogs();
    pollTimer = window.setInterval(pollLogs, POLL_MS);
  }

  function stopPolling() {
    if (pollTimer) {
      window.clearInterval(pollTimer);
      pollTimer = 0;
    }
  }

  async function runStep(stepId, { requirePatient = true } = {}) {
    const patientId = selectedPatient();
    if (requirePatient && !patientId) return;
    logOffset = 0;
    logInitialized = false;
    if (logEl) logEl.textContent = "Starting…\n";
    setRunningUi(true);
    setStatus("running");
    try {
      const resp = await fetch("/api/pipeline/run", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          patient_id: requirePatient ? patientId : "",
          step_id: stepId,
          overwrite: Boolean(overwriteBox && overwriteBox.checked),
          allow_non_thalamic: Boolean(allowBox && allowBox.checked),
        }),
      });
      const data = await resp.json().catch(() => ({}));
      if (!resp.ok) {
        setRunningUi(false);
        setStatus("failed");
        if (logEl) logEl.textContent = data.detail || `Failed to start (${resp.status})`;
        return;
      }
      applyPythonInfo(data);
      updateJobSummary(data.job);
      startPolling();
    } catch (err) {
      setRunningUi(false);
      setStatus("failed");
      if (logEl) logEl.textContent = String(err);
    }
  }

  if (runAllBtn) {
    runAllBtn.addEventListener("click", () => runStep("all"));
  }
  if (runStep8Btn) {
    runStep8Btn.addEventListener("click", () => runStep("8", { requirePatient: false }));
  }
  stepButtons.forEach((btn) => {
    btn.addEventListener("click", () => runStep(btn.getAttribute("data-step-id") || ""));
  });
  if (cancelBtn) {
    cancelBtn.addEventListener("click", async () => {
      cancelBtn.disabled = true;
      try {
        const resp = await fetch("/api/pipeline/cancel", { method: "POST" });
        const data = await resp.json().catch(() => ({}));
        if (!resp.ok && logEl) {
          logEl.textContent += `\n${data.detail || "Cancel failed"}\n`;
        }
        startPolling();
      } catch (_err) {
        startPolling();
      }
    });
  }
  if (patientSelect) {
    patientSelect.addEventListener("change", () => {
      const params = new URLSearchParams(window.location.search);
      const patientId = selectedPatient();
      if (patientId) params.set("patient_id", patientId);
      else params.delete("patient_id");
      const query = params.toString();
      window.history.replaceState({}, "", query ? `/pipeline?${query}` : "/pipeline");
      setRunningUi(running);
      refreshOutputs();
    });
  }

  setRunningUi(false);
  refreshOutputs();
  startPolling();
});
