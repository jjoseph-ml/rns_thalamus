from unittest.mock import MagicMock, patch

import pytest
from fastapi.testclient import TestClient

from web_v2.config import Config
from web_v2.pipeline_jobs import reset_for_tests


@pytest.fixture(autouse=True)
def pipeline_job_env(tmp_path):
    reset_for_tests(tmp_path / "pipeline_runs")
    yield
    reset_for_tests()


def _fake_proc(pid=4242, exit_code=None):
    proc = MagicMock()
    proc.pid = pid
    proc.poll.return_value = exit_code
    proc.wait.return_value = exit_code
    return proc


def test_windows_job_state_outside_data_root(tmp_path, monkeypatch):
    import json
    from web_v2 import pipeline_jobs

    reset_for_tests()
    local = tmp_path / "local_app_data"
    monkeypatch.setenv("LOCALAPPDATA", str(local))
    monkeypatch.setattr(pipeline_jobs.sys, "platform", "win32")
    runs_dir = pipeline_jobs.get_runs_dir()
    assert runs_dir == local / Config.REPO_ROOT.name / "pipeline_runs"
    runs_dir.mkdir(parents=True)
    state_path = runs_dir / pipeline_jobs.STATE_FILENAME
    pipeline_jobs._write_json(state_path, {"status": "running"})
    pipeline_jobs._write_json(state_path, {"status": "succeeded"})
    assert json.loads(state_path.read_text()) == {"status": "succeeded"}


def test_pipeline_page_renders(app_client: TestClient):
    response = app_client.get("/pipeline")
    assert response.status_code == 200
    assert ">Pipeline</a>" in response.text or 'href="/pipeline"' in response.text
    assert "Run all steps (1–7)" in response.text
    assert "Run Step 8 (cohort)" in response.text
    assert "Allow non-Thalamic" in response.text
    assert 'id="pipeline-log"' in response.text
    assert 'id="localization-filter"' in response.text
    assert '<option value="thalamic"' in response.text
    assert "Load catalog" in response.text
    assert "NTF" in response.text
    assert "Poisson GLM" in response.text
    assert '<option value="2222222"' in response.text
    assert '<option value="7000001"' not in response.text
    assert '<option value="1111111"' not in response.text


def test_pipeline_page_defaults_to_thalamic_filter(app_client: TestClient):
    response = app_client.get("/pipeline")
    assert response.status_code == 200
    loc_html = response.text.split('id="localization-filter"')[1].split("</select>")[0]
    assert 'value="thalamic"' in loc_html
    assert 'value="thalamic" selected>' in loc_html or 'value="thalamic" selected ' in loc_html
    assert 'value="all" selected>' not in loc_html and 'value="all" selected ' not in loc_html


def test_pipeline_page_localization_all(app_client: TestClient):
    response = app_client.get("/pipeline?localization=all")
    assert response.status_code == 200
    assert '<option value="7000001"' in response.text
    assert '<option value="1111111"' in response.text
    assert '<option value="2222222"' in response.text


def test_pipeline_page_selected_patient_requires_filter(app_client: TestClient):
    hidden = app_client.get("/pipeline?patient_id=7000001")
    assert hidden.status_code == 200
    assert '<option value="7000001" selected>' not in hidden.text

    visible = app_client.get("/pipeline?localization=all&patient_id=7000001")
    assert visible.status_code == 200
    assert '<option value="7000001" selected>' in visible.text


def test_pipeline_status_idle(app_client: TestClient):
    response = app_client.get("/api/pipeline/status")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "idle"
    assert data["job"] is None
    assert data["python"]


def test_pipeline_run_unknown_patient(app_client: TestClient):
    response = app_client.post(
        "/api/pipeline/run",
        json={"patient_id": "0000000", "step_id": "1"},
    )
    assert response.status_code == 400
    assert "Unknown patient" in response.json()["detail"]


def test_pipeline_run_unknown_step(app_client: TestClient):
    response = app_client.post(
        "/api/pipeline/run",
        json={"patient_id": "7000001", "step_id": "not-a-step"},
    )
    assert response.status_code == 400
    assert "Unknown step" in response.json()["detail"]


def test_pipeline_run_step_argv(app_client: TestClient):
    fake = _fake_proc()
    with patch("web_v2.pipeline_jobs.subprocess.Popen", return_value=fake) as popen:
        response = app_client.post(
            "/api/pipeline/run",
            json={
                "patient_id": "7000001",
                "step_id": "3a",
                "overwrite": True,
                "allow_non_thalamic": True,
            },
        )
    assert response.status_code == 200
    payload = response.json()
    assert payload["ok"] is True
    assert payload["job"]["step_id"] == "3a"
    assert payload["job"]["pid"] == 4242

    argv = popen.call_args[0][0]
    assert argv[0].endswith("python.exe") or "python" in argv[0].lower()
    assert argv[1] == "-u"
    assert argv[2].endswith("003_extract_linelength.py")
    assert argv[3:5] == ["--patient", "7000001"]
    assert "--overwrite" in argv
    assert "--allow-non-thalamic" in argv
    assert popen.call_args.kwargs["env"]["PYTHONUNBUFFERED"] == "1"


def test_pipeline_run_step7_overwrite(app_client: TestClient):
    fake = _fake_proc()
    with patch("web_v2.pipeline_jobs.subprocess.Popen", return_value=fake) as popen:
        response = app_client.post(
            "/api/pipeline/run",
            json={"patient_id": "7000001", "step_id": "7", "overwrite": True},
        )
    assert response.status_code == 200
    argv = popen.call_args[0][0]
    assert argv[2].endswith("012_fit_poisson_glm.py")
    assert "--overwrite" in argv


def test_pipeline_run_step8_uses_all_not_patient(app_client: TestClient):
    fake = _fake_proc()
    with patch("web_v2.pipeline_jobs.subprocess.Popen", return_value=fake) as popen:
        response = app_client.post(
            "/api/pipeline/run",
            json={"step_id": "8", "overwrite": True, "allow_non_thalamic": True},
        )
        assert response.status_code == 200
        payload = response.json()
        assert payload["job"]["step_id"] == "8"
        assert payload["job"]["patient_id"] == ""
        argv = popen.call_args[0][0]
        assert argv[2].endswith("013_fit_prediction_horizon.py")
        assert "--all" in argv
        assert "--patient" not in argv
        assert "--overwrite" in argv
        assert "--allow-non-thalamic" in argv

        fake.poll.return_value = 0
        with_patient = app_client.post(
            "/api/pipeline/run",
            json={"patient_id": "7000001", "step_id": "8"},
        )
        assert with_patient.status_code == 200
        argv2 = popen.call_args[0][0]
        assert "--all" in argv2
        assert "--patient" not in argv2
        assert "7000001" not in argv2


def test_pipeline_run_failed_state_write_stops_child(app_client: TestClient):
    fake = _fake_proc()
    with (
        patch("web_v2.pipeline_jobs.subprocess.Popen", return_value=fake),
        patch("web_v2.pipeline_jobs._write_json", side_effect=PermissionError("state file locked")),
        patch("web_v2.pipeline_jobs._kill_process_tree") as kill,
    ):
        response = app_client.post("/api/pipeline/run", json={"step_id": "8"})
    assert response.status_code == 400
    assert "state file locked" in response.json()["detail"]
    kill.assert_called_once_with(fake.pid)
    fake.wait.assert_called_once_with(timeout=5)
    assert app_client.get("/api/pipeline/status").json()["status"] == "idle"


def test_pipeline_run_spawn_error_is_reported(app_client: TestClient):
    with patch("web_v2.pipeline_jobs.subprocess.Popen", side_effect=OSError("launch denied")):
        response = app_client.post("/api/pipeline/run", json={"step_id": "8"})
    assert response.status_code == 400
    assert "launch denied" in response.json()["detail"]
    assert app_client.get("/api/pipeline/status").json()["status"] == "idle"


def test_pipeline_running_child_blocks_launch_with_stale_state(app_client: TestClient):
    fake = _fake_proc()
    with patch("web_v2.pipeline_jobs.subprocess.Popen", return_value=fake) as popen:
        first = app_client.post("/api/pipeline/run", json={"step_id": "8"})
        with patch("web_v2.pipeline_jobs._load_state", return_value={"status": "succeeded"}):
            second = app_client.post("/api/pipeline/run", json={"step_id": "8"})
    assert first.status_code == 200
    assert second.status_code == 409
    assert popen.call_count == 1


def test_pipeline_run_all_uses_orchestrator(app_client: TestClient):
    fake = _fake_proc()
    with patch("web_v2.pipeline_jobs.subprocess.Popen", return_value=fake) as popen:
        response = app_client.post(
            "/api/pipeline/run",
            json={"patient_id": "7000001", "step_id": "all", "overwrite": True},
        )
    assert response.status_code == 200
    argv = popen.call_args[0][0]
    assert argv[2].endswith("run_pipeline.py")
    assert "--overwrite" in argv


def test_pipeline_run_step1_ignores_overwrite(app_client: TestClient):
    fake = _fake_proc()
    with patch("web_v2.pipeline_jobs.subprocess.Popen", return_value=fake) as popen:
        response = app_client.post(
            "/api/pipeline/run",
            json={"patient_id": "7000001", "step_id": "1", "overwrite": True},
        )
    assert response.status_code == 200
    argv = popen.call_args[0][0]
    assert argv[2].endswith("001_load_raw_data.py")
    assert "--overwrite" not in argv


def test_pipeline_logs_and_success_status(app_client: TestClient):
    fake = _fake_proc()
    with patch("web_v2.pipeline_jobs.subprocess.Popen", return_value=fake):
        started = app_client.post(
            "/api/pipeline/run",
            json={"patient_id": "7000001", "step_id": "2"},
        )
    assert started.status_code == 200

    logs = app_client.get("/api/pipeline/logs?since=0")
    assert logs.status_code == 200
    body = logs.json()
    assert body["status"] == "running"
    assert "002_stim_blanking.py" in body["text"]
    assert body["next"] > 0

    fake.poll.return_value = 0
    status = app_client.get("/api/pipeline/status")
    assert status.json()["status"] == "succeeded"


def test_pipeline_cancel_kills_process_tree(app_client: TestClient):
    fake = _fake_proc()
    fake.poll.return_value = None
    with patch("web_v2.pipeline_jobs.subprocess.Popen", return_value=fake):
        started = app_client.post(
            "/api/pipeline/run",
            json={"patient_id": "7000001", "step_id": "4"},
        )
    assert started.status_code == 200

    with patch("web_v2.pipeline_jobs._kill_process_tree") as kill:
        cancelled = app_client.post("/api/pipeline/cancel")
    assert cancelled.status_code == 200
    kill.assert_called_once_with(4242)
    assert cancelled.json()["status"] == "cancelled"


def test_pipeline_cancel_when_idle(app_client: TestClient):
    response = app_client.post("/api/pipeline/cancel")
    assert response.status_code == 409


def test_pipeline_outputs_badges(app_client: TestClient, tmp_path, monkeypatch):
    patient_id = "7000001"
    root = tmp_path / "patients" / patient_id
    (root / "metadata").mkdir(parents=True)
    (root / "metadata" / "catalog.csv").write_text("Filename\n", encoding="utf-8")
    stim_dir = root / "rns_net_reorg" / "stim_detect"
    stim_dir.mkdir(parents=True)
    (stim_dir / f"Summary.Stim_Detect.{patient_id}.pkl").write_bytes(b"x")
    (stim_dir / f"Stim_Detect.Meta.{patient_id}.json").write_text("{}", encoding="utf-8")
    ll_dir = root / "rns_net_reorg" / "linelength"
    ll_dir.mkdir(parents=True)
    (ll_dir / f"LineLength.{patient_id}.clip1.dat.npz").write_bytes(b"x")
    (ll_dir / f"LineLength.{patient_id}.clip2.dat.npz").write_bytes(b"x")

    monkeypatch.setattr(
        Config,
        "get_patients_dir",
        classmethod(lambda cls: tmp_path / "patients"),
    )

    response = app_client.get(f"/api/pipeline/outputs?patient_id={patient_id}")
    assert response.status_code == 200
    by_id = {row["id"]: row for row in response.json()["steps"]}
    assert by_id["1"]["badge"] == "catalog"
    assert by_id["2"]["badge"] == "present"
    assert by_id["3a"]["badge"] == "2 clips"
    assert by_id["6"]["badge"] == "missing"
    assert by_id["7"]["badge"] == "missing"


def test_pipeline_step2_badge_needs_pickle_and_sidecar(app_client: TestClient, tmp_path, monkeypatch):
    patient_id = "7000001"
    stim_dir = tmp_path / "patients" / patient_id / "rns_net_reorg" / "stim_detect"
    stim_dir.mkdir(parents=True)
    (stim_dir / f"Summary.Stim_Detect.{patient_id}.pkl").write_bytes(b"x")
    monkeypatch.setattr(
        Config,
        "get_patients_dir",
        classmethod(lambda cls: tmp_path / "patients"),
    )

    response = app_client.get(f"/api/pipeline/outputs?patient_id={patient_id}")
    by_id = {row["id"]: row for row in response.json()["steps"]}
    assert by_id["2"]["badge"] == "missing"


def test_pipeline_steps_3a_and_4_need_step2():
    from web_v2.pipeline_jobs import list_table_steps

    needs = {step["id"]: step["needs"] for step in list_table_steps()}
    assert needs["3a"] == "raw .dat + Step 2"
    assert needs["4"] == "raw .dat + Step 2"
