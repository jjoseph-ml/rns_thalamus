from web_v2.net_reorg_status import (
    daily_plv_presence,
    job_status_badges,
    poisson_glm_presence,
)


def _patch_status_dirs(monkeypatch, tmp_path):
    monkeypatch.setattr("web_v2.net_reorg_status.PATIENTS_DIR", tmp_path)
    monkeypatch.setattr("rns_net_reorg.preproc.line_length.PATIENTS_DIR", tmp_path)
    monkeypatch.setattr("rns_net_reorg.connectivity.plv.PATIENTS_DIR", tmp_path)
    monkeypatch.setattr("rns_net_reorg.connectivity.aggregate.PATIENTS_DIR", tmp_path)


def _touch(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"x")


def test_daily_plv_presence_counts_existing_npzs(tmp_path, monkeypatch):
    _patch_status_dirs(monkeypatch, tmp_path)
    patient_id = "123"
    conn = tmp_path / patient_id / "rns_net_reorg" / "connectivity"
    _touch(conn / f"PLV.Pre_Trigger.{patient_id}.npz")
    _touch(conn / f"PLV.Full.{patient_id}.npz")
    flags = daily_plv_presence(patient_id)
    assert flags["pre_trigger"] is True
    assert flags["full"] is True
    assert flags["pre_trigger_despiked"] is False
    assert flags["full_despiked"] is False
    assert flags["present_count"] == 2
    assert flags["missing_labels"] == ["Pre-trigger despiked", "Full despiked"]


def test_poisson_glm_presence_states(tmp_path, monkeypatch):
    _patch_status_dirs(monkeypatch, tmp_path)
    patient_id = "123"
    glm_dir = tmp_path / patient_id / "rns_net_reorg" / "glm"
    missing = poisson_glm_presence(patient_id)
    assert missing["state"] == "missing"
    assert missing["missing_labels"] == ["Daily_NTF_Clinical", "Poisson_Therapy_GLM"]

    _touch(glm_dir / f"Daily_NTF_Clinical.{patient_id}.pkl")
    partial = poisson_glm_presence(patient_id)
    assert partial["state"] == "partial"
    assert partial["missing_labels"] == ["Poisson_Therapy_GLM"]

    _touch(glm_dir / f"Poisson_Therapy_GLM.{patient_id}.pkl")
    complete = poisson_glm_presence(patient_id)
    assert complete["state"] == "complete"
    assert complete["missing_labels"] == []


def test_job_status_badges_missing(tmp_path, monkeypatch):
    _patch_status_dirs(monkeypatch, tmp_path)
    badges = {row["id"]: row for row in job_status_badges("123")}
    assert badges["pretrigger"]["state"] == "missing"
    assert badges["pretrigger"]["title"] == "Run Step 3d aggregation"
    assert badges["pretrigger"]["href"] == "/net-reorg-explorer?patient_id=123"
    assert badges["daily_plv"]["state"] == "missing"
    assert "009_aggregate_plv.py" in badges["daily_plv"]["title"]
    assert badges["daily_plv"]["href"] == "/net-reorg/daily-plv?patient_id=123"
    assert badges["poisson_glm"]["state"] == "missing"
    assert "012_fit_poisson_glm.py" in badges["poisson_glm"]["title"]
    assert badges["poisson_glm"]["href"] == "/net-reorg/poisson-glm?patient_id=123"


def test_job_status_badges_partial_and_complete(tmp_path, monkeypatch):
    _patch_status_dirs(monkeypatch, tmp_path)
    patient_id = "123"
    root = tmp_path / patient_id / "rns_net_reorg"
    _touch(root / "linelength" / f"LL_FEAT.Pre_Trigger.{patient_id}.npz")
    _touch(root / "connectivity" / f"PLV.Pre_Trigger.{patient_id}.npz")
    _touch(root / "connectivity" / f"PLV.Full.{patient_id}.npz")
    _touch(root / "glm" / f"Daily_NTF_Clinical.{patient_id}.pkl")

    partial = {row["id"]: row for row in job_status_badges(patient_id)}
    assert partial["pretrigger"]["state"] == "complete"
    assert partial["pretrigger"]["title"] == "LL only"
    assert partial["daily_plv"]["state"] == "partial"
    assert partial["daily_plv"]["title"] == "Missing: Pre-trigger despiked, Full despiked"
    assert partial["poisson_glm"]["state"] == "partial"
    assert partial["poisson_glm"]["title"] == "Missing: Poisson_Therapy_GLM"

    _touch(root / "npspkdetect" / f"NPSPKDETECT_FEAT.Pre_Trigger.{patient_id}.npz")
    _touch(root / "connectivity" / f"PLVDespiked.Pre_Trigger.{patient_id}.npz")
    _touch(root / "connectivity" / f"PLVDespiked.Full.{patient_id}.npz")
    _touch(root / "glm" / f"Poisson_Therapy_GLM.{patient_id}.pkl")

    complete = {row["id"]: row for row in job_status_badges(patient_id)}
    assert complete["pretrigger"]["title"] == "LL + Desai present"
    assert complete["pretrigger"]["state"] == "complete"
    assert complete["daily_plv"]["state"] == "complete"
    assert complete["poisson_glm"]["state"] == "complete"
    assert complete["poisson_glm"]["label"] == "Poisson GLM"
    assert complete["daily_plv"]["label"] == "Daily PLV"
    assert complete["pretrigger"]["label"] == "Pre-trigger features"
