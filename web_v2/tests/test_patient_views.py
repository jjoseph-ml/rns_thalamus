from fastapi.testclient import TestClient

def test_patient_list_page_loads(app_client: TestClient):
    """Main patient directory renders core elements, mock patients, and dims rows without data."""
    response = app_client.get("/")
    assert response.status_code == 200
    
    html_content = response.text
    assert "Patient Directory" in html_content
    assert "id=\"patientsTable\"" in html_content
    
    # Assert columns are present in HTML headers
    assert "Patient ID" in html_content
    assert "First Name" in html_content
    assert "Last Name" in html_content
    assert "Localization" in html_content
    assert "Bookmarked" in html_content
    assert "Job Status" in html_content
    assert "Actions" in html_content

    # Verify ID links for patients with data
    assert "/patient/7000001/sessions/thumbnails" in html_content
    assert "/patient/1111111/sessions/thumbnails" in html_content
    assert "/patient/2222222/sessions/thumbnails" in html_content
    
    # Verify plain text IDs for patients without data
    assert "9999999" in html_content
    assert "5555555" in html_content

    # Verify name columns
    assert "John" in html_content
    assert "Doe" in html_content
    assert "Alice" in html_content
    assert "Smith" in html_content
    assert "Charlie" in html_content
    assert "Brown" in html_content
    assert "Dave" in html_content
    assert "Miller" in html_content

    # Verify localizations
    assert "Hippocampal" in html_content
    assert "Neocortical" in html_content
    assert "Thalamic" in html_content

    # Verify dynamic option rendered in dropdown
    assert '<option value="thalamic"' in html_content

    # Verify action links exist only for patients with data
    assert "/iea-detection?patient_id=7000001" in html_content
    assert "/iea-detection?patient_id=9999999" not in html_content

    for pid in ["7000001", "1111111", "2222222", "9999999", "5555555"]:
        assert pid in html_content

    # 9999999 and 5555555 have no data -> two dimmed rows; the rest are not dimmed
    assert html_content.count("opacity: 0.65") == 2
    # ...and the 3 rows with data carry the blue tint
    assert html_content.count('class="patient-row-has-data"') == 3


def test_patient_list_localization_filter(app_client: TestClient):
    """Localization filter narrows the list; a patient matches any of its localizations."""
    # 'hippocampal' (shows Hippocampal records only)
    html_hippo = app_client.get("/?localization=hippocampal").text
    assert "7000001" in html_hippo  # Hippocampal
    assert "9999999" in html_hippo  # Hippocampal
    assert "1111111" not in html_hippo  # Neocortical
    assert "5555555" not in html_hippo  # None
    assert "2222222" not in html_hippo  # Thalamic

    # 'neocortical'
    html_neo = app_client.get("/?localization=neocortical").text
    assert "1111111" in html_neo
    assert "7000001" not in html_neo
    assert "2222222" not in html_neo

    # 'none' (Unknown/Other)
    html_none = app_client.get("/?localization=none").text
    assert "5555555" in html_none
    assert "7000001" not in html_none
    assert "1111111" not in html_none
    assert "2222222" not in html_none

    # 'thalamic'
    html_thal = app_client.get("/?localization=thalamic").text
    assert "2222222" in html_thal
    assert "7000001" not in html_thal
    assert "1111111" not in html_thal


def test_patient_list_job_status_column(app_client: TestClient, monkeypatch):
    """Every patient row shows the three explorer job badges."""

    def fake_badges(patient_id):
        return [
            {
                "id": "pretrigger",
                "label": "Pre-trigger features",
                "state": "complete",
                "title": "LL only",
                "href": f"/net-reorg-explorer?patient_id={patient_id}",
            },
            {
                "id": "daily_plv",
                "label": "Daily PLV",
                "state": "partial",
                "title": "Missing: Full despiked",
                "href": f"/net-reorg/daily-plv?patient_id={patient_id}",
            },
            {
                "id": "poisson_glm",
                "label": "Poisson GLM",
                "state": "missing",
                "title": "Run Step 7 (scripts/012_fit_poisson_glm.py)",
                "href": f"/net-reorg/poisson-glm?patient_id={patient_id}",
            },
        ]

    monkeypatch.setattr("web_v2.routers.views.job_status_badges", fake_badges)
    html = app_client.get("/").text
    assert "Job Status" in html
    assert 'aria-label="Pre-trigger features: LL only"' in html
    assert 'aria-label="Daily PLV: Missing: Full despiked"' in html
    assert 'aria-label="Poisson GLM: Run Step 7 (scripts/012_fit_poisson_glm.py)"' in html
    assert "/net-reorg-explorer?patient_id=7000001" in html
    assert "/net-reorg/daily-plv?patient_id=7000001" in html
    assert "/net-reorg/poisson-glm?patient_id=7000001" in html
    assert 'class="job-status-badge job-status-complete"' in html
    assert 'class="job-status-badge job-status-partial"' in html
    assert 'class="job-status-badge job-status-missing"' in html
    assert "/net-reorg-explorer?patient_id=9999999" in html
    assert "/net-reorg/daily-plv?patient_id=9999999" in html
    assert "/net-reorg/poisson-glm?patient_id=9999999" in html


def test_patient_list_has_np_reference_switch(app_client: TestClient):
    html = app_client.get("/").text
    assert 'name="directory-view"' in html
    assert 'value="patients"' in html
    assert 'value="np-reference"' in html
    assert "NP reference" in html
    assert 'id="patients-view"' in html
    assert 'id="npReferenceTable"' in html
    assert "/api/np-reference" in html
    assert "/api/np-reference/baselines" in html
    assert "toFixed(2)" in html
    assert 'id="np-reference-save"' in html
    assert "rebuilds responder labels for the whole table" in html
    assert 'input.type = "number"' in html
    assert 'col.key === "baseline"' in html
    assert "pctFromFit" in html
    assert "FIT_KEYS" in html
    assert "Calculate" not in html.split("np-reference-view", 1)[1]


def test_np_reference_endpoint_returns_sorted_rows_and_inf(monkeypatch, app_client: TestClient):
    def snapshot():
        return [
            {
                "patient_id": "22",
                "note_patient_id": "N2",
                "date_first_implant": "3/3/2020",
                "implant_location": None,
                "localization": "Thalamic",
                "pct_change_6mo": float("inf"),
                "pct_change_12mo": float("-inf"),
                "pct_change_18mo": None,
                "responder_6mo": "Responders",
                "responder_12mo": None,
                "responder_18mo": "Non Responders",
            },
            {
                "patient_id": "3",
                "note_patient_id": "N3",
                "date_first_implant": "1/1/2020",
                "implant_location": None,
                "localization": "Hippocampal",
                "pct_change_6mo": -10.0,
                "pct_change_12mo": None,
                "pct_change_18mo": 1.5,
                "responder_6mo": None,
                "responder_12mo": None,
                "responder_18mo": None,
            },
        ], []

    monkeypatch.setattr("web_v2.routers.views.read_snapshot", snapshot)
    response = app_client.get("/api/np-reference")
    assert response.status_code == 200
    assert response.headers["cache-control"] == "no-store"
    body = response.json()
    assert [col["key"] for col in body["columns"]] == [
        "patient_id",
        "date_first_implant",
        "baseline",
        "fit_6mo",
        "fit_12mo",
        "fit_18mo",
        "pct_change_6mo",
        "pct_change_12mo",
        "pct_change_18mo",
        "responder_6mo",
        "responder_12mo",
        "responder_18mo",
        "responder_override",
        "implant_location",
        "localization",
    ]
    assert body["columns"][12] == {"key": "responder_override", "header": "Override"}
    assert body["rows"][0]["responder_override"] is None
    assert body["columns"][0] == {"key": "patient_id", "header": "ID"}
    assert body["columns"][3] == {"key": "fit_6mo", "header": "Fit 6mo"}
    assert body["columns"][6] == {"key": "pct_change_6mo", "header": "% 6mo"}
    assert body["columns"][-2] == {"key": "implant_location", "header": "Implant loc"}
    assert body["columns"][-1] == {"key": "localization", "header": "Localization"}
    assert "note_patient_id" not in {col["key"] for col in body["columns"]}
    assert "Note_Pat_id" not in {col["header"] for col in body["columns"]}
    assert "note_patient_id" not in body["rows"][0]
    assert [row["patient_id"] for row in body["rows"]] == ["3", "22"]
    assert body["rows"][0]["pct_change_6mo"] == -10.0
    assert body["rows"][1]["pct_change_6mo"] == "inf"
    assert body["rows"][1]["pct_change_12mo"] == "-inf"
    assert body["rows"][1]["responder_6mo"] == "Responders"
    assert "fit_6mo" in body["rows"][0]
    assert "fit_12mo" in body["rows"][0]
    assert "fit_18mo" in body["rows"][0]
    assert body["rows"][0]["fit_6mo"] is None


def test_np_reference_endpoint_missing_db_is_404(monkeypatch, app_client: TestClient):
    def missing():
        raise FileNotFoundError("Reference database not found")

    monkeypatch.setattr("web_v2.routers.views.read_snapshot", missing)
    assert app_client.get("/api/np-reference").status_code == 404


def test_np_save_endpoint_forwards_rule_and_overrides(monkeypatch, app_client: TestClient):
    calls = []

    def save(baselines, **kwargs):
        calls.append((baselines, kwargs))
        return 3

    monkeypatch.setattr("web_v2.routers.views.save_np_baselines", save)
    baselines = [{"patient_id": "3", "baseline": 2.5}]
    overrides = [{"patient_id": "3", "override": "Responders"}, {"patient_id": "4", "override": None}]
    response = app_client.post(
        "/api/np-reference/baselines",
        json={"baselines": baselines, "rule": "tail", "overrides": overrides},
    )
    assert response.status_code == 200
    assert response.headers["cache-control"] == "no-store"
    assert response.json() == {"updated": 3}
    assert calls == [(baselines, {"rule": "tail", "overrides": overrides})]
    app_client.post("/api/np-reference/baselines", json={"baselines": []})
    assert calls[1] == ([], {"rule": "slope", "overrides": []})


def test_np_save_endpoint_missing_id_is_400(monkeypatch, app_client: TestClient):
    def missing(baselines, **kwargs):
        raise ValueError("missing np_reference row for patient 999")

    monkeypatch.setattr("web_v2.routers.views.save_np_baselines", missing)
    response = app_client.post(
        "/api/np-reference/baselines",
        json={"baselines": [{"patient_id": "999", "baseline": 1.0}]},
    )
    assert response.status_code == 400
    assert "missing" in response.json()["detail"]


def test_portal_button_visibility(monkeypatch, app_client: TestClient):
    from web_v2.config import Config

    monkeypatch.setattr(Config, "PORTAL_URL", "")
    hidden = app_client.get("/")
    assert hidden.status_code == 200
    assert "Go to Portal" not in hidden.text

    monkeypatch.setattr(Config, "PORTAL_URL", "https://portal.example/")
    shown = app_client.get("/")
    assert shown.status_code == 200
    assert 'href="https://portal.example/"' in shown.text
    assert "Go to Portal" in shown.text
