from fastapi.testclient import TestClient

def test_ecog_thumbnails_page_loads(app_client: TestClient):
    """Test that the raw ECoG sessions thumbnails page loads successfully."""
    response = app_client.get("/patient/7000001/sessions/thumbnails")
    assert response.status_code == 200
    
    html = response.text
    # Title & Headers
    assert "Sessions" in html
    assert "ECoG Sessions" in html
    assert "7000001" in html
    assert "John M Doe" in html  # Patient name from MockPatientRepository
    
    # Check that filter elements exist
    assert 'id="trigger_type"' in html
    assert 'id="with_stimulation"' in html
    assert 'id="filename"' in html
    
    # Grid and card elements
    assert 'class="thumb-grid"' in html
    assert 'class="thumb-card thumb-link"' in html
    
    # Timestamps, durations & badges
    assert "Scheduled" in html
    assert "Real_Time" in html
    assert 'class="thumb-duration"' in html
    
    # Line Length green buttons
    assert "Line Length" in html
    assert "#10b981" in html  # Green border/color styling for LL buttons
    
    # Modal container
    assert 'id="ecog-modal"' in html
    assert 'id="modal-zoom"' in html


def test_ecog_thumbnails_invalid_patient(app_client: TestClient):
    """Test that requesting thumbnails for an invalid or non-existent patient ID returns 404."""
    response = app_client.get("/patient/9999999/sessions/thumbnails")
    assert response.status_code == 404


def test_ecog_thumbnails_trigger_filter(app_client: TestClient):
    """Test that filtering by trigger type correctly propagates filter parameters."""
    response = app_client.get("/patient/7000001/sessions/thumbnails?trigger_type=Scheduled")
    assert response.status_code == 200
    html = response.text
    assert '<option value="Scheduled" selected>' in html
    assert '<option value="Real_Time" selected>' not in html


def test_ecog_thumbnails_stimulation_filter(app_client: TestClient):
    """Test that filtering by stimulation presence returns only stimulation-present sessions."""
    # Synthetic stimulation session indices are 0 and 2.
    response = app_client.get("/patient/7000001/sessions/thumbnails?with_stimulation=1")
    assert response.status_code == 200
    html = response.text
    
    assert 'data-session-id="0"' in html
    assert 'data-session-id="2"' in html
    assert 'data-session-id="1"' not in html


def test_ecog_thumbnails_filename_filter(app_client: TestClient):
    """Filename stem filter shows only the matching session thumbnail."""
    stem = "100000000000000001"
    response = app_client.get(f"/patient/7000001/sessions/thumbnails?filename={stem}")
    assert response.status_code == 200
    html = response.text
    assert 'id="filename"' in html
    assert f'value="{stem}"' in html
    assert f"{stem}.dat" in html
    assert 'data-session-id="0"' in html
    assert 'data-session-id="1"' not in html
    assert "Showing <strong>1 &ndash; 1</strong> of <strong>1</strong>" in html


def test_ecog_thumbnails_pagination(app_client: TestClient):
    """Test that pagination query parameters properly slice the data."""
    # Page 1, 10 per page
    response = app_client.get("/patient/7000001/sessions/thumbnails?per_page=10&page=1")
    assert response.status_code == 200
    html = response.text
    assert "Showing <strong>1 &ndash; 10</strong> of" in html
    
    # Page 2, 10 per page
    response = app_client.get("/patient/7000001/sessions/thumbnails?per_page=10&page=2")
    assert response.status_code == 200
    html = response.text
    assert "Showing <strong>11 &ndash; 20</strong> of" in html
