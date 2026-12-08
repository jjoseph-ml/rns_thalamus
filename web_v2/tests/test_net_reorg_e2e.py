import os
import shutil
import pandas as pd
import pytest
from pathlib import Path
from playwright.sync_api import Page, expect

@pytest.fixture(scope="module", autouse=True)
def setup_stim_detect_pickle():
    # Setup mock Summary.Stim_Detect.7000001.pkl
    from web_v2.config import Config
    patients_dir = Config.get_patients_dir()
    stim_dir = patients_dir / "7000001" / "rns_net_reorg" / "stim_detect"
    pkl_path = stim_dir / "Summary.Stim_Detect.7000001.pkl"
    
    existed = pkl_path.is_file()
    created_dir = False
    if not stim_dir.exists():
        stim_dir.mkdir(parents=True, exist_ok=True)
        created_dir = True
        
    if not existed:
        df = pd.DataFrame([
            # 100000000000000003.dat -> 1 stim (1 Stims badge)
            {"NP_code": "7000001", "Filename": "100000000000000003.dat", "StimOnset_ix": 1000, "StimOffset_ix": 1100},
            # 100000000000000004.dat -> 2 stims that merge to 1, and 1 separate -> 2 stims total
            {"NP_code": "7000001", "Filename": "100000000000000004.dat", "StimOnset_ix": 1200, "StimOffset_ix": 1300},
            {"NP_code": "7000001", "Filename": "100000000000000004.dat", "StimOnset_ix": 1250, "StimOffset_ix": 1350},  # overlaps with [1200, 1300]
            {"NP_code": "7000001", "Filename": "100000000000000004.dat", "StimOnset_ix": 1500, "StimOffset_ix": 1600},
        ])
        df.to_pickle(pkl_path)
        
    yield pkl_path
    
    if not existed and pkl_path.is_file():
        pkl_path.unlink()
    if created_dir:
        try:
            shutil.rmtree(patients_dir / "7000001" / "rns_net_reorg")
        except Exception:
            pass

def test_net_reorg_explorer_navigation_and_rendering(test_server: str, page: Page, synthetic_recordings):
    """Test the main page layout, pagination, navigation, thumbnail info, badge texts, and filters."""
    # 1. Open the Net Reorg page for patient 7000001
    page.goto(f"{test_server}/net-reorg-explorer?patient_id=7000001")
    
    # Assert header elements (matches middle initial John M Doe)
    expect(page.locator("h1")).to_contain_text("Net Reorg Explorer - John M Doe (7000001)")
    
    # Assert Catalog integrity and Stim Cache badges are visible and correct
    expect(page.locator(".badge-catalog-warning")).to_be_visible()
    present = synthetic_recordings["scheduled_on_disk"]
    total = synthetic_recordings["scheduled"]
    percent = int(present * 100 / total)
    expect(page.locator(".badge-catalog-warning")).to_contain_text(
        f"Catalog: {present}/{total} on disk ({percent}%)"
    )
    expect(page.locator(".badge-stim-cached")).to_be_visible()
    expect(page.locator(".badge-stim-cached")).to_contain_text("Stim Cache: Present")

    
    # Wait for the clips grid to populate
    clips_grid = page.locator("#clipsGrid")
    clips_grid.wait_for(state="visible")
    
    # Verify thumbnail elements and badge styles for No Stims vs Stims
    # We should have a clip without stims (e.g. 100000000000000002.dat)
    no_stim_card = page.locator(".thumb-card[title='Clip: 100000000000000002.dat']").first
    no_stim_card.wait_for(state="visible")
    expect(no_stim_card.locator(".badge", has_text="No Stims")).to_be_visible()
    expect(no_stim_card.locator("span", has_text="Scheduled")).to_be_visible()
    # Check that duration is shown (e.g., contains 's' unit)
    expect(no_stim_card.locator(".thumb-header")).to_contain_text("s")

    # We should have a clip with 1 stim (100000000000000003.dat)
    one_stim_card = page.locator(".thumb-card[title='Clip: 100000000000000003.dat']").first
    one_stim_card.wait_for(state="visible")
    expect(one_stim_card.locator(".badge", has_text="1 Stims")).to_be_visible()
    
    # We should have a clip with 2 stims (100000000000000004.dat)
    two_stim_card = page.locator(".thumb-card[title='Clip: 100000000000000004.dat']").first
    two_stim_card.wait_for(state="visible")
    expect(two_stim_card.locator(".badge", has_text="2 Stims")).to_be_visible()
    
    # 2. Test stimulation filter select
    # Select 'Stimulations Only'
    page.select_option("#with_stimulation", "1")
    page.wait_for_load_state("networkidle")
    
    # URL should contain with_stimulation=1
    assert "with_stimulation=1" in page.url
    
    # Grid should now only display clips with stims
    expect(page.locator(".thumb-card[title='Clip: 100000000000000002.dat']")).to_have_count(0)
    expect(page.locator(".thumb-card[title='Clip: 100000000000000003.dat']")).to_be_visible()
    expect(page.locator(".thumb-card[title='Clip: 100000000000000004.dat']")).to_be_visible()
    
    # 3. Test empty catalog state with stimulation filter
    # Select patient 2500001 (no pickle file) and set stimulation filter
    page.goto(f"{test_server}/net-reorg-explorer?patient_id=2500001&with_stimulation=1")
    page.wait_for_load_state("networkidle")
    
    # Verify noClipsAlert is visible and clips grid is empty
    expect(page.locator("#noClipsAlert")).to_be_visible()
    expect(page.locator("#clipsGrid .thumb-card")).to_have_count(0)
    
    # Verify Catalog badge is visible as warning and Stim Cache badge is marked as Missing
    expect(page.locator(".badge-catalog-warning")).to_be_visible()
    total = synthetic_recordings["missing_only"]
    expect(page.locator(".badge-catalog-warning")).to_contain_text(f"Catalog: 0/{total} on disk (0%)")
    expect(page.locator(".badge-catalog-ok")).to_have_count(0)
    expect(page.locator(".badge-stim-missing")).to_be_visible()
    expect(page.locator(".badge-stim-missing")).to_contain_text("Stim Cache: Missing")




def test_net_reorg_modal_interaction(test_server: str, page: Page):
    """Test modal opening, Plotly loading, Zoom/Gain controls, checkboxes toggling, viewport sliding, and closing."""
    page.goto(f"{test_server}/net-reorg-explorer?patient_id=7000001")
    
    # Wait for grid to load and click on a clip card with stims (100000000000000004.dat)
    card = page.locator(".thumb-card[title='Clip: 100000000000000004.dat']").first
    card.wait_for(state="visible")
    card.click()
    
    # Modal should be open
    modal = page.locator("#net-reorg-modal")
    expect(modal).to_have_class("modal-overlay is-open")
    
    # Plotly graph should mount
    plotly_div = page.locator("#modal-plotly-container .plotly")
    plotly_div.wait_for(state="attached", timeout=120000)
    
    # 1. Verify Zoom and Gain dropdowns presence and default values
    zoom_select = page.locator("#modal-zoom")
    expect(zoom_select).to_be_visible()
    expect(zoom_select).to_have_value("full")
    zoom_options = zoom_select.locator("option")
    expect(zoom_options).to_have_count(4)
    assert [opt.get_attribute("value") for opt in zoom_options.all()] == ["full", "30", "10", "5"]
    
    gain_select = page.locator("#modal-gain")
    expect(gain_select).to_be_visible()
    expect(gain_select).to_have_value("1")

    # LL_DUR_EXPLORE — switching windows requests the matching API variant.
    ll_window = page.locator("#modal-ll-window")
    expect(ll_window).to_have_value("0.04")
    assert [opt.get_attribute("value") for opt in ll_window.locator("option").all()] == [
        "0.04",
        "0.08",
        "0.16",
        "0.32",
    ]
    with page.expect_request(lambda request: "ll_dur=0.08" in request.url):
        ll_window.select_option("0.08")
    page.locator("#modal-plotly-container .plotly").wait_for(
        state="attached", timeout=120000
    )
    
    # 2. Verify trace visibility toggles (Show Raw and Show Blanked)
    # Default traces count should be 8 (4 raw channels + 4 blanked channels)
    initial_traces = page.evaluate("() => document.getElementById('modal-plotly-container').data.length")
    assert initial_traces == 8
    
    # Uncheck 'Show Raw' -> should reduce count to 4 (only blanked)
    page.uncheck("#modal-show-raw")
    page.wait_for_timeout(300)
    traces_after_raw_uncheck = page.evaluate("() => document.getElementById('modal-plotly-container').data.length")
    assert traces_after_raw_uncheck == 4
    # All active traces should be blanked
    trace_names = page.evaluate("() => document.getElementById('modal-plotly-container').data.map(t => t.name)")
    assert all("Blanked" in name for name in trace_names)
    
    # Check 'Show Raw' back
    page.check("#modal-show-raw")
    page.wait_for_timeout(300)
    assert page.evaluate("() => document.getElementById('modal-plotly-container').data.length") == 8
    
    # Uncheck 'Show Blanked' -> should reduce count to 4 (only raw)
    page.uncheck("#modal-show-blanked")
    page.wait_for_timeout(300)
    assert page.evaluate("() => document.getElementById('modal-plotly-container').data.length") == 4
    trace_names = page.evaluate("() => document.getElementById('modal-plotly-container').data.map(t => t.name)")
    assert all("Raw" in name for name in trace_names)
    
    # Check 'Show Blanked' back
    page.check("#modal-show-blanked")
    page.wait_for_timeout(300)
    
    # 3. Verify stimulation highlight toggle
    # By default highlight is checked, layout should have shapes
    shapes_count = page.evaluate("() => (document.getElementById('modal-plotly-container').layout.shapes || []).length")
    assert shapes_count > 0
    
    # Uncheck 'Highlight Stims' -> shapes should be cleared
    page.uncheck("#modal-highlight-stims")
    page.wait_for_timeout(300)
    assert page.evaluate("() => (document.getElementById('modal-plotly-container').layout.shapes || []).length") == 0
    
    # Check 'Highlight Stims' back
    page.check("#modal-highlight-stims")
    page.wait_for_timeout(300)
    assert page.evaluate("() => (document.getElementById('modal-plotly-container').layout.shapes || []).length") > 0
    
    # 4. Verify keyboard viewport sliding
    # Set zoom to 10s
    page.select_option("#modal-zoom", "10")
    page.wait_for_timeout(500)
    
    initial_range = page.evaluate("() => document.getElementById('modal-plotly-container').layout.xaxis.range")
    assert initial_range is not None
    assert abs((initial_range[1] - initial_range[0]) - 10.0) < 0.2

    # Moving the rangeslider updates Plotly's live layout. Controls that rebuild
    # the chart must preserve that viewport instead of returning to zero.
    page.evaluate(
        """() => Plotly.relayout(
            document.getElementById('modal-plotly-container'),
            {'xaxis.range': [20, 30]}
        )"""
    )
    page.uncheck("#modal-show-raw")
    page.wait_for_timeout(300)
    range_after_control = page.evaluate(
        "() => document.getElementById('modal-plotly-container').layout.xaxis.range"
    )
    assert abs(range_after_control[0] - 20.0) < 0.2
    assert abs(range_after_control[1] - 30.0) < 0.2
    page.check("#modal-show-raw")

    # LL-window changes refetch clip data but should retain zoom and position.
    with page.expect_request(lambda request: "ll_dur=0.16" in request.url):
        ll_window.select_option("0.16")
    page.locator("#modal-plotly-container .plotly").wait_for(
        state="attached", timeout=120000
    )
    range_after_ll_reload = page.evaluate(
        "() => document.getElementById('modal-plotly-container').layout.xaxis.range"
    )
    assert abs(range_after_ll_reload[0] - 20.0) < 0.2
    assert abs(range_after_ll_reload[1] - 30.0) < 0.2
    expect(zoom_select).to_have_value("10")
    
    # Blur the select element by clicking on non-interactive text to allow keydown navigation
    page.locator("#modal-timestamp").click()
    page.wait_for_timeout(200)
    
    # Press ArrowRight -> shifts viewport forward
    page.keyboard.press("ArrowRight")
    page.wait_for_timeout(300)
    right_range = page.evaluate("() => document.getElementById('modal-plotly-container').layout.xaxis.range")
    assert right_range[0] > initial_range[0]
    assert abs((right_range[1] - right_range[0]) - 10.0) < 0.2
    
    # Press ArrowLeft -> shifts viewport backward
    page.keyboard.press("ArrowLeft")
    page.wait_for_timeout(300)
    left_range = page.evaluate("() => document.getElementById('modal-plotly-container').layout.xaxis.range")
    assert left_range[0] < right_range[0]
    
    # 5. Verify navigation between clips
    prev_btn = page.locator("#modal-prev")
    next_btn = page.locator("#modal-next")
    
    # Let's navigate to next clip
    next_btn.click()
    page.wait_for_timeout(500)
    # Check that Plotly is still loaded
    expect(page.locator("#modal-plotly-container .plotly")).to_be_attached()
    
    # 6. Verify modal closing behaviors
    # Close by Close button
    page.locator("#modal-close").click()
    expect(modal).not_to_have_class("is-open")
    
    # Open again by clicking card
    card.click()
    expect(modal).to_have_class("modal-overlay is-open")
    
    # Close by clicking background backdrop wrapper overlay
    # Click overlay at coordinates outside modal-box (e.g. x: 5, y: 5)
    page.click("#net-reorg-modal", position={"x": 5, "y": 5})
    expect(modal).not_to_have_class("is-open")


def test_net_reorg_spike_bookmark_toggle_and_filter(test_server: str, page: Page):
    """Bookmarking updates the modal, card badge, and server-side grid filter."""
    from web_v2.dependencies import get_spike_bookmark_store

    store = get_spike_bookmark_store()
    original = store.load("7000001")
    store.replace_all("7000001", {})

    target_filename = "100000000000000004.dat"
    try:
        page.goto(f"{test_server}/net-reorg-explorer?patient_id=7000001")
        card = page.locator(f".thumb-card[title='Clip: {target_filename}']").first
        card.wait_for(state="visible")
        card.click()

        bookmark_btn = page.locator("#modal-spike-bookmark")
        expect(bookmark_btn).to_be_enabled(timeout=60000)
        expect(bookmark_btn).to_have_text("☆ Mark spike")
        bookmark_btn.click()

        expect(bookmark_btn).to_have_text("★ Spike identified")
        expect(bookmark_btn).to_have_attribute("aria-pressed", "true")
        page.locator("#modal-close").click()
        expect(card.locator(".spike-bookmark-badge")).to_have_text("★ Spike")

        page.select_option("#spike_bookmarked", "1")
        page.wait_for_load_state("networkidle")
        assert "spike_bookmarked=1" in page.url
        filtered_cards = page.locator("#clipsGrid .thumb-card")
        expect(filtered_cards).to_have_count(1)

        filtered_card = page.locator(
            f".thumb-card[title='Clip: {target_filename}']"
        )
        expect(filtered_card).to_be_visible()
        filtered_card.click()
        expect(bookmark_btn).to_be_enabled(timeout=60000)
        bookmark_btn.click()

        expect(page.locator("#net-reorg-modal")).not_to_have_class("is-open")
        expect(page.locator("#noClipsAlert")).to_be_visible()
        expect(filtered_cards).to_have_count(0)
    finally:
        store.replace_all("7000001", original)


def test_daily_plv_marker_click_opens_explorer(test_server: str, page: Page):
    """Clicking a non-null marker opens Explorer; OLS traces do not navigate."""
    all_payload = {
        "plv_present": True,
        "plv_despiked_present": True,
        "npz_present": True,
        "epoch": "pre_trigger",
        "epoch_label": "Pre-trigger (30 s)",
        "despiked": False,
        "bin": "day",
        "period_label": "day",
        "split": "all",
        "band": "Alpha (8-15Hz)",
        "metric": "global",
        "metric_label": "Global",
        "metric_column": "PLV_Global",
        "dates": ["2020-01-06", "2020-01-07"],
        "values": [0.4, 0.6],
        "series": [],
        "n_calendar_days": 2,
        "n_observed_days": 2,
        "n_calendar_bins": 2,
        "n_observed_bins": 2,
        "n_unclassified_clips": 0,
        "available_bands": ["Alpha (8-15Hz)"],
        "available_metrics": ["global", "intra", "inter"],
        "metric_options": [
            {"value": "global", "label": "Global", "montage_varies": False}
        ],
        "y_label": "Daily PLV Global",
        "message": None,
    }

    def handle_features(route):
        url = route.request.url
        payload = dict(all_payload)
        if "split=day_night" in url:
            payload["split"] = "day_night"
            payload["series"] = [
                {"id": "day", "label": "Day", "values": [0.4, 0.55]},
                {"id": "night", "label": "Night", "values": [0.2, 0.7]},
            ]
        route.fulfill(status=200, json=payload)

    page.route("**/api/net-reorg/patient/**/daily-plv-features**", handle_features)
    page.goto(f"{test_server}/net-reorg/daily-plv?patient_id=7000001")
    page.wait_for_function(
        """() => {
          const gd = document.getElementById('daily-plotly-container');
          return !!(gd && gd.data && gd.data.length);
        }"""
    )

    opened = page.evaluate(
        """() => {
          const gd = document.getElementById('daily-plotly-container');
          const urls = [];
          const orig = window.open;
          window.open = (url) => { urls.push(String(url)); return { closed: false }; };
          const marker = (gd.data || []).findIndex(
            (t) => t.meta && t.meta.kind === 'markers'
          );
          const slope = (gd.data || []).findIndex(
            (t) => t.meta && t.meta.kind === 'slope'
          );
          const markerTrace = gd.data[marker];
          gd.emit('plotly_click', {
            points: [{
              curveNumber: marker,
              data: markerTrace,
              x: markerTrace.x[0],
              y: markerTrace.y[0],
              pointIndex: 0,
            }],
          });
          if (slope >= 0) {
            const slopeTrace = gd.data[slope];
            gd.emit('plotly_click', {
              points: [{
                curveNumber: slope,
                data: slopeTrace,
                x: slopeTrace.x[0],
                y: slopeTrace.y[0],
                pointIndex: 0,
              }],
            });
          }
          window.open = orig;
          return urls;
        }"""
    )
    assert len(opened) == 1
    assert "date_from=2020-01-06" in opened[0]
    assert "date_to=2020-01-06" in opened[0]
    assert "plv_epoch=pre_trigger" in opened[0]
    assert "plv_despiked=false" in opened[0]

    page.goto(
        f"{test_server}/net-reorg/daily-plv?patient_id=7000001&split=day_night"
    )
    page.wait_for_function(
        """() => {
          const gd = document.getElementById('daily-plotly-container');
          return !!(gd && gd.data && gd.data.some(
            (t) => t.meta && t.meta.series === 'night'
          ));
        }"""
    )
    night_opened = page.evaluate(
        """() => {
          const gd = document.getElementById('daily-plotly-container');
          const urls = [];
          const orig = window.open;
          window.open = (url) => { urls.push(String(url)); return { closed: false }; };
          const night = (gd.data || []).findIndex(
            (t) => t.meta && t.meta.kind === 'markers' && t.meta.series === 'night'
          );
          const trace = gd.data[night];
          gd.emit('plotly_click', {
            points: [{
              curveNumber: night,
              data: trace,
              x: trace.x[0],
              y: trace.y[0],
              pointIndex: 0,
            }],
          });
          window.open = orig;
          return urls;
        }"""
    )
    assert len(night_opened) == 1
    assert "analysis_date=2020-01-06" in night_opened[0]
    assert "analysis_bin=day" in night_opened[0]
    assert "clip_period=night" in night_opened[0]
    assert "plv_epoch=pre_trigger" in night_opened[0]


def test_poisson_glm_window_pills_and_r2_click_stay_synchronized(test_server: str, page: Page):
    payload = {
        "available": True,
        "reason": None,
        "message": None,
        "metadata": {
            "patient_id": "7000001",
            "implant_date": "2020-01-01",
            "n_days": 3,
            "n_complete_days": 3,
            "start_date": "2020-01-01",
            "end_date": "2020-01-03",
            "windows": [0, 90, 180],
            "default_window": 90,
        },
        "timeline": {
            "days": [0, 1, 2],
            "dates": ["2020-01-01", "2020-01-02", "2020-01-03"],
            "tx_dose": [1, 2, 3],
            "dx_le": [0, 1, 0],
            "fac_0": [0.1, 0.2, 0.3],
            "fac_1": [0.3, 0.2, 0.1],
            "fac_2": [0.4, 0.5, 0.6],
            "ll_covr": [0.2, 0.3, 0.4],
            "is_complete": [True, True, True],
            "wce_smoothed": {
                "0": [1, 2, 3],
                "90": [1.2, 1.8, 2.4],
                "180": [1.1, 1.6, 2.1],
            },
        },
        "trajectories": {
            "windows": [0, 90, 180],
            "true_r2": [0.05, 0.22, 0.11],
            "null_p05": [0.0, 0.0, 0.0],
            "null_p50": [0.01, 0.01, 0.01],
            "null_p95": [0.02, 0.02, 0.02],
            "null_max": [0.03, 0.03, 0.03],
            "betas": {
                "LL_CoVR": [0.1, 0.2, 0.15],
                "Fac_0": [0.2, 0.3, 0.25],
                "Fac_1": [-0.1, -0.2, -0.15],
                "Fac_2": [0.05, 0.08, 0.06],
            },
        },
        "windows_data": {},
    }
    for window, r2 in ((0, 0.05), (90, 0.22), (180, 0.11)):
        payload["windows_data"][str(window)] = {
            "window": window,
            "available": True,
            "r2": r2,
            "deviance_model": 80,
            "deviance_null": 100,
            "deviance_diff": 20,
            "nobs": 3,
            "converged": True,
            "p_val": 0.02 if window else 0.25,
            "n_permutations_valid": 8,
            "n_permutations_total": 10,
            "betas": {
                "LL_CoVR": 0.1,
                "Fac_0": 0.2,
                "Fac_1": -0.1,
                "Fac_2": 0.05,
            },
            "rate_ratios": {
                "LL_CoVR": 1.1,
                "Fac_0": 1.22,
                "Fac_1": 0.9,
                "Fac_2": 1.05,
            },
            "perm_r2_values": [0.01, 0.02, 0.015],
            "perm_r2_p95": 0.02,
            "perm_r2_max": 0.03,
            "perm_betas_ci": {
                "LL_CoVR": {"p05": -0.1, "p50": 0.0, "p95": 0.1},
                "Fac_0": {"p05": -0.1, "p50": 0.0, "p95": 0.1},
                "Fac_1": {"p05": -0.1, "p50": 0.0, "p95": 0.1},
                "Fac_2": {"p05": -0.1, "p50": 0.0, "p95": 0.1},
            },
            "kernel": {
                "window": window,
                "half_life": 0 if window == 0 else window * 0.693,
                "ninety_pct": 0 if window == 0 else window * 2.3,
                "k_days": [0, 1, 2],
                "k_weights": [1.0, 0.5, 0.25] if window else [1.0, 0, 0],
            },
            "fitted": {
                "intercept": 1.0,
                "comp_days": [0, 1, 2],
                "comp_dates": ["2020-01-01", "2020-01-02", "2020-01-03"],
                "observed": [1, 2, 3],
                "predicted": [1.1, 1.9, 2.8],
                "corr_r": 0.91 if window == 90 else 0.4,
                "aic": 12.0,
            },
        }

    def handle_glm(route):
        route.fulfill(status=200, json=payload)

    page.route("**/api/net-reorg/patient/**/poisson-glm**", handle_glm)
    page.goto(f"{test_server}/net-reorg/poisson-glm?patient_id=7000001")
    page.wait_for_function(
        """() => {
          const kpi = document.getElementById('kpi-r2');
          const active = document.querySelector('.pill-btn.active');
          return !!(kpi && kpi.textContent && kpi.textContent.includes('0.2200')
            && active && active.getAttribute('data-window') === '90');
        }"""
    )
    page.locator('.pill-btn[data-window="0"]').click()
    page.wait_for_function(
        """() => {
          const kpi = document.getElementById('kpi-r2');
          const badge = document.getElementById('kpi-window-badge');
          const active = document.querySelector('.pill-btn.active');
          return !!(kpi && kpi.textContent.includes('0.0500')
            && badge && badge.textContent.includes('0d')
            && active && active.getAttribute('data-window') === '0');
        }"""
    )
    page.evaluate(
        """() => {
          const gd = document.getElementById('plot-trajectory-r2');
          const trueTrace = (gd.data || []).findIndex((t) => t.name === 'True model R²');
          const trace = gd.data[trueTrace];
          gd.emit('plotly_click', {
            points: [{
              curveNumber: trueTrace,
              data: trace,
              x: 180,
              y: 0.11,
              pointIndex: 2,
            }],
          });
        }"""
    )
    page.wait_for_function(
        """() => {
          const kpi = document.getElementById('kpi-r2');
          const badge = document.getElementById('header-window-span');
          const active = document.querySelector('.pill-btn.active');
          return !!(kpi && kpi.textContent.includes('0.1100')
            && badge && badge.textContent.includes('180')
            && active && active.getAttribute('data-window') === '180');
        }"""
    )


def test_poisson_glm_failed_true_window_shows_reason_and_clears_plot(
    test_server: str, page: Page
):
    payload = {
        "available": True,
        "reason": None,
        "message": None,
        "metadata": {
            "patient_id": "7000001",
            "implant_date": "2020-01-01",
            "n_days": 3,
            "n_complete_days": 3,
            "start_date": "2020-01-01",
            "end_date": "2020-01-03",
            "windows": [0, 90],
            "default_window": 90,
        },
        "timeline": {
            "days": [0, 1, 2],
            "dates": ["2020-01-01", "2020-01-02", "2020-01-03"],
            "tx_dose": [0, 2, 3],
            "dx_le": [0, 1, 0],
            "fac_0": [0.1, 0.2, 0.3],
            "fac_1": [0.3, 0.2, 0.1],
            "fac_2": [0.4, 0.5, 0.6],
            "ll_covr": [0.2, 0.3, 0.4],
            "is_complete": [True, True, True],
            "wce_smoothed": {"0": [0, 2, 3], "90": [1.2, 1.8, 2.4]},
        },
        "trajectories": {
            "windows": [0, 90],
            "true_r2": [None, 0.22],
            "null_p05": [None, 0.0],
            "null_p50": [None, 0.01],
            "null_p95": [None, 0.02],
            "null_max": [None, 0.03],
            "betas": {
                "LL_CoVR": [None, 0.2],
                "Fac_0": [None, 0.3],
                "Fac_1": [None, -0.2],
                "Fac_2": [None, 0.08],
            },
        },
        "windows_data": {
            "0": {
                "window": 0,
                "available": False,
                "r2": None,
                "failure_reason": "Null Poisson deviance is zero or non-finite",
                "deviance_model": None,
                "deviance_null": None,
                "deviance_diff": None,
                "nobs": None,
                "converged": False,
                "p_val": None,
                "n_permutations_valid": 3,
                "n_permutations_total": 3,
                "betas": None,
                "rate_ratios": None,
                "perm_r2_values": [0.01, 0.02, 0.015],
                "perm_r2_p95": None,
                "perm_r2_max": None,
                "perm_betas_ci": None,
                "kernel": {
                    "window": 0,
                    "half_life": 0,
                    "ninety_pct": 0,
                    "k_days": [0, 1, 2],
                    "k_weights": [1.0, 0, 0],
                },
                "fitted": None,
            },
            "90": {
                "window": 90,
                "available": True,
                "r2": 0.22,
                "failure_reason": None,
                "deviance_model": 80,
                "deviance_null": 100,
                "deviance_diff": 20,
                "nobs": 3,
                "converged": True,
                "p_val": 0.02,
                "n_permutations_valid": 3,
                "n_permutations_total": 3,
                "betas": {"LL_CoVR": 0.1, "Fac_0": 0.2, "Fac_1": -0.1, "Fac_2": 0.05},
                "rate_ratios": {"LL_CoVR": 1.1, "Fac_0": 1.22, "Fac_1": 0.9, "Fac_2": 1.05},
                "perm_r2_values": [0.01, 0.02, 0.015],
                "perm_r2_p95": 0.02,
                "perm_r2_max": 0.03,
                "perm_betas_ci": {
                    "LL_CoVR": {"p05": -0.1, "p50": 0.0, "p95": 0.1},
                    "Fac_0": {"p05": -0.1, "p50": 0.0, "p95": 0.1},
                    "Fac_1": {"p05": -0.1, "p50": 0.0, "p95": 0.1},
                    "Fac_2": {"p05": -0.1, "p50": 0.0, "p95": 0.1},
                },
                "kernel": {
                    "window": 90,
                    "half_life": 62.4,
                    "ninety_pct": 207.0,
                    "k_days": [0, 1, 2],
                    "k_weights": [1.0, 0.5, 0.25],
                },
                "fitted": {
                    "intercept": 1.0,
                    "comp_days": [0, 1, 2],
                    "comp_dates": ["2020-01-01", "2020-01-02", "2020-01-03"],
                    "observed": [1, 2, 3],
                    "predicted": [1.1, 1.9, 2.8],
                    "corr_r": 0.91,
                    "aic": 12.0,
                },
            },
        },
    }

    page.route(
        "**/api/net-reorg/patient/**/poisson-glm**",
        lambda route: route.fulfill(status=200, json=payload),
    )
    page.goto(f"{test_server}/net-reorg/poisson-glm?patient_id=7000001")
    page.wait_for_function(
        "() => document.getElementById('kpi-r2')?.textContent?.includes('0.2200')"
    )
    page.locator('.pill-btn[data-window="0"]').click()
    expect(page.locator("#kpi-explainer")).to_contain_text(
        "The model could not be fitted for this window: Null Poisson deviance is zero or non-finite"
    )
    for explainer_id in ("#kpi-explainer", "#perm-explainer", "#effect-explainer"):
        text = page.locator(explainer_id).inner_text().lower()
        assert "could not be fitted" in text
        assert "no valid permutation" not in text
        assert "no finite null" not in text
        assert "until permutation statistics are valid" not in text
    perm_data = page.evaluate(
        "() => document.getElementById('plot-permutation')?.data || []"
    )
    assert perm_data == []

