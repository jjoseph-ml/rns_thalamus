from playwright.sync_api import Page, expect

def test_ecog_thumbnails_navigation_and_rendering(test_server: str, page: Page):
    """Test navigation from the Patient Directory page to the sessions thumbnails page and verify elements."""
    # Navigate to home
    page.goto(test_server)
    
    # Locate patient 7000001 row
    patient_row = page.locator("#patientsTable tbody tr:has-text('7000001')")
    raw_ecog_link = patient_row.locator("a:has-text('Raw ECoG')")
    expect(raw_ecog_link).to_be_visible()
    
    # Click Raw ECoG link which opens in a new tab (target="_blank")
    with page.context.expect_page() as new_page_info:
        raw_ecog_link.click()
    new_page = new_page_info.value
    new_page.wait_for_load_state()
    
    # Verify navigation completes and correct patient header renders on new page
    expect(new_page).to_have_url(f"{test_server}/patient/7000001/sessions/thumbnails")
    expect(new_page.locator("h1")).to_contain_text("ECoG Sessions - John M Doe (7000001)")
    
    # Verify thumbnail cards grid is rendered
    cards = new_page.locator(".thumb-card")
    expect(cards.first).to_be_visible()
    
    # Assert thumbnail image lazy loading
    # Wait for the lazy loading script to resolve and update the src attribute
    new_page.wait_for_function("() => { const img = document.querySelector('.lazy-thumb'); return img && img.src && !img.src.startsWith('data:'); }")
    
    # Assigning src starts a request; wait for its PNG to finish loading as well.
    new_page.wait_for_function(
        "() => { const img = document.querySelector('.lazy-thumb'); "
        "return img && img.complete && img.naturalWidth > 0; }"
    )
    
    # Assert timestamp, trigger badge, duration, and active green Line Length button
    card_ts = cards.first.locator(".thumb-header")
    expect(card_ts).not_to_have_text("")
    
    # Assert ECoG duration is shown on the card (e.g. "90.1s")
    card_duration = cards.first.locator(".thumb-duration")
    expect(card_duration).to_be_visible()
    expect(card_duration).to_contain_text("s")
    
    card_badge = cards.first.locator(".badge")
    expect(card_badge).not_to_have_text("")
    
    ll_btn = cards.first.locator(".thumb-footer a")
    expect(ll_btn).to_be_visible()
    expect(ll_btn).to_have_text("Line Length")
    
    # Assert specific green styling of the Line Length button
    btn_style = ll_btn.get_attribute("style") or ""
    assert "color: rgb(4, 120, 87)" in btn_style or "color: #047857" in btn_style


def test_ecog_thumbnails_filtering_and_pagination(test_server: str, page: Page, synthetic_recordings):
    """Test filtering by trigger type, stimulation presence, and pagination controls."""
    page.goto(f"{test_server}/patient/7000001/sessions/thumbnails")
    
    # Wait for thumbnails grid to populate
    page.locator(".thumb-card").first.wait_for(state="visible")
    
    # 1. Trigger dropdown filtering
    page.select_option("#trigger_type", "Scheduled")
    page.wait_for_load_state("networkidle")
    
    # Confirm all rendered cards have the Scheduled trigger badge
    badges = page.locator(".thumb-card .badge").all_text_contents()
    assert len(badges) > 0
    assert all(b.strip() == "Scheduled" for b in badges)
    
    # Reset trigger dropdown
    page.select_option("#trigger_type", "")
    page.wait_for_load_state("networkidle")
    
    # 2. Stimulation dropdown filtering
    page.select_option("#with_stimulation", "1")
    page.wait_for_load_state("networkidle")
    
    # Confirm the visible cards match mocked stimulation session indices {0, 2}.
    session_ids = [card.get_attribute("data-session-id") for card in page.locator(".thumb-card").all()]
    assert len(session_ids) > 0
    assert all(sid in ["0", "2"] for sid in session_ids if sid)
    
    # Reset stimulation dropdown
    page.select_option("#with_stimulation", "0")
    page.wait_for_load_state("networkidle")
    
    # 3. Pagination verification
    pagination_text = page.locator("div:has-text('Showing')").first
    total = synthetic_recordings["sessions"]
    expect(pagination_text).to_contain_text(f"Showing 1 – 25 of {total}")
    
    # Click next page
    page.locator("a:has-text('Next')").click()
    page.wait_for_load_state("networkidle")
    
    # Assert grid pagination offset is updated
    expect(pagination_text).to_contain_text(f"Showing 26 – {total} of {total}")


def test_ecog_modal_interaction(test_server: str, page: Page):
    """Test Plotly modal display, loading of signal traces, zoom options, gain selector, keyboard arrow navigation, and navigation buttons."""
    page.goto(f"{test_server}/patient/7000001/sessions/thumbnails")
    
    # Wait for the first card to render and click it to open modal
    first_card = page.locator(".thumb-card").first
    first_card.wait_for(state="visible")
    
    # Only get the timestamp span content (ignoring the duration span)
    card_ts = first_card.locator(".thumb-header span").first.text_content() or ""
    first_card.click()
    
    # Assert modal opens and sets correct active state classes
    modal = page.locator("#ecog-modal")
    expect(modal).to_have_class("modal-overlay is-open")
    expect(page.locator("#modal-timestamp")).to_have_text(card_ts.strip())
    
    # Wait for the Plotly container elements to be attached in the DOM
    plotly_div = page.locator("#modal-plotly-container .plotly")
    plotly_div.wait_for(state="attached", timeout=15000)
    
    # Check bounding box info for debug/logging output
    print("Plotly div bounding box:", plotly_div.bounding_box())
    print("Modal box bounding box:", page.locator(".modal-box").bounding_box())
    
    # Verify channel names are shown on the y-axes of the Plotly layout
    y_axis_titles = page.evaluate("""() => {
        const layout = document.getElementById('modal-plotly-container').layout;
        const titles = [];
        for (const k in layout) {
            // Plotly layout axes are yaxis, yaxis2, yaxis3, etc.
            if (k.startsWith('yaxis') && layout[k].title) {
                titles.push(layout[k].title.text);
            }
        }
        return titles;
    }""")
    assert len(y_axis_titles) > 0
    # Channel titles should match patient's channels (e.g. contains 'hip' or 'MN')
    assert any("hip" in t or "MN" in t for t in y_axis_titles)
    
    # Verify modal zoom dropdown options list
    zoom_select = page.locator("#modal-zoom")
    zoom_options = zoom_select.locator("option")
    expect(zoom_options).to_have_count(4)
    
    options_values = [opt.get_attribute("value") for opt in zoom_options.all()]
    assert options_values == ["", "10", "30", "60"]
    
    # Verify "Open Full Session Page" button has correct href and target="_blank"
    full_page_link = page.locator("#modal-full-page-link")
    expect(full_page_link).to_be_visible()
    expect(full_page_link).to_have_attribute("target", "_blank")
    assert "/patient/7000001/session/0/line-length" in (full_page_link.get_attribute("href") or "")
    
    # Test modal gain selector
    gain_select = page.locator("#modal-gain")
    gain_select.select_option("2")  # Select 2X gain
    page.wait_for_timeout(200)       # Let Plotly update scale
    
    # Test timescale zoom options (10s, 30s, 60s)
    for zoom_val in ["10", "30", "60"]:
        zoom_select.select_option(zoom_val)
        page.wait_for_timeout(500)       # Allow Plotly to relayout
        r = page.evaluate("() => document.getElementById('modal-plotly-container').layout.xaxis.range")
        assert r is not None
        assert len(r) == 2
        # Span should match zoom duration
        span = float(zoom_val)
        assert abs((r[1] - r[0]) - span) < 0.1
        
    # Re-zoom to 10s to test keyboard arrow key navigation
    zoom_select.select_option("10")
    page.wait_for_timeout(500)       # Allow Plotly to relayout
    
    initial_range = page.evaluate("() => document.getElementById('modal-plotly-container').layout.xaxis.range")
    assert initial_range is not None
    assert len(initial_range) == 2
    assert abs((initial_range[1] - initial_range[0]) - 10.0) < 0.1
    
    # Press ArrowRight to navigate/shift view window forward
    page.keyboard.press("ArrowRight")
    page.wait_for_timeout(300)
    
    right_range = page.evaluate("() => document.getElementById('modal-plotly-container').layout.xaxis.range")
    # Verify the view shifted forward in time
    assert right_range[0] > initial_range[0]
    # Span should remain 10 seconds
    assert abs((right_range[1] - right_range[0]) - 10.0) < 0.1
    
    # Press ArrowLeft to navigate/shift view window backward
    page.keyboard.press("ArrowLeft")
    page.wait_for_timeout(300)
    
    left_range = page.evaluate("() => document.getElementById('modal-plotly-container').layout.xaxis.range")
    # Verify the view shifted backward in time
    assert left_range[0] < right_range[0]
    
    # Assert modal pagination navigation states
    modal_prev = page.locator("#modal-prev")
    modal_next = page.locator("#modal-next")
    
    # First card is index 0 -> Previous is disabled, Next is enabled
    expect(modal_prev).to_be_disabled()
    expect(modal_next).to_be_enabled()
    
    # Click Next inside modal to view next session's trace
    modal_next.click()
    
    # Wait for next session's Plotly elements
    plotly_div.wait_for(state="attached")
    
    # Previous button should now be enabled
    expect(modal_prev).to_be_enabled()
    
    # Click Close to exit the modal overlay
    page.locator("#modal-close").click()
    expect(modal).not_to_have_class("is-open")
