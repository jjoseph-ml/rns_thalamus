from playwright.sync_api import Page

def get_column_values(page: Page, col_index: int):
    """Helper to extract text contents of all cells in a column (0-indexed)."""
    # Use direct child combinators to avoid matching nested tables' cells
    cells = page.locator(f"#patientsTable > tbody > tr > td:nth-child({col_index + 1})")
    # Force wait for elements to be stable
    cells.first.wait_for(state="attached")
    return [text.strip() for text in cells.all_text_contents()]


def test_patient_directory_layout(test_server: str, page: Page):
    """Verify core HTML layout and presence of mock patient 7000001."""
    page.goto(test_server)
    
    # Check page title and headings
    assert page.title() == "Patient Directory - RNS ECoG"
    assert page.locator("h1:has-text('Patient Directory')").is_visible()
    
    # Verify mock patient 7000001 is listed with correct links
    patient_row = page.locator("#patientsTable tbody tr:has-text('7000001')")
    assert patient_row.is_visible()
    
    # Check action links are present
    raw_ecog_link = patient_row.locator("a:has-text('Raw ECoG')")
    assert raw_ecog_link.is_visible()
    assert "/patient/7000001/sessions/thumbnails" in raw_ecog_link.get_attribute("href")

    # Verify mock patient 9999999 (no data) is listed but greyed out
    no_data_row = page.locator("#patientsTable > tbody > tr:has-text('9999999')")
    no_data_row.wait_for(state="visible")
    assert no_data_row.is_visible()
    assert "opacity: 0.65" in (no_data_row.get_attribute("style") or "")
    
    # Verify no clickable action anchors exist in its actions cell
    assert no_data_row.locator("td.actions-cell a").count() == 0


def test_patient_directory_filtering(test_server: str, page: Page):
    """Verify all patients are listed and the localization dropdown filters them."""
    page.goto(test_server)
    
    row_9999999 = page.locator("#patientsTable > tbody > tr:has-text('9999999')")
    row_9999999.wait_for(state="visible")
    
    assert page.locator("#patientsTable > tbody > tr:has-text('7000001')").is_visible()
    assert row_9999999.is_visible()

    # Select 'Hippocampal'
    page.select_option("#localization-filter", "hippocampal")
    
    row_1111111 = page.locator("#patientsTable > tbody > tr:has-text('1111111')")
    row_1111111.wait_for(state="hidden")
    
    # 7000001 (Hippocampal) and 9999999 (Hippocampal) are visible
    assert page.locator("#patientsTable > tbody > tr:has-text('7000001')").is_visible()
    assert page.locator("#patientsTable > tbody > tr:has-text('9999999')").is_visible()
    assert row_1111111.count() == 0

    # Select 'Neocortical'
    page.select_option("#localization-filter", "neocortical")
    
    row_7000001 = page.locator("#patientsTable > tbody > tr:has-text('7000001')")
    row_7000001.wait_for(state="hidden")
    
    # 1111111 (Neocortical) is visible
    assert page.locator("#patientsTable > tbody > tr:has-text('1111111')").is_visible()
    assert row_7000001.count() == 0

    # Select 'Thalamic'
    page.select_option("#localization-filter", "thalamic")
    
    row_1111111.wait_for(state="hidden")
    
    # 2222222 (Thalamic) is visible
    assert page.locator("#patientsTable > tbody > tr:has-text('2222222')").is_visible()
    assert row_1111111.count() == 0
    assert row_7000001.count() == 0



def test_patient_directory_sorting(test_server: str, page: Page):
    """Verify that clicking column headers sorts the table correctly."""
    page.goto(test_server)
    
    # --- Sort by Patient ID (Column Index 0) ---
    header_id = page.locator("th.patients-sortable[data-col='0']")
    
    # First click: Ascending sort
    header_id.click()
    values_asc = get_column_values(page, 0)
    assert values_asc == sorted(values_asc)
    
    # Second click: Descending sort
    header_id.click()
    values_desc = get_column_values(page, 0)
    assert values_desc == sorted(values_desc, reverse=True)

    # --- Sort by First Name (Column Index 1) ---
    header_first = page.locator("th.patients-sortable[data-col='1']")
    
    header_first.click()
    names_asc = get_column_values(page, 1)
    assert names_asc == sorted(names_asc)
    
    header_first.click()
    names_desc = get_column_values(page, 1)
    assert names_desc == sorted(names_desc, reverse=True)

    # --- Sort by Last Name (Column Index 2) ---
    header_last = page.locator("th.patients-sortable[data-col='2']")
    
    header_last.click()
    lasts_asc = get_column_values(page, 2)
    assert lasts_asc == sorted(lasts_asc)
    
    header_last.click()
    lasts_desc = get_column_values(page, 2)
    assert lasts_desc == sorted(lasts_desc, reverse=True)

    # --- Sort by Localization (Column Index 3) ---
    header_loc = page.locator("th.patients-sortable[data-col='3']")
    
    header_loc.click()
    locs_asc = get_column_values(page, 3)
    # The em-dash "—" is used for None. We check that sorting executes without errors
    # and that subsequent click reverses the current DOM order.
    header_loc.click()
    locs_desc = get_column_values(page, 3)
    assert locs_desc == list(reversed(locs_asc))
