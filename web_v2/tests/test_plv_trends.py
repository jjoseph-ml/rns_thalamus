"""Direct checks for chart preparation without a web request or application singleton."""
import json
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

from web_v2 import plv_trends
from rns_net_reorg.connectivity import plv
from rns_net_reorg.io import catalog

# Catalog columns that load_catalog requires; these values keep every row.
_KEEP_COLUMNS = {"ECoG trigger": "Scheduled", **{f"Ch {ch} enabled": "On" for ch in range(1, 5)}}


@pytest.fixture
def artifacts(tmp_path, monkeypatch):
    monkeypatch.setattr(plv, "PATIENTS_DIR", tmp_path)
    monkeypatch.setattr(catalog, "PATIENTS_DIR", tmp_path)
    patient_id = "p1"
    folder = tmp_path / patient_id
    conn = folder / "rns_net_reorg/connectivity"
    conn.mkdir(parents=True)
    (folder / "metadata").mkdir()
    timestamps = ["2020-06-15T13:00:00", "2020-06-17T06:00:00", "2020-06-18T03:00:00"]
    names = ["day.dat", "early_night.dat", "late_night.dat"]
    pd.DataFrame({"Filename": names, "Raw UTC Timestamp": timestamps, **_KEEP_COLUMNS}).to_csv(
        folder / "metadata/catalog.csv", index=False
    )
    labels = np.tile(["A.B", "A.C", "A.D", "B.C", "B.D", "C.D"], (3, 1))
    labels[1, 0] = "W.X"
    path = conn / f"PLV.Pre_Trigger.{patient_id}.npz"
    np.savez(
        path,
        signal=np.broadcast_to(np.array([0.2, 0.6, 0.8])[:, None, None], (3, 25, 6)),
        freqs=np.logspace(np.log10(96), np.log10(3), 25),
        clip_filename=names, clip_timestamp=timestamps,
        channel_label=np.tile(["A", "B", "C", "D"], (3, 1)), pair_label=labels,
    )
    return patient_id, path


def test_series_grid_dates_gaps_pair_labels_and_weekly_bins(artifacts):
    patient_id, _ = artifacts
    series = plv_trends.series_payload(patient_id, metric="pair_1")
    assert series["dates"] == ["2020-06-15", "2020-06-16", "2020-06-17"]
    assert series["values"][0] == pytest.approx(0.2)
    assert series["values"][1] is None
    assert series["values"][2] == pytest.approx(0.7)
    assert series["metric_label"] == "A / C"
    assert series["n_observed_days"] == 2
    grid = plv_trends.grid_payload(patient_id)
    assert grid["dates"] == series["dates"]
    assert grid["values"]["Alpha (8-15Hz)"]["pair_1"] == series["values"]
    assert list(grid["values"]["Alpha (8-15Hz)"]) == [
        "global", "intra", "inter", "pair_0", "pair_1", "pair_2", "pair_3", "pair_4", "pair_5"
    ]
    assert grid["metric_options"][3] == {
        "value": "pair_0", "label": "Pair 1 (montage varies)", "montage_varies": True
    }
    assert "positional" in grid["montage_note"]
    weekly = plv_trends.series_payload(patient_id, bin_value="week")
    assert weekly["dates"] == ["2020-06-15"]
    assert weekly["values"] == pytest.approx([1.6 / 3])
    assert weekly["n_calendar_days"] == 0
    assert weekly["n_observed_bins"] == 1
    assert plv_trends.grid_payload(patient_id, bin_value="week")["dates"] == weekly["dates"]
    json.dumps(grid, allow_nan=False)


def test_day_night_uses_previous_analysis_day_and_dst(artifacts):
    patient_id, _ = artifacts
    payload = plv_trends.series_payload(patient_id, split="day_night")
    assert payload["dates"] == ["2020-06-15", "2020-06-16", "2020-06-17"]
    assert payload["values"] == pytest.approx([0.2, 0.6, 0.8])
    assert payload["series"][0] == {"id": "day", "label": "Day", "values": [pytest.approx(0.2), None, None]}
    assert payload["series"][1] == {"id": "night", "label": "Night", "values": [None, pytest.approx(0.6), pytest.approx(0.8)]}


def test_missing_variant_catalog_and_malformed_file(artifacts):
    patient_id, path = artifacts
    for payload in (plv_trends.series_payload(patient_id, despiked=True), plv_trends.grid_payload(patient_id, despiked=True)):
        assert payload["plv_present"] is True
        assert payload["plv_despiked_present"] is False
        assert payload["dates"] == []
        assert "despiked" in payload["message"]
    path.parents[2].joinpath("metadata/catalog.csv").unlink()
    assert "Catalog not found" in plv_trends.series_payload(patient_id)["message"]
    pd.DataFrame({"Filename": ["day.dat"], **_KEEP_COLUMNS}).to_csv(path.parents[2] / "metadata/catalog.csv", index=False)
    path.write_bytes(b"not an npz")
    for operation in (plv_trends.series_payload, plv_trends.grid_payload):
        with pytest.raises(plv_trends.PLVTrendError, match="Failed to build PLV trend series"):
            operation(patient_id)


@pytest.mark.parametrize("options,detail", [
    ({"metric": "bad", "bin_value": "bad", "epoch": "bad"}, "metric must"),
    ({"bin_value": "bad", "split": "bad", "epoch": "bad"}, "bin must"),
    ({"split": "bad", "epoch": "bad"}, "split must"),
    ({"epoch": "bad"}, "epoch must"),
    ({"band": "bad"}, "band must"),
])
def test_validation_order(artifacts, options, detail):
    with pytest.raises(plv_trends.PLVTrendError, match=detail):
        plv_trends.series_payload(artifacts[0], **options)


def test_processing_imports_do_not_load_web_application():
    result = subprocess.run([
        sys.executable, "-c",
        "import sys; from web_v2 import iea_analysis, plv_trends; "
        "assert not any(name in sys.modules for name in "
        "('fastapi', 'web_v2.main', 'web_v2.dependencies', 'web_v2.routers.api', 'web_v2.routers.net_reorg'))",
    ], capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stderr
