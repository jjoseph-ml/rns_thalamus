from support_reference import point_reference_at
import os
import tempfile
import numpy as np
import pandas as pd
import pytest
from datetime import timezone
from pathlib import Path

from rns_net_reorg.io.catalog import (
    normalize_catalog_columns,
    read_dat,
    build_data_dict,
    load_catalog,
    load_catalog_unfiltered,
    parse_utc_timestamp,
    format_timestamp_central,
)
from rns_net_reorg.io.npref import (
    load_outcome_labels,
    is_thalamic_patient,
    get_patient_implant_date,
)
from rns_net_reorg.io.histograms import load_hourly_counts

def test_normalize_catalog_columns():
    df = pd.DataFrame(columns=[
        "ecog trigger", "Sampling Rate", "ch 1 enabled", "FILENAME"
    ])
    df_norm = normalize_catalog_columns(df)
    assert "ECoG trigger" in df_norm.columns
    assert "Sampling rate" in df_norm.columns
    assert "Ch 1 enabled" in df_norm.columns
    assert "Filename" in df_norm.columns


def test_load_catalog_unfiltered_keeps_detection_triggers(monkeypatch, tmp_path):
    patient_id = "111"
    meta = tmp_path / patient_id / "metadata"
    meta.mkdir(parents=True)
    pd.DataFrame(
        {
            "Filename": ["a.dat", "b.dat", "c.dat", "d.dat"],
            "ECoG trigger": ["Scheduled", "Long_Episode", "Real_Time", "Scheduled"],
            "Ch 1 enabled": ["On", "On", "Off", "On"],
            "Ch 2 enabled": ["On", "On", "On", "On"],
            "Ch 3 enabled": ["On", "On", "On", "Off"],
            "Ch 4 enabled": ["On", "On", "On", "On"],
        }
    ).to_csv(meta / "catalog.csv", index=False)
    monkeypatch.setattr("rns_net_reorg.io.catalog.PATIENTS_DIR", tmp_path)

    unfiltered = load_catalog_unfiltered(patient_id)
    assert list(unfiltered["Filename"]) == ["a.dat", "b.dat", "c.dat", "d.dat"]
    assert list(unfiltered["ECoG trigger"]) == ["Scheduled", "Long_Episode", "Real_Time", "Scheduled"]
    assert list(unfiltered["original_index"]) == [0, 1, 2, 3]

    scheduled = load_catalog(patient_id)
    assert list(scheduled["Filename"]) == ["a.dat"]
    assert list(scheduled["ECoG trigger"]) == ["Scheduled"]
    assert len(scheduled) == 1


def test_read_dat():
    # Setup temporary directory and mock data
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_dat = Path(tmpdir) / "test_raw.dat"
        
        # Write dummy interleaved samples: 100 samples, 4 channels
        n_sample = 100
        n_chan = 4
        # Value = sample_idx * 10 + channel_idx
        mock_data = np.zeros((n_sample, n_chan), dtype=np.int16)
        for s in range(n_sample):
            for c in range(n_chan):
                mock_data[s, c] = s * 10 + c + 512 # Include device offset
                
        # Interleave (s1_c1, s1_c2, s1_c3, s1_c4, s2_c1, ...)
        interleaved = mock_data.flatten()
        interleaved.tofile(tmp_dat)
        
        # Read the dat file
        loaded = read_dat(str(tmp_dat), n_chan=n_chan, n_sample=n_sample)
        
        assert loaded.shape == (n_sample, n_chan)
        # Verify offset correction (value - 512)
        assert loaded[0, 0] == 0.0
        assert loaded[0, 1] == 1.0
        assert loaded[1, 0] == 10.0
        assert loaded[99, 3] == 993.0


@pytest.mark.parametrize("n_values, n_chan, n_sample", [
    pytest.param(0, 4, 0, id="empty_file"),
    pytest.param(4 * 98, 4, 100, id="two_samples_short"),
    pytest.param(4 * 102, 4, 100, id="two_samples_long"),
    pytest.param(100, 0, 100, id="zero_channels"),
    pytest.param(5 * 100, 5, 100, id="five_channels"),
])
def test_read_dat_rejects_bad_files(tmp_path, n_values, n_chan, n_sample):
    path = tmp_path / "bad.dat"
    np.full(n_values, 512, dtype=np.int16).tofile(path)
    with pytest.raises(ValueError):
        read_dat(str(path), n_chan=n_chan, n_sample=n_sample)


@pytest.mark.parametrize("n_sample", [99, 101])
def test_read_dat_allows_one_sample_difference(tmp_path, n_sample):
    path = tmp_path / "ok.dat"
    np.full(4 * 100, 512, dtype=np.int16).tofile(path)
    assert read_dat(str(path), n_chan=4, n_sample=n_sample).shape == (100, 4)


def _one_channel_clip(monkeypatch, tmp_path, **overrides):
    """Write a 1 s, 1-channel clip and return (patient_id, catalog row)."""
    patient_id = "123"
    raw_dir = tmp_path / patient_id / "raw"
    raw_dir.mkdir(parents=True)
    np.full(250, 512, dtype=np.int16).tofile(raw_dir / "clip.dat")
    monkeypatch.setattr("rns_net_reorg.io.catalog.PATIENTS_DIR", tmp_path)
    fields = {
        "Filename": "clip.dat",
        "Sampling rate": 250.0,
        "ECoG length": 1.0,
        "Waveform count": 1,
        "Ch 1 enabled": "On",
        "Ch 1 name": "LCMN1",
        "Raw UTC Timestamp": "2001-03-15 12:34:56.789",
    }
    fields.update(overrides)
    return patient_id, pd.Series(fields)


def test_build_data_dict_accepts_valid_clip(monkeypatch, tmp_path):
    patient_id, row = _one_channel_clip(monkeypatch, tmp_path)
    data_dict = build_data_dict(patient_id, row)
    assert data_dict["signal"].shape == (250, 1)
    assert list(data_dict["channel"]["label"]) == ["LCMN1"]
    assert len(data_dict["sample"]["timestamp"]) == 250
    assert len(data_dict["sample"]["filename"]) == 250
    assert np.all(data_dict["sample"]["filename"] == "clip.dat")
    expected_t0 = pd.Timestamp("2001-03-15 12:34:56.789", tz="UTC").value * 1e-9
    np.testing.assert_allclose(
        data_dict["sample"]["timestamp"],
        expected_t0 + np.arange(250) / 250.0,
        rtol=1e-12,
        atol=1e-12,
    )
    np.testing.assert_array_equal(data_dict["signal"], np.zeros((250, 1)))


@pytest.mark.parametrize("overrides", [
    pytest.param({"Sampling rate": np.nan}, id="nan_rate"),
    pytest.param({"Sampling rate": 0.0}, id="zero_rate"),
    pytest.param({"ECoG length": np.nan}, id="nan_length"),
    pytest.param({"ECoG length": np.inf}, id="inf_length"),
    pytest.param({"Waveform count": np.nan}, id="nan_channel_count"),
    pytest.param({"Ch 2 enabled": "On", "Ch 2 name": "LCMN2"}, id="more_enabled_than_count"),
    pytest.param({"Ch 1 enabled": "Off"}, id="fewer_enabled_than_count"),
])
def test_build_data_dict_rejects_bad_catalog_row(monkeypatch, tmp_path, overrides):
    patient_id, row = _one_channel_clip(monkeypatch, tmp_path, **overrides)
    with pytest.raises(ValueError):
        build_data_dict(patient_id, row)


@pytest.mark.parametrize("missing", ["ECoG trigger", "Ch 1 enabled", "Ch 4 enabled"])
def test_load_catalog_rejects_missing_filter_column(monkeypatch, tmp_path, missing):
    patient_id = "111"
    meta = tmp_path / patient_id / "metadata"
    meta.mkdir(parents=True)
    columns = {"Filename": ["a.dat"], "ECoG trigger": ["Scheduled"]}
    columns.update({f"Ch {ch} enabled": ["On"] for ch in range(1, 5)})
    del columns[missing]
    pd.DataFrame(columns).to_csv(meta / "catalog.csv", index=False)
    monkeypatch.setattr("rns_net_reorg.io.catalog.PATIENTS_DIR", tmp_path)

    with pytest.raises(ValueError, match=missing):
        load_catalog(patient_id)

def test_is_thalamic_patient(monkeypatch):
    # Setup temporary reference CSV
    with tempfile.TemporaryDirectory() as tmpdir:
        ref_csv = Path(tmpdir) / "NP_Reference.csv"
        
        df_ref = pd.DataFrame({
            "Patient ID": ["111", "222", "333"],
            "Localization": ["Thalamic", "Hippocampal", "Cortico Thalamic"]
        })
        df_ref.to_csv(ref_csv, index=False)
        
        # Point the reference store at a database built from this table
        point_reference_at(monkeypatch, ref_csv)
        
        assert is_thalamic_patient("111") is True
        assert is_thalamic_patient("222") is False
        assert is_thalamic_patient("333") is True
        assert is_thalamic_patient("444") is False # Not in table


def test_get_patient_implant_date(monkeypatch, tmp_path):
    ref_csv = tmp_path / "NP_Reference.csv"
    pd.DataFrame(
        {
            "Patient ID": ["111", "222", "333"],
            "Date_First_Implant": ["03/15/2001", "not-a-date", ""],
        }
    ).to_csv(ref_csv, index=False)
    point_reference_at(monkeypatch, ref_csv)
    assert get_patient_implant_date("111").isoformat() == "2001-03-15"
    assert get_patient_implant_date("222") is None
    assert get_patient_implant_date("333") is None
    assert get_patient_implant_date("444") is None


def test_load_outcome_labels_tolerates_missing_sql_keys(monkeypatch):
    monkeypatch.setattr(
        "rns_net_reorg.io.npref.read_snapshot",
        lambda db_path=None: ([{"patient_id": "1", "localization": "Thalamic"}], []),
    )
    frame = load_outcome_labels()
    assert frame.iloc[0]["Patient ID"] == "1"
    assert pd.isna(frame.iloc[0]["Baseline"])
    assert pd.isna(frame.iloc[0]["Note_Pat_id"])


def test_hourly_count_column_adapter(monkeypatch, tmp_path):
    patient_id = "111"
    derived = tmp_path / patient_id / "derived"
    derived.mkdir(parents=True)
    pd.DataFrame(
        {
            "Patient ID": ["111", "111"],
            "UTC start time": ["2020-01-01 00:00:00", "2020-01-01 01:00:00"],
            "Episode starts with RX": [2, ""],
            "Long episodes": [1, 0],
        }
    ).to_csv(derived / "histograms_hourly.csv", index=False)
    monkeypatch.setattr("rns_net_reorg.io.histograms.PATIENTS_DIR", tmp_path)
    frame = load_hourly_counts(patient_id)
    assert list(frame.columns) == ["episode_starts_with_rx", "long_episodes"]
    assert frame.index.name == "Timestamp"
    assert frame.iloc[0]["episode_starts_with_rx"] == 2
    assert pd.isna(frame.iloc[1]["episode_starts_with_rx"])
    assert frame.iloc[1]["long_episodes"] == 0


def _write_hourly_csv(tmp_path, monkeypatch, text, patient_id="111"):
    derived = tmp_path / patient_id / "derived"
    derived.mkdir(parents=True, exist_ok=True)
    (derived / "histograms_hourly.csv").write_text(text, encoding="utf-8")
    monkeypatch.setattr("rns_net_reorg.io.histograms.PATIENTS_DIR", tmp_path)
    return patient_id


@pytest.mark.parametrize(
    "csv_text",
    [
        pytest.param("utc_start_time,episode_starts_with_rx,long_episodes\n", id="header_only"),
        pytest.param("utc_start_time,episode_starts_with_rx\n2020-01-01 00:00:00,1\n", id="missing_column"),
        pytest.param("utc_start_time,episode_starts_with_rx,long_episodes\nnot-a-time,1,2\nalso-bad,3,4\n", id="all_bad_timestamps"),
    ],
)
def test_load_hourly_counts_rejects_bad_csv(monkeypatch, tmp_path, csv_text):
    patient_id = _write_hourly_csv(tmp_path, monkeypatch, csv_text)
    with pytest.raises(ValueError):
        load_hourly_counts(patient_id)


def test_load_hourly_counts_missing_file_raises(monkeypatch, tmp_path):
    monkeypatch.setattr("rns_net_reorg.io.histograms.PATIENTS_DIR", tmp_path)
    with pytest.raises(FileNotFoundError):
        load_hourly_counts("111")


def test_load_hourly_counts_drops_bad_rows_and_sorts(monkeypatch, tmp_path):
    csv_text = (
        "utc_start_time,episode_starts_with_rx,long_episodes\n"
        "2020-01-01 02:00:00,5,6\n"
        "not-a-timestamp,9,9\n"
        "2020-01-01 00:00:00,1,2\n"
        "2020-01-01 01:00:00,3,4\n"
    )
    patient_id = _write_hourly_csv(tmp_path, monkeypatch, csv_text)
    frame = load_hourly_counts(patient_id)
    assert list(frame.index) == [
        pd.Timestamp("2020-01-01 00:00:00"),
        pd.Timestamp("2020-01-01 01:00:00"),
        pd.Timestamp("2020-01-01 02:00:00"),
    ]
    assert list(frame["episode_starts_with_rx"]) == [1, 3, 5]
    assert list(frame["long_episodes"]) == [2, 4, 6]


def test_load_hourly_counts_utc_z_timestamps(monkeypatch, tmp_path):
    # Pins current behavior for UTC 'Z' timestamps: returns a tz-aware UTC DatetimeIndex
    # (see ST7-04: real hourly files omit 'Z', so this mismatch is not hit in production).
    csv_text = (
        "utc_start_time,episode_starts_with_rx,long_episodes\n"
        "2020-01-01T00:00:00Z,2,1\n"
        "2020-01-01T01:00:00Z,4,0\n"
    )
    patient_id = _write_hourly_csv(tmp_path, monkeypatch, csv_text)
    frame = load_hourly_counts(patient_id)
    assert list(frame.index) == [
        pd.Timestamp("2020-01-01 00:00:00", tz="UTC"),
        pd.Timestamp("2020-01-01 01:00:00", tz="UTC"),
    ]
    assert frame.index.tz == timezone.utc


_MISSING_TIMESTAMP = object()


@pytest.mark.parametrize(
    "raw_timestamp",
    [
        pytest.param(np.nan, id="nan"),
        pytest.param(pd.NaT, id="nat"),
        pytest.param(_MISSING_TIMESTAMP, id="missing"),
    ],
)
def test_build_data_dict_rejects_unparseable_timestamp(monkeypatch, tmp_path, raw_timestamp):
    patient_id = "123"
    filename = "bad_ts.dat"
    raw_dir = tmp_path / patient_id / "raw"
    raw_dir.mkdir(parents=True)
    np.zeros(250, dtype=np.int16).tofile(raw_dir / filename)
    monkeypatch.setattr("rns_net_reorg.io.catalog.PATIENTS_DIR", tmp_path)

    fields = {
        "Filename": filename,
        "Sampling rate": 250.0,
        "ECoG length": 1.0,
        "Waveform count": 1,
        "Ch 1 enabled": "On",
        "Ch 1 name": "LCMN1",
    }
    if raw_timestamp is not _MISSING_TIMESTAMP:
        fields["Raw UTC Timestamp"] = raw_timestamp
    with pytest.raises(ValueError):
        build_data_dict(patient_id, pd.Series(fields))


def test_channel_alphabetical_sorting(monkeypatch, tmp_path):
    # Test that channels are sorted alphabetically and columns are reordered accordingly
    row = pd.Series({
        "Filename": "test_sort.dat",
        "Sampling rate": 250.0,
        "ECoG length": 1.0,
        "Waveform count": 4,
        "Ch 1 enabled": "On",
        "Ch 1 name": "LCMN3",
        "Ch 2 enabled": "On",
        "Ch 2 name": "LCMN1",
        "Ch 3 enabled": "On",
        "Ch 3 name": "LCMN4",
        "Ch 4 enabled": "On",
        "Ch 4 name": "LCMN2",
        "Raw UTC Timestamp": "2001-03-15 12:34:56.789"
    })

    raw_dir = tmp_path / "123" / "raw"
    raw_dir.mkdir(parents=True)
    mock_dat = raw_dir / "test_sort.dat"

    # Create a mock 4-channel signal: col 0 has values 3, col 1 has 1, col 2 has 4, col 3 has 2
    # (plus 512 device offset)
    n_samples = 250
    signal_data = np.zeros((n_samples, 4), dtype=np.int16)
    signal_data[:, 0] = 3 + 512
    signal_data[:, 1] = 1 + 512
    signal_data[:, 2] = 4 + 512
    signal_data[:, 3] = 2 + 512

    # Save interleaved
    signal_data.flatten().tofile(mock_dat)
    monkeypatch.setattr("rns_net_reorg.io.catalog.PATIENTS_DIR", tmp_path)

    data_dict = build_data_dict("123", row)

    # Expected sorted alphabetical order: LCMN1, LCMN2, LCMN3, LCMN4
    # LCMN1 was Ch 2 (col index 1, value 1)
    # LCMN2 was Ch 4 (col index 3, value 2)
    # LCMN3 was Ch 1 (col index 0, value 3)
    # LCMN4 was Ch 3 (col index 2, value 4)
    expected_labels = ["LCMN1", "LCMN2", "LCMN3", "LCMN4"]
    assert list(data_dict["channel"]["label"]) == expected_labels

    # Verify the signal columns were reordered to match the alphabetical order
    assert np.all(data_dict["signal"][:, 0] == 1.0)
    assert np.all(data_dict["signal"][:, 1] == 2.0)
    assert np.all(data_dict["signal"][:, 2] == 3.0)
    assert np.all(data_dict["signal"][:, 3] == 4.0)


def test_parse_utc_timestamp_accepts_z_offset_and_naive_as_utc():
    # bug: offset-bearing catalog times are not normalized to UTC, shifting every clip's Central time
    expected = pd.Timestamp("2024-03-10T07:59:59Z").to_pydatetime()
    assert parse_utc_timestamp("2024-03-10T07:59:59Z") == expected
    assert parse_utc_timestamp("2024-03-10T02:59:59-05:00") == expected
    assert parse_utc_timestamp("2024-03-10 07:59:59") == expected  # assumption: naive catalog times are UTC
    assert parse_utc_timestamp("2024-03-10T07:59:59Z").tzinfo == timezone.utc
    # bug: placeholder strings are parsed into a real date instead of being treated as missing
    for missing in (None, "", "   ", "nan", "NaN", "None", "not a date"):
        assert parse_utc_timestamp(missing) is None


def test_format_timestamp_central_follows_dst_transitions():
    # bug: Central display uses a fixed UTC-6 offset, so summer and the DST switch hours render wrong
    assert format_timestamp_central("2024-03-10T07:59:59Z") == "Mar 10, 2024 01:59:59"  # CST, before spring-forward
    assert format_timestamp_central("2024-03-10T08:00:00Z") == "Mar 10, 2024 03:00:00"  # CDT, 02:xx skipped
    assert format_timestamp_central("2024-11-03T06:59:59Z") == "Nov 03, 2024 01:59:59"  # first 01:xx, still CDT
    assert format_timestamp_central("2024-11-03T07:00:00Z") == "Nov 03, 2024 01:00:00"  # second 01:xx, now CST
    assert format_timestamp_central("2024-07-04T18:00:00Z") == "Jul 04, 2024 13:00:00"
    assert format_timestamp_central("nan") == "—"
