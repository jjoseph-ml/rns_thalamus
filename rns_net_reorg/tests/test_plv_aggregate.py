import numpy as np
import pandas as pd
import pytest

from rns_net_reorg.connectivity import aggregate
from rns_net_reorg.connectivity import plv


CHANNELS = np.array(["A", "B", "C", "D"])
FREQS = np.logspace(np.log10(96), np.log10(3), 25)
PAIRS = np.array(["A.B", "A.C", "A.D", "B.C", "B.D", "C.D"])


def _clip_plv_payload(
    filename,
    timestamp,
    value=0.5,
    channels=None,
    pairs=None,
    n_samples=1875,
):
    channels = CHANNELS if channels is None else np.asarray(channels)
    if pairs is None:
        pairs = plv.pair_labels(channels)
    else:
        pairs = np.asarray(pairs)
    signal = np.full((25, 6), value, dtype=float)
    return {
        "signal": signal,
        "freqs": FREQS.copy(),
        "pair_label": pairs.astype(str),
        "channel_label": channels.astype(str),
        "epoch": np.array("Pre_Trigger"),
        "epoch_sec": np.array(30.0),
        "fs_output": np.array(62.5),
        "filename": np.array(filename),
        "timestamp": np.array(timestamp),
        "patient_id": np.array("123"),
        "despiked": np.array(False),
        "n_samples": np.array(n_samples, dtype=int),
        "masked_fraction_channel": np.zeros(4, dtype=float),
        "masked_fraction_pair": np.zeros(6, dtype=float),
        "axis_ord": np.array(["wavelet", "pair"]),
    }


def _save_clip_plv(
    root,
    patient_id,
    filename,
    timestamp,
    value=0.5,
    channels=None,
    epochs=("Pre_Trigger", "Full"),
    despiked_values=(False, True),
):
    conn = root / patient_id / "rns_net_reorg" / "connectivity"
    conn.mkdir(parents=True, exist_ok=True)
    for epoch in epochs:
        for despiked in despiked_values:
            payload = _clip_plv_payload(
                filename,
                timestamp,
                value=value + (0.1 if despiked else 0.0),
                channels=channels,
            )
            payload["epoch"] = np.array(epoch)
            payload["despiked"] = np.array(despiked)
            prefix = "PLVDespiked" if despiked else "PLV"
            np.savez(
                conn / f"{prefix}.{epoch}.{patient_id}.{filename}.npz",
                **payload,
            )


def _rewrite_clip_npz(path, drop=(), replace=None):
    with np.load(path) as z:
        data = dict(z)
    for key in drop:
        del data[key]
    if replace:
        data.update(replace)
    np.savez(path, **data)


def _save_ll_feat(root, patient_id, filenames, timestamps, means, variances):
    ll_dir = root / patient_id / "rns_net_reorg" / "linelength"
    ll_dir.mkdir(parents=True, exist_ok=True)
    n = len(filenames)
    signal = np.zeros((n, 22, 4), dtype=float)
    for index, (mean, var) in enumerate(zip(means, variances)):
        signal[index, 0, :] = mean
        signal[index, 1, :] = var
    payload = {
        "signal": signal,
        "feature_name": np.array(
            ["ll_mean", "ll_variance"] + [f"spike_rate_z{i}" for i in range(1, 21)]
        ),
        "clip_filename": np.asarray(filenames),
        "clip_timestamp": np.asarray(timestamps),
        "channel_label": np.tile(CHANNELS, (n, 1)),
        "epoch_sec": np.array(30.0),
        "axis_ord": np.array(["clip", "feature", "channel"]),
    }
    np.savez(ll_dir / f"LL_FEAT.Pre_Trigger.{patient_id}.npz", **payload)


def test_run_aggregate_plv_patient_stacks_clip_specific_labels(
    tmp_path, monkeypatch
):
    patient_id = "123"
    _save_clip_plv(
        tmp_path,
        patient_id,
        "a.dat",
        "2020-01-01 00:00:00",
        value=0.2,
        channels=np.array(["A", "B", "C", "D"]),
    )
    _save_clip_plv(
        tmp_path,
        patient_id,
        "b.dat",
        "2020-01-02 00:00:00",
        value=0.8,
        channels=np.array(["W", "X", "Y", "Z"]),
    )
    catalog = pd.DataFrame(
        {
            "Filename": ["a.dat", "b.dat", "missing.dat"],
            "ECoG pre-trigger length": [30.0, 45.0, 30.0],
            "Raw UTC Timestamp": [
                "2020-01-01 00:00:00",
                "2020-01-02 00:00:00",
                "2020-01-03 00:00:00",
            ],
            "original_index": [1, 2, 3],
        }
    )
    monkeypatch.setattr(aggregate, "PATIENTS_DIR", tmp_path)
    monkeypatch.setattr(plv, "PATIENTS_DIR", tmp_path)
    monkeypatch.setattr(aggregate, "load_catalog", lambda _pid: catalog)

    result = aggregate.run_aggregate_plv_patient(patient_id)
    assert result.written is True
    assert result.included_clips["PLV.Pre_Trigger"] == 2

    path = result.outputs["PLV.Pre_Trigger"]
    with np.load(path, allow_pickle=False) as npz:
        assert npz["signal"].shape == (2, 25, 6)
        assert npz["channel_label"].shape == (2, 4)
        assert npz["pair_label"].shape == (2, 6)
        assert npz["channel_label"][0].tolist() == ["A", "B", "C", "D"]
        assert npz["channel_label"][1].tolist() == ["W", "X", "Y", "Z"]
        assert npz["pair_label"][1].tolist()[0] == "W.X"
        assert npz["n_samples"].shape == (2,)
        assert npz["masked_fraction_channel"].shape == (2, 4)
        assert npz["masked_fraction_pair"].shape == (2, 6)
        assert npz["clip_filename"].tolist() == ["a.dat", "b.dat"]
        assert np.allclose(npz["signal"][0], 0.2)
        assert np.allclose(npz["signal"][1], 0.8)

    # Resume skip
    again = aggregate.run_aggregate_plv_patient(patient_id)
    assert again.written is False


_STACK_KEYS = (
    "PLV.Pre_Trigger",
    "PLV.Full",
    "PLVDespiked.Pre_Trigger",
    "PLVDespiked.Full",
)
_PER_CLIP_FIELDS = (
    "signal",
    "clip_filename",
    "clip_timestamp",
    "clip_catalog_index",
    "clip_pretrigger_sec",
    "channel_label",
    "pair_label",
    "n_samples",
    "masked_fraction_channel",
    "masked_fraction_pair",
)
_B_CHANNELS = np.array(["W", "X", "Y", "Z"])
_B_PAIRS = np.array(["W.X", "W.Y", "W.Z", "X.Y", "X.Z", "Y.Z"])


def _damage_clip_files(patient_id, filename, drop=(), replace=None):
    for epoch in ("Pre_Trigger", "Full"):
        for despiked in (False, True):
            path = plv.plv_clip_path(
                patient_id, filename, epoch, despiked=despiked
            )
            _rewrite_clip_npz(path, drop=drop, replace=replace)


def _assert_outputs_match_b(result, value=0.8, original_index=20, pretrigger=45.0):
    assert result.included_clips == {key: 1 for key in _STACK_KEYS}
    b_pairs = [str(p) for p in _B_PAIRS]
    for key, path in result.outputs.items():
        expected_value = value + (0.1 if "Despiked" in key else 0.0)
        with np.load(path, allow_pickle=False) as npz:
            for name in _PER_CLIP_FIELDS:
                assert npz[name].shape[0] == 1
            assert np.allclose(npz["signal"][0], expected_value)
            assert npz["clip_filename"].tolist() == ["b.dat"]
            assert npz["clip_timestamp"].tolist() == ["2020-01-02 00:00:00"]
            assert npz["clip_catalog_index"].tolist() == [original_index]
            assert np.allclose(npz["clip_pretrigger_sec"], [pretrigger])
            assert npz["channel_label"][0].tolist() == _B_CHANNELS.tolist()
            assert npz["pair_label"][0].tolist() == b_pairs
            assert npz["n_samples"].tolist() == [1875]
            assert np.allclose(npz["masked_fraction_channel"][0], 0.0)
            assert np.allclose(npz["masked_fraction_pair"][0], 0.0)


@pytest.mark.parametrize(
    "field",
    [
        "channel_label",
        "pair_label",
        "n_samples",
        "masked_fraction_channel",
        "masked_fraction_pair",
    ],
)
def test_missing_later_field(tmp_path, monkeypatch, field):
    patient_id = "123"
    _save_clip_plv(
        tmp_path,
        patient_id,
        "a.dat",
        "2020-01-01 00:00:00",
        value=0.2,
        channels=np.array(["A", "B", "C", "D"]),
    )
    _save_clip_plv(
        tmp_path,
        patient_id,
        "b.dat",
        "2020-01-02 00:00:00",
        value=0.8,
        channels=_B_CHANNELS,
    )
    catalog = pd.DataFrame(
        {
            "Filename": ["a.dat", "b.dat"],
            "ECoG pre-trigger length": [30.0, 45.0],
            "Raw UTC Timestamp": [
                "2020-01-01 00:00:00",
                "2020-01-02 00:00:00",
            ],
            "original_index": [10, 20],
        }
    )
    monkeypatch.setattr(aggregate, "PATIENTS_DIR", tmp_path)
    monkeypatch.setattr(plv, "PATIENTS_DIR", tmp_path)
    monkeypatch.setattr(aggregate, "load_catalog", lambda _pid: catalog)
    _damage_clip_files(patient_id, "a.dat", drop=(field,))

    result = aggregate.run_aggregate_plv_patient(patient_id)
    _assert_outputs_match_b(result)


@pytest.mark.parametrize(
    "field,bad_value",
    [
        pytest.param(
            "channel_label",
            np.array(["A", "B", "C"]),
            id="channel_label",
        ),
        pytest.param("pair_label", np.array(["p"] * 5), id="pair_label"),
        pytest.param(
            "masked_fraction_channel",
            np.zeros(3),
            id="masked_fraction_channel",
        ),
        pytest.param(
            "masked_fraction_pair",
            np.zeros(5),
            id="masked_fraction_pair",
        ),
        pytest.param("n_samples", np.array([1, 2]), id="n_samples"),
    ],
)
def test_wrong_shape(tmp_path, monkeypatch, field, bad_value):
    patient_id = "123"
    _save_clip_plv(
        tmp_path,
        patient_id,
        "a.dat",
        "2020-01-01 00:00:00",
        value=0.2,
        channels=np.array(["A", "B", "C", "D"]),
    )
    _save_clip_plv(
        tmp_path,
        patient_id,
        "b.dat",
        "2020-01-02 00:00:00",
        value=0.8,
        channels=_B_CHANNELS,
    )
    catalog = pd.DataFrame(
        {
            "Filename": ["a.dat", "b.dat"],
            "ECoG pre-trigger length": [30.0, 45.0],
            "Raw UTC Timestamp": [
                "2020-01-01 00:00:00",
                "2020-01-02 00:00:00",
            ],
            "original_index": [10, 20],
        }
    )
    monkeypatch.setattr(aggregate, "PATIENTS_DIR", tmp_path)
    monkeypatch.setattr(plv, "PATIENTS_DIR", tmp_path)
    monkeypatch.setattr(aggregate, "load_catalog", lambda _pid: catalog)
    _damage_clip_files(patient_id, "a.dat", replace={field: bad_value})

    result = aggregate.run_aggregate_plv_patient(patient_id)
    _assert_outputs_match_b(result)


def test_only_clip_fails(tmp_path, monkeypatch):
    patient_id = "123"
    _save_clip_plv(
        tmp_path,
        patient_id,
        "a.dat",
        "2020-01-01 00:00:00",
        value=0.2,
        channels=np.array(["A", "B", "C", "D"]),
    )
    catalog = pd.DataFrame(
        {
            "Filename": ["a.dat"],
            "ECoG pre-trigger length": [30.0],
            "Raw UTC Timestamp": ["2020-01-01 00:00:00"],
            "original_index": [0],
        }
    )
    monkeypatch.setattr(aggregate, "PATIENTS_DIR", tmp_path)
    monkeypatch.setattr(plv, "PATIENTS_DIR", tmp_path)
    monkeypatch.setattr(aggregate, "load_catalog", lambda _pid: catalog)
    path = plv.plv_clip_path(
        patient_id, "a.dat", "Pre_Trigger", despiked=False
    )
    _rewrite_clip_npz(path, drop=("channel_label",))

    result = aggregate.run_aggregate_plv_patient(patient_id)
    assert result.included_clips["PLV.Pre_Trigger"] == 0
    assert not result.outputs["PLV.Pre_Trigger"].is_file()
    for key in ("PLV.Full", "PLVDespiked.Pre_Trigger", "PLVDespiked.Full"):
        assert result.included_clips[key] == 1
        assert result.outputs[key].is_file()


def test_catalog_index_fallback(tmp_path, monkeypatch):
    patient_id = "123"
    _save_clip_plv(
        tmp_path,
        patient_id,
        "a.dat",
        "2020-01-01 00:00:00",
        value=0.2,
        channels=np.array(["A", "B", "C", "D"]),
    )
    _save_clip_plv(
        tmp_path,
        patient_id,
        "b.dat",
        "2020-01-02 00:00:00",
        value=0.5,
        channels=np.array(["W", "X", "Y", "Z"]),
    )
    _save_clip_plv(
        tmp_path,
        patient_id,
        "c.dat",
        "2020-01-03 00:00:00",
        value=0.8,
        channels=np.array(["E", "F", "G", "H"]),
    )
    catalog = pd.DataFrame(
        {
            "Filename": ["a.dat", "b.dat", "c.dat"],
            "ECoG pre-trigger length": [30.0, 40.0, 50.0],
            "Raw UTC Timestamp": [
                "2020-01-01 00:00:00",
                "2020-01-02 00:00:00",
                "2020-01-03 00:00:00",
            ],
        }
    )
    monkeypatch.setattr(aggregate, "PATIENTS_DIR", tmp_path)
    monkeypatch.setattr(plv, "PATIENTS_DIR", tmp_path)
    monkeypatch.setattr(aggregate, "load_catalog", lambda _pid: catalog)
    _damage_clip_files(patient_id, "a.dat", drop=("channel_label",))

    result = aggregate.run_aggregate_plv_patient(patient_id)
    for key in _STACK_KEYS:
        with np.load(result.outputs[key], allow_pickle=False) as npz:
            assert npz["clip_catalog_index"].tolist() == [0, 1]
        assert result.included_clips[key] == 2


@pytest.mark.parametrize(
    "replace,drop",
    [
        pytest.param({"freqs": FREQS[:24]}, (), id="len24"),
        pytest.param(
            {"freqs": np.concatenate(([np.nan], FREQS[1:]))},
            (),
            id="nan",
        ),
        pytest.param(
            {"freqs": FREQS + 1.0},
            ("channel_label",),
            id="shifted_drop_channel_label",
        ),
        pytest.param(
            {
                "freqs": FREQS + 1.0,
                "masked_fraction_pair": np.zeros(5),
            },
            (),
            id="shifted_mask_len5",
        ),
    ],
)
def test_bad_first_axis(tmp_path, monkeypatch, replace, drop):
    patient_id = "123"
    _save_clip_plv(
        tmp_path,
        patient_id,
        "a.dat",
        "2020-01-01 00:00:00",
        value=0.2,
        channels=np.array(["A", "B", "C", "D"]),
    )
    _save_clip_plv(
        tmp_path,
        patient_id,
        "b.dat",
        "2020-01-02 00:00:00",
        value=0.5,
        channels=np.array(["W", "X", "Y", "Z"]),
    )
    _save_clip_plv(
        tmp_path,
        patient_id,
        "c.dat",
        "2020-01-03 00:00:00",
        value=0.8,
        channels=np.array(["E", "F", "G", "H"]),
    )
    catalog = pd.DataFrame(
        {
            "Filename": ["a.dat", "b.dat", "c.dat"],
            "ECoG pre-trigger length": [30.0, 40.0, 50.0],
            "Raw UTC Timestamp": [
                "2020-01-01 00:00:00",
                "2020-01-02 00:00:00",
                "2020-01-03 00:00:00",
            ],
            "original_index": [0, 1, 2],
        }
    )
    monkeypatch.setattr(aggregate, "PATIENTS_DIR", tmp_path)
    monkeypatch.setattr(plv, "PATIENTS_DIR", tmp_path)
    monkeypatch.setattr(aggregate, "load_catalog", lambda _pid: catalog)
    _damage_clip_files(patient_id, "a.dat", drop=drop, replace=replace)

    result = aggregate.run_aggregate_plv_patient(patient_id)
    for key in _STACK_KEYS:
        assert result.included_clips[key] == 2
        with np.load(result.outputs[key], allow_pickle=False) as npz:
            assert npz["clip_filename"].tolist() == ["b.dat", "c.dat"]
            assert np.array_equal(npz["freqs"], FREQS)


def test_later_incompatible_axis(tmp_path, monkeypatch):
    patient_id = "123"
    _save_clip_plv(
        tmp_path,
        patient_id,
        "a.dat",
        "2020-01-01 00:00:00",
        value=0.2,
        channels=np.array(["A", "B", "C", "D"]),
    )
    _save_clip_plv(
        tmp_path,
        patient_id,
        "b.dat",
        "2020-01-02 00:00:00",
        value=0.5,
        channels=np.array(["W", "X", "Y", "Z"]),
    )
    _save_clip_plv(
        tmp_path,
        patient_id,
        "c.dat",
        "2020-01-03 00:00:00",
        value=0.8,
        channels=np.array(["E", "F", "G", "H"]),
    )
    catalog = pd.DataFrame(
        {
            "Filename": ["a.dat", "b.dat", "c.dat"],
            "ECoG pre-trigger length": [30.0, 40.0, 50.0],
            "Raw UTC Timestamp": [
                "2020-01-01 00:00:00",
                "2020-01-02 00:00:00",
                "2020-01-03 00:00:00",
            ],
            "original_index": [0, 1, 2],
        }
    )
    monkeypatch.setattr(aggregate, "PATIENTS_DIR", tmp_path)
    monkeypatch.setattr(plv, "PATIENTS_DIR", tmp_path)
    monkeypatch.setattr(aggregate, "load_catalog", lambda _pid: catalog)
    _damage_clip_files(patient_id, "b.dat", replace={"freqs": FREQS + 1.0})

    result = aggregate.run_aggregate_plv_patient(patient_id)
    for key in _STACK_KEYS:
        assert result.included_clips[key] == 2
        with np.load(result.outputs[key], allow_pickle=False) as npz:
            assert npz["clip_filename"].tolist() == ["a.dat", "c.dat"]
            assert np.array_equal(npz["freqs"], FREQS)


def test_build_daily_ll_features_computes_fano_covr_and_daily_mean(tmp_path):
    patient_id = "123"
    _save_ll_feat(
        tmp_path,
        patient_id,
        filenames=["a.dat", "b.dat", "c.dat"],
        timestamps=[
            "2020-01-01 01:00:00",
            "2020-01-01 13:00:00",
            "2020-01-02 08:00:00",
        ],
        means=[2.0, 4.0, 3.0],
        variances=[8.0, 4.0, 12.0],
    )
    path = (
        tmp_path
        / patient_id
        / "rns_net_reorg"
        / "linelength"
        / f"LL_FEAT.Pre_Trigger.{patient_id}.npz"
    )
    daily = aggregate.build_daily_ll_features(path)
    assert list(daily.columns) == ["ll_mean", "ll_variance", "Fano", "CoVR"]
    # Day 1 averages clip values: means (2,4)->3; vars (8,4)->6;
    # Fano (4,1)->2.5; CoVR (sqrt8/2, sqrt4/4)->(~1.414, 0.5)->~0.957
    day1 = daily.loc[pd.Timestamp("2020-01-01")]
    assert np.isclose(day1["ll_mean"], 3.0)
    assert np.isclose(day1["ll_variance"], 6.0)
    assert np.isclose(day1["Fano"], 2.5)
    assert np.isclose(day1["CoVR"], (np.sqrt(8) / 2 + 0.5) / 2)
    day2 = daily.loc[pd.Timestamp("2020-01-02")]
    assert np.isclose(day2["CoVR"], np.sqrt(12) / 3)


def test_build_daily_plv_features_bands_and_daily_mean(tmp_path):
    patient_id = "123"
    conn = tmp_path / patient_id / "rns_net_reorg" / "connectivity"
    conn.mkdir(parents=True)
    # Two clips same day with different broadband-ish values.
    signal = np.zeros((2, 25, 6), dtype=float)
    # Put energy in alpha band (~8-15): freqs logspaced 96->3; find indices.
    alpha_ix = np.flatnonzero((FREQS >= 8) & (FREQS < 15))
    signal[0, alpha_ix, :] = 0.2
    signal[1, alpha_ix, :] = 0.6
    # Intra pairs are 0 and 5; inter are 1..4 — already uniform so Global=Intra=Inter.
    payload = {
        "signal": signal,
        "freqs": FREQS.copy(),
        "clip_filename": np.array(["a.dat", "b.dat"]),
        "clip_timestamp": np.array(
            ["2020-01-01 01:00:00", "2020-01-01 15:00:00"]
        ),
        "channel_label": np.tile(CHANNELS, (2, 1)),
        "pair_label": np.tile(PAIRS, (2, 1)),
        "axis_ord": np.array(["clip", "wavelet", "pair"]),
    }
    path = conn / f"PLV.Pre_Trigger.{patient_id}.npz"
    np.savez(path, **payload)

    daily = aggregate.build_daily_plv_features(path)
    alpha = daily[daily["PLV_Band"] == "Alpha (8-15Hz)"].loc[
        pd.Timestamp("2020-01-01")
    ]
    assert np.isclose(alpha["PLV_Global"], 0.4)
    assert np.isclose(alpha["PLV_Intra"], 0.4)
    assert np.isclose(alpha["PLV_Inter"], 0.4)
    for pair_i in range(6):
        assert np.isclose(alpha[f"PLV_Pair_{pair_i}"], 0.4)


def test_build_daily_plv_features_pair_columns_are_independent(tmp_path):
    patient_id = "123"
    conn = tmp_path / patient_id / "rns_net_reorg" / "connectivity"
    conn.mkdir(parents=True)
    signal = np.zeros((2, 25, 6), dtype=float)
    alpha_ix = np.flatnonzero((FREQS >= 8) & (FREQS < 15))
    signal[0, alpha_ix, 0] = 0.2
    signal[0, alpha_ix, 1:] = 0.8
    signal[1, alpha_ix, 0] = 0.4
    signal[1, alpha_ix, 1:] = 0.8
    payload = {
        "signal": signal,
        "freqs": FREQS.copy(),
        "clip_filename": np.array(["a.dat", "b.dat"]),
        "clip_timestamp": np.array(
            ["2020-01-01 01:00:00", "2020-01-01 15:00:00"]
        ),
        "channel_label": np.tile(CHANNELS, (2, 1)),
        "pair_label": np.tile(PAIRS, (2, 1)),
        "axis_ord": np.array(["clip", "wavelet", "pair"]),
    }
    path = conn / f"PLV.Pre_Trigger.{patient_id}.npz"
    np.savez(path, **payload)

    daily = aggregate.build_daily_plv_features(path)
    alpha = daily[daily["PLV_Band"] == "Alpha (8-15Hz)"].loc[
        pd.Timestamp("2020-01-01")
    ]
    assert np.isclose(alpha["PLV_Pair_0"], 0.3)
    assert np.isclose(alpha["PLV_Pair_1"], 0.8)


def _one_clip_daily_plv(tmp_path, signal, freqs=FREQS):
    patient_id = "123"
    conn = tmp_path / patient_id / "rns_net_reorg" / "connectivity"
    conn.mkdir(parents=True)
    payload = {
        "signal": signal,
        "freqs": np.asarray(freqs, dtype=float),
        "clip_filename": np.array(["a.dat"]),
        "clip_timestamp": np.array(["2020-01-01 01:00:00"]),
        "channel_label": np.tile(CHANNELS, (1, 1)),
        "pair_label": np.tile(PAIRS, (1, 1)),
        "axis_ord": np.array(["clip", "wavelet", "pair"]),
    }
    path = conn / f"PLV.Pre_Trigger.{patient_id}.npz"
    np.savez(path, **payload)
    return aggregate.build_daily_plv_features(path)


def test_band_value_is_median_over_pairs_then_max_over_frequencies(tmp_path):
    alpha_ix = np.flatnonzero((FREQS >= 8) & (FREQS < 15))
    f1, f2 = alpha_ix[0], alpha_ix[1]
    signal = np.zeros((1, FREQS.size, 6), dtype=float)
    signal[0, f1, :3] = 0.9
    signal[0, f1, 3:] = 0.1
    signal[0, f2, :3] = 0.1
    signal[0, f2, 3:] = 0.9

    daily = _one_clip_daily_plv(tmp_path, signal)
    alpha = daily[daily["PLV_Band"] == "Alpha (8-15Hz)"].loc[
        pd.Timestamp("2020-01-01")
    ]
    assert np.isclose(alpha["PLV_Global"], 0.5)
    assert np.isclose(alpha["PLV_Intra"], 0.5)
    assert np.isclose(alpha["PLV_Inter"], 0.5)
    assert np.isclose(alpha["PLV_Pair_0"], 0.9)


def test_intra_is_pairs_0_and_5_and_inter_is_pairs_1_to_4(tmp_path):
    alpha_ix = np.flatnonzero((FREQS >= 8) & (FREQS < 15))
    signal = np.zeros((1, FREQS.size, 6), dtype=float)
    signal[0, alpha_ix[0], [0, 5]] = 0.7
    signal[0, alpha_ix[0], 1:5] = 0.3

    daily = _one_clip_daily_plv(tmp_path, signal)
    alpha = daily[daily["PLV_Band"] == "Alpha (8-15Hz)"].loc[
        pd.Timestamp("2020-01-01")
    ]
    assert np.isclose(alpha["PLV_Intra"], 0.7)
    assert np.isclose(alpha["PLV_Inter"], 0.3)
    assert np.isclose(alpha["PLV_Global"], 0.3)


def test_band_edges_include_lo_and_exclude_hi(tmp_path):
    freqs = np.array([3.0, 4.0, 8.0, 15.0, 30.0, 70.0, 100.0])
    values = np.array([0.9, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6])
    signal = np.broadcast_to(values[None, :, None], (1, freqs.size, 6)).copy()

    daily = _one_clip_daily_plv(tmp_path, signal, freqs=freqs)
    expected = {
        "Theta (4-8Hz)": 0.1,
        "Alpha (8-15Hz)": 0.2,
        "Beta (15-30Hz)": 0.3,
        "LowG (30-70Hz)": 0.4,
        "HighG (70-100Hz)": 0.5,
        "Gamma (30-100Hz)": 0.5,
        "Broadband (4-100Hz)": 0.5,
    }
    for band_name, exp in expected.items():
        row = daily[daily["PLV_Band"] == band_name].loc[
            pd.Timestamp("2020-01-01")
        ]
        assert np.isclose(row["PLV_Global"], exp)
        assert np.isclose(row["PLV_Intra"], exp)
        assert np.isclose(row["PLV_Inter"], exp)


def test_run_daily_features_patient_writes_pickles(tmp_path, monkeypatch):
    patient_id = "123"
    _save_ll_feat(
        tmp_path,
        patient_id,
        filenames=["a.dat"],
        timestamps=["2020-01-01 00:00:00"],
        means=[2.0],
        variances=[8.0],
    )
    _save_clip_plv(
        tmp_path,
        patient_id,
        "a.dat",
        "2020-01-01 00:00:00",
        value=0.5,
    )
    catalog = pd.DataFrame(
        {
            "Filename": ["a.dat"],
            "ECoG pre-trigger length": [30.0],
            "Raw UTC Timestamp": ["2020-01-01 00:00:00"],
            "original_index": [0],
        }
    )
    monkeypatch.setattr(aggregate, "PATIENTS_DIR", tmp_path)
    monkeypatch.setattr(plv, "PATIENTS_DIR", tmp_path)
    monkeypatch.setattr(aggregate, "load_catalog", lambda _pid: catalog)

    # Need patient-level Pre_Trigger aggregates first.
    aggregate.run_aggregate_plv_patient(patient_id)
    monkeypatch.setattr(
        aggregate,
        "get_linelength_dir",
        lambda pid, _dur: tmp_path / pid / "rns_net_reorg" / "linelength",
    )

    result = aggregate.run_daily_features_patient(patient_id)
    assert result.written is True
    assert result.ll_output.is_file()
    assert result.plv_output.is_file()
    assert result.plv_despiked_output.is_file()
    assert result.plv_full_output.is_file()
    assert result.plv_despiked_full_output.is_file()
    assert result.plv_output.name == f"Daily_PLV_Features.{patient_id}.pkl"
    assert (
        result.plv_full_output.name
        == f"Daily_PLV_Full_Features.{patient_id}.pkl"
    )
    assert (
        result.plv_despiked_full_output.name
        == f"Daily_PLVDespiked_Full_Features.{patient_id}.pkl"
    )

    ll = pd.read_pickle(result.ll_output)
    plv_daily = pd.read_pickle(result.plv_output)
    plv_full = pd.read_pickle(result.plv_full_output)
    assert "CoVR" in ll.columns
    assert "PLV_Global" in plv_daily.columns
    assert "PLV_Band" in plv_daily.columns
    assert "PLV_Pair_0" in plv_daily.columns
    assert "PLV_Pair_5" in plv_daily.columns
    assert "PLV_Global" in plv_full.columns
    assert "PLV_Band" in plv_full.columns

    again = aggregate.run_daily_features_patient(patient_id)
    assert again.written is False


def _save_patient_plv_npz(root, patient_id, clips):
    """Write a patient-level PLV NPZ from clip specs.

    Each clip spec: filename, timestamp, value, optional utc_timestamp.
    """
    conn = root / patient_id / "rns_net_reorg" / "connectivity"
    conn.mkdir(parents=True, exist_ok=True)
    n = len(clips)
    signal = np.zeros((n, 25, 6), dtype=float)
    alpha_ix = np.flatnonzero((FREQS >= 8) & (FREQS < 15))
    filenames = []
    timestamps = []
    for i, clip in enumerate(clips):
        signal[i, alpha_ix, :] = clip["value"]
        filenames.append(clip["filename"])
        timestamps.append(clip["timestamp"])
    payload = {
        "signal": signal,
        "freqs": FREQS.copy(),
        "clip_filename": np.asarray(filenames),
        "clip_timestamp": np.asarray(timestamps),
        "channel_label": np.tile(CHANNELS, (n, 1)),
        "pair_label": np.tile(PAIRS, (n, 1)),
        "axis_ord": np.array(["clip", "wavelet", "pair"]),
    }
    path = conn / f"PLV.Pre_Trigger.{patient_id}.npz"
    np.savez(path, **payload)
    catalog_rows = []
    for clip in clips:
        catalog_rows.append(
            {
                "Filename": clip["filename"],
                "ECoG pre-trigger length": 30.0,
                "Raw UTC Timestamp": clip.get(
                    "utc_timestamp", clip["timestamp"]
                ),
                "original_index": len(catalog_rows),
            }
        )
    catalog = pd.DataFrame(catalog_rows)
    return path, catalog


def test_build_weekly_plv_features_clip_weighted_mean(tmp_path):
    patient_id = "123"
    path, catalog = _save_patient_plv_npz(
        tmp_path,
        patient_id,
        [
            {
                "filename": "mon.dat",
                "timestamp": "2020-01-06 08:00:00",
                "utc_timestamp": "2020-01-06T14:00:00",
                "value": 0.2,
            },
            {
                "filename": "fri.dat",
                "timestamp": "2020-01-10 08:00:00",
                "utc_timestamp": "2020-01-10T14:00:00",
                "value": 0.6,
            },
            {
                "filename": "next.dat",
                "timestamp": "2020-01-13 08:00:00",
                "utc_timestamp": "2020-01-13T14:00:00",
                "value": 0.9,
            },
        ],
    )
    weekly = aggregate.build_weekly_plv_features(path, catalog)
    alpha = weekly[weekly["PLV_Band"] == "Alpha (8-15Hz)"]
    week1 = alpha.loc[pd.Timestamp("2020-01-06")]
    week2 = alpha.loc[pd.Timestamp("2020-01-13")]
    assert np.isclose(week1["PLV_Global"], 0.4)
    assert np.isclose(week2["PLV_Global"], 0.9)


def test_build_plv_trend_day_night_classification(tmp_path):
    patient_id = "123"
    path, catalog = _save_patient_plv_npz(
        tmp_path,
        patient_id,
        [
            {
                "filename": "day.dat",
                "timestamp": "2020-01-06 08:00:00",
                "utc_timestamp": "2020-01-06T14:00:00",
                "value": 0.2,
            },
            {
                "filename": "night.dat",
                "timestamp": "2020-01-06 22:00:00",
                "utc_timestamp": "2020-01-07T04:00:00",
                "value": 0.8,
            },
            {
                "filename": "mon_night.dat",
                "timestamp": "2020-01-07 01:00:00",
                "utc_timestamp": "2020-01-07T07:00:00",
                "value": 0.5,
            },
            {
                "filename": "sun_night.dat",
                "timestamp": "2020-01-06 01:00:00",
                "utc_timestamp": "2020-01-06T07:00:00",
                "value": 0.3,
            },
            {
                "filename": "bad.dat",
                "timestamp": "2020-01-08 08:00:00",
                "utc_timestamp": "",
                "value": 0.99,
            },
        ],
    )
    result = aggregate.build_plv_trend_from_npz(
        path,
        catalog,
        bin_rule="1D",
        split="day_night",
    )
    assert result.n_unclassified_clips == 1
    alpha_day = result.day[result.day["PLV_Band"] == "Alpha (8-15Hz)"]
    alpha_night = result.night[result.night["PLV_Band"] == "Alpha (8-15Hz)"]
    assert np.isclose(alpha_day.loc[pd.Timestamp("2020-01-06"), "PLV_Global"], 0.2)
    assert np.isclose(
        alpha_night.loc[pd.Timestamp("2020-01-06"), "PLV_Global"],
        np.mean([0.8, 0.5]),
    )
    assert np.isclose(alpha_night.loc[pd.Timestamp("2020-01-05"), "PLV_Global"], 0.3)

    weekly = aggregate.build_plv_trend_from_npz(
        path,
        catalog,
        bin_rule="W-SUN",
        split="day_night",
    )
    alpha_week = weekly.night[weekly.night["PLV_Band"] == "Alpha (8-15Hz)"]
    assert pd.Timestamp("2019-12-30") in alpha_week.index
    assert np.isclose(alpha_week.loc[pd.Timestamp("2019-12-30"), "PLV_Global"], 0.3)


def test_build_plv_trend_all_uses_central_thumbnail_date(tmp_path):
    """Daily/Weekly All bins on America/Chicago thumbnail date, not UTC or night-rollover."""
    path, catalog = _save_patient_plv_npz(
        tmp_path,
        "123",
        [
            {
                "filename": "evening.dat",
                "timestamp": "2020-01-07 05:00:00",
                "utc_timestamp": "2020-01-07T05:00:00",
                "value": 0.4,
            },
            {
                "filename": "monday_early.dat",
                "timestamp": "2020-01-06 01:00:00",
                "utc_timestamp": "2020-01-06T07:00:00",
                "value": 0.8,
            },
        ],
    )
    daily = aggregate.build_plv_trend_from_npz(
        path, catalog, bin_rule="1D", split="all"
    )
    alpha = daily.combined[daily.combined["PLV_Band"] == "Alpha (8-15Hz)"]
    assert pd.Timestamp("2020-01-06") in alpha.index
    assert pd.Timestamp("2020-01-07") not in alpha.index
    assert np.isclose(
        alpha.loc[pd.Timestamp("2020-01-06"), "PLV_Global"],
        np.mean([0.4, 0.8]),
    )

    weekly = aggregate.build_plv_trend_from_npz(
        path, catalog, bin_rule="W-SUN", split="all"
    )
    alpha_week = weekly.combined[weekly.combined["PLV_Band"] == "Alpha (8-15Hz)"]
    assert pd.Timestamp("2020-01-06") in alpha_week.index
    assert np.isclose(
        alpha_week.loc[pd.Timestamp("2020-01-06"), "PLV_Global"],
        np.mean([0.4, 0.8]),
    )

    night = aggregate.build_plv_trend_from_npz(
        path, catalog, bin_rule="1D", split="day_night"
    )
    alpha_night = night.night[night.night["PLV_Band"] == "Alpha (8-15Hz)"]
    assert np.isclose(alpha_night.loc[pd.Timestamp("2020-01-05"), "PLV_Global"], 0.8)



def _metric_row(date_value, band, value):
    row = {col: value for col in aggregate._metric_columns()}
    row.update({"PLV_Band": band, "thumbnail_date": pd.Timestamp(date_value)})
    return row


def test_aggregate_clip_frame_averages_clips_and_keeps_calendar_gaps():
    # bug: days without clips are dropped (shifting the series) or same-day clips are summed, not averaged
    clip = pd.DataFrame([
        _metric_row("2024-03-04", "Alpha (8-15Hz)", 0.2),
        _metric_row("2024-03-04", "Alpha (8-15Hz)", 0.6),
        _metric_row("2024-03-06", "Alpha (8-15Hz)", 0.9),
        _metric_row("2024-03-03", "Alpha (8-15Hz)", 0.5),
    ])

    daily = aggregate._aggregate_clip_frame(clip, date_col="thumbnail_date", bin_rule="1D")
    assert list(daily.index) == list(pd.to_datetime(["2024-03-03", "2024-03-04", "2024-03-05", "2024-03-06"]))
    np.testing.assert_allclose(daily["PLV_Global"].to_numpy(), [0.5, 0.4, np.nan, 0.9])

    # W-SUN weeks run Monday..Sunday: Sunday 2024-03-03 closes the week starting 2024-02-26
    weekly = aggregate._aggregate_clip_frame(clip, date_col="thumbnail_date", bin_rule="W-SUN")
    assert list(weekly.index) == list(pd.to_datetime(["2024-02-26", "2024-03-04"]))
    np.testing.assert_allclose(weekly["PLV_Global"].to_numpy(), [0.5, (0.2 + 0.6 + 0.9) / 3])
