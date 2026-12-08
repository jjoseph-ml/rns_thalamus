import numpy as np
import pytest

from rns_net_reorg.io.atomic import save_npz_atomic


def _payload():
    sample = np.empty((), dtype=object)
    sample[()] = {
        "timestamp": np.array([0.0, np.nan, 0.008]),
        "filename": np.array(["clip.dat", "clip.dat", "clip.dat"]),
        "nested": {"gain": np.array([1.0, np.nan])},
    }
    return {"signal": np.array([1.0, np.nan, 3.5]), "sample": sample}


def _equal(left, right):
    if isinstance(left, dict) or isinstance(right, dict):
        assert isinstance(left, dict) and isinstance(right, dict)
        assert left.keys() == right.keys()
        return all(_equal(left[key], right[key]) for key in left)
    left_arr = np.asarray(left)
    right_arr = np.asarray(right)
    if left_arr.dtype == object and left_arr.shape == ():
        return _equal(left_arr.item(), right_arr.item())
    if np.issubdtype(left_arr.dtype, np.number) or np.issubdtype(right_arr.dtype, np.number):
        return np.array_equal(left_arr, right_arr, equal_nan=True)
    return np.array_equal(left_arr, right_arr)


def _assert_same_npz(left_path, right_path):
    with np.load(left_path, allow_pickle=True) as left, np.load(
        right_path, allow_pickle=True
    ) as right:
        assert left.files == right.files
        for key in left.files:
            assert _equal(left[key], right[key])


@pytest.mark.parametrize("as_path", [True, False], ids=["path", "str"])
def test_save_npz_atomic_matches_direct_savez(tmp_path, as_path):
    payload = _payload()
    direct = tmp_path / "direct.npz"
    target = tmp_path / "atomic.npz"
    np.savez(direct, **payload)
    save_npz_atomic(target if as_path else str(target), **_payload())
    _assert_same_npz(direct, target)
    assert {path.name for path in tmp_path.iterdir()} == {"direct.npz", "atomic.npz"}


def test_save_npz_atomic_replaces_existing_file(tmp_path):
    target = tmp_path / "out.npz"
    np.savez(target, signal=np.array([1.0]))
    direct = tmp_path / "direct.npz"
    np.savez(direct, **_payload())
    save_npz_atomic(target, **_payload())
    _assert_same_npz(direct, target)
    assert {path.name for path in tmp_path.iterdir()} == {"direct.npz", "out.npz"}


def _raise_after_bytes(exc_type):
    def fail(file_obj, *args, **kwargs):
        file_obj.write(b"partial")
        raise exc_type("stopped")

    return fail


@pytest.mark.parametrize("exc_type", [RuntimeError, KeyboardInterrupt])
def test_mid_write_failure_leaves_no_file_when_target_is_new(tmp_path, monkeypatch, exc_type):
    monkeypatch.setattr("rns_net_reorg.io.atomic.np.savez", _raise_after_bytes(exc_type))
    target = tmp_path / "out.npz"
    with pytest.raises(exc_type):
        save_npz_atomic(target, signal=np.array([1.0]))
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("exc_type", [RuntimeError, KeyboardInterrupt])
def test_mid_write_failure_keeps_existing_file(tmp_path, monkeypatch, exc_type):
    target = tmp_path / "out.npz"
    np.savez(target, signal=np.array([1.0, 2.0]))
    before = target.read_bytes()
    monkeypatch.setattr("rns_net_reorg.io.atomic.np.savez", _raise_after_bytes(exc_type))
    with pytest.raises(exc_type):
        save_npz_atomic(target, signal=np.array([9.0]))
    assert target.read_bytes() == before
    assert list(tmp_path.iterdir()) == [target]


@pytest.mark.parametrize("exc_type", [PermissionError])
def test_replace_failure_deletes_temp_and_keeps_old_file(tmp_path, monkeypatch, exc_type):
    target = tmp_path / "out.npz"
    np.savez(target, signal=np.array([1.0, 2.0]))
    before = target.read_bytes()

    def deny(src, dst):
        raise exc_type("locked")

    monkeypatch.setattr("rns_net_reorg.io.atomic.os.replace", deny)
    with pytest.raises(exc_type):
        save_npz_atomic(target, signal=np.array([3.0, np.nan]))
    assert target.read_bytes() == before
    assert list(tmp_path.iterdir()) == [target]
