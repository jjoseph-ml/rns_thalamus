import socket

import pytest
from fastapi.testclient import TestClient

from rns_net_reorg import config
from web_v2.config import Config
from web_v2.main import app


def test_asgi_startup_rejects_missing_storage(monkeypatch, tmp_path):
    root = tmp_path / "missing"
    monkeypatch.setattr(config, "DATA_ROOT", root)
    with pytest.raises(FileNotFoundError, match="RNS_DATA_PATH"):
        with TestClient(app):
            pass
    assert not root.exists()


def test_asgi_startup_validates_snapshot_not_changed_environment(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "DATA_ROOT", tmp_path)
    monkeypatch.setenv("RNS_DATA_PATH", str(tmp_path / "not_the_active_root"))
    with TestClient(app):
        assert config.ensure_data_root() == tmp_path
    assert not (tmp_path / "not_the_active_root").exists()


def test_lan_ipv4_addresses_skips_loopback_and_link_local(monkeypatch):
    infos = [
        (socket.AF_INET, 0, 0, "", ("127.0.0.1", 0)),
        (socket.AF_INET, 0, 0, "", ("169.254.1.1", 0)),
        (socket.AF_INET, 0, 0, "", ("192.0.2.10", 0)),
        (socket.AF_INET, 0, 0, "", ("192.0.2.10", 0)),
    ]
    monkeypatch.setattr("web_v2.config.socket.gethostname", lambda: "host")
    monkeypatch.setattr("web_v2.config.socket.getaddrinfo", lambda *args, **kwargs: infos)
    assert Config.lan_ipv4_addresses() == ["192.0.2.10"]
