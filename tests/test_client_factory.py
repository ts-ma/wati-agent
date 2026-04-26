from __future__ import annotations

import pytest

from agent.client import get_client
from wati.client import RealWatiClient
from wati.mock_client import MockWatiClient


def test_get_client_returns_mock_by_default(monkeypatch):
    monkeypatch.setenv("USE_MOCK", "true")
    client = get_client()
    assert isinstance(client, MockWatiClient)


def test_get_client_returns_real_when_env_is_complete(monkeypatch):
    monkeypatch.setenv("USE_MOCK", "false")
    monkeypatch.setenv("WATI_TENANT_ID", "tenant-123")
    monkeypatch.setenv("WATI_TOKEN", "secret-token")
    client = get_client()
    assert isinstance(client, RealWatiClient)


def test_get_client_requires_live_credentials(monkeypatch):
    monkeypatch.setenv("USE_MOCK", "false")
    monkeypatch.delenv("WATI_TENANT_ID", raising=False)
    monkeypatch.delenv("WATI_TOKEN", raising=False)
    with pytest.raises(EnvironmentError):
        get_client()
