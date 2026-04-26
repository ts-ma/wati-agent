"""
Client selection helpers.

This keeps environment loading and mock/live client wiring out of the planner
and executor so each layer stays focused on a single job.
"""

from __future__ import annotations

import os

from dotenv import load_dotenv

from wati.client import RealWatiClient, WatiClient
from wati.mock_client import MockWatiClient

load_dotenv()


def get_client() -> WatiClient:
    """
    Build the configured WATI client.

    USE_MOCK=true returns MockWatiClient. Otherwise the function expects
    WATI_TENANT_ID and WATI_TOKEN for the live API.
    """
    use_mock = os.getenv("USE_MOCK", "true").lower() == "true"
    if use_mock:
        return MockWatiClient()

    tenant_id = os.getenv("WATI_TENANT_ID", "").strip()
    token = os.getenv("WATI_TOKEN", "").strip()
    if not tenant_id or not token:
        raise EnvironmentError(
            "WATI_TENANT_ID and WATI_TOKEN must be set when USE_MOCK=false."
        )
    return RealWatiClient(tenant_id=tenant_id, token=token)
