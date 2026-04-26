"""
WATI HTTP client — abstract base + real implementation.

The abstract base (WatiClient) defines every method the agent can call.
RealWatiClient implements them against the live WATI API.
MockWatiClient (in mock_client.py) implements the same interface with fake data.

Swap between them via the USE_MOCK env var — nothing else in the codebase
needs to change.
"""

from __future__ import annotations

import asyncio
from abc import ABC, abstractmethod
from typing import Any

import httpx


class WatiClient(ABC):
    """
    Abstract interface for WATI API calls.

    Every method here corresponds directly to one or more endpoints from the
    WATI API Reference (§3 of the assignment).  The executor calls these
    methods; it never constructs HTTP requests itself.
    """

    # ------------------------------------------------------------------
    # Contacts  (GET /api/v1/getContacts, GET /api/v1/getContactInfo)
    # ------------------------------------------------------------------

    @abstractmethod
    async def get_contacts(
        self,
        tag: str | None = None,
        page_size: int = 20,
        page_number: int = 1,
    ) -> list[dict[str, Any]]:
        """
        GET /api/v1/getContacts
        Filter by tag if provided.  Returns raw contact dicts from the API.
        """

    @abstractmethod
    async def get_contact_info(self, whatsapp_number: str) -> dict[str, Any]:
        """GET /api/v1/getContactInfo/{whatsappNumber}"""

    # ------------------------------------------------------------------
    # Contacts — write  (POST /api/v1/addContact, updateContactAttributes)
    # ------------------------------------------------------------------

    @abstractmethod
    async def add_contact(
        self,
        whatsapp_number: str,
        name: str,
        custom_params: list[dict[str, str]] | None = None,
    ) -> dict[str, Any]:
        """POST /api/v1/addContact/{whatsappNumber}"""

    @abstractmethod
    async def update_contact_attributes(
        self,
        whatsapp_number: str,
        custom_params: list[dict[str, str]],
    ) -> dict[str, Any]:
        """POST /api/v1/updateContactAttributes/{whatsappNumber}"""

    # ------------------------------------------------------------------
    # Tags  (POST /api/v1/addTag, DELETE /api/v1/removeTag)
    # ------------------------------------------------------------------

    @abstractmethod
    async def add_tag(self, whatsapp_number: str, tag: str) -> dict[str, Any]:
        """POST /api/v1/addTag/{whatsappNumber}"""

    @abstractmethod
    async def remove_tag(self, whatsapp_number: str, tag_name: str) -> dict[str, Any]:
        """DELETE /api/v1/removeTag/{whatsappNumber}/{tagName}"""

    # ------------------------------------------------------------------
    # Messages
    # ------------------------------------------------------------------

    @abstractmethod
    async def send_session_message(
        self, whatsapp_number: str, message_text: str
    ) -> dict[str, Any]:
        """POST /api/v1/sendSessionMessage/{whatsappNumber}"""

    @abstractmethod
    async def send_template_message(
        self,
        whatsapp_number: str,
        template_name: str,
        broadcast_name: str,
        parameters: list[dict[str, str]],
    ) -> dict[str, Any]:
        """
        POST /api/v2/sendTemplateMessage/{whatsappNumber}
        Uses v2 naming: parameters[].name = "body_1", "body_2", …
        (Internally we normalise v1 "1","2" → v2 "body_1","body_2".)
        """

    # ------------------------------------------------------------------
    # Templates  (GET /api/v1/getMessageTemplates)
    # ------------------------------------------------------------------

    @abstractmethod
    async def get_message_templates(
        self, page_size: int = 20, page_number: int = 1
    ) -> list[dict[str, Any]]:
        """GET /api/v1/getMessageTemplates"""

    # ------------------------------------------------------------------
    # Broadcasts  (POST /api/v1/sendBroadcastToSegment)
    # ------------------------------------------------------------------

    @abstractmethod
    async def send_broadcast_to_segment(
        self,
        template_name: str,
        broadcast_name: str,
        segment_name: str,
    ) -> dict[str, Any]:
        """POST /api/v1/sendBroadcastToSegment"""

    # ------------------------------------------------------------------
    # Operators & Tickets
    # ------------------------------------------------------------------

    @abstractmethod
    async def get_operators(self) -> list[dict[str, Any]]:
        """GET /api/v1/getOperators"""

    @abstractmethod
    async def assign_operator(
        self, whatsapp_number: str, email: str
    ) -> dict[str, Any]:
        """POST /api/v1/assignOperator/{whatsappNumber}"""

    @abstractmethod
    async def assign_ticket(
        self, whatsapp_number: str, team_name: str
    ) -> dict[str, Any]:
        """POST /api/v1/tickets/assign"""


# ---------------------------------------------------------------------------
# Real implementation
# ---------------------------------------------------------------------------

class RealWatiClient(WatiClient):
    """
    Live WATI API client using httpx.

    Handles:
    - Bearer token auth
    - 429 rate-limit back-off (retries up to 3 times with exponential delay)
    - 401 short-circuits immediately (bad token — no point retrying)
    """

    MAX_RETRIES = 3

    def __init__(self, tenant_id: str, token: str) -> None:
        self._base = f"https://live-mt-server.wati.io/{tenant_id}"
        self._headers = {
            "Authorization": f"Bearer {token}",
            "Content-Type": "application/json",
        }

    async def _request(
        self,
        method: str,
        path: str,
        *,
        params: dict | None = None,
        json: dict | None = None,
    ) -> dict[str, Any]:
        url = f"{self._base}{path}"
        for attempt in range(self.MAX_RETRIES):
            async with httpx.AsyncClient(timeout=30) as client:
                resp = await client.request(
                    method, url, headers=self._headers, params=params, json=json
                )
            if resp.status_code == 401:
                raise PermissionError("WATI API: 401 Unauthorized — check your token.")
            if resp.status_code == 429:
                wait = 2 ** attempt
                await asyncio.sleep(wait)
                continue
            resp.raise_for_status()
            return resp.json()
        raise RuntimeError("WATI API: rate limit exceeded after retries.")

    async def get_contacts(self, tag=None, page_size=20, page_number=1):
        params = {"pageSize": page_size, "pageNumber": page_number}
        if tag:
            params["tag"] = tag
        return (await self._request("GET", "/api/v1/getContacts", params=params)).get("contact_list", [])

    async def get_contact_info(self, whatsapp_number):
        return await self._request("GET", f"/api/v1/getContactInfo/{whatsapp_number}")

    async def add_contact(self, whatsapp_number, name, custom_params=None):
        body: dict[str, Any] = {"name": name}
        if custom_params:
            body["customParams"] = custom_params
        return await self._request("POST", f"/api/v1/addContact/{whatsapp_number}", json=body)

    async def update_contact_attributes(self, whatsapp_number, custom_params):
        return await self._request(
            "POST",
            f"/api/v1/updateContactAttributes/{whatsapp_number}",
            json={"customParams": custom_params},
        )

    async def add_tag(self, whatsapp_number, tag):
        return await self._request("POST", f"/api/v1/addTag/{whatsapp_number}", json={"tag": tag})

    async def remove_tag(self, whatsapp_number, tag_name):
        return await self._request("DELETE", f"/api/v1/removeTag/{whatsapp_number}/{tag_name}")

    async def send_session_message(self, whatsapp_number, message_text):
        return await self._request(
            "POST",
            f"/api/v1/sendSessionMessage/{whatsapp_number}",
            json={"messageText": message_text},
        )

    async def send_template_message(self, whatsapp_number, template_name, broadcast_name, parameters):
        # Always use v2 endpoint (body_1 naming)
        return await self._request(
            "POST",
            f"/api/v2/sendTemplateMessage/{whatsapp_number}",
            json={
                "template_name": template_name,
                "broadcast_name": broadcast_name,
                "parameters": parameters,
            },
        )

    async def get_message_templates(self, page_size=20, page_number=1):
        return (
            await self._request(
                "GET",
                "/api/v1/getMessageTemplates",
                params={"pageSize": page_size, "pageNumber": page_number},
            )
        ).get("messageTemplates", [])

    async def send_broadcast_to_segment(self, template_name, broadcast_name, segment_name):
        return await self._request(
            "POST",
            "/api/v1/sendBroadcastToSegment",
            json={
                "template_name": template_name,
                "broadcast_name": broadcast_name,
                "segmentName": segment_name,
            },
        )

    async def get_operators(self):
        return (await self._request("GET", "/api/v1/getOperators")).get("operators", [])

    async def assign_operator(self, whatsapp_number, email):
        return await self._request(
            "POST",
            f"/api/v1/assignOperator/{whatsapp_number}",
            json={"email": email},
        )

    async def assign_ticket(self, whatsapp_number, team_name):
        return await self._request(
            "POST",
            "/api/v1/tickets/assign",
            json={"whatsappNumber": whatsapp_number, "teamName": team_name},
        )