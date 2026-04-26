"""
MockWatiClient — realistic fake WATI API responses.

Data is designed to exercise all three example instructions from §2A:
  1. "Find VIP contacts and send renewal_reminder template"
  2. "Escalate 6281234567890 → assign to Support, tag escalated"
  3. "Send flash_sale broadcast to contacts with city=Jakarta"

No network calls are made.  Swap in/out via USE_MOCK=true in .env.
"""

from __future__ import annotations

import asyncio
from typing import Any

from wati.client import WatiClient


# ---------------------------------------------------------------------------
# Seed data — mirrors what a real WATI account might hold
# ---------------------------------------------------------------------------

_CONTACTS: list[dict[str, Any]] = [
    {
        "wAid": "6281111111111",
        "fullName": "Andi Santoso",
        "tags": ["VIP"],
        "customParams": [{"name": "city", "value": "Jakarta"}, {"name": "plan", "value": "gold"}],
    },
    {
        "wAid": "6282222222222",
        "fullName": "Budi Wijaya",
        "tags": ["VIP"],
        "customParams": [{"name": "city", "value": "Surabaya"}, {"name": "plan", "value": "gold"}],
    },
    {
        "wAid": "6283333333333",
        "fullName": "Citra Lestari",
        "tags": ["VIP", "newsletter"],
        "customParams": [{"name": "city", "value": "Jakarta"}, {"name": "plan", "value": "platinum"}],
    },
    {
        "wAid": "6281234567890",  # the "escalate" contact from §2A example 2
        "fullName": "Dewi Rahayu",
        "tags": [],
        "customParams": [{"name": "city", "value": "Bandung"}],
    },
    {
        "wAid": "6285555555555",
        "fullName": "Eko Prasetyo",
        "tags": ["newsletter"],
        "customParams": [{"name": "city", "value": "Jakarta"}],
    },
]

_TEMPLATES: list[dict[str, Any]] = [
    {
        "name": "renewal_reminder",
        "status": "APPROVED",
        # body_1 = customer name placeholder
        "components": [
            {
                "type": "BODY",
                "text": "Hi {{1}}, your subscription is due for renewal. Tap below to renew.",
                "example": {"body_text": [["Andi"]]},
            }
        ],
    },
    {
        "name": "flash_sale",
        "status": "APPROVED",
        "components": [
            {
                "type": "BODY",
                "text": "🔥 Flash Sale! Get 50% off all plans today only.",
                "example": {},
            }
        ],
    },
    {
        "name": "welcome_message",
        "status": "APPROVED",
        "components": [
            {
                "type": "BODY",
                "text": "Welcome to WATI, {{1}}! We're excited to have you.",
                "example": {"body_text": [["New User"]]},
            }
        ],
    },
]

_OPERATORS: list[dict[str, Any]] = [
    {"name": "Support Agent 1", "email": "support1@company.com", "teams": ["Support"]},
    {"name": "Sales Agent",     "email": "sales@company.com",    "teams": ["Sales"]},
    {"name": "Support Agent 2", "email": "support2@company.com", "teams": ["Support"]},
]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _contacts_by_tag(tag: str) -> list[dict]:
    return [c for c in _CONTACTS if tag in c.get("tags", [])]


def _contacts_by_param(name: str, value: str) -> list[dict]:
    return [
        c for c in _CONTACTS
        if any(p["name"] == name and p["value"] == value for p in c.get("customParams", []))
    ]


def _find_contact(number: str) -> dict | None:
    return next((c for c in _CONTACTS if c["wAid"] == number), None)


# ---------------------------------------------------------------------------
# Mock client
# ---------------------------------------------------------------------------

class MockWatiClient(WatiClient):
    """
    Implements WatiClient using in-memory seed data.
    Adds a small async sleep to simulate network latency.
    """

    async def _delay(self) -> None:
        await asyncio.sleep(0.05)  # 50 ms fake latency

    # --- Contacts ---

    async def get_contacts(self, tag=None, page_size=20, page_number=1):
        await self._delay()
        contacts = _contacts_by_tag(tag) if tag else list(_CONTACTS)
        # Simple pagination
        start = (page_number - 1) * page_size
        return contacts[start : start + page_size]

    async def get_contact_info(self, whatsapp_number):
        await self._delay()
        contact = _find_contact(whatsapp_number)
        if not contact:
            raise ValueError(f"Contact not found: {whatsapp_number}")
        return contact

    async def add_contact(self, whatsapp_number, name, custom_params=None):
        await self._delay()
        return {"result": True, "wAid": whatsapp_number}

    async def update_contact_attributes(self, whatsapp_number, custom_params):
        await self._delay()
        return {"result": True, "wAid": whatsapp_number, "updated": custom_params}

    # --- Tags ---

    async def add_tag(self, whatsapp_number, tag):
        await self._delay()
        return {"result": True, "wAid": whatsapp_number, "tag": tag}

    async def remove_tag(self, whatsapp_number, tag_name):
        await self._delay()
        return {"result": True, "wAid": whatsapp_number, "removedTag": tag_name}

    # --- Messages ---

    async def send_session_message(self, whatsapp_number, message_text):
        await self._delay()
        return {"result": True, "wAid": whatsapp_number, "messageText": message_text}

    async def send_template_message(self, whatsapp_number, template_name, broadcast_name, parameters):
        await self._delay()
        # Validate template exists
        template = next((t for t in _TEMPLATES if t["name"] == template_name), None)
        if not template:
            raise ValueError(f"Template not found: {template_name!r}")
        return {
            "result": True,
            "wAid": whatsapp_number,
            "template_name": template_name,
            "parameters": parameters,
        }

    # --- Templates ---

    async def get_message_templates(self, page_size=20, page_number=1):
        await self._delay()
        start = (page_number - 1) * page_size
        return _TEMPLATES[start : start + page_size]

    # --- Broadcasts ---

    async def send_broadcast_to_segment(self, template_name, broadcast_name, segment_name):
        await self._delay()
        template = next((t for t in _TEMPLATES if t["name"] == template_name), None)
        if not template:
            raise ValueError(f"Template not found: {template_name!r}")
        # Count how many contacts would be in the segment for a realistic response
        # Segment "jakarta_contacts" maps to city=Jakarta in our seed data
        matched = _contacts_by_param("city", "Jakarta") if "jakarta" in segment_name.lower() else _CONTACTS
        return {
            "result": True,
            "template_name": template_name,
            "broadcast_name": broadcast_name,
            "segmentName": segment_name,
            "contactsQueued": len(matched),
        }

    # --- Operators & Tickets ---

    async def get_operators(self):
        await self._delay()
        return list(_OPERATORS)

    async def assign_operator(self, whatsapp_number, email):
        await self._delay()
        op = next((o for o in _OPERATORS if o["email"] == email), None)
        if not op:
            raise ValueError(f"Operator not found: {email!r}")
        return {"result": True, "wAid": whatsapp_number, "assignedTo": email}

    async def assign_ticket(self, whatsapp_number, team_name):
        await self._delay()
        return {"result": True, "wAid": whatsapp_number, "teamName": team_name}