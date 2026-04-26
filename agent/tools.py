"""
WATI API tool definitions for LLM function calling.

Each entry is a JSON-schema-compatible tool definition that the LLM uses to
understand what actions are available and what parameters they require.

Design decisions:
- One tool per logical action (not per endpoint version)
- Descriptions explain *business purpose*, not HTTP mechanics
- send_template_message uses v2 "body_N" naming internally; the LLM never
  needs to know about the v1 "1","2" naming difference
- Parameter names match WatiClient method signatures exactly so the executor
  can call them with **params directly
"""

from __future__ import annotations

TOOLS: list[dict] = [

    # ------------------------------------------------------------------
    # Contacts — read
    # ------------------------------------------------------------------
    {
        "name": "get_contacts",
        "description": (
            "Retrieve a list of contacts from WATI. "
            "Use 'tag' to filter to contacts with a specific tag (e.g. 'VIP'). "
            "Returns contact details including name, WhatsApp number, tags, and custom attributes."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "tag": {
                    "type": "string",
                    "description": "Filter contacts by this tag, e.g. 'VIP'. Omit to get all contacts.",
                },
                "page_size": {
                    "type": "integer",
                    "description": "Number of contacts per page (default 20).",
                    "default": 20,
                },
                "page_number": {
                    "type": "integer",
                    "description": "Page number for pagination (default 1).",
                    "default": 1,
                },
            },
            "required": [],
        },
    },
    {
        "name": "get_contact_info",
        "description": (
            "Look up full details of a single contact by their WhatsApp number. "
            "Use this to check tags, custom attributes, and name before taking action on a specific contact."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "whatsapp_number": {
                    "type": "string",
                    "description": "The contact's WhatsApp number in international format, e.g. '6281234567890'.",
                },
            },
            "required": ["whatsapp_number"],
        },
    },

    # ------------------------------------------------------------------
    # Contacts — write
    # ------------------------------------------------------------------
    {
        "name": "add_contact",
        "description": "Add a new contact to WATI with an optional name and custom attributes.",
        "input_schema": {
            "type": "object",
            "properties": {
                "whatsapp_number": {"type": "string", "description": "WhatsApp number in international format."},
                "name": {"type": "string", "description": "Contact's display name."},
                "custom_params": {
                    "type": "array",
                    "description": "Optional list of custom attributes, e.g. [{\"name\":\"city\",\"value\":\"Jakarta\"}].",
                    "items": {
                        "type": "object",
                        "properties": {
                            "name": {"type": "string"},
                            "value": {"type": "string"},
                        },
                        "required": ["name", "value"],
                    },
                },
            },
            "required": ["whatsapp_number", "name"],
        },
    },
    {
        "name": "update_contact_attributes",
        "description": "Update custom attributes on an existing contact, e.g. set city, plan tier, or any field.",
        "input_schema": {
            "type": "object",
            "properties": {
                "whatsapp_number": {"type": "string"},
                "custom_params": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "name": {"type": "string"},
                            "value": {"type": "string"},
                        },
                        "required": ["name", "value"],
                    },
                },
            },
            "required": ["whatsapp_number", "custom_params"],
        },
    },

    # ------------------------------------------------------------------
    # Tags
    # ------------------------------------------------------------------
    {
        "name": "add_tag",
        "description": "Add a tag to a contact. Tags are used to segment contacts for filtering and broadcasts.",
        "input_schema": {
            "type": "object",
            "properties": {
                "whatsapp_number": {"type": "string"},
                "tag": {"type": "string", "description": "Tag label to add, e.g. 'VIP' or 'escalated'."},
            },
            "required": ["whatsapp_number", "tag"],
        },
    },
    {
        "name": "remove_tag",
        "description": (
            "Remove a tag from a contact. "
            "DESTRUCTIVE: use only when explicitly asked by the user."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "whatsapp_number": {"type": "string"},
                "tag_name": {"type": "string", "description": "The tag to remove."},
            },
            "required": ["whatsapp_number", "tag_name"],
        },
    },

    # ------------------------------------------------------------------
    # Messages
    # ------------------------------------------------------------------
    {
        "name": "send_session_message",
        "description": (
            "Send a plain text message to a contact within an active WhatsApp session window (24 hours). "
            "Use for informal or conversational messages. For structured or bulk messaging, use send_template_message."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "whatsapp_number": {"type": "string"},
                "message_text": {"type": "string", "description": "The text message to send."},
            },
            "required": ["whatsapp_number", "message_text"],
        },
    },
    {
        "name": "send_template_message",
        "description": (
            "Send a pre-approved WhatsApp template message to a single contact. "
            "Use get_message_templates first to find the correct template name and its required parameters. "
            "Parameters use 'body_N' naming, e.g. body_1 for the first placeholder."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "whatsapp_number": {"type": "string"},
                "template_name": {
                    "type": "string",
                    "description": "Exact template name as returned by get_message_templates.",
                },
                "broadcast_name": {
                    "type": "string",
                    "description": "A label for this send batch, used for tracking in WATI dashboard.",
                },
                "parameters": {
                    "type": "array",
                    "description": "Template parameter values. Use body_1, body_2, … as names.",
                    "items": {
                        "type": "object",
                        "properties": {
                            "name": {"type": "string", "description": "e.g. 'body_1'"},
                            "value": {"type": "string", "description": "The value to fill in."},
                        },
                        "required": ["name", "value"],
                    },
                },
            },
            "required": ["whatsapp_number", "template_name", "broadcast_name", "parameters"],
        },
    },

    # ------------------------------------------------------------------
    # Templates
    # ------------------------------------------------------------------
    {
        "name": "get_message_templates",
        "description": (
            "List all approved WhatsApp message templates. "
            "Call this first to discover template names and their required parameters "
            "before calling send_template_message or send_broadcast_to_segment."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "page_size": {"type": "integer", "default": 20},
                "page_number": {"type": "integer", "default": 1},
            },
            "required": [],
        },
    },

    # ------------------------------------------------------------------
    # Broadcasts
    # ------------------------------------------------------------------
    {
        "name": "send_broadcast_to_segment",
        "description": (
            "Send a template message to an entire segment of contacts at once. "
            "More efficient than looping send_template_message when the audience is large. "
            "DESTRUCTIVE: requires user confirmation before execution. "
            "Use get_message_templates first to confirm the template exists."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "template_name": {"type": "string"},
                "broadcast_name": {"type": "string", "description": "Tracking label for this broadcast."},
                "segment_name": {
                    "type": "string",
                    "description": "The name of the pre-defined contact segment in WATI.",
                },
            },
            "required": ["template_name", "broadcast_name", "segment_name"],
        },
    },

    # ------------------------------------------------------------------
    # Operators & Tickets
    # ------------------------------------------------------------------
    {
        "name": "get_operators",
        "description": "List all available operators and their team memberships. Use this to find the right email to pass to assign_operator.",
        "input_schema": {
            "type": "object",
            "properties": {},
            "required": [],
        },
    },
    {
        "name": "assign_operator",
        "description": "Assign a contact's active conversation to a specific operator by email.",
        "input_schema": {
            "type": "object",
            "properties": {
                "whatsapp_number": {"type": "string"},
                "email": {"type": "string", "description": "Operator's email address."},
            },
            "required": ["whatsapp_number", "email"],
        },
    },
    {
        "name": "assign_ticket",
        "description": (
            "Assign a contact's conversation to a team (e.g. 'Support', 'Sales'). "
            "Use this when the user says 'escalate to Support' or 'assign to the sales team'."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "whatsapp_number": {"type": "string"},
                "team_name": {"type": "string", "description": "Team name, e.g. 'Support' or 'Sales'."},
            },
            "required": ["whatsapp_number", "team_name"],
        },
    },
]


def get_tool_names() -> list[str]:
    """Return all tool names — used by the executor to validate plan steps."""
    return [t["name"] for t in TOOLS]


def get_tool_definition(name: str) -> dict:
    """Return a tool definition by name."""
    for tool in TOOLS:
        if tool["name"] == name:
            return tool
    raise KeyError(f"Unknown tool definition: {name}")


def get_required_params(name: str) -> list[str]:
    """Return the list of required top-level parameters for a tool."""
    return list(get_tool_definition(name)["input_schema"].get("required", []))
