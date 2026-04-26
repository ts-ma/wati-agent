# WATI Agent

WATI Agent is a Python CLI that converts natural-language WhatsApp operations into a validated, stateful execution plan for the WATI API. It separates reasoning, execution, and transport so a user can describe a workflow such as "find VIP contacts and send a renewal template" and the agent can preview or run the required WATI actions in sequence.

The repository is structured as a small MVP for an AI operations assistant: the planner uses an LLM to map intent to tool calls, the executor resolves dependencies between steps at runtime, and the WATI client layer can be swapped between a live API client and a realistic in-memory mock.

## Project Purpose

This project appears to target a common operational gap in WhatsApp CRM tooling: business users think in workflows, while APIs require exact endpoints, parameters, and ordering. Based on code, the goal is to bridge:

`natural language instruction -> execution plan -> WATI API calls`

The implementation is optimized for:

- Turning free text into concrete WATI actions.
- Previewing plans safely before execution.
- Executing multi-step workflows where later steps depend on earlier results.
- Supporting both demo mode (`USE_MOCK=true`) and live WATI mode.

## Tech Stack

- Python 3.11+ (from [pyproject.toml](/wati-agent/pyproject.toml:1))
- `pydantic` for typed plan/result models
- `httpx` for LLM and WATI HTTP requests
- `python-dotenv` for environment-based configuration
- `rich` for CLI plan previews and execution output
- `pytest` and `pytest-asyncio` for test coverage
- Gemini or SiliconFlow as the planner LLM provider

## Core Features

- Natural-language planning
  The planner in [agent/planner.py]/wati-agent/agent/planner.py:1) prompts an LLM to return JSON plans using only the supported WATI tools.

- Stateful multi-step execution
  Steps can reference previous results with expressions like `{{ steps.lookup_contact.result.wAid }}`, allowing later actions to consume earlier outputs.

- Batch fan-out with `foreach`
  A single plan step can expand across a contact list, for example sending the same template to every VIP contact.

- Risk-aware execution
  Medium- and high-risk write actions require confirmation unless `--auto-confirm` is used.

- Dry-run mode
  The CLI can preview the plan without making API calls.

- Mock and live execution backends
  The executor talks only to the `WatiClient` interface, so the same plan can run against [wati/mock_client.py](/wati-agent/wati/mock_client.py:1) or [wati/client.py](/wati-agent/wati/client.py:1).

- Missing-parameter recovery
  If a required parameter is missing at execution time, the executor can prompt for it interactively.

- Retry handling for rate limits
  Both the executor and the live WATI client include retry logic for HTTP 429 responses.

## Architecture Overview

```text
+------------------+
| User instruction |
+---------+--------+
          |
          v
+------------------------+
| CLI (agent/cli.py)     |
| - parse args           |
| - call planner         |
| - create client        |
| - call executor        |
+-----------+------------+
            |
            v
+------------------------+
| Planner (agent/planner)|
| - tool catalog prompt  |
| - few-shot examples    |
| - JSON validation      |
| - risk normalization   |
+-----------+------------+
            |
            v
+------------------------+
| ExecutionPlan          |
| - ordered steps        |
| - ids                  |
| - params               |
| - foreach              |
| - risk                 |
+-----------+------------+
            |
            v
+------------------------+
| Executor               |
| (agent/executor.py)    |
| - explain plan         |
| - resolve refs         |
| - foreach expansion    |
| - confirm writes       |
| - retry failures       |
| - persist state        |
+-----------+------------+
            |
            v
+------------------------+
| WatiClient interface   |
+-----------+------------+
            |
    +-------+-------+
    |               |
    v               v
+-----------+   +----------------+
| MockWati  |   | RealWatiClient |
| Client    |   | httpx -> WATI  |
+-----------+   +----------------+
```

## Key Modules

- [agent/cli.py](/wati-agent/agent/cli.py:1)
  Entry point for `wati天舒/项目-agent`. Parses `instruction`, `--dry-run`, and `--auto-confirm`.

- [agent/planner.py](/wati-agent/agent/planner.py:1)
  Owns prompt design, provider selection, mock-plan fallback, plan parsing, step ID normalization, and risk classification.

- [agent/executor.py](/wati-agent/agent/executor.py:1)
  Runs the plan, resolves `{{ ... }}` expressions, expands `foreach`, prompts for missing params, gates risky actions, retries 429s, and stores runtime state.

- [agent/models.py](/wati-agent/agent/models.py:1)
  Defines the typed boundary between planner output and executor input: `ExecutionPlan`, `PlanStep`, `ExecutionResult`, and related enums/models.

- [agent/tools.py](/wati-agent/agent/tools.py:1)
  Declares the planner-visible tool catalog and JSON-schema-like parameter definitions.

- [agent/client.py](/wati-agent/agent/client.py:1)
  Chooses the mock or live WATI implementation based on environment variables.

- [wati/client.py](/wati-agent/wati/client.py:1)
  Defines the abstract WATI interface plus the real HTTP implementation.

- [wati/mock_client.py](/wati-agent/wati/mock_client.py:1)
  Provides deterministic seed data for contacts, templates, and operators so the agent can be demoed without external dependencies.

- [tests](/wati-agent/tests:1)
  Covers models, planner parsing, mock planner fallback, executor behavior, CLI wiring, and client selection.

## Supported WATI Operations

Based on [agent/tools.py](/wati-agent/agent/tools.py:1), the agent currently supports:

- Contacts: `get_contacts`, `get_contact_info`, `add_contact`, `update_contact_attributes`
- Tags: `add_tag`, `remove_tag`
- Messages: `send_session_message`, `send_template_message`
- Templates: `get_message_templates`
- Broadcasts: `send_broadcast_to_segment`
- Operators and tickets: `get_operators`, `assign_operator`, `assign_ticket`

## How It Works

1. The CLI receives a natural-language instruction.
2. The planner builds a tool-aware prompt and asks the configured LLM to return a JSON execution plan.
3. The planner validates the response, enforces allowed tools, generates stable step IDs if needed, and normalizes risk.
4. The executor prints a readable plan preview.
5. Each step is resolved at runtime:
   - plain params are passed through
   - `{{ steps.some_step.result.field }}` pulls data from prior results
   - `foreach` expands one logical step into many executions
6. Risky steps require confirmation unless auto-confirm is enabled.
7. The executor stores per-step state and continues or stops based on step outcome and `continue_on_error`.
8. The CLI exits with a non-zero code if execution contains failures.

### Example Plan Shape

```json
{
  "summary": "Fetch VIP contacts and send renewal_reminder to each contact",
  "steps": [
    {
      "id": "load_templates",
      "tool": "get_message_templates",
      "params": {},
      "description": "Verify that renewal_reminder exists",
      "risk": "low"
    },
    {
      "id": "load_vip_contacts",
      "tool": "get_contacts",
      "params": { "tag": "VIP" },
      "description": "Fetch VIP contacts",
      "risk": "low"
    },
    {
      "id": "send_renewal",
      "tool": "send_template_message",
      "foreach": "{{ steps.load_vip_contacts.result }}",
      "continue_on_error": true,
      "params": {
        "whatsapp_number": "{{ item.wAid }}",
        "template_name": "renewal_reminder",
        "broadcast_name": "vip_renewal_batch",
        "parameters": [
          { "name": "body_1", "value": "{{ item.fullName }}" }
        ]
      },
      "description": "Send the template to each VIP contact",
      "risk": "medium"
    }
  ]
}
```

## Installation

Assumed based on code: this is a standard Python package installed from source via `pyproject.toml`.

```bash
python -m venv .venv
```

Activate the environment:

```bash
# macOS / Linux
source .venv/bin/activate

# Windows PowerShell
.venv\Scripts\Activate.ps1
```

Install the project:

```bash
pip install -e ".[dev]"
```

Copy environment variables:

```bash
cp .env.example .env
```

On Windows, use:

```powershell
Copy-Item .env.example .env
```

## Configuration

Environment variables from [.env.example](/wati-agent/.env.example:1):

### Planner

- `PLANNER_PROVIDER=gemini` or `siliconflow`
- `GEMINI_API_KEY`
- `GEMINI_BASE_URL`
- `GEMINI_MODEL`
- `GEMINI_TIMEOUT_SECONDS`
- `SILICONFLOW_API_KEY`
- `SILICONFLOW_BASE_URL`
- `SILICONFLOW_MODEL`
- `SILICONFLOW_TIMEOUT_SECONDS`

### WATI backend

- `USE_MOCK=true` for demo mode
- `USE_MOCK=false` plus `WATI_TENANT_ID` and `WATI_TOKEN` for live execution

## Usage

Run via the installed console script:

```bash
wati-agent "Find all contacts tagged VIP and send them the renewal_reminder template with their name filled in." --dry-run
```

Or run the module directly:

```bash
python -m agent.cli "Escalate 6281234567890 to Support and tag the contact as escalated." --auto-confirm
```

### Useful flags

- `--dry-run`: preview the plan without making API calls
- `--auto-confirm`: skip confirmation prompts for medium/high-risk actions

## API / Integration Examples

This repository does not expose its own HTTP API. Assumed based on code, its integration surfaces are the CLI, the planner output format, and the `WatiClient` interface.

### Example 1: CLI instruction

```bash
wati-agent "Send the flash_sale template to the Jakarta contacts segment."
```

### Example 2: WatiClient method shape

```python
await client.send_template_message(
    whatsapp_number="6281111111111",
    template_name="renewal_reminder",
    broadcast_name="vip_renewal_batch",
    parameters=[{"name": "body_1", "value": "Andi Santoso"}],
)
```

### Example 3: Stateful reference in a plan

```json
{
  "id": "assign_support_ticket",
  "tool": "assign_ticket",
  "params": {
    "whatsapp_number": "{{ steps.lookup_contact.result.wAid }}",
    "team_name": "Support"
  }
}
```

## Project Structure

```text
wati-agent/
|-- agent/
|   |-- cli.py           # CLI entrypoint
|   |-- client.py        # mock/live client selection
|   |-- executor.py      # runtime orchestration and stateful execution
|   |-- models.py        # typed plan/result models
|   |-- planner.py       # LLM planning and plan validation
|   `-- tools.py         # tool catalog exposed to the planner
|-- wati/
|   |-- client.py        # abstract WATI interface + live HTTP client
|   `-- mock_client.py   # mock WATI backend with seed data
|-- tests/
|   |-- test_step1_step2.py
|   |-- test_step3_planner.py
|   |-- test_step4_executor.py
|   |-- test_cli.py
|   `-- test_client_factory.py
|-- .env.example
`-- pyproject.toml
```

## Design Decisions / Technical Highlights

- Strict planner-to-executor contract
  The planner outputs structured `ExecutionPlan` data instead of calling APIs directly. This keeps reasoning and side effects separate.

- Tool-constrained prompting
  The planner prompt includes an explicit tool catalog and domain-specific rules such as "fetch templates before template sends" to reduce invalid plans.

- Stateful execution instead of static sequencing
  Step IDs, runtime state, and expression resolution make the system flexible enough for real multi-step workflows.

- Swappable transport layer
  The executor depends only on `WatiClient`, making the code easy to test and safe to demo offline.

- Human-in-the-loop safety
  Risk levels, dry-run previews, and confirmation prompts show good product judgment for write-heavy automation.

- Graceful degradation
  Missing info and missing required params are surfaced explicitly instead of being silently guessed.

## Testing

The test suite covers:

- Pydantic model defaults and counters
- Mock WATI data behavior
- Tool catalog completeness
- Plan parsing and validation
- Mock planner fallbacks
- Stateful references and `foreach`
- Error handling, retry logic, and risk gating
- CLI entrypoint wiring
- Client factory behavior

Assumed based on code: run tests with:

```bash
pytest -q
```

In the current local shell session used to inspect this repository, `python` and `pytest` were not available on `PATH`, so I could not verify the suite from this environment even though the repository includes tests.

## Limitations

- Arbitrary instructions still require a configured LLM provider, even when `USE_MOCK=true`.
- Mock planning fallback only recognizes a small set of seeded demo instructions.
- The project is a CLI agent, not a long-running service or chat UI.
- Validation is mostly structural; deeper business validation such as checking segment existence or template schema compatibility is limited.
- `MISSING_INFO` currently exits instead of continuing as a multi-turn conversation.

## Submission Support

The assignment-specific demo guidance, write-up, build notes, and trade-offs are captured in [SUBMISSION_NOTES.md](/wati-agent/SUBMISSION_NOTES.md:1).
