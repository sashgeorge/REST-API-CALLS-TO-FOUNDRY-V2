# Azure AI Foundry — REST API Samples (Python)

A collection of Python scripts that call Azure AI Foundry REST endpoints directly using Bearer token authentication. Includes raw `requests` calls, workflow (multi-agent) invocation with SSE streaming, and agent lifecycle management.

---

## Prerequisites

- Python 3.10+
- `az login` completed for your tenant (or a pre-fetched `AZURE_ACCESS_TOKEN` — see [Authentication](#authentication))
- `.env` file configured (copy `.env.sample` and fill in your values)

### Install dependencies

```bash
python -m venv myvenv
myvenv\Scripts\activate          # Windows
pip install -r requirements.txt
```

### `requirements.txt`
```
requests
azure-identity
python-dotenv
azure-ai-projects
```

---

## Configuration — `.env`

All scripts read from a shared `.env` file. Copy `.env.sample` to `.env` and fill in:

| Variable | Description |
|---|---|
| `AZURE_AI_FOUNDRY_ENDPOINT` | Project-level endpoint: `https://<account>.services.ai.azure.com/api/projects/<project>` |
| `AZURE_TENANT_ID` | Your Azure Entra ID tenant ID |
| `AZURE_AI_FOUNDRY_MODEL` | Default model deployment name (e.g., `gpt-5.1`) |
| `OPPORTUNITY_DATA_AGENT_MODEL` | Agent model deployment name (e.g., `gpt-4.1`) |
| `AZURE_AUTH_SCOPE` | Auth scope for token acquisition (`https://ai.azure.com/.default`) |
| `AGENTS_API_VERSION` | Foundry Agents API version (`2025-11-15-preview`) |
| `DEFAULT_WF_INPUT` | JSON string sent as user input to the workflow scripts |
| `AZURE_ACCESS_TOKEN` | *(Optional)* Pre-fetched Bearer token — bypasses `AzureCliCredential` |

**Reference:** [Microsoft Foundry Project REST Reference (preview)](https://learn.microsoft.com/en-us/azure/foundry/reference/foundry-project-rest-preview)

---

## Scripts

### `ResponsesAPI-REST-CallingModel.py`

> Invokes the **Responses API** directly, without creating an agent object. Demonstrates stateless, multi-turn conversation using `previous_response_id`.

**What it does:**
1. Authenticates with `AzureCliCredential`
2. Calls `POST /openai/responses` with a model name and instructions inline
3. Asks a second question, linking to the first response via `previous_response_id`
4. Prints the full answer and token usage for each turn

**API used:** OpenAI Responses API (via Azure AI Foundry)

| | Value |
|---|---|
| Endpoint | `POST {BASE_URL}/openai/responses` |
| API version | `RESPONSES_API_VERSION` (e.g., `2025-04-01-preview`) |
| Auth scope | `https://ai.azure.com/.default` |

**Run:**
```bash
python ResponsesAPI-REST-CallingModel.py
```

**Reference:**
- [Responses API — Microsoft Foundry REST Reference](https://learn.microsoft.com/en-us/azure/foundry/reference/foundry-project-rest-preview)
- [OpenAI Responses API concepts](https://platform.openai.com/docs/api-reference/responses)

---

### `CreateAgent_run_delete.py`

> Full **Foundry Agents lifecycle** demo — creates a prompt agent, invokes it twice in a multi-turn conversation, then deletes it. Uses the new Foundry Agents API (`/agents` endpoints), not the legacy Assistants API.

**What it does:**
1. Creates a `PromptAgentDefinition` agent via `POST /agents`
2. Invokes the agent via `POST /openai/responses` using an `agent_reference`
3. Asks a follow-up question using `previous_response_id` for conversation continuity
4. Deletes the agent via `DELETE /agents/{name}` (always runs, even on errors)

**API used:** Foundry Agents API + Responses API (invocation)

| | Value |
|---|---|
| Create agent | `POST {ENDPOINT}/agents` |
| Invoke agent | `POST {ENDPOINT}/openai/responses` |
| Delete agent | `DELETE {ENDPOINT}/agents/{name}` |
| API version | `AGENTS_API_VERSION` (`2025-11-15-preview`) |
| Auth scope | `https://ai.azure.com/.default` |

**Agent body schema:**
```json
{
  "name": "weather-demo-agent",
  "definition": {
    "kind": "prompt",
    "model": "gpt-4.1",
    "instructions": "You are a weather assistant..."
  }
}
```

**Run:**
```bash
python CreateAgent_run_delete.py
```

**Reference:**
- [Foundry Project REST Reference — Agents - create agent](https://learn.microsoft.com/en-us/azure/foundry/reference/foundry-project-rest-preview#agents---create-agent)
- [PromptAgentDefinition schema](https://learn.microsoft.com/en-us/azure/foundry/reference/foundry-project-rest-preview#promptagentdefinition)

---

### `list_agents.py`

> Lists all agents in the Foundry project, showing ID, name, and model in a formatted table. Handles pagination automatically.

**What it does:**
1. Calls `GET /agents?limit=100`
2. Follows cursor-based pagination (`has_more` + `after=<last_id>`) to retrieve all pages
3. Prints a table with columns: `#`, `ID`, `Name`, `Model`

**API used:** Foundry Agents API

| | Value |
|---|---|
| Endpoint | `GET {ENDPOINT}/agents` |
| API version | `AGENTS_API_VERSION` (`2025-11-15-preview`) |
| Auth scope | `https://ai.azure.com/.default` |

**Run:**
```bash
python list_agents.py
```

**Reference:**
- [Foundry Project REST Reference — Agents - list agents](https://learn.microsoft.com/en-us/azure/foundry/reference/foundry-project-rest-preview#agents---list-agents)

---

### `delete_agent.py`

> Deletes a single agent from the Foundry project by name. Accepts the name as a CLI argument or prompts interactively.

**What it does:**
1. Accepts agent name as `sys.argv[1]` or prompts `Enter agent name to delete:`
2. Calls `DELETE /agents/{agent_name}`
3. Prints confirmation or a specific error (e.g., 404 not found)

**API used:** Foundry Agents API

| | Value |
|---|---|
| Endpoint | `DELETE {ENDPOINT}/agents/{name}` |
| API version | `AGENTS_API_VERSION` (`2025-11-15-preview`) |
| Auth scope | `https://ai.azure.com/.default` |

**Run:**
```bash
python delete_agent.py my-agent-name   # name as CLI argument
python delete_agent.py                  # prompted interactively
```

**Reference:**
- [Foundry Project REST Reference — Agents - delete agent](https://learn.microsoft.com/en-us/azure/foundry/reference/foundry-project-rest-preview#agents---delete-agent)

---

### `Run-WF-REST.py`

> Calls the **Segmentation Demo Workflow** via raw REST with **SSE streaming output**. All HTTP calls use `requests` directly — no SDK.

**What it does:**
1. Acquires a Bearer token (see [Authentication](#authentication))
2. Creates a new conversation via `POST /openai/conversations` (required for workflow agents)
3. POSTs to `/openai/responses` with `"stream": true` and reads Server-Sent Events line-by-line
4. Prints text deltas to the terminal as they stream, then summarises token usage

**API used:** Foundry Conversations API + Responses API (streaming)

| | Value |
|---|---|
| Create conversation | `POST {ENDPOINT}/openai/conversations` |
| Invoke workflow | `POST {ENDPOINT}/openai/responses` |
| API version | `AGENTS_API_VERSION` (`2025-11-15-preview`) |
| Auth scope | `https://ai.azure.com/.default` |

**Request body (responses):**
```json
{
  "agent":        {"type": "agent_reference", "name": "<workflow-name>"},
  "conversation": {"id": "<conversation_id>"},
  "input":        "<JSON string from DEFAULT_WF_INPUT>",
  "stream":       true
}
```

**SSE event types handled:** `response.created`, `response.output_text.delta`, `response.output_item.done`, `response.completed`

**Run:**
```bash
python Run-WF-REST.py
```

---

### `Run-WF-PythonSDK.py`

> Same workflow invocation as `Run-WF-REST.py` but written as a **flat script** (no helper functions). Uses the same REST calls under the hood. Useful as a minimal, readable reference.

**What it does:**
1. Authenticates and acquires a Bearer token
2. Creates a conversation
3. Streams the workflow response via SSE
4. Prints deltas live and shows token usage at the end

**Run:**
```bash
python Run-WF-PythonSDK.py
```

---

### `call_ecpd_agent.py`

> Calls a **regular (non-workflow) Foundry agent** (`vz-seg-ecpd-agent`) via REST. Does not require a pre-created conversation — workflow agents do, regular agents do not.

**Run:**
```bash
python call_ecpd_agent.py
```

---

## API Architecture Summary

```
Azure AI Foundry Project Endpoint
  https://<account>.services.ai.azure.com/api/projects/<project>
  │
  ├── /openai/conversations      ← Conversations API (required for workflow agents)
  │     api-version: 2025-11-15-preview
  │     POST /openai/conversations   → returns conversation_id
  │
  ├── /openai/responses          ← Responses API (invoke agent or workflow)
  │     api-version: 2025-11-15-preview
  │     POST with stream: true   → Server-Sent Events
  │
  └── /agents                    ← Foundry Agents API (CRUD for prompt agents)
        api-version: 2025-11-15-preview
        ├── POST   /agents            create agent
        ├── GET    /agents            list agents
        └── DELETE /agents/{name}     delete agent
```

> **Note:** The legacy OpenAI Assistants API (`/assistants`, `api-version: v1`) is a separate compatibility layer. Agents created there are **not** visible in the new Azure AI Foundry portal. Always use `/agents` with `api-version: 2025-11-15-preview` for new development.

---

## Authentication

Scripts resolve credentials in this order:

1. **`AZURE_ACCESS_TOKEN` env var** — set a pre-fetched token to bypass `az` subprocess issues (e.g., Windows Store Python sandbox). Get the value with:
   ```powershell
   az account get-access-token --resource https://ai.azure.com --tenant <tenant-id> --query accessToken -o tsv
   ```
   Add to `.env`:
   ```
   AZURE_ACCESS_TOKEN=eyJ...
   ```

2. **`AzureCliCredential`** — requires `az login`. Tries with a 15-second timeout:
   ```bash
   az login --tenant <your-tenant-id>
   ```

3. **`InteractiveBrowserCredential`** — opens a browser window for interactive sign-in as a last resort.

Token is acquired for scope `https://ai.azure.com/.default` and passed as `Authorization: Bearer <token>`.
