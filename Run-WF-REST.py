"""
Run-WF-REST.py

Call the Azure AI Foundry workflow "Segmentation-Demo-WF" via REST API.

Steps:
  1. Authenticate with Azure and obtain a Bearer token.
  2. Create a new conversation (required for workflow agents).
  3. POST to /openai/responses with the agent reference and user input.
  4. Display the workflow response.

Reference:
    https://learn.microsoft.com/en-us/azure/foundry/reference/foundry-project-rest-preview
"""
from __future__ import annotations

import sys

import requests
from azure.identity import AzureCliCredential, DefaultAzureCredential, InteractiveBrowserCredential
from dotenv import load_dotenv
import os

load_dotenv()

# ── Configuration ─────────────────────────────────────────────────────────────
ENDPOINT           = os.getenv("AZURE_AI_FOUNDRY_ENDPOINT", "").strip()
TENANT_ID          = (
    os.getenv("AZURE_OPENAI_TENANT_ID") or os.getenv("AZURE_TENANT_ID") or ""
).strip() or None
AUTH_SCOPE         = os.getenv("AZURE_AUTH_SCOPE", "https://ai.azure.com/.default")
AGENTS_API_VERSION = os.getenv("AGENTS_API_VERSION", "2025-11-15-preview")

WORKFLOW_NAME = "segmentation-recommender-WF"
DEFAULT_INPUT = os.getenv("DEFAULT_WF_INPUT", "")

# ── Auth helpers ──────────────────────────────────────────────────────────────

def _get_token() -> str:
    """Acquire a Bearer token for Azure AI Foundry.

    Resolution order:
      1. AZURE_ACCESS_TOKEN env var (pre-fetched token — bypasses CLI issues)
      2. AzureCliCredential  (requires `az login`)
      3. InteractiveBrowserCredential (browser pop-up fallback)
    """
    raw = os.getenv("AZURE_ACCESS_TOKEN", "").strip()
    if raw:
        print("  Auth: AZURE_ACCESS_TOKEN (env var)")
        return raw
    try:
        credential = (
            AzureCliCredential(tenant_id=TENANT_ID, process_timeout=15)
            if TENANT_ID
            else DefaultAzureCredential()
        )
        token = credential.get_token(AUTH_SCOPE).token
        print("  Auth: AzureCliCredential")
        return token
    except Exception as cli_err:
        print(f"  AzureCliCredential failed ({cli_err}), falling back to browser login...")
        try:
            browser_cred = InteractiveBrowserCredential(tenant_id=TENANT_ID)
            token = browser_cred.get_token(AUTH_SCOPE).token
            print("  Auth: InteractiveBrowserCredential")
            return token
        except Exception as browser_err:
            print(f"ERROR: All auth methods failed.\n  CLI: {cli_err}\n  Browser: {browser_err}")
            print("TIP: Set AZURE_ACCESS_TOKEN in .env with the output of:")
            print(f"  az account get-access-token --resource https://ai.azure.com --tenant {TENANT_ID} --query accessToken -o tsv")
            raise SystemExit(1)


def _headers(token: str) -> dict:
    return {
        "Authorization": f"Bearer {token}",
        "Content-Type": "application/json",
    }

# ── Workflow helpers ──────────────────────────────────────────────────────────

def create_conversation(token: str) -> str:
    """Create a new conversation and return its ID (required for workflow agents)."""
    url  = f"{ENDPOINT}/openai/conversations?api-version={AGENTS_API_VERSION}"
    resp = requests.post(url, headers=_headers(token), json={})
    if not resp.ok:
        print(f"ERROR {resp.status_code} creating conversation:")
        print(resp.text)
        sys.exit(1)
    conversation_id = resp.json().get("id")
    print(f"  Conversation ID : {conversation_id}")
    return conversation_id


def call_workflow_streaming(token: str, conversation_id: str, user_input: str) -> None:
    """
    Invoke the workflow via the Responses API with SSE streaming.

    POST {ENDPOINT}/openai/responses?api-version=...
    {
        "agent":        {"type": "agent_reference", "name": "<workflow>"},
        "conversation": {"id": "<conversation_id>"},
        "input":        "<user message>",
        "stream":       true
    }
    Streams Server-Sent Events and prints text deltas as they arrive.
    """
    import json as _json

    url  = f"{ENDPOINT}/openai/responses?api-version={AGENTS_API_VERSION}"
    body = {
        "agent": {
            "type": "agent_reference",
            "name": WORKFLOW_NAME,
        },
        "conversation": {"id": conversation_id},
        "input": user_input,
        "stream": True,
    }

    print(f"\n  Endpoint  : {ENDPOINT}/openai/responses")
    print(f"  Workflow  : {WORKFLOW_NAME}")
    print(f"  Mode      : streaming\n")
    print("=" * 70)
    print(f"  Workflow Response — {WORKFLOW_NAME}")
    print("=" * 70)

    response_id = "?"
    model       = "?"
    usage: dict = {}

    with requests.post(url, headers=_headers(token), json=body, stream=True) as resp:
        if not resp.ok:
            print(f"ERROR {resp.status_code} from workflow:")
            print(resp.text)
            sys.exit(1)

        for raw_line in resp.iter_lines():
            if not raw_line:
                continue
            line = raw_line.decode("utf-8") if isinstance(raw_line, bytes) else raw_line
            if not line.startswith("data:"):
                continue
            data_str = line[len("data:"):].strip()
            if data_str == "[DONE]":
                break
            try:
                event = _json.loads(data_str)
            except _json.JSONDecodeError:
                continue

            event_type = event.get("type", "")

            if event_type == "response.created":
                resp_obj    = event.get("response", {})
                response_id = resp_obj.get("id", "?")
                model       = resp_obj.get("model", "?")

            elif event_type == "response.output_text.delta":
                print(event.get("delta", ""), end="", flush=True)

            elif event_type == "response.output_item.done":
                if event.get("item", {}).get("type") == "message":
                    print()  # newline after streamed message

            elif event_type == "response.completed":
                usage       = event.get("response", {}).get("usage", {})
                response_id = event.get("response", {}).get("id", response_id)
                model       = event.get("response", {}).get("model", model)

    print(f"\n{'─' * 70}")
    if usage:
        print(
            f"  Tokens — input: {usage.get('input_tokens', '?')}, "
            f"output: {usage.get('output_tokens', '?')}, "
            f"total: {usage.get('total_tokens', '?')}"
        )
    print(f"  Response ID : {response_id}")
    print(f"  Model       : {model}")
    print("=" * 70)

# ── Main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    if not ENDPOINT:
        print("ERROR: AZURE_AI_FOUNDRY_ENDPOINT is not set in .env")
        sys.exit(1)

    if not DEFAULT_INPUT:
        print("ERROR: DEFAULT_WF_INPUT is not set in .env")
        sys.exit(1)

    print("Authenticating ...")
    token = _get_token()

    print(f"\nCreating conversation for workflow '{WORKFLOW_NAME}' ...")
    conversation_id = create_conversation(token)

    print(f"Calling workflow '{WORKFLOW_NAME}' ...")
    call_workflow_streaming(token, conversation_id, DEFAULT_INPUT)


if __name__ == "__main__":
    main()
