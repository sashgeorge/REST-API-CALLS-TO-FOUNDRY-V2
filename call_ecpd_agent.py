"""
call_ecpd_agent.py

Call the existing Azure AI Foundry agent "vz-seg-ecpd-agent" via REST API.

Usage:
    python call_ecpd_agent.py              # prompted for company name
    python call_ecpd_agent.py "Verizon"    # pass company name as CLI argument

If no company name is entered (or an empty string), defaults to "Ameresco Inc".

Reference:
    https://learn.microsoft.com/en-us/azure/foundry/reference/foundry-project-rest-preview
"""
from __future__ import annotations

import sys

import requests
from azure.identity import AzureCliCredential, DefaultAzureCredential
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

AGENT_NAME         = "vz-seg-ecpd-agent"
# AGENT_NAME = "Segmentation-Demo-WF"
DEFAULT_COMPANY    = "Ameresco Inc"

# ── Auth helpers ──────────────────────────────────────────────────────────────

def _get_token() -> str:
    try:
        credential = (
            AzureCliCredential(tenant_id=TENANT_ID)
            if TENANT_ID
            else DefaultAzureCredential()
        )
    except Exception:
        credential = DefaultAzureCredential()
    return credential.get_token(AUTH_SCOPE).token


def _headers(token: str) -> dict:
    return {
        "Authorization": f"Bearer {token}",
        "Content-Type": "application/json",
    }

# ── Call Agent ────────────────────────────────────────────────────────────────

def call_ecpd_agent(token: str, company_name: str, previous_response_id: str | None = None) -> dict:
    """
    Invoke vz-seg-ecpd-agent via the Responses API.

    POST {ENDPOINT}/openai/responses
    {
        "agent": {"type": "agent_reference", "name": "vz-seg-ecpd-agent"},
        "input": "<user message>"
    }
    """
    url  = f"{ENDPOINT}/openai/responses?api-version={AGENTS_API_VERSION}"
    body: dict = {
        "agent": {
            "type": "agent_reference",
            "name": AGENT_NAME,
        },
        "input": f"Provide the ECPD/company profile and key information for company: {company_name}",
    }
    if previous_response_id:
        body["previous_response_id"] = previous_response_id

    print(f"\nCalling agent '{AGENT_NAME}' for company: {company_name} ...")
    print(f"  Endpoint : {ENDPOINT}/openai/responses")
    print(f"  Agent    : {AGENT_NAME}\n")

    resp = requests.post(url, headers=_headers(token), json=body)

    if not resp.ok:
        print(f"ERROR {resp.status_code} from agent:")
        print(resp.text)
        sys.exit(1)

    return resp.json()

# ── Display helper ────────────────────────────────────────────────────────────

def display_result(result: dict, company_name: str) -> None:
    print("=" * 70)
    print(f"  ECPD Agent Response — {company_name}")
    print("=" * 70)

    for item in result.get("output", []):
        if item.get("type") == "message":
            for block in item.get("content", []):
                if block.get("type") == "output_text":
                    print(block.get("text", ""))

    usage = result.get("usage", {})
    if usage:
        print(f"\n{'─' * 70}")
        print(
            f"  Tokens — input: {usage.get('input_tokens', '?')}, "
            f"output: {usage.get('output_tokens', '?')}, "
            f"total: {usage.get('total_tokens', '?')}"
        )
    print(f"  Response ID : {result.get('id', '?')}")
    print(f"  Model       : {result.get('model', '?')}")
    print("=" * 70)

# ── Main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    if not ENDPOINT:
        print("ERROR: AZURE_AI_FOUNDRY_ENDPOINT is not set in .env")
        sys.exit(1)

    # Resolve company name: CLI arg → interactive prompt → default
    if len(sys.argv) >= 2:
        company_name = " ".join(sys.argv[1:]).strip()
    else:
        company_name = input(f"Enter company name [{DEFAULT_COMPANY}]: ").strip()

    if not company_name:
        company_name = DEFAULT_COMPANY
        print(f"  (using default: {DEFAULT_COMPANY})")

    print("\nAuthenticating ...")
    token = _get_token()

    result = call_ecpd_agent(token, company_name)
    display_result(result, company_name)


if __name__ == "__main__":
    main()
