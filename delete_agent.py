"""
delete_agent.py
Delete a specific agent from an Azure AI Foundry project via REST API.

Usage:
    python delete_agent.py <agent_name>   # pass name as CLI argument
    python delete_agent.py                # omit argument to be prompted

Configuration is read from .env.
"""
from __future__ import annotations

import sys

import requests
from azure.identity import AzureCliCredential, DefaultAzureCredential
from dotenv import load_dotenv
import os

load_dotenv()

# ── Configuration ────────────────────────────────────────────────────────────
ENDPOINT = os.getenv("AZURE_AI_FOUNDRY_ENDPOINT", "").strip()
TENANT_ID = (
    os.getenv("AZURE_OPENAI_TENANT_ID") or os.getenv("AZURE_TENANT_ID") or ""
).strip() or None

# Reference: https://learn.microsoft.com/en-us/azure/foundry/reference/foundry-project-rest-preview
AUTH_SCOPE = os.getenv("AZURE_AUTH_SCOPE", "https://ai.azure.com/.default")
AGENTS_API_VERSION = os.getenv("AGENTS_API_VERSION", "2025-11-15-preview")

# ── Helpers ──────────────────────────────────────────────────────────────────

def _get_token() -> str:
    """Acquire a Bearer token for Azure AI Foundry."""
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

# ── Delete Agent ──────────────────────────────────────────────────────────────

def delete_agent(token: str, agent_name: str) -> None:
    """Delete a single agent by name."""
    url = f"{ENDPOINT}/agents/{agent_name}?api-version={AGENTS_API_VERSION}"

    print(f"Deleting agent '{agent_name}' ...")
    resp = requests.delete(url, headers=_headers(token))

    if resp.status_code == 404:
        print(f"ERROR: Agent '{agent_name}' not found (404).")
        sys.exit(1)

    if not resp.ok:
        print(f"ERROR deleting agent: {resp.status_code}")
        print(resp.text)
        sys.exit(1)

    # Success — response may be empty or a deletion confirmation object
    try:
        result = resp.json()
        deleted_id = result.get("name", agent_name)
        deleted    = result.get("deleted", True)
        print(f"  Agent '{deleted_id}' deleted successfully. (deleted={deleted})")
    except Exception:
        print(f"  Agent '{agent_name}' deleted successfully.")


# ── Main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    if not ENDPOINT:
        print("ERROR: AZURE_AI_FOUNDRY_ENDPOINT is not set in .env")
        sys.exit(1)

    if len(sys.argv) >= 2:
        agent_name = sys.argv[1].strip()
    else:
        agent_name = input("Enter agent name to delete: ").strip()

    if not agent_name:
        print("ERROR: agent name cannot be empty.")
        sys.exit(1)

    print("Authenticating ...")
    token = _get_token()
    delete_agent(token, agent_name)


if __name__ == "__main__":
    main()
