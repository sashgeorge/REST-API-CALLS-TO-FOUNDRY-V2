"""
list_agents.py
List all agents (assistants) in an Azure AI Foundry project via REST API.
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

# ── List Agents ───────────────────────────────────────────────────────────────

def list_agents(token: str) -> list[dict]:
    """Fetch all agents from Azure AI Foundry, handling pagination."""
    url = f"{ENDPOINT}/agents?api-version={AGENTS_API_VERSION}&limit=100"
    agents: list[dict] = []

    while url:
        resp = requests.get(url, headers=_headers(token))
        if not resp.ok:
            print(f"ERROR listing agents: {resp.status_code}")
            print(resp.text)
            sys.exit(1)

        data = resp.json()
        page = data.get("data", data) if isinstance(data, dict) else data
        if isinstance(page, list):
            agents.extend(page)

        # Handle cursor-based pagination if present
        has_more = data.get("has_more", False) if isinstance(data, dict) else False
        last_id = agents[-1]["id"] if has_more and agents else None
        if has_more and last_id:
            url = (
                f"{ENDPOINT}/agents?api-version={AGENTS_API_VERSION}"
                f"&limit=100&after={last_id}"
            )
        else:
            url = None

    return agents


def display_agents(agents: list[dict]) -> None:
    """Print a formatted table of agents."""
    if not agents:
        print("No agents found in this Foundry project.")
        return

    col_id   = max(len(a.get("id", "")) for a in agents)
    col_name = max(len(a.get("name", "(unnamed)")) for a in agents)
    col_id   = max(col_id, len("AGENT ID"))
    col_name = max(col_name, len("NAME"))

    header = f"  {'AGENT ID':<{col_id}}  {'NAME':<{col_name}}  MODEL"
    sep    = "  " + "-" * col_id + "  " + "-" * col_name + "  " + "-" * 20

    print(f"\nFound {len(agents)} agent(s) in project: {ENDPOINT}\n")
    print(header)
    print(sep)
    for a in agents:
        print(
            f"  {a.get('id', ''):<{col_id}}"
            f"  {a.get('name', '(unnamed)'):<{col_name}}"
            f"  {a.get('model', '')}"
        )
    print()


# ── Main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    if not ENDPOINT:
        print("ERROR: AZURE_AI_FOUNDRY_ENDPOINT is not set in .env")
        sys.exit(1)

    print("Authenticating ...")
    token = _get_token()
    print("Fetching agents ...")
    agents = list_agents(token)
    display_agents(agents)


if __name__ == "__main__":
    main()
