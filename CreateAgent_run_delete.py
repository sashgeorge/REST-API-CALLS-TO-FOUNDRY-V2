"""
agent_run_delete.py

Demonstrates the full Foundry Agents lifecycle via REST API:
  1. Create a prompt agent  (POST   /agents)
  2. Ask two questions using the Responses API with an agent reference
  3. Delete the agent       (DELETE /agents/{name})

Reference:
  https://learn.microsoft.com/en-us/azure/foundry/reference/foundry-project-rest-preview

Key schema (CreateAgentRequest):
  {
    "name":        "<agent-name>",          # required, at top level
    "definition": {                          # required
      "kind":         "prompt",             # AgentDefinition discriminator
      "model":        "<deployment-name>",  # required for PromptAgentDefinition
      "instructions": "<system-prompt>"     # optional
    }
  }

Invocation pattern:
  POST {endpoint}/openai/responses
  {
    "agent": {"type": "agent_reference", "name": "<agent-name>"},
    "input": "<user message>",
    ["previous_response_id": "<id>"]        # for multi-turn
  }

Configuration is read from .env.
Auth helpers are consistent with ResponsesAPI-REST.py.
"""
from __future__ import annotations

import sys

import requests
from azure.identity import AzureCliCredential, DefaultAzureCredential
from dotenv import load_dotenv
import os

load_dotenv()

# ── Configuration ────────────────────────────────────────────────────────────
ENDPOINT = os.getenv("AZURE_AI_FOUNDRY_ENDPOINT", "").strip()  # project-level
TENANT_ID = (
    os.getenv("AZURE_OPENAI_TENANT_ID") or os.getenv("AZURE_TENANT_ID") or ""
).strip() or None

MODEL              = os.getenv("OPPORTUNITY_DATA_AGENT_MODEL", "gpt-4.1")
AUTH_SCOPE         = os.getenv("AZURE_AUTH_SCOPE",    "https://ai.azure.com/.default")
AGENTS_API_VERSION = os.getenv("AGENTS_API_VERSION",  "2025-11-15-preview")

AGENT_NAME = "weather-demo-agent1"
AGENT_INSTRUCTIONS = (
    "You are a knowledgeable weather assistant. "
    "Provide detailed, well-structured weather information including temperature ranges, "
    "precipitation, humidity, and any relevant seasonal notes."
)
QUESTION_1 = "Weather in Dallas TX in May 2025?"
QUESTION_2 = "What was the weather in Boston in March 2025?"

# ── Auth helpers ─────────────────────────────────────────────────────────────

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

# ── Foundry Agents REST wrappers ─────────────────────────────────────────────

def create_agent(token: str) -> str:
    """
    POST /agents — create a PromptAgentDefinition and return its name.

    The CreateAgentRequest requires:
      - name       (top-level, string)
      - definition (top-level, object)
          kind         = "prompt"          (AgentDefinition discriminator)
          model        = deployment name   (required for PromptAgentDefinition)
          instructions = system prompt     (optional)
    """
    url = f"{ENDPOINT}/agents?api-version={AGENTS_API_VERSION}"
    body = {
        "name": AGENT_NAME,
        "definition": {
            "kind": "prompt",
            "model": MODEL,
            "instructions": AGENT_INSTRUCTIONS,
        },
    }
    resp = requests.post(url, headers=_headers(token), json=body)
    if not resp.ok:
        print(f"ERROR creating agent: {resp.status_code}")
        print(resp.text)
        sys.exit(1)
    data = resp.json()
    agent_name = data.get("name", AGENT_NAME)
    print(f"[+] Agent created  : {agent_name}  (id={data.get('id', '?')})")
    return agent_name


def call_agent(
    token: str,
    question: str,
    agent_name: str,
    previous_response_id: str | None = None,
) -> dict:
    """
    POST /openai/responses — invoke the agent via the Responses API.

    Uses the project-level endpoint so the service can resolve the agent reference.
    For multi-turn conversations pass previous_response_id from the prior call.
    """
    url = f"{ENDPOINT}/openai/responses?api-version={AGENTS_API_VERSION}"
    body: dict = {
        "agent": {
            "type": "agent_reference",
            "name": agent_name,
        },
        "input": question,
    }
    if previous_response_id:
        body["previous_response_id"] = previous_response_id

    resp = requests.post(url, headers=_headers(token), json=body)
    if not resp.ok:
        print(f"ERROR calling agent: {resp.status_code}")
        print(resp.text)
        sys.exit(1)
    return resp.json()


def delete_agent(token: str, agent_name: str) -> None:
    """DELETE /agents/{agent_name} — remove the agent by name."""
    url = f"{ENDPOINT}/agents/{agent_name}?api-version={AGENTS_API_VERSION}"
    resp = requests.delete(url, headers=_headers(token))
    if not resp.ok:
        print(f"ERROR deleting agent: {resp.status_code}")
        print(resp.text)
        return
    print(f"[-] Agent deleted  : {agent_name}")


# ── Display helper ────────────────────────────────────────────────────────────

def display_result(result: dict, question: str, label: str) -> None:
    print()
    print("=" * 60)
    print(f"  {label}")
    print("=" * 60)
    print(f"  Q: {question}")
    print()
    for item in result.get("output", []):
        if item.get("type") == "message" and item.get("role") == "assistant":
            for block in item.get("content", []):
                if block.get("type") == "output_text":
                    print(block.get("text", ""))
    usage = result.get("usage", {})
    if usage:
        print(f"\n{'─' * 60}")
        print(
            f"  Tokens — input: {usage.get('input_tokens', '?')}, "
            f"output: {usage.get('output_tokens', '?')}, "
            f"total: {usage.get('total_tokens', '?')}"
        )
    print(f"  Response ID: {result.get('id', '?')}")
    print("=" * 60)


# ── Main ─────────────────────────────────────────────────────────────────────

def main() -> None:
    if not ENDPOINT:
        print("ERROR: AZURE_AI_FOUNDRY_ENDPOINT is not set in .env")
        sys.exit(1)

    token = _get_token()

    # 1. Create agent
    agent_name = create_agent(token)

    try:
        # 2a. First question
        print(f"\n[>] Q1: {QUESTION_1}")
        result1 = call_agent(token, QUESTION_1, agent_name)
        display_result(result1, QUESTION_1, "RESPONSE 1")

        # 2b. Follow-up question (multi-turn via previous_response_id)
        print(f"\n[>] Q2: {QUESTION_2}")
        result2 = call_agent(
            token, QUESTION_2, agent_name,
            previous_response_id=result1.get("id"),
        )
        display_result(result2, QUESTION_2, "RESPONSE 2")

    finally:
        # 3. Always delete the agent
        print()
        delete_agent(token, agent_name)
        print("\n[✓] Done.")


if __name__ == "__main__":
    main()
