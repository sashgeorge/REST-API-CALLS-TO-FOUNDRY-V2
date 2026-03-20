from __future__ import annotations

import sys

import requests
from azure.identity import AzureCliCredential, DefaultAzureCredential
from dotenv import load_dotenv
import os

load_dotenv()

# ── Configuration ────────────────────────────────────────────────────────────
ENDPOINT = os.getenv("AZURE_AI_FOUNDRY_ENDPOINT", "")          # project-level
BASE_URL = ENDPOINT.split("/api/projects")[0] if "/api/projects" in ENDPOINT else ENDPOINT
TENANT_ID = (
    os.getenv("AZURE_OPENAI_TENANT_ID") or os.getenv("AZURE_TENANT_ID") or ""
).strip() or None

MODEL = os.getenv("OPPORTUNITY_DATA_AGENT_MODEL", "gpt-4.1-mini")
# Reference: https://learn.microsoft.com/en-us/azure/foundry/reference/foundry-project-rest-preview
AUTH_SCOPE = os.getenv("AZURE_AUTH_SCOPE", "https://ai.azure.com/.default")
RESPONSES_API_VERSION = os.getenv("RESPONSES_API_VERSION", "2025-04-01-preview")
AGENT_INSTRUCTIONS = (
    "You are a knowledgeable weather assistant. "
    "Provide detailed, well-structured weather information including temperature ranges, "
    "precipitation, humidity, and any relevant seasonal notes."
)
QUESTION_1 = "Weather in Dallas TX in May 2025?"
QUESTION_2 = "What was the weather in Boston in March 2025?"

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

# ── Call Responses API via REST ──────────────────────────────────────────────

def call_responses_api(
    token: str,
    question: str,
    previous_response_id: str | None = None,
) -> dict:
    """
    Call the Azure OpenAI Responses API.

    Args:
        token: Bearer token.
        question: The user question to ask.
        previous_response_id: If provided, continues the same conversation.

    Returns:
        Full response JSON.
    """
    url = f"{BASE_URL}/openai/responses?api-version={RESPONSES_API_VERSION}"
    body: dict = {
        "model": MODEL,
        "instructions": AGENT_INSTRUCTIONS,
        "input": question,
    }
    if previous_response_id:
        body["previous_response_id"] = previous_response_id

    print(f"\nCalling Responses API ...")
    print(f"  Endpoint : {BASE_URL}/openai/responses")
    print(f"  Model    : {MODEL}")
    print(f"  Question : {question}")
    if previous_response_id:
        print(f"  Continuing conversation: {previous_response_id}")
    print()

    resp = requests.post(url, headers=_headers(token), json=body)

    if not resp.ok:
        print(f"ERROR from Responses API: {resp.status_code}")
        print(resp.text)
        sys.exit(1)

    return resp.json()

def display_result(result: dict, label: str = "RESPONSE") -> None:
    """Pretty-print a Responses API result."""
    print("=" * 60)
    print(f"  {label}")
    print("=" * 60)

    for item in result.get("output", []):
        if item.get("type") == "message":
            for content_block in item.get("content", []):
                if content_block.get("type") == "output_text":
                    print(content_block.get("text", ""))

    usage = result.get("usage", {})
    if usage:
        print(f"\n{'─' * 60}")
        print(f"  Tokens — input: {usage.get('input_tokens', '?')}, "
              f"output: {usage.get('output_tokens', '?')}, "
              f"total: {usage.get('total_tokens', '?')}")

    print(f"  Response ID: {result.get('id', '?')}")
    print(f"  Model: {result.get('model', '?')}")
    print("=" * 60)

# ── Main ─────────────────────────────────────────────────────────────────────

def main() -> None:
    if not ENDPOINT:
        print("ERROR: AZURE_AI_FOUNDRY_ENDPOINT is not set in .env")
        sys.exit(1)

    token = _get_token()

    # First question
    result1 = call_responses_api(token, QUESTION_1)
    display_result(result1, "RESPONSE 1")

    # Follow-up question (same conversation via previous_response_id)
    response_id = result1.get("id")
    result2 = call_responses_api(token, QUESTION_2, previous_response_id=response_id)
    display_result(result2, "RESPONSE 2 (same conversation)")

if __name__ == "__main__":
    main()
