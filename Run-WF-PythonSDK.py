
from dotenv import load_dotenv
import os
import sys
import requests
from azure.identity import AzureCliCredential, DefaultAzureCredential, InteractiveBrowserCredential

load_dotenv()

ENDPOINT           = os.getenv("AZURE_AI_FOUNDRY_ENDPOINT", "").strip()
TENANT_ID          = (
    os.getenv("AZURE_OPENAI_TENANT_ID") or os.getenv("AZURE_TENANT_ID") or ""
).strip() or None
AUTH_SCOPE         = os.getenv("AZURE_AUTH_SCOPE", "https://ai.azure.com/.default")
AGENTS_API_VERSION = os.getenv("AGENTS_API_VERSION", "2025-11-15-preview")

WORKFLOW_NAME = "segmentation-recommender-WF"
USER_INPUT    = os.getenv("DEFAULT_WF_INPUT", "")

if not ENDPOINT:
    print("ERROR: AZURE_AI_FOUNDRY_ENDPOINT is not set in .env")
    sys.exit(1)

# 1. Authenticate
# Option A: provide a pre-fetched token via AZURE_ACCESS_TOKEN env var to bypass CLI auth issues
token = os.getenv("AZURE_ACCESS_TOKEN", "").strip()
if not token:
    try:
        credential = (
            AzureCliCredential(tenant_id=TENANT_ID, process_timeout=15)
            if TENANT_ID
            else DefaultAzureCredential()
        )
        token = credential.get_token(AUTH_SCOPE).token
        print("  Auth: AzureCliCredential")
    except Exception as cli_err:
        print(f"  AzureCliCredential failed ({cli_err}), falling back to browser login...")
        try:
            browser_cred = InteractiveBrowserCredential(tenant_id=TENANT_ID)
            token = browser_cred.get_token(AUTH_SCOPE).token
            print("  Auth: InteractiveBrowserCredential")
        except Exception as browser_err:
            print(f"ERROR: All auth methods failed.\n  CLI: {cli_err}\n  Browser: {browser_err}")
            print("TIP: Set AZURE_ACCESS_TOKEN in .env with the output of:")
            print(f"  az account get-access-token --resource https://ai.azure.com --tenant {TENANT_ID} --query accessToken -o tsv")
            sys.exit(1)
else:
    print("  Auth: AZURE_ACCESS_TOKEN (env var)")
headers = {
    "Authorization": f"Bearer {token}",
    "Content-Type": "application/json",
}

# 2. Create a conversation first (required for workflow agents)
conv_url  = f"{ENDPOINT}/openai/conversations?api-version={AGENTS_API_VERSION}"
conv_resp = requests.post(conv_url, headers=headers, json={})
if not conv_resp.ok:
    print(f"ERROR {conv_resp.status_code} creating conversation:")
    print(conv_resp.text)
    sys.exit(1)
conversation_id = conv_resp.json().get("id")
print(f"  Conversation ID: {conversation_id}")

# 3. Call the workflow via the Responses API with SSE streaming
import json as _json

url  = f"{ENDPOINT}/openai/responses?api-version={AGENTS_API_VERSION}"
body = {
    "agent": {
        "type": "agent_reference",
        "name": WORKFLOW_NAME,
    },
    "conversation": {"id": conversation_id},
    "input": USER_INPUT,
    "stream": True,
}

print(f"\nCalling workflow '{WORKFLOW_NAME}' (streaming) ...")
print("=" * 70)
print(f"  Workflow Response — {WORKFLOW_NAME}")
print("=" * 70)

response_id = "?"
model       = "?"
usage: dict = {}

with requests.post(url, headers=headers, json=body, stream=True) as resp:
    if not resp.ok:
        print(f"ERROR {resp.status_code}:")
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
