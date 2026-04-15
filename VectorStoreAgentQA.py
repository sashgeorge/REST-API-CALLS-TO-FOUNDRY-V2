"""
VectorStoreAgentQA.py

End-to-end RAG demo via Azure AI Foundry REST APIs:
  1. Create a vector store
  2. Upload all files from tpd-data/ and attach them to the vector store
  3. Poll until the vector store finishes processing
  4. Create a prompt agent with a file_search tool pointing at the vector store
  5. Interactive Q&A loop — answers are streamed by default; use --no-stream to disable
  6. Cleanup: delete the agent, vector store, and uploaded files on exit

Reference:
  https://learn.microsoft.com/en-us/azure/foundry/reference/foundry-project-rest-preview

Configuration is read from .env (same keys as the rest of this project).
"""
from __future__ import annotations

import argparse
import json
import mimetypes
import os
import re
import sys
import time
from pathlib import Path

import requests
from azure.identity import (
    AzureCliCredential,
    DefaultAzureCredential,
    InteractiveBrowserCredential,
)
from dotenv import load_dotenv

load_dotenv()

# ── Configuration ─────────────────────────────────────────────────────────────
ENDPOINT = os.getenv("AZURE_AI_FOUNDRY_ENDPOINT", "").strip()
TENANT_ID = (
    os.getenv("AZURE_OPENAI_TENANT_ID") or os.getenv("AZURE_TENANT_ID") or ""
).strip() or None

MODEL              = os.getenv("OPPORTUNITY_DATA_AGENT_MODEL", "gpt-4.1")
AUTH_SCOPE         = os.getenv("AZURE_AUTH_SCOPE",    "https://ai.azure.com/.default")
AGENTS_API_VERSION = os.getenv("AGENTS_API_VERSION",  "2025-11-15-preview")

TPD_DATA_DIR       = Path(__file__).parent / "tpd-data"
VECTOR_STORE_NAME  = "tpd-vector-store"
AGENT_NAME         = "tpd-qa-agent"
AGENT_INSTRUCTIONS = (
    "You are a helpful document Q&A assistant. "
    "Use the file_search tool to look up information from the uploaded documents before answering. "
    "Answer based on what the documents say. "
    "When you answer, cite the document name and the relevant section so the user knows where the information came from. "
    "If the documents do not contain enough information to answer, say: "
    "'I don't know — the answer was not found in the provided documents.'"
)

# ── Auth helpers ──────────────────────────────────────────────────────────────

def _get_token() -> str:
    """Acquire a Bearer token for Azure AI Foundry.

    Resolution order:
      1. AZURE_ACCESS_TOKEN env var  (pre-fetched token — bypasses CLI issues)
      2. AzureCliCredential          (requires `az login`)
      3. InteractiveBrowserCredential (browser pop-up fallback)
    """
    raw = os.getenv("AZURE_ACCESS_TOKEN", "").strip()
    if raw:
        return raw

    try:
        credential = (
            AzureCliCredential(tenant_id=TENANT_ID, process_timeout=15)
            if TENANT_ID
            else DefaultAzureCredential()
        )
        return credential.get_token(AUTH_SCOPE).token
    except Exception as cli_err:
        print(f"  AzureCliCredential failed ({cli_err}), falling back to browser login...")
        try:
            browser_cred = InteractiveBrowserCredential(tenant_id=TENANT_ID)
            return browser_cred.get_token(AUTH_SCOPE).token
        except Exception as browser_err:
            print(
                f"ERROR: All auth methods failed.\n"
                f"  CLI:     {cli_err}\n"
                f"  Browser: {browser_err}\n"
                f"TIP: Set AZURE_ACCESS_TOKEN in .env with:\n"
                f"  az account get-access-token --resource https://ai.azure.com "
                f"--tenant {TENANT_ID} --query accessToken -o tsv"
            )
            raise SystemExit(1)


def _json_headers(token: str) -> dict:
    return {
        "Authorization": f"Bearer {token}",
        "Content-Type": "application/json",
    }


def _auth_only_headers(token: str) -> dict:
    """Bearer-only headers — used for multipart file uploads (no Content-Type)."""
    return {"Authorization": f"Bearer {token}"}


# ── Vector Store ──────────────────────────────────────────────────────────────

def create_vector_store(token: str) -> str:
    """POST /openai/vector_stores — create a vector store and return its ID."""
    url = f"{ENDPOINT}/openai/vector_stores?api-version={AGENTS_API_VERSION}"
    body = {
        "name": VECTOR_STORE_NAME,
        "expires_after": {"anchor": "last_active_at", "days": 7},
    }
    resp = requests.post(url, headers=_json_headers(token), json=body)
    if not resp.ok:
        print(f"ERROR creating vector store: {resp.status_code}\n{resp.text}")
        raise SystemExit(1)
    vs_id = resp.json()["id"]
    print(f"[+] Vector store created : {vs_id}")
    return vs_id


def _safe_filename(name: str) -> str:
    """Return a filename safe for multipart upload (ASCII, no special chars)."""
    # Keep alphanumerics, dots, underscores, hyphens; collapse runs of others to _
    safe = re.sub(r"[^A-Za-z0-9._-]+", "_", name)
    # Collapse multiple consecutive underscores
    safe = re.sub(r"_+", "_", safe).strip("_")
    # Preserve the original extension
    original_ext = Path(name).suffix
    if original_ext and not safe.endswith(original_ext):
        safe = Path(safe).stem + original_ext
    return safe


def upload_file(token: str, file_path: Path) -> str | None:
    """POST /openai/files (multipart) — upload a file and return its file ID.

    Returns None and prints a warning if the upload fails (non-fatal).
    """
    url = f"{ENDPOINT}/openai/files?api-version={AGENTS_API_VERSION}"
    safe_name = _safe_filename(file_path.name)
    mime_type, _ = mimetypes.guess_type(file_path.name)
    mime_type = mime_type or "application/octet-stream"

    if safe_name != file_path.name:
        print(f"  [~] Renaming for upload: '{file_path.name}' → '{safe_name}'")

    with open(file_path, "rb") as fh:
        resp = requests.post(
            url,
            headers=_auth_only_headers(token),
            files={"file": (safe_name, fh, mime_type)},
            data={"purpose": "assistants"},
        )
    if not resp.ok:
        print(f"  WARN: Upload failed for '{file_path.name}': HTTP {resp.status_code}")
        print(f"        {resp.text}")
        return None
    file_id: str = resp.json()["id"]
    print(f"  [+] Uploaded : {file_path.name}  (id={file_id})")
    return file_id


def attach_file_to_vector_store(token: str, vs_id: str, file_id: str) -> None:
    """POST /openai/vector_stores/{vs_id}/files — attach an uploaded file."""
    url = f"{ENDPOINT}/openai/vector_stores/{vs_id}/files?api-version={AGENTS_API_VERSION}"
    resp = requests.post(url, headers=_json_headers(token), json={"file_id": file_id})
    if not resp.ok:
        print(f"  ERROR attaching file {file_id}: {resp.status_code}\n{resp.text}")
        raise SystemExit(1)
    print(f"  [~] Attached file {file_id} to vector store.")


def wait_for_vector_store(token: str, vs_id: str, poll_interval: int = 5) -> None:
    """GET /openai/vector_stores/{vs_id} — poll until all files are indexed."""
    url = f"{ENDPOINT}/openai/vector_stores/{vs_id}?api-version={AGENTS_API_VERSION}"
    print("[~] Waiting for vector store indexing", end="", flush=True)
    while True:
        resp = requests.get(url, headers=_json_headers(token))
        if not resp.ok:
            print(f"\nERROR polling vector store: {resp.status_code}\n{resp.text}")
            raise SystemExit(1)
        data      = resp.json()
        counts    = data.get("file_counts", {})
        status    = data.get("status", "")
        in_prog   = counts.get("in_progress", 0)
        failed    = counts.get("failed", 0)
        completed = counts.get("completed", 0)
        total     = counts.get("total", 0)

        if status == "failed":
            print(f"\nERROR: Vector store entered 'failed' state.")
            raise SystemExit(1)

        if in_prog == 0:
            print(f" done. ({completed}/{total} files ready", end="")
            if failed:
                print(f", {failed} failed", end="")
            print(")")
            if failed == total:
                print("ERROR: All files failed to index. Check file formats.")
                raise SystemExit(1)
            return

        print(".", end="", flush=True)
        time.sleep(poll_interval)


def delete_vector_store(token: str, vs_id: str) -> None:
    """DELETE /openai/vector_stores/{vs_id}."""
    url = f"{ENDPOINT}/openai/vector_stores/{vs_id}?api-version={AGENTS_API_VERSION}"
    resp = requests.delete(url, headers=_json_headers(token))
    if resp.ok:
        print(f"[-] Vector store deleted : {vs_id}")
    else:
        print(f"WARN: Could not delete vector store {vs_id}: {resp.status_code}")


def delete_uploaded_file(token: str, file_id: str) -> None:
    """DELETE /openai/files/{file_id}."""
    url = f"{ENDPOINT}/openai/files/{file_id}?api-version={AGENTS_API_VERSION}"
    resp = requests.delete(url, headers=_json_headers(token))
    if not resp.ok:
        print(f"WARN: Could not delete file {file_id}: {resp.status_code}")


# ── Agent ─────────────────────────────────────────────────────────────────────

def create_agent(token: str, vs_id: str) -> str:
    """POST /agents — create a prompt agent with file_search tool, return its name."""
    url = f"{ENDPOINT}/agents?api-version={AGENTS_API_VERSION}"
    body = {
        "name": AGENT_NAME,
        "definition": {
            "kind": "prompt",
            "model": MODEL,
            "instructions": AGENT_INSTRUCTIONS,
            "temperature": 0.2,
            "tools": [
                {
                    "type": "file_search",
                    "vector_store_ids": [vs_id],
                }
            ],
        },
    }
    resp = requests.post(url, headers=_json_headers(token), json=body)
    if not resp.ok:
        print(f"ERROR creating agent: {resp.status_code}\n{resp.text}")
        raise SystemExit(1)
    data = resp.json()
    name = data.get("name", AGENT_NAME)
    print(f"[+] Agent created        : {name}  (id={data.get('id', '?')})")
    return name


def delete_agent(token: str, agent_name: str) -> None:
    """DELETE /agents/{agent_name}."""
    url = f"{ENDPOINT}/agents/{agent_name}?api-version={AGENTS_API_VERSION}"
    resp = requests.delete(url, headers=_json_headers(token))
    if resp.ok:
        print(f"[-] Agent deleted        : {agent_name}")
    else:
        print(f"WARN: Could not delete agent {agent_name}: {resp.status_code}")


# ── Streaming Responses API ───────────────────────────────────────────────────

def _print_citations(output_items: list) -> None:
    """Extract and print file citations from output message annotations."""
    seen: set[str] = set()
    citations: list[str] = []
    for item in output_items:
        if item.get("type") != "message":
            continue
        for block in item.get("content", []):
            if block.get("type") != "output_text":
                continue
            for ann in block.get("annotations", []):
                if ann.get("type") == "file_citation":
                    filename = ann.get("filename") or ann.get("file_id", "unknown")
                    # quote index may not always be present
                    key = filename
                    if key not in seen:
                        seen.add(key)
                        citations.append(filename)
    if citations:
        print(f"\n  📄 Citations:")
        for i, name in enumerate(citations, 1):
            print(f"     [{i}] {name}")

def stream_agent_response(
    token: str,
    agent_name: str,
    question: str,
    previous_response_id: str | None = None,
) -> str:
    """
    POST /openai/responses with stream=True.

    Parses Server-Sent Events (SSE) and prints text deltas as they arrive.
    Returns the final response ID for multi-turn continuation.

    Key SSE event types handled:
      response.output_text.delta  — incremental text chunk
      response.completed          — final response object (contains usage + id)
      error                       — server-side error
    """
    url = f"{ENDPOINT}/openai/responses?api-version={AGENTS_API_VERSION}"
    body: dict = {
        "agent": {
            "type": "agent_reference",
            "name": agent_name,
        },
        "input": question,
        "stream": True,
    }
    if previous_response_id:
        body["previous_response_id"] = previous_response_id

    response_id = ""
    print("\n[Assistant]: ", end="", flush=True)

    with requests.post(url, headers=_json_headers(token), json=body, stream=True) as resp:
        if not resp.ok:
            print(f"\nERROR from Responses API: {resp.status_code}\n{resp.text}")
            return response_id

        for raw_line in resp.iter_lines(decode_unicode=True):
            if not raw_line:
                continue
            # SSE lines start with "data: "; skip "event:" lines
            if not raw_line.startswith("data: "):
                continue

            data_str = raw_line[6:]
            if data_str.strip() == "[DONE]":
                break

            try:
                event = json.loads(data_str)
            except json.JSONDecodeError:
                continue

            event_type = event.get("type", "")

            if event_type == "response.output_text.delta":
                print(event.get("delta", ""), end="", flush=True)

            elif event_type == "response.completed":
                response_obj = event.get("response", {})
                response_id  = response_obj.get("id", "")
                usage        = response_obj.get("usage", {})
                if usage:
                    print(
                        f"\n{'─' * 60}\n"
                        f"  Tokens — input: {usage.get('input_tokens', '?')}, "
                        f"output: {usage.get('output_tokens', '?')}, "
                        f"total: {usage.get('total_tokens', '?')}\n"
                        f"  Response ID: {response_id}"
                    )
                _print_citations(response_obj.get("output", []))

            elif event_type == "error":
                print(f"\nERROR event: {event.get('message', event)}")
                break

    print()  # ensure the prompt starts on a new line
    return response_id


def call_agent_response(
    token: str,
    agent_name: str,
    question: str,
    previous_response_id: str | None = None,
) -> str:
    """
    POST /openai/responses without streaming.

    Waits for the full response and prints it at once.
    Returns the response ID for multi-turn continuation.
    """
    url = f"{ENDPOINT}/openai/responses?api-version={AGENTS_API_VERSION}"
    body: dict = {
        "agent": {
            "type": "agent_reference",
            "name": agent_name,
        },
        "input": question,
        "stream": False,
    }
    if previous_response_id:
        body["previous_response_id"] = previous_response_id

    resp = requests.post(url, headers=_json_headers(token), json=body)
    if not resp.ok:
        print(f"\nERROR from Responses API: {resp.status_code}\n{resp.text}")
        return ""

    data        = resp.json()
    response_id = data.get("id", "")

    print("\n[Assistant]: ", end="")
    for item in data.get("output", []):
        if item.get("type") == "message" and item.get("role") == "assistant":
            for block in item.get("content", []):
                if block.get("type") == "output_text":
                    print(block.get("text", ""), end="")

    usage = data.get("usage", {})
    if usage:
        print(
            f"\n{'─' * 60}\n"
            f"  Tokens — input: {usage.get('input_tokens', '?')}, "
            f"output: {usage.get('output_tokens', '?')}, "
            f"total: {usage.get('total_tokens', '?')}\n"
            f"  Response ID: {response_id}"
        )
    _print_citations(data.get("output", []))
    print()
    return response_id


# ── Main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Vector Store + Agent RAG (tpd-data → Foundry REST)"
    )
    parser.add_argument(
        "--no-stream",
        action="store_true",
        default=False,
        help="Disable streaming; wait for the full response before printing.",
    )
    args = parser.parse_args()
    use_stream = not args.no_stream
    if not ENDPOINT:
        print("ERROR: AZURE_AI_FOUNDRY_ENDPOINT is not set in .env")
        sys.exit(1)

    if not TPD_DATA_DIR.exists():
        print(f"ERROR: tpd-data/ directory not found at {TPD_DATA_DIR}")
        sys.exit(1)

    files = sorted(f for f in TPD_DATA_DIR.iterdir() if f.is_file())
    if not files:
        print(f"ERROR: No files found in {TPD_DATA_DIR}")
        sys.exit(1)

    print(f"\n{'=' * 60}")
    print("  Vector Store + Agent RAG  (tpd-data → Foundry REST)")
    print(f"{'=' * 60}")
    print(f"  Endpoint : {ENDPOINT}")
    print(f"  Model    : {MODEL}")
    print(f"  Streaming: {'enabled' if use_stream else 'disabled (--no-stream)'}")
    print(f"  Files    : {[f.name for f in files]}")
    print(f"{'=' * 60}\n")

    token = _get_token()

    # ── Step 1: Create vector store ───────────────────────────────────────────
    vs_id = create_vector_store(token)
    uploaded_file_ids: list[str] = []

    try:
        # ── Step 2: Upload files and attach to vector store ───────────────────
        print(f"\n[~] Uploading {len(files)} file(s) from tpd-data/ ...")
        for file_path in files:
            file_id = upload_file(token, file_path)
            if file_id is None:
                continue  # skip failed uploads; keep going with the rest
            uploaded_file_ids.append(file_id)
            attach_file_to_vector_store(token, vs_id, file_id)

        if not uploaded_file_ids:
            print("ERROR: No files uploaded successfully. Aborting.")
            raise SystemExit(1)
        print(f"[+] {len(uploaded_file_ids)}/{len(files)} file(s) uploaded and attached.\n")

        # ── Step 3: Wait for indexing ─────────────────────────────────────────
        wait_for_vector_store(token, vs_id)

        # ── Step 4: Create agent ──────────────────────────────────────────────
        print()
        agent_name = create_agent(token, vs_id)

        try:
            # ── Step 5: Interactive Q&A loop ──────────────────────────────────
            print(f"\n{'─' * 60}")
            print("  Ask questions about your documents.")
            print(f"  Streaming: {'ON' if use_stream else 'OFF  (run without --no-stream to enable)'}")
            print("  Type 'q' and press Enter to quit.")
            print(f"{'─' * 60}\n")

            previous_response_id: str | None = None

            while True:
                try:
                    question = input("[You]: ").strip()
                except (EOFError, KeyboardInterrupt):
                    print()
                    break

                if question.lower() == "q":
                    break

                if not question:
                    continue

                # Refresh token for long-running sessions (azure.identity caches it)
                token = _get_token()

                if use_stream:
                    result_id = stream_agent_response(
                        token, agent_name, question, previous_response_id
                    )
                else:
                    result_id = call_agent_response(
                        token, agent_name, question, previous_response_id
                    )
                if result_id:
                    previous_response_id = result_id

        finally:
            # ── Step 6a: Delete agent ─────────────────────────────────────────
            print()
            delete_agent(token, agent_name)

    finally:
        # ── Step 6b: Delete vector store and uploaded files ───────────────────
        delete_vector_store(token, vs_id)
        for fid in uploaded_file_ids:
            delete_uploaded_file(token, fid)

        print("\n[✓] Done.")


if __name__ == "__main__":
    main()
