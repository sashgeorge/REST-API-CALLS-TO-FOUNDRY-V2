"""
InferenceREST_VectorStore_RAG.py

RAG (Retrieval-Augmented Generation) demo using:
  - Azure AI Foundry Project REST API  → vector store lifecycle
      POST   /openai/vector_stores               create
      POST   /openai/files                       upload
      POST   /openai/vector_stores/{id}/files    attach
      GET    /openai/vector_stores/{id}          poll indexing
      POST   /openai/vector_stores/{id}/search   retrieve chunks
      DELETE /openai/vector_stores/{id}          cleanup
      DELETE /openai/files/{id}                  cleanup
  - Azure AI Model Inference REST API            LLM chat (no SDK)
      POST   /models/chat/completions            non-streaming
      POST   /models/chat/completions            streaming (SSE)

Reference:
  https://learn.microsoft.com/en-us/rest/api/aifoundry/modelinference/
  https://learn.microsoft.com/en-us/azure/foundry/reference/foundry-project-rest-preview

Run:
    python InferenceREST_VectorStore_RAG.py
    python InferenceREST_VectorStore_RAG.py --no-stream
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
_FOUNDRY_ENDPOINT = os.getenv("AZURE_AI_FOUNDRY_ENDPOINT", "").strip()
# Derive base resource URL:  https://<account>.services.ai.azure.com
_BASE_RESOURCE = (
    _FOUNDRY_ENDPOINT.split("/api/projects")[0]
    if "/api/projects" in _FOUNDRY_ENDPOINT
    else _FOUNDRY_ENDPOINT
)
# Model Inference REST base URL
INFERENCE_BASE = f"{_BASE_RESOURCE}/models"
# Model Inference API version (stable release for chat/completions)
INFERENCE_API_VERSION = "2024-05-01-preview"

TENANT_ID = (
    os.getenv("AZURE_OPENAI_TENANT_ID") or os.getenv("AZURE_TENANT_ID") or ""
).strip() or None

MODEL              = os.getenv("OPPORTUNITY_DATA_AGENT_MODEL", "gpt-4.1")
AUTH_SCOPE         = os.getenv("AZURE_AUTH_SCOPE", "https://ai.azure.com/.default")
AGENTS_API_VERSION = os.getenv("AGENTS_API_VERSION", "2025-11-15-preview")

TPD_DATA_DIR       = Path(__file__).parent / "tpd-data"
VECTOR_STORE_NAME  = "tpd-inference-rest-vs"

TOP_K              = 5      # number of chunks to retrieve per question
TEMPERATURE        = 0.2

SYSTEM_PROMPT_TEMPLATE = """\
You are a helpful document Q&A assistant.
Use the context below (retrieved from the uploaded documents) to answer the user's question.
Answer based on what the context says. Cite the document name and relevant section in your reply.
If the context does not contain enough information, say: "I don't know — the answer was not found in the provided documents."

Retrieved context:
{context}
"""

# ── Auth helpers ──────────────────────────────────────────────────────────────

def _get_token() -> str:
    """Acquire a Bearer token — env var, AzureCliCredential, or browser fallback."""
    raw = os.getenv("AZURE_ACCESS_TOKEN", "").strip()
    if raw:
        return raw
    try:
        cred = (
            AzureCliCredential(tenant_id=TENANT_ID, process_timeout=15)
            if TENANT_ID
            else DefaultAzureCredential()
        )
        return cred.get_token(AUTH_SCOPE).token
    except Exception as cli_err:
        print(f"  AzureCliCredential failed ({cli_err}), falling back to browser ...")
        try:
            return InteractiveBrowserCredential(tenant_id=TENANT_ID).get_token(AUTH_SCOPE).token
        except Exception as browser_err:
            print(f"ERROR: All auth methods failed.\n  CLI: {cli_err}\n  Browser: {browser_err}")
            raise SystemExit(1)


def _json_headers(token: str) -> dict:
    return {"Authorization": f"Bearer {token}", "Content-Type": "application/json"}


def _auth_only_headers(token: str) -> dict:
    return {"Authorization": f"Bearer {token}"}

# ── Vector Store helpers (Foundry Project REST) ───────────────────────────────

def create_vector_store(token: str) -> str:
    url  = f"{_FOUNDRY_ENDPOINT}/openai/vector_stores?api-version={AGENTS_API_VERSION}"
    body = {"name": VECTOR_STORE_NAME, "expires_after": {"anchor": "last_active_at", "days": 7}}
    resp = requests.post(url, headers=_json_headers(token), json=body)
    if not resp.ok:
        print(f"ERROR creating vector store: {resp.status_code}\n{resp.text}")
        raise SystemExit(1)
    vs_id = resp.json()["id"]
    print(f"[+] Vector store created : {vs_id}")
    return vs_id


def _safe_filename(name: str) -> str:
    safe = re.sub(r"[^A-Za-z0-9._-]+", "_", name)
    safe = re.sub(r"_+", "_", safe).strip("_")
    ext  = Path(name).suffix
    if ext and not safe.endswith(ext):
        safe = Path(safe).stem + ext
    return safe


def upload_file(token: str, file_path: Path) -> str | None:
    url       = f"{_FOUNDRY_ENDPOINT}/openai/files?api-version={AGENTS_API_VERSION}"
    safe_name = _safe_filename(file_path.name)
    mime, _   = mimetypes.guess_type(file_path.name)
    mime      = mime or "application/octet-stream"
    if safe_name != file_path.name:
        print(f"  [~] Renaming for upload: '{file_path.name}' → '{safe_name}'")
    with open(file_path, "rb") as fh:
        resp = requests.post(
            url,
            headers=_auth_only_headers(token),
            files={"file": (safe_name, fh, mime)},
            data={"purpose": "assistants"},
        )
    if not resp.ok:
        print(f"  WARN: Upload failed for '{file_path.name}': HTTP {resp.status_code}\n        {resp.text}")
        return None
    fid = resp.json()["id"]
    print(f"  [+] Uploaded : {file_path.name}  (id={fid})")
    return fid


def attach_file(token: str, vs_id: str, file_id: str) -> None:
    url  = f"{_FOUNDRY_ENDPOINT}/openai/vector_stores/{vs_id}/files?api-version={AGENTS_API_VERSION}"
    resp = requests.post(url, headers=_json_headers(token), json={"file_id": file_id})
    if not resp.ok:
        print(f"  WARN: Attach failed for {file_id}: {resp.status_code}")
    else:
        print(f"  [~] Attached {file_id} to vector store.")


def wait_for_indexing(token: str, vs_id: str, poll_interval: int = 5) -> None:
    url = f"{_FOUNDRY_ENDPOINT}/openai/vector_stores/{vs_id}?api-version={AGENTS_API_VERSION}"
    print("[~] Waiting for indexing", end="", flush=True)
    while True:
        resp = requests.get(url, headers=_json_headers(token))
        if not resp.ok:
            print(f"\nERROR polling: {resp.status_code}\n{resp.text}")
            raise SystemExit(1)
        data     = resp.json()
        counts   = data.get("file_counts", {})
        in_prog  = counts.get("in_progress", 0)
        failed   = counts.get("failed", 0)
        complete = counts.get("completed", 0)
        total    = counts.get("total", 0)
        if data.get("status") == "failed":
            print("\nERROR: Vector store failed.")
            raise SystemExit(1)
        if in_prog == 0:
            print(f" done. ({complete}/{total} ready{f', {failed} failed' if failed else ''})")
            if failed == total:
                print("ERROR: All files failed to index.")
                raise SystemExit(1)
            return
        print(".", end="", flush=True)
        time.sleep(poll_interval)


def search_vector_store(token: str, vs_id: str, query: str) -> list[dict]:
    """POST /openai/vector_stores/{id}/search — return top-k chunks."""
    url  = f"{_FOUNDRY_ENDPOINT}/openai/vector_stores/{vs_id}/search?api-version={AGENTS_API_VERSION}"
    body = {"query": query, "max_num_results": TOP_K}
    resp = requests.post(url, headers=_json_headers(token), json=body)
    if not resp.ok:
        print(f"  WARN: Vector store search failed: {resp.status_code}\n{resp.text}")
        return []
    return resp.json().get("data", [])


def delete_vector_store(token: str, vs_id: str) -> None:
    url  = f"{_FOUNDRY_ENDPOINT}/openai/vector_stores/{vs_id}?api-version={AGENTS_API_VERSION}"
    resp = requests.delete(url, headers=_json_headers(token))
    print(f"[-] Vector store deleted : {vs_id}" if resp.ok else f"WARN: Could not delete VS {vs_id}: {resp.status_code}")


def delete_file(token: str, file_id: str) -> None:
    url  = f"{_FOUNDRY_ENDPOINT}/openai/files/{file_id}?api-version={AGENTS_API_VERSION}"
    resp = requests.delete(url, headers=_json_headers(token))
    if not resp.ok:
        print(f"WARN: Could not delete file {file_id}: {resp.status_code}")

# ── Model Inference REST helpers ──────────────────────────────────────────────

def _build_messages(system_prompt: str, question: str) -> list[dict]:
    return [
        {"role": "system", "content": system_prompt},
        {"role": "user",   "content": question},
    ]


def _inference_url(stream: bool) -> str:
    """
    POST https://<resource>.services.ai.azure.com/models/chat/completions
         ?api-version=2024-05-01-preview

    Reference:
      https://learn.microsoft.com/en-us/rest/api/aifoundry/modelinference/
      Operation: chat-completions/create
    """
    return f"{INFERENCE_BASE}/chat/completions?api-version={INFERENCE_API_VERSION}"


def ask_streaming_rest(token: str, system_prompt: str, question: str) -> None:
    """
    POST /models/chat/completions with stream=true.

    Parses SSE lines:
      data: {"choices":[{"delta":{"content":"..."}}]}
      data: [DONE]
    """
    url  = _inference_url(stream=True)
    body = {
        "model":       MODEL,
        "messages":    _build_messages(system_prompt, question),
        "temperature": TEMPERATURE,
        "stream":      True,
    }
    print("\n[Assistant]: ", end="", flush=True)

    with requests.post(url, headers=_json_headers(token), json=body, stream=True) as resp:
        if not resp.ok:
            print(f"\nERROR from Inference REST: {resp.status_code}\n{resp.text}")
            return

        for raw_line in resp.iter_lines(decode_unicode=True):
            if not raw_line:
                continue
            if not raw_line.startswith("data: "):
                continue
            data_str = raw_line[6:]
            if data_str.strip() == "[DONE]":
                break
            try:
                event = json.loads(data_str)
            except json.JSONDecodeError:
                continue
            for choice in event.get("choices", []):
                delta = choice.get("delta", {}).get("content")
                if delta:
                    print(delta, end="", flush=True)

            # Print usage if present on the final chunk
            usage = event.get("usage")
            if usage:
                print(
                    f"\n{'─' * 62}\n"
                    f"  Tokens — input: {usage.get('prompt_tokens', '?')}, "
                    f"output: {usage.get('completion_tokens', '?')}, "
                    f"total: {usage.get('total_tokens', '?')}"
                )

    print()


def ask_non_streaming_rest(token: str, system_prompt: str, question: str) -> None:
    """
    POST /models/chat/completions with stream=false.

    Reference:
      https://learn.microsoft.com/en-us/rest/api/aifoundry/modelinference/
      Response schema: choices[0].message.content, usage.prompt_tokens, etc.
    """
    url  = _inference_url(stream=False)
    body = {
        "model":       MODEL,
        "messages":    _build_messages(system_prompt, question),
        "temperature": TEMPERATURE,
        "stream":      False,
    }
    resp = requests.post(url, headers=_json_headers(token), json=body)
    if not resp.ok:
        print(f"\nERROR from Inference REST: {resp.status_code}\n{resp.text}")
        return

    data    = resp.json()
    content = (data.get("choices") or [{}])[0].get("message", {}).get("content", "")
    usage   = data.get("usage", {})

    print("\n[Assistant]: ", end="")
    print(content)
    if usage:
        print(
            f"\n{'─' * 62}\n"
            f"  Tokens — input: {usage.get('prompt_tokens', '?')}, "
            f"output: {usage.get('completion_tokens', '?')}, "
            f"total: {usage.get('total_tokens', '?')}"
        )

# ── Shared helpers ────────────────────────────────────────────────────────────

def _build_context_block(chunks: list[dict]) -> str:
    if not chunks:
        return "(No relevant content found in documents.)"
    parts = []
    for i, chunk in enumerate(chunks, 1):
        filename = chunk.get("filename", "unknown")
        score    = chunk.get("score", 0)
        texts    = [c.get("text", "") for c in chunk.get("content", []) if c.get("type") == "text"]
        text     = " ".join(texts).strip()
        parts.append(f"[{i}] Source: {filename}  (score: {score:.3f})\n{text}")
    return "\n\n".join(parts)


def _print_citations(chunks: list[dict]) -> None:
    seen: set[str] = set()
    citations = []
    for chunk in chunks:
        name = chunk.get("filename", "unknown")
        if name not in seen:
            seen.add(name)
            citations.append(name)
    if citations:
        print("\n  📄 Citations:")
        for i, name in enumerate(citations, 1):
            print(f"     [{i}] {name}")

# ── Main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(description="Model Inference REST API RAG with Foundry Vector Store")
    parser.add_argument("--no-stream", action="store_true", default=False,
                        help="Disable streaming; print full response at once.")
    args       = parser.parse_args()
    use_stream = not args.no_stream

    if not _FOUNDRY_ENDPOINT:
        print("ERROR: AZURE_AI_FOUNDRY_ENDPOINT is not set in .env")
        sys.exit(1)
    if not TPD_DATA_DIR.exists():
        print(f"ERROR: tpd-data/ directory not found at {TPD_DATA_DIR}")
        sys.exit(1)
    files = sorted(f for f in TPD_DATA_DIR.iterdir() if f.is_file())
    if not files:
        print("ERROR: No files found in tpd-data/")
        sys.exit(1)

    print(f"\n{'=' * 62}")
    print("  Inference REST RAG  (Model Inference REST + Foundry VS)")
    print(f"{'=' * 62}")
    print(f"  Foundry endpoint  : {_FOUNDRY_ENDPOINT}")
    print(f"  Inference endpoint: {INFERENCE_BASE}/chat/completions")
    print(f"  Model             : {MODEL}")
    print(f"  Streaming         : {'ON' if use_stream else 'OFF (--no-stream)'}")
    print(f"  Files             : {[f.name for f in files]}")
    print(f"{'=' * 62}\n")

    token = _get_token()

    vs_id             = create_vector_store(token)
    uploaded_file_ids: list[str] = []

    try:
        print(f"\n[~] Uploading {len(files)} file(s) from tpd-data/ ...")
        for fp in files:
            fid = upload_file(token, fp)
            if fid is None:
                continue
            uploaded_file_ids.append(fid)
            attach_file(token, vs_id, fid)

        if not uploaded_file_ids:
            print("ERROR: No files uploaded successfully.")
            raise SystemExit(1)
        print(f"[+] {len(uploaded_file_ids)}/{len(files)} file(s) uploaded and attached.\n")

        wait_for_indexing(token, vs_id)

        print(f"\n{'─' * 62}")
        print("  Ask questions about your documents.")
        print(f"  Streaming: {'ON' if use_stream else 'OFF'} | Type 'q' to quit.")
        print(f"{'─' * 62}\n")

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

            # Refresh token for long sessions
            token = _get_token()

            # 1. Retrieve relevant chunks from vector store
            chunks  = search_vector_store(token, vs_id, question)
            context = _build_context_block(chunks)

            # 2. Build grounded system prompt
            system_prompt = SYSTEM_PROMPT_TEMPLATE.format(context=context)

            # 3. Call LLM via Model Inference REST
            if use_stream:
                ask_streaming_rest(token, system_prompt, question)
            else:
                ask_non_streaming_rest(token, system_prompt, question)

            # 4. Show citations
            _print_citations(chunks)
            print()

    finally:
        print()
        delete_vector_store(token, vs_id)
        for fid in uploaded_file_ids:
            delete_file(token, fid)
        print("\n[✓] Done.")


if __name__ == "__main__":
    main()
