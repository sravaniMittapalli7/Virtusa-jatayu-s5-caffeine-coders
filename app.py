import logging
import os
import json
import re
import base64
import threading
import html
import time
from collections import OrderedDict
from typing import Any

import faiss
import numpy as np
import requests
from flask import Flask, jsonify, request
from werkzeug.exceptions import HTTPException
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer

from splunk_rag_llm import (
    fetch_rag_chunks,
    fetch_splunk_logs,
    generate_splunk_query,
    generate_triage,
)

app = Flask(__name__)

# Load runtime configuration from local env files if present.
load_dotenv()
if not os.getenv("SPLUNK_TOKEN"):
    load_dotenv(".env.example")

# Configure app logging for local visibility.
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

SPLUNK_URL = os.getenv("SPLUNK_URL", "https://localhost:8088/services/collector")
SPLUNK_TOKEN = os.getenv("SPLUNK_TOKEN", "")
SPLUNK_VERIFY_TLS = os.getenv("SPLUNK_VERIFY_TLS", "false").strip().lower() in {
    "1",
    "true",
    "yes",
}
SPLUNK_TIMEOUT_SECONDS = float(os.getenv("SPLUNK_TIMEOUT_SECONDS", "5"))
SERVICE_NAME = os.getenv("SERVICE_NAME", "flask-app")
_missing_token_warned = False

CONFLUENCE_BASE_URL = os.getenv("CONFLUENCE_BASE_URL", "")
CONFLUENCE_EMAIL = os.getenv("CONFLUENCE_EMAIL", "")
CONFLUENCE_API_TOKEN = os.getenv("CONFLUENCE_API_TOKEN", "")
CONFLUENCE_LIMIT = int(os.getenv("CONFLUENCE_LIMIT", "20"))
RAG_EMBED_MODEL = os.getenv("RAG_EMBED_MODEL", "all-MiniLM-L6-v2")
RAG_MODE = os.getenv("RAG_MODE", "remote").strip().lower()

_rag_lock = threading.Lock()
_rag_model: Any = None
_rag_documents: list[str] = []
_rag_index: Any = None
_rag_ready = False

TRIAGE_CACHE_ENABLED = os.getenv("TRIAGE_CACHE_ENABLED", "true").strip().lower() in {"1", "true", "yes"}
TRIAGE_CACHE_TTL_SECONDS = int(os.getenv("TRIAGE_CACHE_TTL_SECONDS", "3600"))
TRIAGE_CACHE_MAX_ENTRIES = int(os.getenv("TRIAGE_CACHE_MAX_ENTRIES", "200"))
CACHE_HIT_DELAY_SECONDS = float(os.getenv("CACHE_HIT_DELAY_SECONDS", "10"))
_triage_cache_lock = threading.Lock()
_triage_cache: "OrderedDict[str, dict]" = OrderedDict()


def _normalize_issue_key(issue: str) -> str:
    return re.sub(r"\s+", " ", issue).strip().lower()


def _cache_get(issue: str) -> dict | None:
    if not TRIAGE_CACHE_ENABLED:
        return None

    key = _normalize_issue_key(issue)
    now = time.time()
    with _triage_cache_lock:
        entry = _triage_cache.get(key)
        if not entry:
            return None

        if now - float(entry.get("ts", 0)) > TRIAGE_CACHE_TTL_SECONDS:
            _triage_cache.pop(key, None)
            return None

        _triage_cache.move_to_end(key)
        return entry.get("payload")


def _cache_put(issue: str, payload: dict) -> None:
    if not TRIAGE_CACHE_ENABLED:
        return

    key = _normalize_issue_key(issue)
    now = time.time()
    with _triage_cache_lock:
        _triage_cache[key] = {"payload": payload, "ts": now}
        _triage_cache.move_to_end(key)

        while len(_triage_cache) > TRIAGE_CACHE_MAX_ENTRIES:
            _triage_cache.popitem(last=False)


def _load_confluence_fallback() -> tuple[str, str, str]:
    """Reuse credentials from confluence_fetch.py when env values are placeholders."""
    try:
        with open("confluence_fetch.py", "r", encoding="utf-8") as f:
            content = f.read()

        def _find_value(name: str) -> str:
            match = re.search(rf'^{name}\s*=\s*"([^"]+)"\s*$', content, re.MULTILINE)
            return match.group(1) if match else ""

        return _find_value("BASE_URL"), _find_value("EMAIL"), _find_value("API_TOKEN")
    except Exception:
        return "", "", ""


def _get_confluence_config() -> tuple[str, str, str]:
    base_url = CONFLUENCE_BASE_URL
    email = CONFLUENCE_EMAIL
    api_token = CONFLUENCE_API_TOKEN

    placeholder_email = email in {"", "your_email"}
    placeholder_token = api_token in {"", "your_token"}
    if placeholder_email or placeholder_token or not base_url:
        fallback_base_url, fallback_email, fallback_api_token = _load_confluence_fallback()
        if not base_url and fallback_base_url:
            base_url = fallback_base_url
        if placeholder_email and fallback_email:
            email = fallback_email
        if placeholder_token and fallback_api_token:
            api_token = fallback_api_token

    return base_url.rstrip("/"), email, api_token


def _fetch_confluence_pages() -> list[str]:
    base_url, email, api_token = _get_confluence_config()
    if not base_url or not email or not api_token:
        logger.warning("Confluence config missing; continuing without RAG documents.")
        return []

    url = f"{base_url}/rest/api/content?expand=body.storage&limit={CONFLUENCE_LIMIT}"
    encoded_auth = base64.b64encode(f"{email}:{api_token}".encode()).decode()
    headers = {
        "Authorization": f"Basic {encoded_auth}",
        "Accept": "application/json",
    }

    try:
        response = requests.get(url, headers=headers, timeout=30)
        response.raise_for_status()
        data = response.json()
    except requests.RequestException as exc:
        logger.warning("Confluence fetch failed: %s", exc)
        return []
    except ValueError:
        logger.warning("Confluence response was not valid JSON.")
        return []

    docs: list[str] = []
    for page in data.get("results", []):
        title = page.get("title", "")
        body = page.get("body", {}).get("storage", {}).get("value", "")
        text = f"{title} {body}".strip()
        if text:
            docs.append(text)
    return docs


def _ensure_rag_ready() -> None:
    global _rag_model, _rag_documents, _rag_index, _rag_ready
    if _rag_ready:
        return

    with _rag_lock:
        if _rag_ready:
            return

        documents = _fetch_confluence_pages()
        if not documents:
            _rag_documents = []
            _rag_index = None
            _rag_ready = True
            return

        model = SentenceTransformer(RAG_EMBED_MODEL)
        embeddings = model.encode(documents)
        embedding_array = np.array(embeddings, dtype="float32")

        index = faiss.IndexFlatL2(embedding_array.shape[1])
        index.add(embedding_array)

        _rag_model = model
        _rag_documents = documents
        _rag_index = index
        _rag_ready = True
        logger.info("Local RAG initialized with %d Confluence documents", len(_rag_documents))


def _search_local_rag_chunks(query: str, k: int = 3) -> list[str]:
    if not query.strip():
        return []

    _ensure_rag_ready()
    if _rag_index is None or _rag_model is None or not _rag_documents:
        return []

    query_embedding = _rag_model.encode([query])
    query_array = np.array(query_embedding, dtype="float32")
    _, indices = _rag_index.search(query_array, k=min(k, len(_rag_documents)))
    return [_rag_documents[i] for i in indices[0] if i < len(_rag_documents)]


def _get_rag_chunks(issue: str) -> list[str]:
    if RAG_MODE == "local":
        return _search_local_rag_chunks(issue)
    return fetch_rag_chunks(issue)


def send_to_splunk(message: str, level: str = "INFO", **extra_fields: Any) -> None:
    """Send a structured event to Splunk HEC without crashing the request path."""
    global _missing_token_warned
    if not SPLUNK_TOKEN:
        if not _missing_token_warned:
            logger.warning("SPLUNK_TOKEN is not set. Skipping Splunk log send.")
            _missing_token_warned = True
        return

    headers = {"Authorization": f"Splunk {SPLUNK_TOKEN}"}
    data = {
        "event": {
            "level": level,
            "message": message,
            "service": SERVICE_NAME,
            **extra_fields,
        }
    }

    try:
        response = requests.post(
            SPLUNK_URL,
            headers=headers,
            json=data,
            verify=SPLUNK_VERIFY_TLS,
            timeout=SPLUNK_TIMEOUT_SECONDS,
        )
        response.raise_for_status()
    except requests.RequestException as exc:
        logger.exception("Failed to send event to Splunk: %s", exc)


def _extract_json_object(text: str) -> str:
    stripped = text.strip()
    if stripped.startswith("{") and stripped.endswith("}"):
        return stripped

    match = re.search(r"\{[\s\S]*\}", stripped)
    if match:
        return match.group(0)

    raise ValueError("No JSON object found in LLM response")


def _cleanup_json_text(text: str) -> str:
    cleaned = text.replace("```json", "").replace("```", "").strip()
    cleaned = re.sub(r"//.*", "", cleaned)
    # Remove non-printable control chars that commonly break JSON parsing.
    return re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f]", "", cleaned)


def _escape_quotes_in_backticks(text: str) -> str:
    """Escape double-quotes inside `...` so near-JSON from LLM can be parsed."""
    out: list[str] = []
    in_backticks = False
    for ch in text:
        if ch == "`":
            in_backticks = not in_backticks
            out.append(ch)
            continue
        if in_backticks and ch == '"':
            out.append('\\"')
            continue
        out.append(ch)
    return "".join(out)


def _parse_triage_json(raw: str) -> dict | None:
    cleaned = _cleanup_json_text(raw)
    candidates = [cleaned]
    try:
        candidates.append(_extract_json_object(cleaned))
    except Exception:
        pass

    for candidate in candidates:
        if not candidate:
            continue
        repaired = _escape_quotes_in_backticks(candidate)
        # Escape quotes in query fragments like key="value" inside JSON strings.
        repaired = re.sub(r'="([^"]+)"', r'=\\"\1\\"', repaired)
        repaired = re.sub(r",\s*([}\]])", r"\1", repaired)
        try:
            parsed = json.loads(repaired)
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            continue
    return None


def _normalize_query_text(value: Any) -> str:
    text = str(value or "").strip()
    text = text.replace("```spl", "").replace("```", "").strip()
    text = re.sub(r"^(Query|Splunk Query)\s*:\s*", "", text, flags=re.IGNORECASE)
    return text


def _normalize_additional_query(value: Any) -> str:
    q = _normalize_query_text(value)
    q = re.sub(r"\s+", " ", q).strip()
    q = re.sub(r'(\b\w+)\s*:\s*"([^"]+)"', r'\1="\2"', q)
    if q.startswith("index=") and "earliest=" not in q:
        q = f"{q} earliest=-30m"
    return q


def _extract_json_string_field(raw: str, key: str) -> str:
    pattern = rf'"{re.escape(key)}"\s*:\s*"((?:\\.|[^"\\])*)"'
    match = re.search(pattern, raw, flags=re.DOTALL)
    if not match:
        return ""
    try:
        return bytes(match.group(1), "utf-8").decode("unicode_escape").strip()
    except Exception:
        return match.group(1).strip()


def _extract_json_array_block(raw: str, key: str) -> str:
    start_match = re.search(rf'"{re.escape(key)}"\s*:\s*\[', raw)
    if not start_match:
        return ""
    i = start_match.end()
    depth = 1
    while i < len(raw):
        ch = raw[i]
        if ch == "[":
            depth += 1
        elif ch == "]":
            depth -= 1
            if depth == 0:
                return raw[start_match.end():i]
        i += 1
    return raw[start_match.end():]


def _extract_list_like_items(raw: str, key: str) -> list[str]:
    block = _extract_json_array_block(raw, key)
    if not block:
        return []

    items: list[str] = []

    for m in re.finditer(r'"((?:\\.|[^"\\])*)"', block):
        text = m.group(1)
        if text in {"local-id", "localid", "local-id"}:
            continue
        if re.fullmatch(r"[0-9a-fA-F]{8,}", text.strip()):
            continue
        try:
            text = bytes(text, "utf-8").decode("unicode_escape")
        except Exception:
            pass
        text = text.strip()
        if text:
            items.append(text)

    for m in re.finditer(r'local-id\s*"?\s*:\s*"([^"]+)"', block):
        items.append(f"[DocumentID={m.group(1).strip()}]")

    for m in re.finditer(r'\b(local[0-9a-f]{8,})\b', block):
        items.append(f"[DocumentID={m.group(1)}]")

    unique: list[str] = []
    for item in items:
        if item not in unique:
            unique.append(item)
    return unique


def _salvage_triage_from_text(raw: str) -> dict:
    return {
        "SplunkLogsSummary": _extract_json_string_field(raw, "SplunkLogsSummary"),
        "RelevantDocuments": _extract_list_like_items(raw, "RelevantDocuments"),
        "ActionableInsights": _extract_list_like_items(raw, "ActionableInsights"),
        "RootCause": _extract_json_string_field(raw, "RootCause"),
        "Impact": _extract_json_string_field(raw, "Impact"),
        "FixSteps": _extract_list_like_items(raw, "FixSteps"),
        "Severity": _extract_json_string_field(raw, "Severity"),
        "AdditionalQueries": _extract_list_like_items(raw, "AdditionalQueries"),
    }


def _normalize_list_item(value: Any) -> str:
    def _clean_text(text: str) -> str:
        cleaned = html.unescape(text)
        cleaned = cleaned.replace('"/>', " ").replace("/>", " ").replace('\">', " ")
        cleaned = re.sub(r"<p\s+local[-_]id\s*=\s*", " ", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r'"[0-9a-fA-F]{8,}"', " ", cleaned)
        cleaned = re.sub(r"\b[0-9a-fA-F]{8,}\b", " ", cleaned)
        cleaned = re.sub(r"<[^>]+>", " ", cleaned)
        cleaned = re.sub(r"\s+", " ", cleaned).strip()
        cleaned = cleaned.replace("`", "")
        cleaned = cleaned.strip('"\' />')
        cleaned = cleaned.lstrip(">:- ").strip()

        if cleaned.lower() in {"p", "/p", "local-id", "local_id"}:
            return ""
        if "local-id=" in cleaned.lower() or "local_id=" in cleaned.lower():
            return ""
        if re.fullmatch(r"[0-9a-fA-F]{8,}", cleaned):
            return ""
        if len(cleaned) < 3:
            return ""
        return cleaned

    if value is None:
        return ""
    if isinstance(value, str):
        return _clean_text(value)
    if isinstance(value, dict):
        local_id = value.get("local-id") or value.get("local_id")
        if local_id:
            return ""
        return _clean_text(json.dumps(value))
    return _clean_text(str(value))


def _normalize_fix_steps(steps: list[str]) -> list[str]:
    normalized: list[str] = []

    for step in steps:
        if not step:
            continue

        # Split multi-line blobs and remove empty lines.
        lines = [ln.strip() for ln in step.splitlines() if ln.strip()]
        if not lines:
            continue

        for line in lines:
            line = line.strip()
            lowered = line.lower()

            # Remove schema/noise tokens emitted by malformed model output.
            if lowered in {
                "steptitle",
                "indexquery",
                "languagetitle",
                "steptitleanguagetitle",
                "steptitleangaue_title",
                "steptitleangaueTitle".lower(),
            }:
                continue

            if re.fullmatch(r"step[_\s-]*\d+\s*:??", line, flags=re.IGNORECASE):
                continue

            line = re.sub(r"^step[_\s-]*\d+\s*:??\s*", "", line, flags=re.IGNORECASE)
            line = re.sub(r"^(steptitle|indexquery|languagetitle)\s*:?\s*", "", line, flags=re.IGNORECASE)

            # Remove templated placeholder queries that are not directly usable.
            if "{search_term}" in line.lower():
                continue

            # Remove clearly malformed syntax leftovers.
            if re.search(r"\b(within|label=bar|span=\[0/60\])\b", line, flags=re.IGNORECASE):
                continue

            if not line:
                continue

            normalized.append(line)

    # De-duplicate while preserving order.
    unique: list[str] = []
    for step in normalized:
        if step not in unique:
            unique.append(step)
    return unique


def _normalize_triage_payload(raw: Any) -> dict:
    default_payload = {
        "SplunkLogsSummary": "",
        "RelevantDocuments": [],
        "ActionableInsights": [],
        "RootCause": "",
        "Impact": "",
        "FixSteps": [],
        "Severity": "",
        "AdditionalQueries": [],
    }

    if isinstance(raw, dict):
        parsed = raw
    elif isinstance(raw, str):
        parsed = _parse_triage_json(raw)
        if parsed is None:
            cleaned = _cleanup_json_text(raw)
            parsed = _salvage_triage_from_text(cleaned)
            if not any(parsed.values()):
                parsed = default_payload.copy()
                parsed["SplunkLogsSummary"] = cleaned[:1200]
                parsed["ActionableInsights"] = [
                    "LLM returned malformed JSON. Showing raw summary fallback."
                ]
    else:
        parsed = default_payload.copy()

    normalized = default_payload.copy()
    normalized.update({k: v for k, v in parsed.items() if k in normalized})

    # Keep response shape predictable for the UI.
    for key in ("RelevantDocuments", "ActionableInsights", "FixSteps", "AdditionalQueries"):
        if not isinstance(normalized.get(key), list):
            normalized[key] = []
        normalized[key] = [_normalize_list_item(item) for item in normalized[key]]
        normalized[key] = [item for item in normalized[key] if item]

    normalized["FixSteps"] = _normalize_fix_steps(normalized["FixSteps"])
    for key in ("SplunkLogsSummary", "RootCause", "Impact", "Severity"):
        if not isinstance(normalized.get(key), str):
            normalized[key] = str(normalized.get(key) or "")

    normalized["AdditionalQueries"] = [
        _normalize_additional_query(item)
        for item in normalized["AdditionalQueries"]
        if _normalize_additional_query(item).startswith("index=")
    ]

    if not normalized["RootCause"].strip():
        normalized["RootCause"] = "Likely Splunk query syntax or endpoint issue; validate with AdditionalQueries."
    if not normalized["Impact"].strip():
        normalized["Impact"] = "Incident triage is degraded; logs may be incomplete until query/results are fixed."
    if not normalized["Severity"].strip():
        normalized["Severity"] = "medium"
    if not normalized["ActionableInsights"]:
        fallback_insights: list[str] = []
        if normalized["SplunkLogsSummary"].strip():
            fallback_insights.append(
                "Validate the incident pattern from SplunkLogsSummary and confirm it with a focused search window."
            )
        if normalized["RelevantDocuments"]:
            fallback_insights.append(
                "Cross-check the top relevant documents and apply the matching runbook steps first."
            )
        fallback_insights.append(
            "Use AdditionalQueries to verify affected hosts/sourcetypes and narrow the blast radius."
        )
        normalized["ActionableInsights"] = fallback_insights[:3]
    if not normalized["FixSteps"]:
        normalized["FixSteps"] = [
            "Run AdditionalQueries to validate index and sourcetype coverage.",
            "Check Splunk management endpoint and credentials.",
            "Retry triage after confirming Ollama and Splunk connectivity."
        ]
    if not normalized["AdditionalQueries"]:
        normalized["AdditionalQueries"] = [
            "index=main earliest=-30m error OR exception | table _time host source sourcetype message",
            "index=main earliest=-30m | stats count by sourcetype, host"
        ]
    return normalized


@app.route("/")
def home() -> str:
    send_to_splunk("Flask app started", "INFO", route="/")
    return "Flask + Splunk working"


@app.route("/error")
def trigger_error() -> str:
    send_to_splunk("Test error occurred", "ERROR", route="/error")
    raise RuntimeError("Intentional test exception for Splunk logging")


@app.errorhandler(Exception)
def handle_exception(error: Exception):
    if isinstance(error, HTTPException):
        return error
    send_to_splunk(str(error), "ERROR", route="exception")
    return "Something went wrong", 500


@app.after_request
def add_cors_headers(response):
    response.headers["Access-Control-Allow-Origin"] = "*"
    response.headers["Access-Control-Allow-Methods"] = "GET,POST,OPTIONS"
    response.headers["Access-Control-Allow-Headers"] = "Content-Type,Authorization"
    return response


@app.route("/triage", methods=["POST", "OPTIONS"])
def triage():
    if request.method == "OPTIONS":
        return ("", 204)

    payload = request.get_json(silent=True) or {}
    issue = (payload.get("issue") or "").strip()
    if not issue:
        return jsonify({"error": "issue is required"}), 400

    cached_payload = _cache_get(issue)
    if cached_payload is not None:
        if CACHE_HIT_DELAY_SECONDS > 0:
            time.sleep(CACHE_HIT_DELAY_SECONDS)
        cached_response = dict(cached_payload)
        cached_response["cached"] = True
        return jsonify(cached_response)

    try:
        query = generate_splunk_query(issue)
        logs = fetch_splunk_logs(query)
        chunks = _get_rag_chunks(issue)
        triage_result = generate_triage(issue, logs, chunks)
        normalized = _normalize_triage_payload(triage_result)

        response_payload = {
            "issue": issue,
            "query": query,
            "triage": normalized,
            "cached": False,
        }
        summary_text = str(normalized.get("SplunkLogsSummary", "")).lower()
        if "splunk fetch failed" not in summary_text:
            _cache_put(issue, response_payload)
        return jsonify(response_payload)
    except Exception as exc:
        logger.exception("/triage failed: %s", exc)
        return jsonify({"error": str(exc)}), 500


if __name__ == "__main__":
    port = int(os.getenv("PORT", "5001"))
    app.run(host="0.0.0.0", port=port, debug=False)
