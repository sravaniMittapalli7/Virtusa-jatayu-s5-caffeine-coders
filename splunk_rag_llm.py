import os
import requests
import json
import re
from requests import RequestException
from requests.exceptions import Timeout
import urllib3

OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434/api/generate")
RAG_URL = os.getenv("RAG_URL", "http://localhost:5003/search")

SPLUNK_URL = os.getenv("SPLUNK_SEARCH_URL", "https://localhost:8089/services/search/jobs/export")
SPLUNK_USERNAME = os.getenv("SPLUNK_USERNAME", "admin")
SPLUNK_PASSWORD = os.getenv("SPLUNK_PASSWORD", "admin123")
SPLUNK_VERIFY_TLS = os.getenv("SPLUNK_VERIFY_TLS", "false").strip().lower() in {"1", "true", "yes"}
OLLAMA_TIMEOUT_SECONDS = int(os.getenv("OLLAMA_TIMEOUT_SECONDS", "120"))
OLLAMA_RETRIES = int(os.getenv("OLLAMA_RETRIES", "1"))
SAFE_DEFAULT_QUERY = 'index=main "connection refused" earliest=-24h | stats count by host, sourcetype'

if not SPLUNK_VERIFY_TLS:
    urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)


def generate_splunk_query(prompt):

    llm_prompt = f"""
You are a Splunk query generator.

Generate ONE valid Splunk search query for this issue:

User Issue:
{prompt}

RULES:
- Query must start with: index=main
- Use a practical time range (for example earliest=-24h)
- Return only the query text
- No markdown
- No code fences
- No explanation
- No placeholders like [SPLUNK_HOME], Copy, utility
"""

    try:
        response = requests.post(
            OLLAMA_URL,
            json={
                "model": "phi3:latest",
                "prompt": llm_prompt,
                "stream": False
            },
            timeout=OLLAMA_TIMEOUT_SECONDS
        )
        response.raise_for_status()
        raw = response.json().get("response", "").strip()
    except RequestException:
        return SAFE_DEFAULT_QUERY

    # Remove markdown fences or assistant prefixes.
    cleaned = raw.replace("```spl", "").replace("```", "").strip()
    cleaned = re.sub(r"^(Query|Splunk Query)\s*:\s*", "", cleaned, flags=re.IGNORECASE)

    # Use the first line that looks like a real Splunk query.
    for line in cleaned.splitlines():
        candidate = line.strip()
        if candidate.startswith("index="):
            return _sanitize_splunk_query(candidate)

    # Fallback to a safe useful query if model output is invalid.
    return SAFE_DEFAULT_QUERY


def _sanitize_splunk_query(query: str) -> str:
    q = query.replace("```", "").replace("`", "").strip()
    q = re.sub(r"\s+", " ", q)
    # Convert malformed field: "value" into valid field="value" format.
    q = re.sub(r'(\b\w+)\s*:\s*"([^"]+)"', r'\1="\2"', q)
    # Convert malformed field:value into field="value" format.
    q = re.sub(r'(\b\w+)\s*:\s*([^\s\|\)\(]+)', r'\1="\2"', q)

    if not q.startswith("index=main"):
        return SAFE_DEFAULT_QUERY

    if "earliest=" not in q:
        q = q.replace("index=main", "index=main earliest=-24h", 1)

    # Guard against clearly invalid placeholders/junk.
    if "[SPLUNK_HOME]" in q or "SPLUNK_REQUEST_ERR" in q:
        return SAFE_DEFAULT_QUERY

    return q


def _ensure_search_prefix(query: str) -> str:
    cleaned = query.strip()
    if cleaned.lower().startswith("search "):
        return cleaned
    return f"search {cleaned}"


def fetch_splunk_logs(query):
    primary_query = _ensure_search_prefix(_sanitize_splunk_query(query))
    fallback_query = _ensure_search_prefix(SAFE_DEFAULT_QUERY)

    try:
        response = requests.post(
            SPLUNK_URL,
            data={
                "search": primary_query,
                "output_mode": "json"
            },
            verify=SPLUNK_VERIFY_TLS,
            auth=(SPLUNK_USERNAME, SPLUNK_PASSWORD),
            timeout=20,
        )
        if response.status_code >= 400 and primary_query != fallback_query:
            retry_resp = requests.post(
                SPLUNK_URL,
                data={
                    "search": fallback_query,
                    "output_mode": "json"
                },
                verify=SPLUNK_VERIFY_TLS,
                auth=(SPLUNK_USERNAME, SPLUNK_PASSWORD),
                timeout=20,
            )
            retry_resp.raise_for_status()
            return retry_resp.text[:4000]

        response.raise_for_status()
        return response.text[:4000]
    except RequestException as exc:
        return f"Splunk fetch failed: {exc}"


def fetch_rag_chunks(query):
    try:
        response = requests.post(
            RAG_URL,
            json={
                "query": query
            },
            timeout=20,
        )
        response.raise_for_status()
        data = response.json()
        results = data.get("results", []) if isinstance(data, dict) else []
        return results if isinstance(results, list) else []
    except RequestException:
        return []


def _clean_doc_snippet(text: str) -> str:
    cleaned = re.sub(r"<[^>]+>", " ", str(text or ""))
    cleaned = re.sub(r'"[0-9a-fA-F]{8,}"', " ", cleaned)
    cleaned = re.sub(r"\b[0-9a-fA-F]{8,}\b", " ", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip('" ').strip()
    return cleaned


def _fallback_triage_payload(prompt: str, logs: str, chunks) -> dict:
    chunks = chunks if isinstance(chunks, list) else []
    clean_docs = [_clean_doc_snippet(doc) for doc in chunks]
    clean_docs = [doc for doc in clean_docs if doc][:3]

    logs_text = str(logs or "")
    logs_lower = logs_text.lower()
    prompt_lower = str(prompt or "").lower()

    if "connection refused" in logs_lower or "connection refused" in prompt_lower:
        summary = "Splunk request shows connection refused, indicating endpoint reachability or service availability issues."
        root_cause = "Splunk management or HEC endpoint is unreachable/refusing connections for the requested operation."
        severity = "high"
        impact = "Log export and triage workflows are disrupted until connectivity is restored."
        insights = [
            "Validate Splunk service status and confirm the target host/port are reachable from this app.",
            "Check authentication and TLS settings for Splunk APIs (8089 search / 8088 HEC).",
            "Use focused queries to identify affected hosts/sourcetypes and scope impact quickly."
        ]
        fix_steps = [
            "Confirm Splunk is running and listening on expected ports (8089 for search API, 8088 for HEC).",
            "Verify credentials/token and TLS configuration used by the app.",
            "Retry with a narrowed query window after connectivity/authentication is fixed."
        ]
        additional = [
            "index=main earliest=-30m \"connection refused\" OR error OR exception | table _time host source sourcetype message",
            "index=main earliest=-30m | stats count by host, sourcetype, source"
        ]
    else:
        summary = "Automated LLM triage was unavailable; returning rule-based preliminary analysis from available logs/documents."
        root_cause = "Likely query syntax, endpoint, or authentication issue in the log retrieval path."
        severity = "medium"
        impact = "Triage confidence is reduced while model-assisted analysis is unavailable."
        insights = [
            "Inspect Splunk API response text for HTTP errors and authentication failures.",
            "Cross-check relevant runbook/documents and validate query syntax.",
            "Use additional Splunk searches to confirm impact scope."
        ]
        fix_steps = [
            "Validate Splunk API endpoint, credentials, and network path.",
            "Run a simple baseline search query and compare with generated query output.",
            "Retry triage after confirming service health and connectivity."
        ]
        additional = [
            "index=main earliest=-30m error OR exception | table _time host source sourcetype message",
            "index=main earliest=-30m | stats count by sourcetype, host"
        ]

    if logs_text.lower().startswith("splunk fetch failed"):
        summary = logs_text[:300]

    return {
        "SplunkLogsSummary": summary,
        "RelevantDocuments": clean_docs,
        "ActionableInsights": insights,
        "RootCause": root_cause,
        "Impact": impact,
        "FixSteps": fix_steps,
        "Severity": severity,
        "AdditionalQueries": additional,
    }


def generate_triage(prompt, logs, chunks):

    llm_prompt = f"""
You are a Splunk incident analysis assistant.

User Issue:
{prompt}

Splunk Logs:
{logs}

Relevant Documents:
{chunks}

Generate a structured response with the following sections:

1. Splunk Logs Summary
2. Relevant Documents
3. Actionable Insights
4. Additional Queries (Only Splunk queries - copy paste friendly, no explanation)
5. Root Cause
6. Impact
7. Fix Steps
8. Severity

IMPORTANT RULES:
- AdditionalQueries must contain ONLY valid Splunk queries
- No explanations in queries
- Queries must be copy-paste friendly
- Do not leave any fields empty
- Every AdditionalQueries item must start with index=
- Do not include placeholders, shell commands, or prose

Return JSON:

{{
 "SplunkLogsSummary": "",
 "RelevantDocuments": [],
 "ActionableInsights": [],
 "RootCause": "",
 "Impact": "",
 "FixSteps": [],
 "Severity": "",
 "AdditionalQueries": []
}}
"""

    last_error = None
    for _ in range(OLLAMA_RETRIES + 1):
        try:
            response = requests.post(
                OLLAMA_URL,
                json={
                    "model": "phi3:latest",
                    "prompt": llm_prompt,
                    "stream": False
                },
                timeout=OLLAMA_TIMEOUT_SECONDS
            )
            response.raise_for_status()
            return response.json().get("response", "")
        except Timeout as exc:
            last_error = exc
        except RequestException as exc:
            last_error = exc
            break

    # Return a valid JSON payload string as a fallback so callers can continue.
    fallback = _fallback_triage_payload(prompt, logs, chunks)
    fallback["RootCause"] = f"{fallback['RootCause']} (LLM unavailable: {last_error})"
    return json.dumps(fallback)


if __name__ == "__main__":

    user_prompt = input("Enter issue: ")

    print("Generating Splunk Query...")
    query = generate_splunk_query(user_prompt)

    print("Query:", query)

    print("Fetching Splunk Logs...")
    logs = fetch_splunk_logs(query)

    print("Fetching RAG Chunks...")
    chunks = fetch_rag_chunks(user_prompt)

    print("Generating Triage...")
    result = generate_triage(user_prompt, logs, chunks)

    print("\n====================")
    print("FINAL TRIAGE")
    print("====================\n")

    print(result)
