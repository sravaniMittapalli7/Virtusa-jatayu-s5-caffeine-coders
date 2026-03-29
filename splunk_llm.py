import os
import json
import time
from typing import Any, Dict

import requests
import urllib3
from dotenv import load_dotenv

urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

# Load runtime configuration from local env files if present.
load_dotenv()
if not os.getenv("SPLUNK_MGMT_URL"):
    load_dotenv(".env.example")

SPLUNK_MGMT_URL = os.getenv(
    "SPLUNK_MGMT_URL", "https://localhost:8089/services/search/jobs/export"
)
SPLUNK_USERNAME = os.getenv("SPLUNK_USERNAME", "admin")
SPLUNK_PASSWORD = os.getenv("SPLUNK_PASSWORD", "admin123")
SPLUNK_VERIFY_TLS = os.getenv("SPLUNK_VERIFY_TLS", "false").strip().lower() in {
    "1",
    "true",
    "yes",
}
SPLUNK_SEARCH_QUERY = os.getenv(
    "SPLUNK_SEARCH_QUERY", "search index=main level=ERROR earliest=-1m"
)

OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434/api/generate")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "phi3")
SPLUNK_TIMEOUT_SECONDS = float(os.getenv("SPLUNK_TIMEOUT_SECONDS", "15"))
LLM_TIMEOUT_SECONDS = float(os.getenv("LLM_TIMEOUT_SECONDS", "120"))
MAX_LOG_CHARS = int(os.getenv("MAX_LOG_CHARS", "8000"))
MONITOR_INTERVAL_SECONDS = int(os.getenv("MONITOR_INTERVAL_SECONDS", "30"))


def fetch_logs() -> str:
    """Fetch raw search export output from Splunk."""
    data = {
        "search": SPLUNK_SEARCH_QUERY,
        "output_mode": "json",
    }

    response = requests.post(
        SPLUNK_MGMT_URL,
        auth=(SPLUNK_USERNAME, SPLUNK_PASSWORD),
        data=data,
        verify=SPLUNK_VERIFY_TLS,
        timeout=SPLUNK_TIMEOUT_SECONDS,
    )
    response.raise_for_status()
    return response.text


def _truncate_logs(logs: str) -> str:
    if len(logs) <= MAX_LOG_CHARS:
        return logs
    return logs[:MAX_LOG_CHARS] + "\n\n[Truncated for prompt size safety]"


def analyze_logs(logs: str) -> str:
    """Send logs to Ollama and return the raw generated text."""
    safe_logs = _truncate_logs(logs)
    prompt = (
        "You are an AI DevOps engineer. "
        "Analyze the logs and respond using only valid JSON with this exact schema: "
        '{"errors_detected": ["..."], "root_cause": "...", "suggested_fix": ["..."]}. '
        "Do not include markdown fences or extra text.\n\n"
        "Logs:\n"
        f"{safe_logs}"
    )

    payload = {
        "model": OLLAMA_MODEL,
        "prompt": prompt,
        "stream": False,
    }

    try:
        response = requests.post(
            OLLAMA_URL,
            json=payload,
            timeout=LLM_TIMEOUT_SECONDS,
        )
        response.raise_for_status()
    except requests.ReadTimeout:
        # First generation can be slow when model is cold; retry once with a larger timeout.
        response = requests.post(
            OLLAMA_URL,
            json=payload,
            timeout=max(LLM_TIMEOUT_SECONDS * 2, 180),
        )
        response.raise_for_status()

    response_payload: Dict[str, Any] = response.json()
    return response_payload.get("response", "No response received from Ollama.")


def _extract_json_object(text: str) -> str:
    """Extract the first JSON object from model output."""
    stripped = text.strip()

    decoder = json.JSONDecoder()
    for idx, char in enumerate(stripped):
        if char != "{":
            continue
        try:
            _, end = decoder.raw_decode(stripped[idx:])
            return stripped[idx : idx + end]
        except json.JSONDecodeError:
            continue

    start = stripped.find("{")
    end = stripped.rfind("}")
    if start != -1 and end != -1 and end > start:
        return stripped[start : end + 1]

    raise ValueError("Model output did not contain a JSON object.")


def parse_analysis(raw_result: str) -> Dict[str, Any]:
    """Parse model output into a normalized analysis object."""
    json_text = _extract_json_object(raw_result)
    parsed = json.loads(json_text)

    errors_detected = parsed.get("errors_detected", [])
    if isinstance(errors_detected, str):
        errors_detected = [errors_detected]

    suggested_fix = parsed.get("suggested_fix", [])
    if isinstance(suggested_fix, str):
        suggested_fix = [suggested_fix]

    return {
        "errors_detected": errors_detected,
        "root_cause": parsed.get("root_cause", "Not provided"),
        "suggested_fix": suggested_fix,
    }


def _to_lines(value: Any) -> list[str]:
    """Convert nested LLM output values into readable list entries."""
    if value is None:
        return []
    if isinstance(value, str):
        text = value.strip()
        return [text] if text else []
    if isinstance(value, list):
        lines: list[str] = []
        for item in value:
            lines.extend(_to_lines(item))
        return lines
    if isinstance(value, dict):
        lines = []
        for key, item in value.items():
            nested = _to_lines(item)
            if nested:
                for part in nested:
                    lines.append(f"{key}: {part}")
            else:
                lines.append(f"{key}: (no details)")
        return lines
    return [str(value)]


def print_analysis_report(analysis: Dict[str, Any]) -> None:
    print("\n============================")
    print("AI INCIDENT ANALYSIS")
    print("============================\n")

    print("Errors detected:")
    errors = _to_lines(analysis.get("errors_detected", []))
    if errors:
        for item in errors:
            print(f"- {item}")
    else:
        print("- None found in fetched logs")

    print("\nRoot Cause:")
    root_causes = _to_lines(analysis.get("root_cause", "Not provided"))
    if root_causes:
        for item in root_causes:
            print(f"- {item}")
    else:
        print("- Not provided")

    print("\nSuggested Fix:")
    fixes = _to_lines(analysis.get("suggested_fix", []))
    if fixes:
        for item in fixes:
            print(f"- {item}")
    else:
        print("- No fix suggestions provided")


def main() -> None:
    print("Starting real-time incident monitoring...\n")
    while True:
        print("Fetching logs from Splunk...\n")
        logs = fetch_logs()

        print("Sending logs to LLM...\n")
        raw_result = analyze_logs(logs)
        analysis = parse_analysis(raw_result)

        print_analysis_report(analysis)
        print("\nWaiting for new logs...\n")
        time.sleep(MONITOR_INTERVAL_SECONDS)


if __name__ == "__main__":
    try:
        main()
    except requests.RequestException as exc:
        print(f"Request failed: {exc}")
    except ValueError as exc:
        print(f"Invalid response format: {exc}")
