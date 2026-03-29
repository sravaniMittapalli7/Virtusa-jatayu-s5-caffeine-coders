import os
import base64
import socket
import re
from typing import List

import faiss
import numpy as np
import requests
from dotenv import load_dotenv
from flask import Flask, jsonify, request
from sentence_transformers import SentenceTransformer

load_dotenv()
if not os.getenv("CONFLUENCE_EMAIL"):
    load_dotenv(".env.example")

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


BASE_URL = os.getenv("CONFLUENCE_BASE_URL", "https://sravanisravani71869.atlassian.net/wiki")
EMAIL = os.getenv("CONFLUENCE_EMAIL", "your_email")
API_TOKEN = os.getenv("CONFLUENCE_API_TOKEN", "your_token")

placeholder_email = EMAIL in {"", "your_email"}
placeholder_token = API_TOKEN in {"", "your_token"}
if placeholder_email or placeholder_token:
    fallback_base_url, fallback_email, fallback_api_token = _load_confluence_fallback()
    if placeholder_email and fallback_email:
        EMAIL = fallback_email
    if placeholder_token and fallback_api_token:
        API_TOKEN = fallback_api_token
    if BASE_URL.endswith("your-domain") and fallback_base_url:
        BASE_URL = fallback_base_url
CONFLUENCE_LIMIT = int(os.getenv("CONFLUENCE_LIMIT", "20"))
RAG_MODEL_NAME = os.getenv("RAG_EMBED_MODEL", "all-MiniLM-L6-v2")
RAG_PORT = int(os.getenv("RAG_SERVER_PORT", "5003"))

model = SentenceTransformer(RAG_MODEL_NAME)


def fetch_confluence_pages() -> List[str]:
    print("Fetching Confluence pages...")

    url = f"{BASE_URL}/rest/api/content?expand=body.storage&limit={CONFLUENCE_LIMIT}"

    auth = f"{EMAIL}:{API_TOKEN}"
    encoded_auth = base64.b64encode(auth.encode()).decode()

    headers = {
        "Authorization": f"Basic {encoded_auth}",
        "Accept": "application/json"
    }

    response = requests.get(url, headers=headers, timeout=30)

    if response.status_code != 200:
        print("Confluence fetch failed:", response.text)
        return []

    content_type = response.headers.get("Content-Type", "")
    if "application/json" not in content_type.lower():
        print("Confluence fetch failed: non-JSON response received")
        print("Response text:", response.text[:200])
        return []

    try:
        data = response.json()
    except requests.JSONDecodeError as exc:
        print("Confluence fetch failed: invalid JSON response", exc)
        print("Response text:", response.text[:200])
        return []

    docs = []

    for page in data.get("results", []):
        title = page.get("title", "")
        body = page.get("body", {}).get("storage", {}).get("value", "")
        text = f"{title} {body}".strip()
        if text:
            docs.append(text)

    print(f"Loaded {len(docs)} Confluence documents")

    return docs


def _confluence_headers() -> dict:
    auth = f"{EMAIL}:{API_TOKEN}"
    encoded_auth = base64.b64encode(auth.encode()).decode()
    return {
        "Authorization": f"Basic {encoded_auth}",
        "Accept": "application/json",
    }


def diagnose_confluence_access() -> dict:
    content_url = f"{BASE_URL}/rest/api/content?limit=1"
    user_url = f"{BASE_URL}/rest/api/user/current"
    headers = _confluence_headers()

    try:
        content_resp = requests.get(content_url, headers=headers, timeout=15)
    except requests.RequestException as exc:
        return {"ok": False, "error": f"content endpoint request failed: {exc}"}

    try:
        user_resp = requests.get(user_url, headers=headers, timeout=15)
        user_status = user_resp.status_code
    except requests.RequestException:
        user_status = None

    payload = {
        "ok": content_resp.status_code == 200,
        "content_status": content_resp.status_code,
        "content_type": content_resp.headers.get("Content-Type", ""),
        "user_status": user_status,
        "base_url": BASE_URL,
    }

    if "application/json" in payload["content_type"].lower():
        try:
            content_data = content_resp.json()
            payload["result_count"] = len(content_data.get("results", []))
        except requests.JSONDecodeError:
            payload["result_count"] = None
            payload["sample"] = content_resp.text[:200]
    else:
        payload["sample"] = content_resp.text[:200]

    return payload


def find_available_port(start_port: int, max_attempts: int = 20) -> int:
    port = start_port
    for _ in range(max_attempts):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            if sock.connect_ex(("127.0.0.1", port)) != 0:
                return port
        port += 1
    raise RuntimeError("No available port found for RAG server")


def build_index(input_docs: List[str]):
    if not input_docs:
        return None

    print("Vectorizing documents...")
    embeddings = model.encode(input_docs)
    embedding_array = np.array(embeddings, dtype="float32")

    dimension = embedding_array.shape[1]
    idx = faiss.IndexFlatL2(dimension)
    idx.add(embedding_array)
    return idx


app = Flask(__name__)
documents = fetch_confluence_pages()
index = build_index(documents)
print("RAG Server Ready")


@app.route("/search", methods=["POST"])
def search():
    if index is None:
        return jsonify({"results": [], "message": "No Confluence documents found."})

    payload = request.get_json(silent=True) or {}
    query = payload.get("query", "").strip()
    if not query:
        return jsonify({"error": "query is required"}), 400

    query_embedding = model.encode([query])
    query_array = np.array(query_embedding, dtype="float32")

    distances, indices = index.search(query_array, k=3)

    results = [documents[i] for i in indices[0] if i < len(documents)]

    return jsonify({"results": results, "distances": distances[0].tolist()})


@app.route("/diag/confluence", methods=["GET"])
def confluence_diag():
    return jsonify(diagnose_confluence_access())


if __name__ == "__main__":
    selected_port = find_available_port(RAG_PORT)
    if selected_port != RAG_PORT:
        print(f"Port {RAG_PORT} is busy. Using {selected_port} instead.")
    app.run(port=selected_port)
