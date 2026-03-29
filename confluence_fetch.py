import requests
from requests.auth import HTTPBasicAuth
import os
from dotenv import load_dotenv

load_dotenv()

BASE_URL = "https://sravanisravani71869.atlassian.net/wiki"
EMAIL = "sravanisravani71869@gmail.com"
API_TOKEN = os.getenv("CONFLUENCE_API_TOKEN")

url = f"{BASE_URL}/rest/api/content"

params = {
    "expand": "body.storage",
    "limit": 10,
}

response = requests.get(
    url,
    auth=HTTPBasicAuth(EMAIL, API_TOKEN),
    params=params,
)

data = response.json()

for page in data["results"]:
    print("Title:", page["title"])
    print("Content:", page["body"]["storage"]["value"])
    print("\n---------------------\n")
