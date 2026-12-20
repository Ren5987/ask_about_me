import os, requests
from dotenv import load_dotenv

load_dotenv(override=True)
r = requests.get(
    "https://api.groq.com/openai/v1/models",
    headers={"Authorization": f"Bearer {os.getenv('GROQ_API_KEY')}"},
    timeout=20,
)
print("HTTP status:", r.status_code)
if r.ok:
    for m in sorted(x["id"] for x in r.json()["data"]):
        print(m)
else:
    print(r.text)