import json
import requests

body = json.load(open("sample.json"))
r = requests.post("http://127.0.0.1:8000/predict", json=body)
print(r.status_code)
out = r.json()
print(out["latest"])
print(out["top_factors"])
for t in out["trend"][::6]:
    print(t)