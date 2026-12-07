import urllib.request
import json
import base64

with open(r'frontend\public\sample_blister.jpg', 'rb') as f:
    img_b64 = 'data:image/jpeg;base64,' + base64.b64encode(f.read()).decode('utf-8')

post_url = 'https://ramganeshm-pill-detection-backend.hf.space/gradio_api/call/predict'
payload = json.dumps({
    'data': [
        {'url': img_b64},
        0.50
    ]
}).encode('utf-8')

req = urllib.request.Request(post_url, data=payload, headers={'Content-Type': 'application/json'})

print('Calling /predict with base64 url...')
with urllib.request.urlopen(req, timeout=30) as resp:
    res = json.loads(resp.read().decode('utf-8'))
    print('Predict event:', res)
    event_id = res['event_id']

sse_url = f'{post_url}/{event_id}'
req_sse = urllib.request.Request(sse_url, headers={'Accept': 'text/event-stream'})
with urllib.request.urlopen(req_sse, timeout=60) as resp:
    while True:
        line = resp.readline().decode('utf-8')
        if not line:
            break
        print('SSE:', line.strip()[:150])
