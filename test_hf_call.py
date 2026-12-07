import urllib.request
import json
import time

with open(r'frontend\public\sample_blister.jpg', 'rb') as f:
    img_bytes = f.read()

boundary = '----WebKitFormBoundary7MA4YWxkTrZu0gW'
body = (
    f'--{boundary}\r\n'
    f'Content-Disposition: form-data; name="files"; filename="sample.jpg"\r\n'
    f'Content-Type: image/jpeg\r\n\r\n'
).encode('utf-8') + img_bytes + f'\r\n--{boundary}--\r\n'.encode('utf-8')

upload_url = 'https://ramganeshm-pill-detection-backend.hf.space/gradio_api/upload'
req = urllib.request.Request(upload_url, data=body, headers={'Content-Type': f'multipart/form-data; boundary={boundary}'})

upload_path = None
try:
    with urllib.request.urlopen(req, timeout=30) as resp:
        upload_res = json.loads(resp.read().decode('utf-8'))
        print('Upload response:', upload_res)
        if isinstance(upload_res, list) and len(upload_res) > 0:
            upload_path = upload_res[0]
except Exception as e:
    print('Upload error:', e)

if upload_path:
    post_url = 'https://ramganeshm-pill-detection-backend.hf.space/gradio_api/call/predict'
    file_data = {
        'path': upload_path,
        'orig_name': 'sample.jpg',
        'mime_type': 'image/jpeg',
        'meta': {'_type': 'gradio.FileData'}
    }
    payload = json.dumps({'data': [file_data, 0.50]}).encode('utf-8')
    req = urllib.request.Request(post_url, data=payload, headers={'Content-Type': 'application/json'})

    print('Calling /predict with uploaded path...')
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
