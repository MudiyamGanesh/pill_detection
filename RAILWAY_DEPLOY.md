# Deploy pill-detection backend on Railway

This project’s FastAPI app (`server.py`) is ready for Railway. The frontend on Vercel should call this API.

## 1. Push the repo (include `best.pt`)

Railway builds from Git. Ensure `best.pt` (~63 MB) is committed or available to the build context.

```bash
git add Dockerfile railway.toml .dockerignore server.py requirements.txt best.pt kaggle_evaluation_results.json
git commit -m "Add Railway backend deploy"
git push
```

If Git LFS is required for `best.pt`, enable LFS before pushing.

## 2. Create the Railway service

1. Go to [railway.app](https://railway.app) → **New Project** → **Deploy from GitHub repo**
2. Select this repository
3. Railway will pick up `Dockerfile` + `railway.toml` automatically
4. After the first deploy, open **Settings → Networking → Generate Domain**
5. Copy the public URL, e.g. `https://pill-detection-production.up.railway.app`

## 3. Verify the API

```bash
curl -i https://YOUR-APP.up.railway.app/api/health
curl -i https://YOUR-APP.up.railway.app/api/status
curl -i -X POST "https://YOUR-APP.up.railway.app/api/predict?conf=0.5" -F "file=@some.jpg"
```

Expect HTTP 200 JSON (status may take longer on first request while weights load).

## 4. Point the Vercel frontend at Railway

### Option A — Vercel rewrite (recommended)

Edit `frontend/vercel.json`:

```json
{
  "rewrites": [
    {
      "source": "/api/:match*",
      "destination": "https://YOUR-APP.up.railway.app/api/:match*"
    },
    { "source": "/(.*)", "destination": "/index.html" }
  ]
}
```

Redeploy the frontend. Browser calls stay same-origin (`/api/...`).

### Option B — Build-time env

In Vercel project settings set:

```
VITE_API_URL=https://YOUR-APP.up.railway.app
```

Or put the same value in `frontend/.env.production`, then rebuild.

## 5. Resource notes

- Image uses **CPU** PyTorch (no GPU on typical Railway hobby plans)
- First cold start can take 30–90s while `best.pt` loads
- Prefer **at least 2 GB RAM**; RT-DETR-L + torch is memory-heavy
- Healthcheck path: `/api/health` (configured in `railway.toml`)

## Local parity

```bash
docker build -t pill-api .
docker run --rm -p 8000:8000 pill-api
curl http://localhost:8000/api/health
```
