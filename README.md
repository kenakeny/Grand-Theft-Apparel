<div align="center">

# 🌴 VICE VOGUE — Grand Theft Apparel

### Multimodal Fashion Captioning Studio

**FastAPI · React 19 · Vite · ONNX Runtime · FashionSigLIP · ResNet50 · Docker · Cloud Run**

*A multimodal fashion catalog workbench that takes product photos and optional catalog metadata, runs five pure-ONNX fusion models head-to-head or in batches, and serves them with zero PyTorch at runtime.*

[Features](#-features) · [Architecture](#-architecture) · [Getting Started](#-getting-started) · [Studio](#-vice-vogue-studio) · [Models & ONNX](#-models--onnx-pipeline) · [API](#-api-reference) · [Deployment](#%EF%B8%8F-deployment) · [Testing](#-testing--verification)

</div>

---

## 📖 Overview

We give Vice Vogue a garment photo (JPEG, PNG, WebP, or AVIF) and whatever catalog attributes we have from `styles.csv` (`gender`, `masterCategory`, `subCategory`, `articleType`, `baseColour`, `season`, `year`, `usage`), and it generates a product display caption ready for a fashion catalog.

The main comparison is across five multimodal fusion architectures — **Intermediate ViT Fusion** (3-seed GPT-2 + gated cross-attention), **Late ViT Fusion** (2-layer Transformer), **Early CNN Fusion** (ResNet50 + additive LSTM), **Intermediate CNN Fusion** (ResNet50 + concatenated LSTM), and **Late CNN Fusion** (0.65 ImageExpert + 0.35 LanguageExpert LSTM blend). All five models and both visual backbones are exported to ONNX (`652.9 MB` total) and served purely via **`onnxruntime` + `numpy` + `tokenizers` + `pillow`** with zero PyTorch imported at runtime.

Live 5-model ONNX Cloud Run studio: **[gtapparelcaption-416332134000.africa-south1.run.app](https://gtapparelcaption-416332134000.africa-south1.run.app/)** · FastAPI Cloud lightweight demo: **[grand-theft-apparel.fastapicloud.dev](https://grand-theft-apparel.fastapicloud.dev/)**

## ✨ Features

| Component | Implementation |
| --- | --- |
| **Frontend Studio** | Retro-futuristic neo-editorial **React 19 + Vite** UI (`frontend/` compiled to `static/`) with Bodoni Moda + Plus Jakarta Sans typography, Vice Plum / Miami sunset pastel palette, and custom SVG favicon (`/static/favicon.svg`, `/favicon.ico`) |
| **Lookbook Desk** | Single-photo captioning (`POST /api/caption`) with drag-and-drop upload, file picker, camera capture, collapsible 8-field Catalog Dossier (4-digit year validation), model selector, copy button, and optional attribution overlay toggle |
| **Model Runway Duel** | Head-to-head comparison (`POST /api/compare`) of two distinct models with side-by-side editorial proof cards, inline SVG **Latency Delta** bar chart, and **Crown Editorial Pick** voting |
| **Batch Shoot Queue** | Multi-image queue (`POST /api/batch`, 1–8 photos) with thumbnail previews, per-item status, throughput summary, and **CSV / JSON export** (with CSV formula-injection escaping) |
| **Telemetry & Gamification** | Inline SVG **Latency Pulse** chart, **Catalog Signal & Token Match** coverage ring, and `localStorage`-persisted **Session XP**, **Editor Rank**, **Style Streak**, and **Model Leaderboard** |
| **XAI Atelier (Explainability)** | Pure-ONNX visual attribution inspector (`Overlay` / `Original` / `Side-by-Side`, live `0%–100%` heatmap opacity slider, perceptual attribution scale), word-level **Token & Catalog Attribution** pills, and active **Model Transparency** card |
| **Visual Backbones (ONNX)** | Shared `fashion_siglip_visual.int8.onnx` (89.6 MB INT8, 5-view + foreground-pooled patch tokens) and `resnet50_encoder.onnx` (89.6 MB FP32) |
| **Caption Decoders (ONNX)** | 5 pure-`onnxruntime` loaders in `caption_models/`: `Intermediate ViT Fusion`, `Late ViT Fusion`, `Early CNN Fusion`, `Intermediate CNN Fusion`, and `Late CNN Fusion` |
| **Image Validation** | Still **JPEG, PNG, WebP, or AVIF** (native Pillow 12.2 support); EXIF auto-orient, alpha compositing onto white, size/pixel bounds, and streaming upload-limit middleware |
| **Observability** | `/healthz`, `/api/status`, `/api/models`, and Prometheus `/metrics` (`hemline_inferences`, `hemline_inference_seconds`) |
| **Cloud Hosting** | BuildKit-free multi-stage `Dockerfile` for **Google Cloud Run** (`$PORT`, `--proxy-headers`, `Cache-Control`, non-root `USER 10001:10001`), `docker compose`, and lean **FastAPI Cloud** deployment |

## 🧱 Architecture

```mermaid
flowchart TD
    U[Vice Vogue React + Vite UI] -->|POST /api/caption, /compare, /batch| A[FastAPI app.py]
    A -->|LimitUploads + EXIF/RGB/AVIF check| R[Model Registry via CAPTION_MODELS]
    R -->|ViT models| V[fashion_siglip_visual.int8.onnx]
    R -->|CNN models| C[resnet50_encoder.onnx]
    V -->|6 x 768 visual tokens| IV[Intermediate ViT Fusion - 3-seed KV-cached INT8]
    V -->|6 x 768 visual tokens| LV[Late ViT Fusion - 2-layer Transformer INT8]
    C -->|2048-d pooled vector| EC[Early CNN Fusion - LSTM FP32]
    C -->|2048-d pooled vector| LC[Late CNN Fusion - 0.75 Img + 0.25 Txt LSTM FP32]
    IV --> O[Caption + inference_ms JSON]
    LV --> O
    EC --> O
    LC --> O
    A --> M[Prometheus /metrics + /healthz]
```

### Repository structure

```text
.
├── app.py                        # FastAPI server, upload limits, static caching, /api/* routes
├── caption_models/               # Pure-onnxruntime model loaders (zero torch imports)
│   ├── cnn_common.py             # Shared ResNet50 ONNX preprocessing + beam/greedy decoding
│   ├── early_cnn.py              # "Early CNN Fusion" loader
│   ├── late_cnn.py               # "Late CNN Fusion" loader
│   ├── vit_common.py             # Shared FashionSigLIP 5-view + foreground-patch ONNX extractor
│   ├── late_vit.py               # "Late ViT Fusion" loader
│   └── intermediate_vit.py       # "Intermediate ViT Fusion" 3-seed KV-cached ensemble loader
├── onnx_models/                  # 8 exported ONNX artifacts (642.8 MB total)
├── scripts/
│   └── export_onnx.py            # PyTorch -> ONNX exporter + INT8 quantization + parity checks
├── frontend/                     # React 19 + Vite source (components, styles, API client)
├── static/                       # Compiled Vite bundle (index.html, assets/*), vice-vogue.png, favicon.svg
├── data/                         # ViT config.json and tokenizer/tokenizer.json
├── fashion-cnn-phase2/           # CNN vocabulary.json, caption_settings.json, training notebook
├── tests/
│   └── test_app.py               # API, validation, AVIF, batch, compare, and metrics tests
├── Dockerfile                    # BuildKit-free multi-stage Node 22 + Python 3.12 Cloud Run image
├── compose.yaml                  # Local Docker Compose setup (:8000)
├── pyproject.toml / uv.lock      # Runtime deps + dev/cloud/ml uv dependency groups
└── .github/workflows/ci.yml      # Unit tests, Docker smoke test, GHCR publish, FastAPI Cloud deploy
```

## 🚀 Getting Started

### Prerequisites

- **Python 3.12** and **[uv](https://docs.astral.sh/uv/)**
- **Node.js 22** and `npm` (for building or developing the React frontend)
- **Docker** (optional, for `docker compose` or Cloud Run container builds)

### Install & build locally

```bash
# 1. Install frontend deps and compile React + Vite into static/
npm install
npm run build

# 2. Install Python runtime + test dependencies
uv sync --group dev
```

### Run the backend

Start FastAPI on port `8000` with all four ONNX models registered:

```bash
# Bash / zsh
export CAPTION_MODELS='{"Intermediate ViT Fusion":"caption_models.intermediate_vit","Late ViT Fusion":"caption_models.late_vit","Early CNN Fusion":"caption_models.early_cnn","Late CNN Fusion":"caption_models.late_cnn"}'
uv run uvicorn app:app --reload
```

```powershell
# PowerShell
$env:CAPTION_MODELS = '{"Intermediate ViT Fusion":"caption_models.intermediate_vit","Late ViT Fusion":"caption_models.late_vit","Early CNN Fusion":"caption_models.early_cnn","Late CNN Fusion":"caption_models.late_cnn"}'
uv run uvicorn app:app --reload
```

Open the studio at [http://127.0.0.1:8000/](http://127.0.0.1:8000/) or interactive Swagger docs at [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs).

For frontend hot-reload during UI edits, run `npm run dev` (serves on [http://localhost:5173](http://localhost:5173)).

## 🖥️ Vice Vogue Studio

| Mode | Endpoint | Workflow |
| --- | --- | --- |
| **Lookbook Desk** | `POST /api/caption` | Drop or capture a product photo, optionally expand **Catalog Dossier** to fill `styles.csv` attributes, pick any loaded model, and inspect the generated caption, latency, and matched catalog tokens. |
| **Model Runway Duel** | `POST /api/compare` | Choose two distinct models (`first !== second`), run them on the same photo, compare captions and latency delta bars side-by-side, and crown your editorial pick for the session leaderboard. |
| **Batch Shoot Queue** | `POST /api/batch` | Queue 1–8 photos, inspect each generated caption in the proof card, and export the batch as **CSV** or **JSON**. |

All session telemetry (**Latency Pulse**, **Catalog Signal**, **XP / Editor Rank / Style Streak / Model Leaderboard**) stays in browser `localStorage`; the server stores no uploaded images or history.

## 🧠 Models & ONNX Pipeline

All five captioning models and both shared visual encoders live in `onnx_models/` (**652.9 MB total**, down from ~2.67 GB in PyTorch FP32) and run with zero PyTorch at serving time:

| Display Name | Loader Module | Visual Encoder | Decoder Artifact(s) | Decoding |
| --- | --- | --- | --- | --- |
| **Intermediate ViT Fusion** | `caption_models.intermediate_vit` | `fashion_siglip_visual.int8.onnx` (89.6 MB) | `intermediate_vit_s{42,43,44}.int8.onnx` (3 × 134.3 MB = **402.8 MB**, KV-cached INT8) | Beam 3, `lp=1.0`, 3-seed ensemble |
| **Late ViT Fusion** | `caption_models.late_vit` | `fashion_siglip_visual.int8.onnx` (89.6 MB) | `late_vit.int8.onnx` (**34.5 MB**, 2-layer Transformer INT8) | Greedy (`beam=1, lp=0.0`) |
| **Early CNN Fusion** | `caption_models.early_cnn` | `resnet50_encoder.onnx` (89.6 MB) | `early_cnn_decoder.onnx` (**9.9 MB**, additive LSTM FP32) | Greedy (`beam=1, lp=0.7`) |
| **Intermediate CNN Fusion** | `caption_models.intermediate_cnn` | `resnet50_encoder.onnx` (89.6 MB) | `intermediate_cnn_decoder.onnx` (**10.1 MB**, concat LSTM FP32) | Greedy (`beam=1, lp=0.7`) |
| **Late CNN Fusion** | `caption_models.late_cnn` | `resnet50_encoder.onnx` (89.6 MB) | `late_cnn_decoder.onnx` (**16.5 MB**, 0.65 ImageExpert + 0.35 LanguageExpert FP32) | Beam 5, `lp=1.0` |

**Visual preprocessing**:
- **ViT models**: Foreground product crop (`RGB < 245`, +8% margin on white square) → `448×448` → 5 `224×224` views (`[global, TL, TR, BL, BR]`, `mean=0.5, std=0.5`) + foreground-pooled patch tokens (`frac > 0.02`) = `6 × 768` visual tokens.
- **CNN models**: `224×224` resize → ImageNet normalization (`mean=[0.485, 0.456, 0.406]`, `std=[0.229, 0.224, 0.225]`) → ResNet50 global average pool (`2048-d`).

### Re-exporting ONNX models from PyTorch

The optional `ml` dependency group (`pyproject.toml`) pins CPU-only PyTorch wheels, `open-clip-torch`, `timm`, `transformers`, `onnx`, and `onnxscript` without bloating production runtime dependencies:

```bash
uv sync --group ml
uv run --group ml python scripts/export_onnx.py
```

To export a subset of artifacts:

```bash
uv run --group ml python scripts/export_onnx.py --only resnet early_cnn late_cnn late_vit intermediate_vit siglip
```

### Connecting a custom model adapter

Any importable Python module exposing `load() -> Callable[[PIL.Image, dict], str | tuple[str, PIL.Image | None]]` works with `app.py`. Register a single model via `CAPTION_MODEL_MODULE` (+ optional `CAPTION_MODEL_NAME`) or multiple models via `CAPTION_MODELS` JSON. The first entry is the default.

## 🔌 API Reference

| Method | Route | Description |
| --- | --- | --- |
| `GET` | `/` | Serves `static/index.html` (`Cache-Control: no-cache`) |
| `GET` | `/favicon.ico` | Serves `static/favicon.svg` (`image/svg+xml`) |
| `GET` | `/static/*` | Serves static media and immutable Vite bundles (`/static/assets/*`: `public, max-age=31536000, immutable`) |
| `GET` | `/healthz` | Liveness probe (`{"status": "ok"}`) |
| `GET` | `/api/status` | Default model and readiness (`{"model": ..., "ready": ...}`) |
| `GET` | `/api/models` | Default model and list of registered model names |
| `POST` | `/api/caption` | Single-image inference (`image`, optional `metadata` JSON, optional `model`) returning caption, `inference_ms`, and instant visual `explanation` |
| `POST` | `/api/xai` | Deep XAI attribution (`image`, optional `metadata` JSON, optional `model`) returning multi-map spatial heatmaps, visual token importance, per-word confidence, and ablation diagnostics |
| `POST` | `/api/compare` | Dual-model comparison (`image`, `first`, `second`, optional `metadata` JSON) |
| `POST` | `/api/batch` | Batch inference (`images` 1–8 files, optional `metadata` JSON, optional `model`) |
| `GET` | `/metrics` | Prometheus metrics (`hemline_inferences`, `hemline_inference_seconds`) |

**Upload & Image Limits**:
- Formats: still **JPEG, PNG, WebP, or AVIF** (animated images return `415`).
- Single-photo (`/api/caption`, `/api/compare`): max **8 MiB**, **20 MP**, **8192 px** per side.
- Batch (`/api/batch`): **1–8 images**, max **4 MP** per image, **24 MiB** total request size.
- Metadata (`styles.csv` schema): `gender`, `masterCategory`, `subCategory`, `articleType`, `baseColour`, `season`, `year` (4 digits), `usage`. Missing fields become `"Unknown"`; extra columns are ignored.
- Returns HTTP `503` (`"No caption model is loaded."`) when no model adapter is configured.

```bash
curl -F 'image=@look.avif' \
  -F 'metadata={"articleType":"Shirts","baseColour":"Navy Blue","year":2011}' \
  -F 'model=Late CNN Fusion' \
  http://127.0.0.1:8000/api/caption
```

## ☁️ Deployment

### Google Cloud Run (Full 4-Model ONNX Hosting via GCS FUSE)

`Dockerfile` uses a lean multi-stage Node 22 + Python 3.12 build with **classic Docker syntax only** (no BuildKit-only `--mount` flags). It compiles the Vite bundle, installs only lean runtime packages (`fastapi`, `uvicorn`, `pillow`, `onnxruntime`, `numpy`, `tokenizers` — zero PyTorch), runs as non-root `USER 10001:10001`, respects `$PORT` (default `8000`, including in `HEALTHCHECK`), and starts Uvicorn with `exec` and `--proxy-headers --forwarded-allow-ips='*'`.

Instead of baking 643 MB of ONNX weights into the Docker image, Cloud Run mounts `gs://devpostagent-hemline-models` read-only at `/app/model_store` via **Cloud Storage FUSE** (`--execution-environment=gen2`) and sets `MODEL_STORE_DIR=/app/model_store`. Both `.dockerignore` and `.gcloudignore` exclude `onnx_models/`, `data/`, `checkpoints/`, `node_modules/`, `.venv/`, and `tests/`, so builds stay fast and work directly from GitHub.

```bash
gcloud run deploy gtapparelcaption \
  --source . \
  --project devpostagent \
  --region africa-south1 \
  --execution-environment=gen2 \
  --memory=4Gi \
  --cpu=2 \
  --allow-unauthenticated \
  --add-volume=name=models,type=cloud-storage,bucket=devpostagent-hemline-models,readonly=true \
  --add-volume-mount=volume=models,mount-path=/app/model_store \
  --set-env-vars=MODEL_STORE_DIR=/app/model_store
```

### Docker Compose

```bash
docker compose up --build
```

Builds the lean image and mounts local `./onnx_models` and `./data` read-only at `/app/model_store` (`MODEL_STORE_DIR=/app/model_store`) on [http://127.0.0.1:8000/](http://127.0.0.1:8000/).

### FastAPI Cloud (Lightweight Frontend & API Demo)

Live URL: **[https://grand-theft-apparel.fastapicloud.dev](https://grand-theft-apparel.fastapicloud.dev)**

```bash
npm ci
npm run build
uv run --group cloud fastapi deploy
```

Because the 4 ONNX models total ~643 MB, `.fastapicloudignore` excludes `onnx_models/`, `caption_models/`, `scripts/`, `data/`, `checkpoints/`, `frontend/`, and `node_modules/` so FastAPI Cloud uploads only the lean Python backend + compiled `static/` bundle (`app:app`). Use **Google Cloud Run** for full 4-model inference.

### GitHub Actions (Auto-Deploy on Push to `main`)

`.github/workflows/ci.yml` runs automatically on pushes to `main`:
1. **`verify`**: Runs `tests/test_app.py`, builds the lean multi-stage Docker image, and smoke-tests `/healthz`, `/`, the built Vite JS/CSS bundles, `/static/vice-vogue.png`, and `/favicon.ico`.
2. **`publish`**: Publishes the verified image to GHCR.
3. **`deploy_cloud_run`**: Authenticates to GCP via **Workload Identity Federation** (keyless OIDC for `kenakeny/Grand-Theft-Apparel`) and deploys `gtapparelcaption` to Cloud Run (`africa-south1`) with the `gs://devpostagent-hemline-models` volume mount.
4. **`deploy_cloud`**: Deploys to FastAPI Cloud automatically when `FASTAPI_CLOUD_TOKEN` is configured in the `fastapi-cloud` GitHub environment (skips cleanly otherwise).

## 📊 Testing & Verification

Run the API and upload-validation test suite (covers model loading, RGB/alpha compositing, AVIF uploads, batch ordering, model comparison, upload limits, and Prometheus metrics):

```bash
uv run --group dev pytest tests/test_app.py -v
# or:
uv run --locked python -m unittest discover -s tests -v
```

| Model | CPU Latency (warm/single) | ONNX Parity vs PyTorch |
| --- | --- | --- |
| **Early CNN Fusion** | ~65–496 ms | `max_abs_diff < 1e-4` |
| **Late CNN Fusion** | ~99–196 ms | `max_abs_diff < 1e-4` |
| **Late ViT Fusion** | ~680–1240 ms (~17 ms decode + FashionSigLIP) | `max_abs_diff = 5.16e-06` |
| **Intermediate ViT Fusion** | ~4.9–6.6 s (3-seed KV-cached beam 3) | `max_abs_diff <= 1.29e-05` |

## ⚠️ Known Limitations

- **ViT catalog metadata encoding**: `data/config.json` stores `CAT_COLS` and `CAT_CARDS`, not string-to-ID vocabularies (`cat_vocabs`). Without an optional `data/cat_vocabs.json`, ViT metadata fields default to ID `0` (`"Unknown"`). If `data/cat_vocabs.json` is added, `caption_models/vit_common.py` loads it automatically.
- **Visual XAI interpretation**: ViT models return **FashionSigLIP 14×14 Patch Cosine Saliency** and CNN models return **ResNet-50 3×3 Occlusion Sensitivity** (`explanation` JPEG data URL, zero PyTorch/autograd). Saliency maps highlight spatial focus regions on the garment rather than causal proof of individual caption words.
- **FastAPI Cloud weight budget**: The 642.8 MB ONNX bundle is stored in GCS (`gs://devpostagent-hemline-models`) and mounted via Cloud Storage FUSE on Google Cloud Run (`4 GiB` RAM); `.fastapicloudignore` keeps FastAPI Cloud lean for the UI + API demo.

## 🛠️ Troubleshooting

| Problem | What to check |
| --- | --- |
| `POST /api/caption` returns `503` | `CAPTION_MODELS` or `CAPTION_MODEL_MODULE` is unset — set `CAPTION_MODELS` before starting Uvicorn |
| Cloud Run build fails on `COPY onnx_models/` | Run `uv run --group ml python scripts/export_onnx.py` first so `onnx_models/*.onnx` exist locally |
| `415 Unsupported Media Type` on upload | Confirm the file is a non-animated JPEG, PNG, WebP, or AVIF image under 8 MiB |
| Frontend assets 404 locally | Run `npm run build` so `static/index.html` and `static/assets/*` are generated |
