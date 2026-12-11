<div align="center">

# Grand Theft Apparel

**A multimodal caption workbench for fashion catalogs**

Drop in a product photo, add whatever catalog details you have, and generate a caption you can put back in the catalog.

**FastAPI · FashionSigLIP adapters · Docker · GitHub Actions**

[Try the live demo](https://grand-theft-apparel.fastapicloud.dev/) · [Run it](#run-it) · [Workbench](#workbench) · [API](#api) · [Connect a model](#connect-a-model) · [Deploy](#deploy)

</div>

![Hemline Caption Studio showing a rust-brown crossbody bag, optional catalog details, and the sample caption](docs/studio.png)

The workbench is called **Hemline**. It comes with a labeled sample, so you can try the layout before installing any model weights. Upload captioning turns on when a local model adapter loads.

## Run it

```sh
git clone https://github.com/kenakeny/Grand-Theft-Apparel.git
cd Grand-Theft-Apparel
docker compose up --build
```

Open the [studio](http://127.0.0.1:8000/) or try the endpoints in [Swagger](http://127.0.0.1:8000/docs).

For Python development with uv and the locked Python 3.12 environment:

```sh
uv run --locked python -m uvicorn app:app --reload
uv run --locked python -m unittest discover -s tests -v
```

## Workbench

| What you can do | How it works |
| --- | --- |
| **Upload a batch** | Drop up to eight JPEG, PNG, or WebP photos. Optional catalog fields apply to the whole queue. |
| **Compare models** | Run two registered models on the same photo and inspect their captions and inference times together. |
| **Inspect explanations** | Switch between the original and an attribution overlay when the selected adapter returns one. |
| **Capture and export** | Take a photo on HTTPS or localhost. Copy a caption or export the batch as CSV or JSON. |
| **Watch the runtime** | Check model readiness and scrape inference counts and latency from Prometheus. |

The queue, comparison view, and camera flow grew out of [VisionAI](https://github.com/kenakeny/VisionAI). Hemline keeps the queue in the browser and stores no upload history.

## API

| Method | Route | What it returns |
| --- | --- | --- |
| POST | `/api/caption` | One caption, model name, latency, and optional explanation |
| POST | `/api/batch` | Ordered results for one to eight repeated `images` fields |
| POST | `/api/compare` | Results from the models named in `first` and `second`, in that order |
| GET | `/api/models` | Loaded model names and the default |
| GET | `/healthz`, `/api/status`, `/metrics` | Process health, model readiness, and Prometheus metrics |

```sh
curl -F 'image=@data/images/15970.jpg' \
  -F 'metadata={"articleType":"Shirts","baseColour":"Navy Blue","year":2011}' \
  http://127.0.0.1:8000/api/caption
```

The [Fashion Product Images dataset](https://www.kaggle.com/datasets/paramaggarwal/fashion-product-images-dataset) pairs each `styles.csv` row with `images/<id>.jpg`. Pass an optional row as JSON in `metadata`. Hemline reads `gender`, `masterCategory`, `subCategory`, `articleType`, `baseColour`, `season`, `year`, and `usage`. Missing fields become `Unknown`. Extra columns, including the training target `productDisplayName`, are ignored.

Each photo can be up to 8 MiB and 8192 pixels on either side. Single-photo routes also cap resolution at 20 MP. The batch API caps each photo at 4 MP and the entire request at 24 MiB. Inference returns HTTP 503 in sample mode.

## Connect a model

An adapter is an importable Python module. Its `load()` function initializes the model once at startup and returns a synchronous predictor that takes a PIL RGB image and the catalog fields. Return a caption string or `(caption, overlay)` with a PIL attribution image. The app serializes inference within each worker.

Set `CAPTION_MODEL_MODULE=caption_adapter` for one model and optionally set `CAPTION_MODEL_NAME` for display. To register several, set `CAPTION_MODELS` to a JSON object such as `{"Early fusion":"early_adapter","Intermediate fusion":"intermediate_adapter"}`. The first entry is the default.

For the Experiment 4 intermediate-fusion model, bring the matching decoder, FashionSigLIP encoder, GPT-2 tokenizer, categorical ID maps, reduced token table, and special token IDs. Its six visual features are the global embedding, four quadrants, and product-patch mean. Keep preprocessing and ID mappings aligned with the training run. The adapter also owns any occlusion or patch-gradient explanation.

For local Python, put the adapter on `PYTHONPATH` and install its dependencies in the app environment. For Docker, build a derived image with those dependencies and mount the bundle read-only at `/models`, which is on the image's `PYTHONPATH`.

## Deploy

```sh
uv run --locked --no-dev --group cloud fastapi deploy
```

FastAPI Cloud uses the `app:app` entry point and the same `uv.lock` as CI and Docker. The initial deployment runs in sample mode. For hosted inference, ship the adapter code and dependencies, load the model artifacts from private storage, and set model configuration in Cloud environment variables.

GitHub Actions tests the API, checks the browser script, and smoke-tests the Docker image. Successful pushes to `main` and version tags publish to GHCR. To deploy from GitHub, configure `FASTAPI_CLOUD_TOKEN` and `FASTAPI_CLOUD_APP_ID` in the `fastapi-cloud` environment, then run **Test and publish container** manually on `main`. [FastAPI Cloud deploy tokens](https://fastapicloud.com/docs/advanced-features/deploy-tokens/)
