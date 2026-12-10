# Hemline Caption Studio

FastAPI app for generating short fashion product captions from a photo and optional catalog attributes. The bundled crossbody photo and its labeled sample caption let you try the studio before installing a model.

## Run

```sh
docker compose up --build
```

Open [the studio](http://127.0.0.1:8000) or [the interactive API docs](http://127.0.0.1:8000/docs).

For local development with uv and Python 3.12:

```sh
uv run --locked python -m unittest discover -s tests -v
uv run --locked python -m uvicorn app:app
```

## Connect your model

Set `CAPTION_MODEL_MODULE` to an importable Python module and optionally set `CAPTION_MODEL_NAME` for display. The module exposes `load()`, which initializes the model once at startup and returns a synchronous `predict(image, attributes) -> str` function. Encoders, tokenizers, checkpoints, device placement and decoding belong inside the adapter. The server supplies an oriented RGB PIL image and a dictionary of the eight categorical values. It serializes inference calls within the worker. A configured model that fails to load causes startup to fail with the underlying error.

For standard local inference, install the model's dependencies in the same Python environment and put its adapter on `PYTHONPATH`. For Docker, use a thin image derived from Hemline to install the model's dependencies:

```dockerfile
FROM hemline:local
USER root
COPY model-requirements.txt /tmp/
RUN pip install --no-cache-dir -r /tmp/model-requirements.txt
USER 10001:10001
```

Build the base with `docker build -t hemline:local .`, then build the derived image in the model bundle's directory. Mount the adapter and artifacts into `/models`, which is already on the base image's `PYTHONPATH`:

```sh
docker run --rm -p 127.0.0.1:8000:8000 -v /absolute/model-bundle:/models:ro -e CAPTION_MODEL_MODULE=caption_adapter hemline-with-model
```

The Experiment 4 intermediate model adapter needs its matching decoder checkpoint, categorical ID maps, reduced token-ID table and special token IDs, GPT-2 tokenizer, and FashionSigLIP encoder. Its image path uses six features in order: global, four quadrants, and product-patch mean. Use the model's own export and inference configuration. Dataset category IDs and reduced vocabulary IDs must match the training run. An adapter should map unseen categories using the model's training-time fallback.

Set `CAPTION_MODELS='{"Early fusion":"early_adapter","Intermediate fusion":"intermediate_adapter"}'` to load several models. The first entry is the default. An adapter can return `(caption, explanation_image)` with an optional PIL image showing an attribution overlay. Use the explanation produced by the model's own method. For Experiment 4, the notebook's revised occlusion or patch-gradient methods are the relevant references.

## Workbench

Choose or drop up to eight images. Catalog details apply to the full queue. Select a model, optionally compare it with another, and open a queue item to inspect its caption, latency and any model-supplied explanation. Export captions and timing as JSON or CSV. A supported browser can capture photos from a camera on HTTPS or localhost. The batch queue and downloads stay in the browser.

The batch queue, comparison, camera workflow and metrics were adapted from [VisionAI](https://github.com/kenakeny/VisionAI).

## Dataset and API

The [Fashion Product Images dataset](https://www.kaggle.com/datasets/paramaggarwal/fashion-product-images-dataset) joins `styles.csv` rows to `images/<id>.jpg`. Send the image and optionally the row as a JSON string. The API uses `gender`, `masterCategory`, `subCategory`, `articleType`, `baseColour`, `season`, `year`, and `usage`. Blank or missing values become `Unknown`. The target column `productDisplayName` and extra columns are ignored. JPEG, PNG and WebP are supported up to 8 MiB, 20 megapixels, and 8192 pixels on either side.

```sh
curl -F 'image=@data/images/15970.jpg' \
  -F 'metadata={"articleType":"Shirts","baseColour":"Navy Blue","year":2011}' \
  http://127.0.0.1:8000/api/caption
```

`GET /healthz` checks the process, `GET /api/status` reports model readiness, and `GET /api/models` lists loaded models. The `/metrics` endpoint exposes model-run counts and latency to Prometheus. Images are processed in the app's runtime and the app keeps no upload history.

- `POST /api/caption` returns the caption, model, inference time and optional explanation. The `model` form field selects a registered model.
- `POST /api/batch` accepts one to eight repeated `images` form fields with shared metadata and a model. It validates all images before inference and returns results in upload order. Each image can be up to 4 MP, with a 24 MiB total request limit.
- `POST /api/compare` accepts one `image` and the model names in `first` and `second`. The response preserves that order.

Inference endpoints return HTTP 503 when no model is configured.

## CI/CD

GitHub Actions runs API tests, checks the browser script, and builds and smoke-tests the container on pull requests, pushes to `main`, and `v*` tags. After a successful push build, it publishes the verified image to `ghcr.io/<owner>/<repo>` with an immutable-by-convention commit tag and either `latest` on main or the pushed version tag. GHCR is the delivery target. For deployment, run the image on your host with access control and mount your model bundle there.

## FastAPI Cloud

The app declares the `app:app` entry point and pins Python 3.12 in `pyproject.toml`. The same `uv.lock` drives Cloud, CI and Docker. Static files are served by FastAPI and deploy with the Python source.

```sh
uv run --locked --no-dev --group cloud fastapi deploy
```

The first deploy uses your FastAPI Cloud account and starts in sample mode. For a repeatable GitHub deployment, create a deploy token for the app, set `FASTAPI_CLOUD_TOKEN` and `FASTAPI_CLOUD_APP_ID` in the repository's `fastapi-cloud` environment secrets, then manually run the **Test and publish container** workflow on `main`. The Cloud job runs after verification. [FastAPI Cloud deploy tokens](https://fastapicloud.com/docs/advanced-features/deploy-tokens/)

For hosted inference, include the adapter as importable application code, declare its runtime dependencies and update the lockfile. Arrange for the adapter to read or download the matching artifacts from private storage at startup. Supply storage credentials and `CAPTION_MODELS` via Cloud environment settings. Model files and local secrets are excluded from the deployment package. Check model startup memory and latency against the selected instance size before enabling inference on the public endpoint. [FastAPI Cloud instance sizes](https://fastapicloud.com/docs/advanced-features/instance-sizes/)
