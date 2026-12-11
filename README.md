<div align="center">

# Grand Theft Apparel

**A multimodal caption workbench for fashion catalogs**

Drop in a product photo, add whatever catalog details you have, and generate a caption you can put back in the catalog.

**React · FastAPI · FashionSigLIP adapters · Docker · GitHub Actions**

[Try the live demo](https://grand-theft-apparel.fastapicloud.dev/) · [Run it](#run-it) · [Workbench](#workbench) · [API](#api) · [Connect a model](#connect-a-model) · [Deploy](#deploy)

</div>

![Vice Vogue caption studio showing a rust-brown crossbody bag, optional catalog details, and the sample caption](docs/studio.png)

The **Vice Vogue** workbench borrows its masthead from the project presentation. It comes with a labeled sample. Upload captioning turns on when a local model adapter loads.

## Run it

```sh
git clone https://github.com/kenakeny/Grand-Theft-Apparel.git
cd Grand-Theft-Apparel
docker compose up --build
```

Open the [studio](http://127.0.0.1:8000/) or try the endpoints in [Swagger](http://127.0.0.1:8000/docs).

For local development with Node 22 and uv:

```sh
npm ci
npm run build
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

### Experiment 4 export

Start with `intermediate_best.pt` from the exact Experiment 4 run and the inference metadata from that same notebook session. The checkpoint stores the model state, including GPT-2 weights. The training-time category IDs and reduced output vocabulary are separate and cannot be recovered from the tensor shapes.

| Item | What to supply |
| --- | --- |
| Decoder | `intermediate_best.pt` from Experiment 4 |
| Inference metadata | Ordered `CAT_COLS`, `cat_vocabs`, `cat_cardinalities`, ordered `valid_tokens` (reduced output index → GPT-2 token ID), `BOS_ID`, `EOS_ID`, `PAD_ID`, `MAX_LENGTH`, and `IMG_DIM` |
| GPT-2 tokenizer and config | `tokenizer.save_pretrained(...)` after adding `[PAD]`, and `models["intermediate"].gpt2.config.save_pretrained(...)` |
| Vision encoder | The `Marqo/marqo-fashionSigLIP` revision used in training, or its local OpenCLIP config and weight files. Include those files if the encoder was modified. |
| Parity sample | One image with its catalog fields and the caption the notebook actually predicted. This helps check the hosted adapter against the notebook. |

The notebook's six visual features are the global embedding, four quadrants, and product-patch mean. Start with beam size 5 and test-time augmentation off, as in the Experiment 4 evaluation. Keep the weights in private artifact storage for deployment. The full dataset and cached training embeddings are unnecessary for serving.

For local Python, put the adapter on `PYTHONPATH` and install its dependencies in the app environment. For Docker, build a derived image with those dependencies and mount the bundle read-only at `/models`, which is on the image's `PYTHONPATH`.

## Deploy

```sh
npm ci
npm run build
uv run --locked --no-dev --group cloud fastapi deploy
```

FastAPI serves the compiled React bundle from `static/`. FastAPI Cloud uploads that bundle and uses the `app:app` entry point and the same `uv.lock` as CI and Docker. The initial deployment runs in sample mode. For hosted inference, ship the adapter code and dependencies, load the model artifacts from private storage, and set model configuration in Cloud environment variables.

GitHub Actions tests the API, builds React inside Docker, and smoke-tests the image. Successful pushes to `main` and version tags publish to GHCR. To deploy from GitHub, configure `FASTAPI_CLOUD_TOKEN` and `FASTAPI_CLOUD_APP_ID` in the `fastapi-cloud` environment, then run **Test and publish container** manually on `main`. [FastAPI Cloud deploy tokens](https://fastapicloud.com/docs/advanced-features/deploy-tokens/)
