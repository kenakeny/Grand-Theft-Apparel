# Hemline Caption Studio

FastAPI app for generating short fashion product captions from a photo and optional catalog attributes. The bundled crossbody photo and its labeled sample caption let you try the studio before installing a model.

## Run

```sh
docker compose up --build
```

Open [the studio](http://127.0.0.1:8000) or [the interactive API docs](http://127.0.0.1:8000/docs).

For local development with Python 3.12:

```sh
python -m pip install -r requirements.txt httpx==0.28.1
python -m unittest discover -s tests -v
python -m uvicorn app:app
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

## Dataset and API

The [Fashion Product Images dataset](https://www.kaggle.com/datasets/paramaggarwal/fashion-product-images-dataset) joins `styles.csv` rows to `images/<id>.jpg`. Send the image and optionally the row as a JSON string. The API uses `gender`, `masterCategory`, `subCategory`, `articleType`, `baseColour`, `season`, `year`, and `usage`. Blank or missing values become `Unknown`. The target column `productDisplayName` and extra columns are ignored. JPEG, PNG and WebP are supported up to 8 MiB, 20 megapixels, and 8192 pixels on either side.

```sh
curl -F 'image=@data/images/15970.jpg' \
  -F 'metadata={"articleType":"Shirts","baseColour":"Navy Blue","year":2011}' \
  http://127.0.0.1:8000/api/caption
```

`GET /healthz` checks the process, and `GET /api/status` reports whether a caption model is ready. `POST /api/caption` returns `{"caption":"…","model":"…"}` or HTTP 503 if no model is configured. Images are processed locally and the app keeps no upload history.

## CI/CD

GitHub Actions runs API tests, checks the browser script, and builds and smoke-tests the container on pull requests, pushes to `main`, and `v*` tags. After a successful push build, it publishes the verified image to `ghcr.io/<owner>/<repo>` with an immutable-by-convention commit tag and either `latest` on main or the pushed version tag. GHCR is the delivery target. For deployment, run the image on your host with access control and mount your model bundle there.
