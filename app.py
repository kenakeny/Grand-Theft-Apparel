import base64
import json
import logging
import os
from contextlib import asynccontextmanager
from importlib import import_module
from io import BytesIO
from pathlib import Path
from threading import Lock
from time import perf_counter
from typing import Annotated

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageOps
from pydantic import BaseModel, Field, ValidationError, field_validator
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Histogram, generate_latest

STATIC = Path(__file__).with_name("static")
MAX_BYTES = 8 * 1024 * 1024
MAX_PIXELS = 20_000_000
FORM_LIMIT = MAX_BYTES + 64 * 1024
IMAGE_FORMATS = ("JPEG", "PNG", "WEBP", "AVIF")
BATCH_LIMIT = 24 * 1024 * 1024
INFERENCES = Counter("hemline_inferences", "Caption model runs", ["outcome"])
LATENCY = Histogram("hemline_inference_seconds", "Time spent running a caption model")


class Attributes(BaseModel):
    gender: str | None = Field(None, max_length=100)
    masterCategory: str | None = Field(None, max_length=100)
    subCategory: str | None = Field(None, max_length=100)
    articleType: str | None = Field(None, max_length=100)
    baseColour: str | None = Field(None, max_length=100)
    season: str | None = Field(None, max_length=100)
    year: str | int | None = None
    usage: str | None = Field(None, max_length=100)

    @field_validator("year")
    @classmethod
    def normalize_year(cls, value):
        if value is None or str(value).strip() in ("", "Unknown"):
            return None
        year = str(value).strip().removesuffix(".0")
        if len(year) != 4 or not year.isascii() or not year.isdecimal():
            raise ValueError("Year must have four digits.")
        return year


class Caption(BaseModel):
    caption: str
    model: str
    inference_ms: float | None = None
    explanation: str | None = None


class BatchItem(BaseModel):
    filename: str
    prediction: Caption


class XaiSpatialMap(BaseModel):
    id: str
    label: str
    description: str
    image: str


class XaiCausalMasking(BaseModel):
    mask_fraction: float
    mask_fill: str
    product_drop: float
    background_drop: float | None = None
    delta: float | None = None
    background_eligible: bool
    product_masked_caption: str
    background_masked_caption: str | None = None


class XaiVisualToken(BaseModel):
    id: str
    label: str
    drop: float


class XaiModalityAblation(BaseModel):
    id: str
    label: str
    caption: str
    drop: float


class XaiWordAttribution(BaseModel):
    word: str
    prob: float


class DeepXaiResponse(BaseModel):
    model: str
    family: str
    caption: str
    elapsed_ms: float
    spatial_maps: list[XaiSpatialMap]
    causal_masking: XaiCausalMasking
    visual_tokens: list[XaiVisualToken]
    modality_ablations: list[XaiModalityAblation]
    word_attributions: list[XaiWordAttribution]


@asynccontextmanager
async def lifespan(app: FastAPI):
    module = os.getenv("CAPTION_MODEL_MODULE", "").strip()
    configured = json.loads(os.getenv("CAPTION_MODELS", "{}"))
    if not isinstance(configured, dict) or any(
        not isinstance(value, str) or not value.strip() or not key.strip() or len(key) > 100
        for key, value in configured.items()
    ):
        raise ValueError("CAPTION_MODELS must map model names to importable modules.")
    if module:
        configured.setdefault(os.getenv("CAPTION_MODEL_NAME", "").strip() or module, module)
    app.state.models = {}
    for name, path in configured.items():
        predict = import_module(path).load()
        if not callable(predict):
            raise TypeError(f"{path}.load() must return a callable.")
        app.state.models[name] = predict
    app.state.inference_lock = Lock()
    yield


class CachedStaticFiles(StaticFiles):
    async def get_response(self, path: str, scope):
        response = await super().get_response(path, scope)
        normalized = path.replace("\\", "/").lstrip("/")
        if response.status_code == 200 and normalized.startswith("assets/"):
            response.headers["Cache-Control"] = "public, max-age=31536000, immutable"
        return response


app = FastAPI(title="Hemline Caption Studio", lifespan=lifespan)
app.mount("/static", CachedStaticFiles(directory=STATIC), name="static")


class LimitUploads:
    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        limits = {
            "/api/caption": FORM_LIMIT,
            "/api/compare": FORM_LIMIT,
            "/api/xai": FORM_LIMIT,
            "/api/batch": BATCH_LIMIT,
        }
        if scope["type"] != "http" or scope["method"] != "POST":
            return await self.app(scope, receive, send)
        limit = limits.get(scope["path"].rstrip("/"))
        if limit is None:
            return await self.app(scope, receive, send)
        length = Request(scope).headers.get("content-length", "")
        if length.isascii() and length.isdecimal() and (len(length) > 10 or int(length) > limit):
            response = JSONResponse({"detail": "The upload exceeds the request size limit."}, status_code=413)
            return await response(scope, receive, send)
        size = 0

        async def bounded_receive():
            nonlocal size
            message = await receive()
            size += len(message.get("body", b""))
            if size > limit:
                raise HTTPException(413, "The upload exceeds the request size limit.")
            return message

        return await self.app(scope, bounded_receive, send)


app.add_middleware(LimitUploads)


@app.get("/", include_in_schema=False)
def studio():
    return FileResponse(STATIC / "index.html", headers={"Cache-Control": "no-cache"})


@app.get("/favicon.ico", include_in_schema=False)
def favicon():
    return FileResponse(STATIC / "favicon.svg", media_type="image/svg+xml")


@app.get("/healthz")
def health():
    return {"status": "ok"}


@app.get("/api/status")
def status():
    return {"model": next(iter(app.state.models), None), "ready": bool(app.state.models)}


@app.get("/api/models")
def models():
    return {"default": next(iter(app.state.models), None), "models": list(app.state.models)}


@app.get("/metrics", include_in_schema=False)
def metrics():
    return Response(generate_latest(), headers={"Content-Type": CONTENT_TYPE_LATEST})


def parse_attributes(metadata: str):
    try:
        attributes = Attributes.model_validate_json(metadata)
    except ValidationError as exc:
        message = exc.errors()[0]
        field = ".".join(map(str, message["loc"]))
        detail = f"{field}: {message['msg']}" if field else message["msg"]
        raise HTTPException(422, detail) from exc
    return {field: str(value or "").strip() or "Unknown" for field, value in attributes.model_dump().items()}


def read_photo(image: UploadFile, max_pixels=MAX_PIXELS):
    data = image.file.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES:
        raise HTTPException(413, "Upload an image under 8 MiB.")
    try:
        with Image.open(BytesIO(data), formats=IMAGE_FORMATS) as original:
            if original.width * original.height > max_pixels or max(original.size) > 8192:
                raise HTTPException(413, f"Image is too large. Limit: {max_pixels // 1_000_000} MP and 8192 px per side.")
            if getattr(original, "is_animated", False):
                raise HTTPException(415, "Use a still image.")
            oriented = ImageOps.exif_transpose(original).convert("RGBA")
            photo = Image.new("RGB", oriented.size, "white")
            photo.paste(oriented, mask=oriented.getchannel("A"))
    except (OSError, ValueError, Image.DecompressionBombError) as exc:
        raise HTTPException(415, "Upload a readable JPEG, PNG, WebP or AVIF image.") from exc
    return photo


def select_model(name):
    if not app.state.models:
        raise HTTPException(503, "No caption model is loaded.")
    name = name or next(iter(app.state.models))
    if name not in app.state.models:
        raise HTTPException(404, "The selected caption model is unavailable.")
    return name


def predict(name, photo, values):
    overlay = None
    try:
        with app.state.inference_lock, LATENCY.time():
            start = perf_counter()
            result = app.state.models[name](photo, values)
            elapsed_ms = round((perf_counter() - start) * 1000, 1)
        if isinstance(result, tuple):
            result, explanation = result
            if explanation is not None:
                explanation.thumbnail((768, 768))
                buffer = BytesIO()
                explanation.convert("RGB").save(buffer, format="JPEG", quality=85)
                overlay = "data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")
        if not isinstance(result, str) or not result.strip():
            raise ValueError("Model returned an empty or invalid caption.")
    except Exception as exc:
        INFERENCES.labels("error").inc()
        logging.getLogger(__name__).exception("Caption inference failed")
        raise HTTPException(500, "The model could not generate a caption.") from exc
    INFERENCES.labels("success").inc()
    return Caption(caption=result.strip(), model=name, inference_ms=elapsed_ms, explanation=overlay)


Upload = Annotated[UploadFile, File(description="JPEG, PNG, WebP or AVIF up to 8 MiB")]
Metadata = Annotated[str, Form(max_length=4096, description="Optional JSON object from styles.csv")]
ModelName = Annotated[str, Form(max_length=100)]


@app.post("/api/caption", response_model=Caption)
def caption(image: Upload, metadata: Metadata = "{}", model: ModelName = ""):
    values = parse_attributes(metadata)
    photo = read_photo(image)
    return predict(select_model(model), photo, values)


@app.post("/api/batch", response_model=list[BatchItem])
def batch(
    images: Annotated[list[UploadFile], File(min_length=1, max_length=8)],
    metadata: Metadata = "{}",
    model: ModelName = "",
):
    name = select_model(model)
    values = parse_attributes(metadata)
    photos = [read_photo(image, max_pixels=4_000_000) for image in images]
    return [
        BatchItem(filename=image.filename or "Product image", prediction=predict(name, photo, values))
        for image, photo in zip(images, photos)
    ]


@app.post("/api/compare", response_model=list[Caption])
def compare(image: Upload, first: ModelName, second: ModelName, metadata: Metadata = "{}"):
    if not first or not second or first == second:
        raise HTTPException(422, "Choose two different caption models.")
    names = (select_model(first), select_model(second))
    values = parse_attributes(metadata)
    photo = read_photo(image)
    return [predict(name, photo.copy(), values.copy()) for name in names]


@app.post("/api/xai", response_model=DeepXaiResponse)
def deep_xai(image: Upload, metadata: Metadata = "{}", model: ModelName = ""):
    name = select_model(model)
    values = parse_attributes(metadata)
    photo = read_photo(image)
    try:
        from caption_models.xai import run_deep_xai

        with app.state.inference_lock:
            result = run_deep_xai(name, photo, values)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    except Exception as exc:
        logging.getLogger(__name__).exception("Deep XAI failed")
        raise HTTPException(500, "Deep XAI analysis could not be completed.") from exc
    return DeepXaiResponse(**result)
