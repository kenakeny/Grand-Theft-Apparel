import logging
import os
from contextlib import asynccontextmanager
from importlib import import_module
from io import BytesIO
from pathlib import Path
from threading import Lock
from typing import Annotated

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageOps
from pydantic import BaseModel, Field, ValidationError, field_validator

STATIC = Path(__file__).with_name("static")
MAX_BYTES = 8 * 1024 * 1024
MAX_PIXELS = 20_000_000
FORM_LIMIT = MAX_BYTES + 64 * 1024
IMAGE_FORMATS = ("JPEG", "PNG", "WEBP")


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


@asynccontextmanager
async def lifespan(app: FastAPI):
    module = os.getenv("CAPTION_MODEL_MODULE", "").strip()
    app.state.predict = import_module(module).load() if module else None
    if module and not callable(app.state.predict):
        raise TypeError("The model module's load() must return a callable.")
    app.state.model = os.getenv("CAPTION_MODEL_NAME", "").strip() or module
    app.state.inference_lock = Lock()
    yield


app = FastAPI(title="Hemline Caption Studio", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=STATIC), name="static")


@app.middleware("http")
async def limit_upload(request: Request, call_next):
    if request.method == "POST" and request.url.path.rstrip("/") == "/api/caption":
        length = request.headers.get("content-length", "")
        if not length.isascii() or not length.isdecimal():
            return JSONResponse({"detail": "Content-Length is required."}, status_code=411)
        if len(length) > 10 or int(length) > FORM_LIMIT:
            return JSONResponse({"detail": "Upload an image under 8 MiB."}, status_code=413)
        if "transfer-encoding" in request.headers:
            return JSONResponse({"detail": "Send a fixed-length upload."}, status_code=400)
    return await call_next(request)


@app.get("/", include_in_schema=False)
def studio():
    return FileResponse(STATIC / "index.html")


@app.get("/healthz")
def health():
    return {"status": "ok"}


@app.get("/api/status")
def status():
    return {"model": app.state.model or None, "ready": app.state.predict is not None}


@app.post("/api/caption", response_model=Caption)
def caption(
    image: Annotated[UploadFile, File(description="JPEG, PNG or WebP up to 8 MiB")],
    metadata: Annotated[str, Form(max_length=4096, description="Optional JSON object from styles.csv")] = "{}",
):
    try:
        attributes = Attributes.model_validate_json(metadata)
    except ValidationError as exc:
        message = exc.errors()[0]
        field = ".".join(map(str, message["loc"]))
        detail = f"{field}: {message['msg']}" if field else message["msg"]
        raise HTTPException(422, detail) from exc

    data = image.file.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES:
        raise HTTPException(413, "Upload an image under 8 MiB.")
    try:
        with Image.open(BytesIO(data), formats=IMAGE_FORMATS) as original:
            if original.width * original.height > MAX_PIXELS or max(original.size) > 8192:
                raise HTTPException(413, "Image is too large. Limit: 20 MP and 8192 px per side.")
            if getattr(original, "is_animated", False):
                raise HTTPException(415, "Use a still image.")
            oriented = ImageOps.exif_transpose(original).convert("RGBA")
            photo = Image.new("RGB", oriented.size, "white")
            photo.paste(oriented, mask=oriented.getchannel("A"))
    except (OSError, ValueError, Image.DecompressionBombError) as exc:
        raise HTTPException(415, "Upload a readable JPEG, PNG or WebP image.") from exc

    if app.state.predict is None:
        raise HTTPException(503, "No caption model is loaded. The sample caption is available in the studio.")
    values = {field: str(value or "").strip() or "Unknown" for field, value in attributes.model_dump().items()}
    try:
        with app.state.inference_lock:
            result = app.state.predict(photo, values)
        if not isinstance(result, str) or not result.strip():
            raise ValueError("Model returned an empty or invalid caption.")
    except Exception as exc:
        logging.getLogger(__name__).exception("Caption inference failed")
        raise HTTPException(500, "The model could not generate a caption.") from exc
    return Caption(caption=result.strip(), model=app.state.model)
