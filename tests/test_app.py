import os
import sys
import unittest
from io import BytesIO
from types import ModuleType
from unittest.mock import patch

from fastapi.testclient import TestClient
from PIL import Image

from app import FORM_LIMIT, app


def photo_upload():
    photo = BytesIO()
    Image.new("RGBA", (12, 8), (0, 0, 0, 0)).save(photo, format="PNG")
    return {"image": ("product.png", photo.getvalue(), "image/png")}


class CaptionTests(unittest.TestCase):
    def test_model_receives_rgb_photo_and_categorical_values(self):
        calls = []

        def predict(photo, attributes):
            calls.append((photo, attributes))
            return " Brown crossbody bag "

        model = ModuleType("test_caption_model")
        model.load = lambda: predict
        with (
            patch.dict(sys.modules, {model.__name__: model}),
            patch.dict(os.environ, CAPTION_MODEL_MODULE=model.__name__, CAPTION_MODEL_NAME="Test fusion"),
            TestClient(app) as client,
        ):
            self.assertEqual(client.get("/api/status").json(), {"ready": True, "model": "Test fusion"})
            response = client.post("/api/caption", files=photo_upload(), data={
                "metadata": '{"baseColour":" Brown ","year":"2012.0","productDisplayName":"Ignored"}',
            })
        self.assertEqual(response.json(), {"caption": "Brown crossbody bag", "model": "Test fusion"})
        photo, attributes = calls[0]
        self.assertEqual(photo.mode, "RGB")
        self.assertEqual(photo.getpixel((0, 0)), (255, 255, 255))
        self.assertEqual(attributes, {
            "gender": "Unknown", "masterCategory": "Unknown", "subCategory": "Unknown",
            "articleType": "Unknown", "baseColour": "Brown", "season": "Unknown",
            "year": "2012", "usage": "Unknown",
        })

    def test_offline_studio_and_upload_validation(self):
        with patch.dict(os.environ, CAPTION_MODEL_MODULE="", CAPTION_MODEL_NAME=""), TestClient(app) as client:
            self.assertEqual(client.get("/healthz").json(), {"status": "ok"})
            self.assertEqual(client.get("/api/status").json(), {"ready": False, "model": None})
            self.assertIn("Caption <em>studio.</em>", client.get("/").text)
            self.assertEqual(client.get("/static/sample.jpg").status_code, 200)
            self.assertEqual(client.post("/api/caption", files=photo_upload()).status_code, 503)
            self.assertEqual(client.post("/api/caption", files={"image": ("fake.png", b"fake")}).status_code, 415)
            self.assertEqual(client.post("/api/caption", files=photo_upload(), data={"metadata": "[]"}).status_code, 422)
            self.assertEqual(client.post("/api/caption", headers={"Content-Length": str(FORM_LIMIT + 1)}).status_code, 413)
