import os
import sys
import unittest
from io import BytesIO
from types import ModuleType
from unittest.mock import patch

from fastapi.testclient import TestClient
from PIL import Image

from app import FORM_LIMIT, app


def photo_upload(image_format="PNG", filename="product.png", mime="image/png"):
    photo = BytesIO()
    Image.new("RGBA", (12, 8), (0, 0, 0, 0)).save(photo, format=image_format)
    return {"image": (filename, photo.getvalue(), mime)}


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
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["caption"], "Brown crossbody bag")
        self.assertEqual(response.json()["model"], "Test fusion")
        self.assertGreaterEqual(response.json()["inference_ms"], 0)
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
            self.assertIn('id="root"', client.get("/").text)
            self.assertEqual(client.get("/static/vice-vogue.png").status_code, 200)
            self.assertEqual(client.post("/api/caption", files=photo_upload()).status_code, 503)
            self.assertEqual(client.post("/api/caption", files={"image": ("fake.png", b"fake")}).status_code, 415)
            self.assertEqual(client.post("/api/caption", files=photo_upload(), data={"metadata": "[]"}).status_code, 422)
            self.assertEqual(client.post("/api/caption", headers={"Content-Length": str(FORM_LIMIT + 1)}).status_code, 413)

    def test_batch_order_model_comparison_and_overlay(self):
        calls = []
        modules = {}
        for name in ("first_adapter", "second_adapter"):
            module = ModuleType(name)
            def load(label=name):
                def predict(photo, attributes):
                    calls.append(label)
                    return label, photo.copy()
                return predict
            module.load = load
            modules[name] = module

        with (
            patch.dict(sys.modules, modules),
            patch.dict(os.environ, CAPTION_MODELS='{"First":"first_adapter","Second":"second_adapter"}'),
            TestClient(app) as client,
        ):
            self.assertEqual(client.get("/api/models").json()["models"], ["First", "Second"])
            upload = photo_upload()["image"]
            batch = client.post("/api/batch", files=[
                ("images", ("one.png", upload[1], upload[2])), ("images", upload),
            ], data={"model": "Second"})
            self.assertEqual(batch.status_code, 200)
            self.assertEqual([row["filename"] for row in batch.json()], ["one.png", "product.png"])
            self.assertEqual(calls, ["second_adapter", "second_adapter"])
            bad = client.post("/api/batch", files=[("images", upload), ("images", ("bad.png", b"bad"))])
            self.assertEqual(bad.status_code, 415)
            self.assertEqual(len(calls), 2)
            compare = client.post("/api/compare", files=photo_upload(), data={"first": "First", "second": "Second"})
            self.assertEqual(compare.status_code, 200)
            self.assertEqual([row["model"] for row in compare.json()], ["First", "Second"])
            self.assertTrue(compare.json()[0]["explanation"].startswith("data:image/jpeg;base64,"))
            self.assertIn("hemline_inferences_total", client.get("/metrics").text)

    def test_avif_upload_succeeds(self):
        def predict(photo, attributes):
            return f"AVIF {photo.mode} {photo.size[0]}x{photo.size[1]}"

        model = ModuleType("test_avif_model")
        model.load = lambda: predict
        with (
            patch.dict(sys.modules, {model.__name__: model}),
            patch.dict(os.environ, CAPTION_MODEL_MODULE=model.__name__, CAPTION_MODEL_NAME="AVIF test"),
            TestClient(app) as client,
        ):
            response = client.post(
                "/api/caption",
                files=photo_upload(image_format="AVIF", filename="look.avif", mime="image/avif"),
            )
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["caption"], "AVIF RGB 12x8")
