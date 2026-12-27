import base64
import os
import unittest
from io import BytesIO
from unittest.mock import patch

from fastapi.testclient import TestClient
from PIL import Image

import api


class ApiTests(unittest.TestCase):
    client = TestClient(api.app)

    def test_health_and_docs(self):
        self.assertEqual(self.client.get("/health").json()["status"], "ok")
        self.assertEqual(self.client.get("/docs").status_code, 200)
        self.assertIn("/segment", self.client.get("/openapi.json").json()["paths"])

    def test_saved_prediction(self):
        self.assertIn("example_1", self.client.get("/examples").json())
        data = self.client.get("/examples/example_1").json()
        with Image.open(BytesIO(base64.b64decode(data["mask_png_base64"]))) as mask:
            self.assertEqual(mask.size, (512, 512))
        self.assertEqual(data["evidence"], api.saved("example_1").evidence())

    def test_unknown_examples(self):
        self.assertEqual(self.client.get("/examples/app.py").status_code, 404)
        response = self.client.post("/ask", json={"question": "test", "example_id": "example_99"})
        self.assertEqual(response.status_code, 404)

    def test_question_validation(self):
        for fields in [{"question": " "}, {"k": 11}, {"mode": "invalid"},
                       {"example_id": "../app.py"}, {"checkpoint": "other.pth"}]:
            with self.subTest(fields=fields):
                response = self.client.post("/ask", json={"question": "test", **fields})
                self.assertEqual(response.status_code, 422)

    @patch("api.index")
    def test_pixel_answer(self, index):
        data = self.client.post("/ask", json={"example_id": "example_1",
                                "question": "What percentage of pixels are water?"}).json()
        index.assert_not_called()
        self.assertIn("[M]", data["text"])
        self.assertFalse(data["generated"])

    @patch.dict(os.environ, OPENAI_BASE_URL="", OPENAI_API_KEY="unused")
    @patch("openai.OpenAI")
    def test_retrieval(self, client):
        data = self.client.post("/ask", json={"question": "segmentation", "k": 1}).json()
        client.assert_not_called()
        self.assertTrue(data["references"]["S1"]["text"])
        self.assertFalse(data["generated"])

    @patch.dict(os.environ, OPENAI_BASE_URL="http://localhost:11434/v1")
    @patch("openai.OpenAI")
    def test_local_validation_and_failure(self, client):
        create = client.return_value.chat.completions.create
        create.return_value.choices[0].message.content = "invalid"
        data = self.client.post("/ask", json={"question": "segmentation"}).json()
        self.assertTrue(data["insufficient"])
        self.assertEqual(create.call_count, 2)
        create.side_effect = ConnectionError("private details")
        response = self.client.post("/ask", json={"question": "segmentation"})
        self.assertEqual(response.status_code, 502)
        self.assertNotIn("private details", response.text)

    def upload(self, content=None, mime="image/png"):
        if content is None:
            buffer = BytesIO()
            Image.new("RGB", (8, 8)).save(buffer, "PNG")
            content = buffer.getvalue()
        return self.client.post("/segment?tta=true", files={"file": ("../../app.py", content, mime)})

    @patch("api.model")
    def test_invalid_uploads(self, model):
        self.assertEqual(self.client.post("/segment").status_code, 422)
        self.assertEqual(self.upload(b"invalid").status_code, 400)
        self.assertEqual(self.upload(mime="image/jpeg").status_code, 415)
        with patch("api.MAX_BYTES", 5):
            self.assertEqual(self.upload().status_code, 413)
        model.assert_not_called()

    @patch("api.model", side_effect=RuntimeError("CUDA unavailable"))
    def test_unavailable(self, model):
        self.assertEqual(self.upload().status_code, 503)

    @patch("api.model")
    @patch("api.vision.predict")
    def test_live_interface(self, predict, model):
        predict.return_value = api.saved("example_1")
        self.assertEqual(self.upload().status_code, 200)
        self.assertTrue(predict.call_args.kwargs["tta"])
        self.assertEqual(predict.call_args.args[1].size, (8, 8))
