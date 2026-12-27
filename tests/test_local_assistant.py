"""Offline tests of Ollama's structured response and retry logic."""
import json
import os
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from geovision.assistant import answer_question, is_local_ollama, validate_local_answer
from geovision.retrieval import Chunk


def local_payload(text="SS2D scans in four directions.", ids=None):
    return json.dumps({"claims": [{"text": text, "source_ids": ["S1"] if ids is None else ids}],
                       "insufficient": False, "reason": ""})


class MockCompletions:
    def __init__(self, responses):
        self.responses = iter(responses)
        self.calls = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(
            content=next(self.responses)))])


class LocalAssistantTests(unittest.TestCase):
    def setUp(self):
        self.chunks = [Chunk("paper.pdf", 5, 1, "SS2D scans in four directions.")]

    def mock_client(self, responses):
        calls = MockCompletions(responses)
        return SimpleNamespace(chat=SimpleNamespace(completions=calls)), calls

    def test_endpoint_detection(self):
        self.assertTrue(is_local_ollama("http://localhost:11434/v1"))
        self.assertTrue(is_local_ollama("http://127.0.0.1:11434/v1/"))
        self.assertFalse(is_local_ollama("https://api.openai.com/v1"))
        self.assertFalse(is_local_ollama("http://localhost.example.com:11434/v1"))

    def test_formats_explicit_evidence(self):
        answer = validate_local_answer(local_payload(), self.chunks)
        self.assertTrue(answer.generated)
        self.assertEqual(answer.references, [("S1", self.chunks[0])])
        self.assertIn("[S1]", answer.text)

    @patch.dict(os.environ, OPENAI_BASE_URL="http://localhost:11434/v1", OPENAI_MODEL="")
    def test_default_local_model(self):
        client, calls = self.mock_client([local_payload()])
        answer_question("SS2D?", self.chunks, client=client)
        self.assertEqual(calls.calls[0]["model"], "qwen2.5:3b")

    def test_rejects_missing_invalid_or_unsupplied_evidence(self):
        for ids in ([], ["S99"], ["M"], [123], ["S1", "S99"]):
            with self.subTest(ids=ids), self.assertRaises(ValueError):
                validate_local_answer(local_payload(ids=ids), self.chunks)

    def test_rejects_citations_outside_source_ids(self):
        for marker in ("[S99]", "[ s2 ]", "[M]"):
            with self.subTest(marker=marker), self.assertRaises(ValueError):
                validate_local_answer(local_payload("Claim " + marker), self.chunks)
        with self.assertRaises(ValueError):
            validate_local_answer(json.dumps({"claims": [], "insufficient": True,
                                              "reason": "Missing evidence [S1]"}), self.chunks)

    def test_image_id_only_with_stats(self):
        answer = validate_local_answer(local_payload("Predicted pixels.", ["M"]), [], {"pixels": 100})
        self.assertIn("[M]", answer.text)
        self.assertEqual(answer.references, [])

    def test_insufficient(self):
        answer = validate_local_answer('{"claims":[],"insufficient":true,"reason":"Evidence does not state that."}',
                                       self.chunks)
        self.assertTrue(answer.insufficient)
        self.assertTrue(answer.generated)

    @patch.dict(os.environ, {"OPENAI_BASE_URL": "http://localhost:11434/v1"})
    def test_local_schema_and_retry(self):
        client, calls = self.mock_client(["not JSON", local_payload()])
        result = answer_question("SS2D?", self.chunks, model="qwen2.5:3b", client=client)
        self.assertTrue(result.generated)
        self.assertEqual(len(calls.calls), 2)
        config = calls.calls[0]["response_format"]
        self.assertEqual(config["type"], "json_schema")
        sources = config["json_schema"]["schema"]["properties"]["claims"]["items"]["properties"]["source_ids"]
        self.assertEqual(sources["items"]["enum"], ["S1"])
        self.assertEqual(sources["maxItems"], 1)

    @patch.dict(os.environ, {"OPENAI_BASE_URL": "http://localhost:11434/v1"})
    def test_invalid_twice_falls_back_without_fabrication(self):
        client, calls = self.mock_client([local_payload(ids=["S99"]), local_payload(ids=[])])
        result = answer_question("SS2D?", self.chunks, model="qwen2.5:3b", client=client)
        self.assertFalse(result.generated)
        self.assertTrue(result.insufficient)
        self.assertEqual(len(calls.calls), 2)


if __name__ == "__main__":
    unittest.main()
