import os
import unittest
from unittest.mock import MagicMock, Mock, patch

from geovision.assistant import answer_question, validate_local_answer
from geovision.retrieval import Chunk


class ImageAnswerTests(unittest.TestCase):
    question = "Which land-cover class occupies the largest predicted pixel percentage in this image?"

    def setUp(self):
        self.stats = {"class_statistics": [{"class": "water", "percent": 22.65},
                                           {"class": "agricultural", "percent": 77.35}]}
        self.docs = [Chunk("research.pdf", 1, 1, "Research results")] * 5

    @patch.dict(os.environ, OPENAI_BASE_URL="http://localhost:11434/v1")
    def test_largest_ignores_pdf_and_llm(self):
        client = MagicMock()
        answer = answer_question(self.question, self.docs, self.stats, client=client)
        client.chat.completions.create.assert_not_called()
        self.assertFalse(answer.generated)
        self.assertFalse(answer.insufficient)
        self.assertEqual(answer.references, [])
        self.assertNotIn("[S", answer.text)
        for term in ("agricultural", "77.35%", "Calculated from model predictions", "[M]"):
            self.assertIn(term, answer.text)

    def test_missing_stats_never_uses_pdf(self):
        for stats in (None, {"class_statistics": []}):
            answer = answer_question(self.question, self.docs, stats, client=Mock())
            self.assertTrue(answer.insufficient)
            self.assertEqual(answer.references, [])

    def test_synthetic_and_tied_classes(self):
        self.stats["source"] = "synthetic demonstration"
        for row in self.stats["class_statistics"]:
            row["percent"] = 50
        answer = answer_question("Which predicted land-cover class occupies the largest pixel proportion in the selected image?", [], self.stats)
        for term in ("water", "agricultural", "synthetic", "50.00%", "[M]"):
            self.assertIn(term, answer.text)

    def test_class_lookup(self):
        answer = answer_question("What percentage of pixels are water?", self.docs, self.stats)
        self.assertIn("22.65%", answer.text)
        self.assertIn("[M]", answer.text)

    @patch.dict(os.environ, OPENAI_BASE_URL="")
    def test_research_still_uses_documents_with_stats(self):
        client = MagicMock()
        client.chat.completions.create.return_value.choices[0].message.content = '{"answer":"Research results [S5].","insufficient":false}'
        answer = answer_question("Which class has the highest IoU in the paper?", self.docs, self.stats, client=client)
        self.assertEqual(answer.references, [("S5", self.docs[4])])

    def test_document_cannot_support_image_measurement(self):
        raw = '{"claims":[{"text":"Agricultural covers 77.35% of predicted pixels.","source_ids":["S5"]}],"insufficient":false,"reason":""}'
        with self.assertRaisesRegex(ValueError, "M alone"):
            validate_local_answer(raw, self.docs, self.stats)
        answer = validate_local_answer(raw.replace("S5", "M"), self.docs, self.stats)
        self.assertIn("[M]", answer.text)
