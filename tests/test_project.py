import unittest
from unittest.mock import patch
import tempfile
import json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from PIL import Image
from geovision.vision import demo_result, result_from_probabilities, preprocess, load_config, load_example
from geovision.retrieval import Chunk, BM25, Retriever, reciprocal_rank_fusion, read_documents
from geovision.assistant import answer_question, validate_answer, build_payload
from evaluate import score

ROOT=Path(__file__).resolve().parents[1]


class VisionTests(unittest.TestCase):
    def test_demo_consistency(self):
        demo=demo_result()
        self.assertTrue(demo.demo)
        self.assertEqual(demo.mask.shape,(512,512))
        self.assertEqual(sum(row["pixels"] for row in demo.statistics()),512**2)
        self.assertAlmostEqual(sum(row["percent"] for row in demo.statistics()),100,places=1)
        self.assertTrue(np.array_equal(demo.mask,demo_result().mask))
        self.assertEqual(demo.overlay().shape,(512,512,3))
        self.assertEqual(demo.uncertainty_map().shape,(512,512,3))

    def test_probabilities(self):
        image=np.zeros((3,4,3),dtype=np.uint8)
        p=np.zeros((7,3,4));p[1]=.8;p[2]=.2
        result=result_from_probabilities(image,p)
        self.assertEqual(result.statistics()[1]["percent"],100)
        self.assertEqual(result.statistics()[0]["mean_confidence"],None)
        self.assertAlmostEqual(result.confidence.mean(),.8)
        with self.assertRaises(ValueError): result_from_probabilities(image,p*2)

    def test_preprocess(self):
        image, tensor=preprocess(Image.new("RGB",(12,9),(255,0,0)))
        self.assertEqual(image.shape,(512,512,3))
        self.assertEqual(tensor.shape,(3,512,512))
        self.assertAlmostEqual(float(tensor[0,0,0]),(1-.485)/.229,places=5)

    def test_config(self):
        self.assertEqual(load_config()["depths"],[2,3,4,2])

    def test_real_examples(self):
        metrics=json.loads((ROOT/"checkpoints/metrics.json").read_text())
        self.assertEqual(load_config(ROOT/"checkpoints/model_config.example.json"),metrics["model_config"])
        for p in sorted((ROOT/"examples").glob("*.npz")):
            example=load_example(p)
            self.assertFalse(example.demo)
            data=example.evidence()
            self.assertIn("Precomputed",data["source"])
            self.assertAlmostEqual(data["provenance"]["checkpoint_validation_miou"],metrics["best_miou"])
            self.assertEqual(sum(row["pixels"] for row in data["class_statistics"]),512*512)
            self.assertAlmostEqual(sum(row["percent"] for row in data["class_statistics"]),100,places=1)
            self.assertEqual(example.color_mask().shape,(512,512,3))
        self.assertEqual(len(list((ROOT/"examples").glob("*.npz"))),4)

    def test_reject_invalid_example(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)/"bad.npz"
            np.savez(p,image=np.zeros((512,512,3),dtype=np.uint8),
                     mask=np.full((512,512),7,dtype=np.uint8),confidence=np.ones((512,512),dtype=np.float32))
            p.with_suffix(".json").write_text('{"best_validation_miou":0.5,"image_shape":[512,512]}')
            with self.assertRaises(ValueError): load_example(p)



class RetrievalTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.chunks=[Chunk("x.pdf",1,1,"water flood coast stream"),
                    Chunk("x.pdf",2,1,"convnext bridge token channel feature"),
                    Chunk("x.pdf",3,1,"tree forest vegetation")]
        cls.index=Retriever(cls.chunks,backend="offline")

    def test_bm25(self):
        self.assertEqual(int(np.argmax(BM25([c.text for c in self.chunks]).scores("forest vegetation"))),2)

    def test_retrieval_modes(self):
        for mode in ("vector","bm25","hybrid"):
            self.assertEqual(self.index.search("convnext bridge",mode,1)[0].page,2)
            self.assertEqual(self.index.search("xyzzynonword",mode,1),[])

    def test_fusion(self):
        self.assertEqual(reciprocal_rank_fusion([[0,1,2],[1,2,3]])[0],1)

    def test_pdf_citations(self):
        chunks=read_documents(ROOT/"knowledge")
        self.assertGreater(len(chunks),14)
        self.assertEqual(len({c.id for c in chunks}),len(chunks))
        self.assertEqual({c.page for c in chunks},set(range(1,15)))
        self.assertTrue(all(len(c.text.split())<=180 for c in chunks))

    def test_eval_pages(self):
        relevant={"pages":[1,2]}
        x=Chunk("CNV-MUNet-paper.pdf",1,1,"a")
        y=Chunk("CNV-MUNet-paper.pdf",1,2,"b")
        wrong=Chunk("other.pdf",2,1,"c")
        self.assertEqual(score(relevant,[wrong,x,y]),{"hit":1,"recall":.5,"rr":.5})


class AssistantTests(unittest.TestCase):
    def setUp(self):
        self.c=Chunk("paper.pdf",5,1,"SS2D scans in four directions.")

    @patch.dict("os.environ", OPENAI_BASE_URL="")
    def test_retrieval_only(self):
        out=answer_question("what is SS2D?",[self.c])
        self.assertFalse(out.generated)
        self.assertEqual(out.references[0][1].page,5)

    def test_valid_answer(self):
        out=validate_answer(json.dumps({"answer":"Four directions [S1].","insufficient":False}),[self.c])
        self.assertTrue(out.generated)
        self.assertEqual(out.references,[("S1",self.c)])

    def test_invalid_answer(self):
        for text in ("Made up [S99]","No citation","Image [M]"):
            with self.assertRaises(ValueError):
                validate_answer(json.dumps({"answer":text,"insufficient":False}),[self.c])

    def test_image_reference(self):
        out=validate_answer('{"answer":"Synthetic data [M].","insufficient":false}',[],{"source":"demo"})
        self.assertTrue(out.generated)

    def test_insufficient(self):
        out=answer_question("unknown",[])
        self.assertTrue(out.insufficient)

    @patch.dict("os.environ", OPENAI_BASE_URL="")
    def test_mock_generation(self):
        class Completion:
            def create(self,**kwargs):
                payload=json.loads(kwargs["messages"][1]["content"])
                assert payload["document_excerpts"][0]["page"]==5
                return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content='{"answer":"Four directions [S1].","insufficient":false}'))])
        client=SimpleNamespace(chat=SimpleNamespace(completions=Completion()))
        out=answer_question("How many directions?",[self.c],client=client)
        self.assertTrue(out.generated)

if __name__=="__main__": unittest.main()
