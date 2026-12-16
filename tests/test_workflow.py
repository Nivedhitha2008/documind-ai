"""API workflow tests with deterministic stand-ins for external AI/vector services."""
import os
import sys
import types
import tempfile
import unittest
from pathlib import Path

# The test harness intentionally avoids downloading BGE or calling paid/network APIs.
def install_test_dependency_stubs():
    tik = types.ModuleType("tiktoken")
    class Encoding:
        def encode(self, text): return list(text)
        def decode(self, tokens): return "".join(tokens)
    tik.get_encoding = lambda name: Encoding()
    sys.modules.setdefault("tiktoken", tik)

    st = types.ModuleType("sentence_transformers")
    class SentenceTransformer:
        def __init__(self, *a, **k): pass
        def encode(self, texts, **kwargs):
            if isinstance(texts, str): return [0.1, 0.2, 0.3]
            return [[0.1, 0.2, 0.3] for _ in texts]
    st.SentenceTransformer = SentenceTransformer
    sys.modules.setdefault("sentence_transformers", st)

    ch = types.ModuleType("chromadb")
    class PersistentClient:
        def __init__(self, *a, **k): pass
        def get_or_create_collection(self, *a, **k): return object()
        def delete_collection(self, *a, **k): pass
    ch.PersistentClient = PersistentClient
    sys.modules.setdefault("chromadb", ch)

    google_genai = types.ModuleType("google.genai")
    google_types = types.ModuleType("google.genai.types")
    google_types.GenerateContentConfig = lambda **kwargs: kwargs
    google_genai.types = google_types
    google_genai.Client = lambda **kwargs: object()
    sys.modules.setdefault("google.genai", google_genai)
    sys.modules.setdefault("google.genai.types", google_types)
    import google
    google.genai = google_genai

install_test_dependency_stubs()
_TEST_TMP = tempfile.TemporaryDirectory()
os.environ["SQLITE_PATH"] = str(Path(_TEST_TMP.name) / "test.sqlite3")

from fastapi.testclient import TestClient
import app as application
from rag.store import RetrievedChunk

class FakeEmbedder:
    def embed_documents(self, texts): return [[0.1, 0.2, 0.3] for _ in texts]
    def embed_query(self, text): return [0.1, 0.2, 0.3]

class FakeStore:
    def __init__(self): self.items = []; self._collection = self
    def add(self, chunks, vectors): self.items.extend(chunks)
    def delete_source(self, source): self.items = [c for c in self.items if c.source != source]
    def count(self): return len(self.items)
    def get(self, include=None):
        return {"metadatas": [{"source": c.source} for c in self.items]}

class WorkflowTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        application.UPLOAD_DIR = Path(_TEST_TMP.name) / "uploads"
        application.UPLOAD_DIR.mkdir()
        application.pipeline.embedder = FakeEmbedder()
        application.pipeline.store = FakeStore()
        cls.client = TestClient(application.app)

    def setUp(self):
        with application.db() as conn:
            conn.execute("DELETE FROM messages")
            conn.execute("DELETE FROM conversations")
        application.pipeline.store.items.clear()

    def test_frontend_and_health_endpoint(self):
        page = self.client.get("/")
        self.assertEqual(page.status_code, 200)
        self.assertIn("Milestone AI", page.text)
        health = self.client.get("/api/health")
        self.assertEqual(health.status_code, 200)
        self.assertEqual(health.json()["status"], "ok")

    def test_upload_and_ingestion(self):
        content = ("The research report explains renewable energy storage, battery systems, "
                   "grid stability and long duration power supply. " * 5)
        response = self.client.post("/api/upload",
            files={"file": ("energy.txt", content.encode(), "text/plain")})
        self.assertEqual(response.status_code, 200, response.text)
        self.assertGreater(response.json()["chunks"], 0)
        docs = self.client.get("/api/documents").json()["documents"]
        self.assertTrue(any(d["name"] == "energy.txt" for d in docs))

    def test_retrieval_answer_citations_and_exact_refusal(self):
        content = ("The report says solar storage supports grid stability and renewable power. " * 5)
        uploaded = self.client.post("/api/upload",
            files={"file": ("report.txt", content.encode(), "text/plain")})
        self.assertEqual(uploaded.status_code, 200)
        chunk = RetrievedChunk(text=content, source="report.txt", page=None, score=0.83)
        application.pipeline.retrieve = lambda question: [chunk]
        application.call_gemini = lambda prompt, system, temperature=0.3: "Solar storage supports grid stability [1]."
        created = self.client.post("/api/conversations").json()
        answer = self.client.post("/api/chat", json={
            "message": "What does solar storage support?", "conversation_id": created["id"]})
        self.assertEqual(answer.status_code, 200, answer.text)
        self.assertEqual(answer.json()["sources"][0]["source"], "report.txt")
        self.assertIn("[1]", answer.json()["answer"])

        application.pipeline.retrieve = lambda question: [
            RetrievedChunk(text="unrelated", source="report.txt", page=None, score=0.08)]
        refused = self.client.post("/api/chat", json={
            "message": "What is the capital of France?", "conversation_id": created["id"]})
        self.assertEqual(refused.status_code, 200)
        self.assertEqual(refused.json()["answer"], application.NO_ANSWER)
        self.assertEqual(refused.json()["sources"], [])

    def test_summary_and_conversation_history(self):
        application.call_gemini = lambda prompt, system, temperature=0.3: "Summary\\nKey takeaways\\n- First point"
        summary = self.client.post("/api/summarise", json={
            "text": "A sufficiently long source text about systems and design. " * 3,
            "length": "medium", "format": "bullets"})
        self.assertEqual(summary.status_code, 200)
        self.assertIn("Key takeaways", summary.json()["summary"])
        cid = self.client.post("/api/conversations").json()["id"]
        application.pipeline.retrieve = lambda q: [
            RetrievedChunk(text="supporting context", source="report.txt", page=2, score=0.9)]
        chat = self.client.post("/api/chat", json={"message": "Remember this detail", "conversation_id": cid})
        self.assertEqual(chat.status_code, 200)
        history = self.client.get(f"/api/conversations/{cid}")
        self.assertEqual(history.status_code, 200)
        self.assertEqual(len(history.json()["messages"]), 2)
        self.assertEqual(history.json()["messages"][0]["role"], "user")

if __name__ == "__main__":
    unittest.main()
