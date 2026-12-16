"""LLM generation, with and without retrieved context."""

from __future__ import annotations

from google import genai
from google.genai import types

from rag.store import RetrievedChunk

NO_ANSWER = "I don't have enough information in the provided documents to answer that."

RAG_SYSTEM_PROMPT = f"""You are a careful assistant that answers questions using ONLY the \
numbered context passages provided.

Rules:
- Use only the context. Do not use outside knowledge.
- If the context does not contain the answer, reply exactly: "{NO_ANSWER}"
- Cite the passages you relied on with their numbers, e.g. [1] or [2][3].
- Be concise and precise."""

PLAIN_SYSTEM_PROMPT = "Answer the question concisely. If you do not know, say so."


def build_prompt(question: str, chunks: list[RetrievedChunk]) -> str:
    """Inject retrieved chunks into the prompt as numbered, labelled passages."""
    passages = "\n\n".join(
        f"[{i}] (source: {chunk.citation})\n{chunk.text}"
        for i, chunk in enumerate(chunks, start=1)
    )
    return f"Context:\n{passages}\n\nQuestion: {question}\n\nAnswer:"


class GeminiGenerator:
    def __init__(self, api_key: str | None, model: str) -> None:
        if not api_key:
            raise RuntimeError(
                "GEMINI_API_KEY is not set. Copy .env.example to .env and add your key "
                "(free at https://aistudio.google.com/apikey)."
            )
        self._client = genai.Client(api_key=api_key)
        self._model = model

    def _generate(self, prompt: str, system: str) -> str:
        response = self._client.models.generate_content(
            model=self._model,
            contents=prompt,
            config=types.GenerateContentConfig(system_instruction=system, temperature=0.2),
        )
        return (response.text or "").strip()

    def answer_with_context(self, question: str, chunks: list[RetrievedChunk]) -> str:
        return self._generate(build_prompt(question, chunks), RAG_SYSTEM_PROMPT)

    def answer_without_context(self, question: str) -> str:
        return self._generate(question, PLAIN_SYSTEM_PROMPT)
