from __future__ import annotations

from typing import Dict, List
from google import genai

from .config import GEMINI_API_KEY, GEMINI_MODEL


class GeminiGenerator:
    def __init__(self):
        if not GEMINI_API_KEY:
            raise ValueError("GEMINI_API_KEY is missing. Create a .env file and add your key.")
        self.client = genai.Client(api_key=GEMINI_API_KEY)

    def _context_block(self, sources: List[Dict]) -> str:
        blocks = []
        for i, src in enumerate(sources, start=1):
            blocks.append(
                f"[Source {i}] Document: {src['source']} | Page: {src['page_start']} | Score: {src.get('score', 0):.3f}\n"
                f"{src['text']}"
            )
        return "\n\n".join(blocks)

    def answer(self, question: str, sources: List[Dict], mode: str = "Direct Answer") -> str:
        context = self._context_block(sources)

        if mode == "Legal Argument":
            output_style = (
                "Write the response like a legal research note. Use headings: Issue, Relevant Facts, "
                "Argument, Supporting Sources, Limitations."
            )
        elif mode == "Weakness Finder":
            output_style = (
                "Identify weaknesses, missing proof, contradictions, and unsupported claims. "
                "Be careful and source every point."
            )
        elif mode == "Timeline":
            output_style = "Create a chronological timeline only from the provided sources."
        else:
            output_style = "Give a clear answer with bullet points and cite Source numbers."

        prompt = f"""
You are CaseLens AI, a legal-document RAG assistant.

Rules:
1. Use ONLY the retrieved sources below.
2. Do NOT use outside knowledge.
3. If the sources do not answer the question, say: "The uploaded document does not contain enough evidence to answer this."
4. Cite sources inline using [Source 1], [Source 2], etc.
5. Do not invent case law, statutes, facts, dates, names, or page numbers.

User question:
{question}

Retrieved sources:
{context}

Output style:
{output_style}
""".strip()

        response = self.client.models.generate_content(
            model=GEMINI_MODEL,
            contents=prompt,
        )
        return response.text or "No answer generated."
