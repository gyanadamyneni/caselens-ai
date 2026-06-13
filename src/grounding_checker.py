from __future__ import annotations

import json
import re
from typing import Dict, List
from google import genai

from .config import GEMINI_API_KEY, GEMINI_MODEL


class GroundingChecker:
    def __init__(self):
        if not GEMINI_API_KEY:
            raise ValueError("GEMINI_API_KEY is missing. Create a .env file and add your key.")
        self.client = genai.Client(api_key=GEMINI_API_KEY)

    def _context_block(self, sources: List[Dict]) -> str:
        return "\n\n".join(
            f"[Source {i}] {src.get('source', 'unknown')} "
            f"page {src.get('page_start', src.get('page', 'unknown'))} "
            f"| score {src.get('score', 0.0)}\n{src.get('text', '')}"
            for i, src in enumerate(sources, start=1)
        )

    @staticmethod
    def _get_max_source_score(sources: List[Dict]) -> float:
        scores = []

        for src in sources:
            try:
                scores.append(float(src.get("score", 0.0)))
            except (TypeError, ValueError):
                scores.append(0.0)

        return max(scores) if scores else 0.0

    @staticmethod
    def _retrieval_confidence_cap(max_score: float) -> float:
        """
        Caps LLM confidence based on FAISS retrieval strength.

        This prevents the model from saying confidence = 1.0
        when the retrieved source chunks are only weak/moderate matches.
        """
        if max_score < 0.25:
            return 0.45
        if max_score < 0.35:
            return 0.55
        if max_score < 0.45:
            return 0.70
        if max_score < 0.55:
            return 0.85
        return 1.0

    def check(self, question: str, answer: str, sources: List[Dict]) -> Dict:
        if not sources:
            return {
                "label": "not supported",
                "confidence": 0.0,
                "reason": "No retrieved source chunks were available.",
                "unsupported_claims": [answer] if answer else [],
                "max_source_score": 0.0,
                "retrieval_confidence_cap": 0.0,
            }

        context = self._context_block(sources)

        prompt = f"""
You are a strict grounding evaluator.

Your job is to evaluate whether the ANSWER is supported by the SOURCES.

Important rules:
1. Do not judge whether the answer is legally correct in the real world.
2. Only judge whether the answer is supported by the provided sources.
3. If the answer adds claims not found in the sources, mark it partially supported or not supported.
4. If the sources are weak, vague, or indirect, avoid giving high confidence.
5. Return ONLY valid JSON.

Return JSON with this exact schema:
{{
  "label": "supported" | "partially supported" | "not supported",
  "confidence": 0.0-1.0,
  "reason": "short explanation",
  "unsupported_claims": ["claim 1", "claim 2"]
}}

Question:
{question}

Answer:
{answer}

Sources:
{context}
""".strip()

        response = self.client.models.generate_content(
            model=GEMINI_MODEL,
            contents=prompt,
        )

        raw = response.text or "{}"
        data = self._parse_json(raw)

        max_source_score = self._get_max_source_score(sources)
        retrieval_cap = self._retrieval_confidence_cap(max_source_score)

        try:
            llm_confidence = float(data.get("confidence", 0.5))
        except (TypeError, ValueError):
            llm_confidence = 0.5

        llm_confidence = max(0.0, min(1.0, llm_confidence))

        final_confidence = min(llm_confidence, retrieval_cap)

        if data["label"] == "not supported":
            final_confidence = min(final_confidence, 0.50)

        if data["label"] == "partially supported":
            final_confidence = min(final_confidence, 0.75)

        data["confidence"] = round(final_confidence, 2)
        data["max_source_score"] = round(max_source_score, 3)
        data["retrieval_confidence_cap"] = round(retrieval_cap, 2)

        return data

    @staticmethod
    def _parse_json(raw: str) -> Dict:
        raw = raw.strip()
        raw = re.sub(r"^```json\s*", "", raw)
        raw = re.sub(r"^```\s*", "", raw)
        raw = re.sub(r"\s*```$", "", raw)

        try:
            data = json.loads(raw)
        except json.JSONDecodeError:
            data = {
                "label": "partially supported",
                "confidence": 0.5,
                "reason": "The grounding response could not be parsed as JSON.",
                "unsupported_claims": [],
                "raw": raw,
            }

        label = str(data.get("label", "partially supported")).lower().strip()

        if label not in {"supported", "partially supported", "not supported"}:
            label = "partially supported"

        data["label"] = label

        if "unsupported_claims" not in data or not isinstance(data["unsupported_claims"], list):
            data["unsupported_claims"] = []

        if "reason" not in data:
            data["reason"] = "No explanation provided by grounding checker."

        return data