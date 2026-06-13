from __future__ import annotations

from datetime import datetime
from typing import Dict, List


def make_research_memo(question: str, answer: str, grounding: Dict, sources: List[Dict]) -> str:
    source_lines = []
    for i, src in enumerate(sources, start=1):
        source_lines.append(
            f"Source {i}: {src['source']}, page {src['page_start']}, score {src.get('score', 0):.3f}\n"
            f"Excerpt: {src['text'][:700]}..."
        )

    return f"""
CASELENS AI — LEGAL RAG RESEARCH MEMO
Generated: {datetime.now().strftime('%Y-%m-%d %H:%M')}

QUESTION
{question}

ANSWER
{answer}

GROUNDING CHECK
Label: {grounding.get('label', 'unknown')}
Confidence: {grounding.get('confidence', 'unknown')}
Reason: {grounding.get('reason', '')}
Unsupported Claims: {', '.join(grounding.get('unsupported_claims', [])) or 'None listed'}

RETRIEVED SOURCES
{chr(10).join(source_lines)}
""".strip()
