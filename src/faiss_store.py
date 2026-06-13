from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Tuple

import faiss
import numpy as np

from .chunker import Chunk
from .config import FAISS_INDEX_PATH, METADATA_PATH
from .embedder import embed_texts


class FaissStore:
    def __init__(self, index_path: Path = FAISS_INDEX_PATH, metadata_path: Path = METADATA_PATH):
        self.index_path = index_path
        self.metadata_path = metadata_path

    def exists(self) -> bool:
        return self.index_path.exists() and self.metadata_path.exists()

    def clear(self) -> None:
        if self.index_path.exists():
            self.index_path.unlink()
        if self.metadata_path.exists():
            self.metadata_path.unlink()

    def build(self, chunks: List[Chunk]) -> Dict[str, int]:
        if not chunks:
            raise ValueError("No chunks available to index.")

        vectors = embed_texts([c.text for c in chunks])
        dim = vectors.shape[1]

        # Cosine similarity over normalized embeddings = inner product search.
        index = faiss.IndexFlatIP(dim)
        index.add(vectors)

        metadata = [c.to_dict() for c in chunks]

        faiss.write_index(index, str(self.index_path))
        self.metadata_path.write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")

        return {"chunks": len(chunks), "dimensions": dim}

    def load(self) -> Tuple[faiss.Index, List[Dict]]:
        if not self.exists():
            raise FileNotFoundError("FAISS index not found. Build the index first.")

        index = faiss.read_index(str(self.index_path))
        metadata = json.loads(self.metadata_path.read_text(encoding="utf-8"))
        return index, metadata

    def search(self, query: str, top_k: int = 5) -> List[Dict]:
        index, metadata = self.load()
        query_vector = embed_texts([query])

        scores, ids = index.search(query_vector, top_k)

        results: List[Dict] = []
        for score, idx in zip(scores[0], ids[0]):
            if idx == -1:
                continue
            item = dict(metadata[int(idx)])
            item["score"] = float(score)
            results.append(item)

        return results
