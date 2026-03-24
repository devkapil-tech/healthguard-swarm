"""
Health signal embeddings for semantic search and similarity detection.

Generates vector embeddings for outbreak signals to enable:
  - Semantic deduplication (avoid double-counting same event)
  - Similar outbreak pattern retrieval
  - Cross-lingual signal matching
"""

from __future__ import annotations

from typing import Any, Optional

import numpy as np
import structlog

logger = structlog.get_logger(__name__)

EMBEDDING_MODEL_ID = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"


class HealthSignalEmbedder:
    """
    Generates multilingual embeddings for health signals.

    Uses a sentence-transformer model. Falls back to TF-IDF-style
    bag-of-words when the transformer model is unavailable.
    """

    def __init__(self) -> None:
        self._model: Optional[Any] = None
        self._initialized = False
        self._vocab: dict[str, int] = {}

    async def initialize(self) -> None:
        """Load embedding model."""
        try:
            from sentence_transformers import SentenceTransformer
            self._model = SentenceTransformer(EMBEDDING_MODEL_ID)
            self._initialized = True
            logger.info("embedder_initialized", model=EMBEDDING_MODEL_ID)
        except ImportError:
            logger.warning("sentence_transformers_unavailable_using_tfidf")
        except Exception as exc:
            logger.warning("embedder_load_failed", error=str(exc))

    def embed(self, texts: list[str]) -> np.ndarray:
        """
        Generate embeddings for a list of texts.

        Args:
            texts: List of text strings to embed.

        Returns:
            2D numpy array of shape (len(texts), embedding_dim).
        """
        if not texts:
            return np.zeros((0, 384))

        if self._initialized and self._model:
            return self._model.encode(texts, show_progress_bar=False, convert_to_numpy=True)
        return self._tfidf_embed(texts)

    def _tfidf_embed(self, texts: list[str]) -> np.ndarray:
        """Fallback: simple normalized bag-of-words embedding."""
        import re

        all_words: set[str] = set()
        tokenized = []
        for text in texts:
            words = set(re.findall(r"\b[a-z]{3,}\b", text.lower()))
            tokenized.append(words)
            all_words.update(words)

        vocab = sorted(all_words)
        vocab_idx = {w: i for i, w in enumerate(vocab)}

        vectors = np.zeros((len(texts), max(len(vocab), 1)))
        for i, words in enumerate(tokenized):
            for w in words:
                if w in vocab_idx:
                    vectors[i, vocab_idx[w]] = 1.0

        # L2 normalize
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return vectors / norms

    def cosine_similarity(self, vec_a: np.ndarray, vec_b: np.ndarray) -> float:
        """Compute cosine similarity between two vectors."""
        dot = np.dot(vec_a, vec_b)
        norm = np.linalg.norm(vec_a) * np.linalg.norm(vec_b)
        return float(dot / norm) if norm > 0 else 0.0

    def find_duplicates(
        self, texts: list[str], threshold: float = 0.92
    ) -> list[tuple[int, int, float]]:
        """
        Find near-duplicate texts by cosine similarity.

        Returns:
            List of (i, j, similarity) tuples for pairs above threshold.
        """
        embeddings = self.embed(texts)
        duplicates = []

        for i in range(len(embeddings)):
            for j in range(i + 1, len(embeddings)):
                sim = self.cosine_similarity(embeddings[i], embeddings[j])
                if sim >= threshold:
                    duplicates.append((i, j, round(sim, 4)))

        return duplicates


# Module-level singleton
signal_embedder = HealthSignalEmbedder()
