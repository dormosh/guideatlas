"""Per-episode BM25 lexical index over node graph text.

Builds a BM25 index over the same sanitized projection text that the
embeddings use (:func:`pipeline.embedding.build_node_embedding_text`),
so the lexical and semantic engines match identical text. Every query
scores the whole corpus (bm25s precomputes sparse scores eagerly), so
type/depth/level filters can be applied after retrieval without missing
candidates that pass the filter.
"""

from __future__ import annotations

import logging
from typing import Any

import bm25s
from Stemmer import Stemmer

from guideatlas.pipeline.embedding import build_node_embedding_text

logger = logging.getLogger(__name__)

_STEMMER = Stemmer("english")


class BM25Index:
    """Lexical BM25 index over a list of node dicts.

    Nodes whose projection text is empty are excluded from the corpus.
    """

    def __init__(self, nodes: list[dict[str, Any]]) -> None:
        self._doc_ids: list[str] = []
        self._retriever: bm25s.BM25 | None = None
        texts: list[str] = []
        for node in nodes:
            text = build_node_embedding_text(node).strip()
            if not text:
                continue
            self._doc_ids.append(node["id"])
            texts.append(text)
        if texts:
            corpus = bm25s.tokenize(
                texts,
                stopwords="en",
                stemmer=_STEMMER,
                show_progress=False,
            )
            retriever = bm25s.BM25()
            retriever.index(corpus, show_progress=False)
            self._retriever = retriever

    @property
    def is_empty(self) -> bool:
        """True when no node has indexable text."""
        return self._retriever is None

    def scores_for(self, query: str) -> dict[str, float]:
        """Return BM25 scores (node_id → score) for the indexed nodes.

        Nodes with no token overlap are omitted (equivalent to 0.0).
        An empty query returns ``{}``.
        """
        if self._retriever is None or not query.strip():
            return {}
        query_tokens = bm25s.tokenize(
            [query],
            stopwords="en",
            stemmer=_STEMMER,
            show_progress=False,
        )
        results = self._retriever.retrieve(
            query_tokens,
            k=len(self._doc_ids),
            show_progress=False,
        )
        documents = results.documents[0]
        scores = results.scores[0]
        return {
            self._doc_ids[int(doc)]: float(score)
            for doc, score in zip(documents, scores, strict=True)
            if score > 0.0
        }
