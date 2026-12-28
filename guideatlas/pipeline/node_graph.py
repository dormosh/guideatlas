"""Read-only accessor for a pre-built node graph JSON file."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import numpy as np

from guideatlas.pipeline.bm25_index import BM25Index

logger = logging.getLogger(__name__)

# Reciprocal Rank Fusion constant (standard RRF k).
_RRF_K = 60


class NodeGraph:
    """Navigate, search, and retrieve content from a hierarchical node graph.

    Attributes:
        nodes: Dict mapping node_id to full node dict. O(1) lookup.
    """

    def __init__(self, json_path: str | Path) -> None:
        self._path = Path(json_path)
        self.episode_name = self._path.stem.replace("_node_graph", "")
        try:
            self._data: dict[str, Any] = json.loads(
                self._path.read_text(encoding="utf-8")
            )
        except FileNotFoundError as e:
            raise FileNotFoundError(f"Node graph file not found: {json_path}") from e
        except json.JSONDecodeError as e:
            raise ValueError(f"Invalid JSON in node graph file: {json_path}") from e

        if "nodes" not in self._data:
            raise ValueError(f"Node graph missing 'nodes' key: {json_path}")
        self.nodes: dict[str, Any] = self._data["nodes"]
        if "search_index" in self._data:
            logger.warning(
                "search_index found in %s — file predates the embedding "
                "migration; run python -m guideatlas.tools.migrate_graphs",
                self._path,
            )
        self._embeddings: dict[str, list[float]] = self._load_embeddings()
        try:
            self._bm25: BM25Index | None = BM25Index(list(self.nodes.values()))
        except Exception as exc:  # a broken index must not block graph loading
            logger.warning("BM25 index build failed for %s: %s", self._path, exc)
            self._bm25 = None

    @property
    def path(self) -> Path:
        """Return the path to the node graph JSON file."""
        return self._path

    @property
    def embedding_count(self) -> int:
        """Number of nodes that carry an embedding vector."""
        return len(self._embeddings)

    @property
    def embeddings(self) -> dict[str, list[float]]:
        """Node id -> embedding vector (empty when no sidecar exists)."""
        return self._embeddings

    def _load_embeddings(self) -> dict[str, list[float]]:
        """Load the ``{node_id: vector}`` sidecar next to the graph file.

        Vectors live in ``<episode>_node_graph_embeddings.json``; the graph
        file itself never contains them. A missing or unreadable sidecar
        simply means the graph has no embeddings.
        """
        sidecar = self._path.with_name(self._path.stem + "_embeddings.json")
        if not sidecar.exists():
            return {}
        try:
            data = json.loads(sidecar.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            logger.warning("Failed to parse embedding sidecar: %s", sidecar)
            return {}
        if not isinstance(data, dict):
            return {}
        return {
            node_id: vector
            for node_id, vector in data.items()
            if isinstance(vector, list)
        }

    @property
    def metadata(self) -> dict[str, Any]:
        """Return the metadata dict from the node graph."""
        return self._data.get("metadata", {})

    # ------------------------------------------------------------------
    # get_toc()
    # ------------------------------------------------------------------

    def get_toc(self) -> list[dict[str, Any]]:
        """Return the full table of contents as a nested tree."""
        return self._data["toc"]

    # ------------------------------------------------------------------
    # get_node(node_id)
    # ------------------------------------------------------------------

    def get_node(self, node_id: str) -> dict[str, Any] | None:
        """Return the full node dict by ID. O(1) lookup.

        Embedding vectors are not part of node dicts — they live in the
        separate embedding sidecar file.
        """
        return self.nodes.get(node_id)

    # ------------------------------------------------------------------
    # get_children(node_id)
    # ------------------------------------------------------------------

    def get_children(self, node_id: str) -> list[dict[str, Any]]:
        """Return summary dicts for the direct children of a node."""
        node = self.nodes.get(node_id)
        if not node:
            return []
        return [
            {
                "id": cid,
                "type": self.nodes[cid]["type"],
                "title": self.nodes[cid]["title"],
            }
            for cid in node.get("children", [])
            if cid in self.nodes
        ]

    # ------------------------------------------------------------------
    # search(query)
    # ------------------------------------------------------------------

    def _pre_filter(
        self,
        node_type: str | None,
        depth: int | None,
        level: int | None,
    ) -> list[dict[str, Any]]:
        """Apply type/depth/level filters to nodes."""
        candidates: list[dict[str, Any]] = []
        for node in self.nodes.values():
            if node_type and node["type"] != node_type:
                continue
            if depth is not None and node.get("depth") != depth:
                continue
            if level is not None and node.get("level") != level:
                continue
            candidates.append(node)
        return candidates

    @staticmethod
    def search_result(
        node: dict[str, Any],
        score: float | None = None,
        semantic_score: float | None = None,
    ) -> dict[str, Any]:
        """Build a search result dict for *node*.

        *score* is the raw (unnormalized) RRF fusion value — the
        multi-guideline store normalizes the final result set. Chunk
        hits additionally carry the full (raw) chunk text inline; table
        and figure hits carry the document ``number`` when present.
        """
        result: dict[str, Any] = {
            "id": node["id"],
            "type": node["type"],
            "title": node["title"],
            "path": node.get("path_string", ""),
            "depth": node.get("depth", 0),
            "level": node.get("level", 0),
        }
        if score is not None:
            result["score"] = score
        if semantic_score is not None:
            result["semantic_score"] = semantic_score
        if node["type"] == "chunk":
            result["text"] = node.get("content", {}).get("text", "")
        if node["type"] in ("table", "figure"):
            number = node.get("content", {}).get("number")
            if number is not None:
                result["number"] = number
        return result

    def _semantic_ranking(
        self,
        query_embedding: list[float],
        candidates: list[dict[str, Any]],
    ) -> list[tuple[str, float]]:
        """(node_id, cosine similarity) pairs, best first.

        Every embedded candidate is ranked (zero similarity included);
        nodes without an embedding are skipped.
        """
        q = np.asarray(query_embedding, dtype=np.float32)
        q_norm = float(np.linalg.norm(q))

        scored: list[tuple[str, float]] = []
        for node in candidates:
            emb = self._embeddings.get(node["id"])
            if not emb:
                continue
            e = np.asarray(emb, dtype=np.float32)
            e_norm = float(np.linalg.norm(e))
            if q_norm == 0 or e_norm == 0:
                sim = 0.0
            else:
                sim = float(np.dot(q, e) / (q_norm * e_norm))
            scored.append((node["id"], sim))

        scored.sort(key=lambda x: x[1], reverse=True)
        return scored

    def _bm25_ranking(
        self,
        query: str,
        candidates: list[dict[str, Any]],
    ) -> list[str]:
        """Node IDs ranked by BM25 score, best first (filter already applied)."""
        if self._bm25 is None:
            return []
        candidate_ids = {node["id"] for node in candidates}
        ranked = [
            (nid, score)
            for nid, score in self._bm25.scores_for(query).items()
            if nid in candidate_ids
        ]
        ranked.sort(key=lambda x: x[1], reverse=True)
        return [nid for nid, _ in ranked]

    @staticmethod
    def rrf_fuse(rankings: list[list[str]]) -> dict[str, float]:
        """Fuse one or more rankings with Reciprocal Rank Fusion (k=60)."""
        fused: dict[str, float] = {}
        for ranking in rankings:
            for rank, nid in enumerate(ranking, start=1):
                fused[nid] = fused.get(nid, 0.0) + 1.0 / (_RRF_K + rank)
        return fused

    def search(
        self,
        query: str,
        node_type: str | None = None,
        depth: int | None = None,
        level: int | None = None,
        limit: int | None = None,
        query_embedding: list[float] | None = None,
    ) -> list[dict[str, Any]]:
        """Search nodes with hybrid lexical (BM25) + semantic ranking.

        Both engines match the full node text built by
        :func:`pipeline.embedding.build_node_embedding_text`. When both
        produce a ranking they are fused with Reciprocal Rank Fusion;
        otherwise the surviving engine's ranking stands. Hits carry a raw
        (unnormalized) RRF *score* plus *semantic_score* (raw cosine, only
        for embedded nodes) — the multi-guideline store normalizes the
        final result set.
        """
        candidates = self._pre_filter(node_type, depth, level)
        if not candidates:
            return []

        semantic_ranked: list[tuple[str, float]] = []
        if query_embedding:
            semantic_ranked = self._semantic_ranking(query_embedding, candidates)
            if not semantic_ranked:
                logger.warning(
                    "No embeddings found in candidates; using lexical "
                    "(BM25) search only"
                )

        rankings: list[list[str]] = []
        if semantic_ranked:
            rankings.append([nid for nid, _ in semantic_ranked])
        lexical = self._bm25_ranking(query, candidates)
        if lexical:
            rankings.append(lexical)
        if not rankings:
            return []

        fused = self.rrf_fuse(rankings)
        node_by_id = {node["id"]: node for node in candidates}
        sem_by_id = dict(semantic_ranked)
        ordered = sorted(fused.items(), key=lambda item: item[1], reverse=True)
        results = [
            self.search_result(
                node_by_id[nid], score=score, semantic_score=sem_by_id.get(nid)
            )
            for nid, score in ordered
        ]
        if limit:
            results = results[:limit]
        return results

    # ------------------------------------------------------------------
    # get_context(node_id, depth=1)
    # ------------------------------------------------------------------

    def get_context(self, node_id: str, depth: int = 1) -> dict[str, Any] | None:
        """Return a node with its children embedded up to N levels."""
        node = self.nodes.get(node_id)
        if not node:
            return None
        return self._build_context(node_id, depth)

    def _build_context(self, node_id: str, depth: int) -> dict[str, Any] | None:
        """Recursively build a node with embedded children up to *depth*."""
        node = self.nodes.get(node_id)
        if not node:
            return None

        result: dict[str, Any] = {
            "id": node["id"],
            "type": node["type"],
            "title": node["title"],
            "content": node.get("content", {}),
        }

        if depth > 0:
            children: list[dict[str, Any]] = []
            for cid in node.get("children", []):
                if cid in self.nodes:
                    child_ctx = self._build_context(cid, depth - 1)
                    if child_ctx:
                        children.append(child_ctx)
            result["children"] = children

        return result

    # ------------------------------------------------------------------
    # get_tables()
    # ------------------------------------------------------------------

    def get_tables(self) -> list[dict[str, Any]]:
        """Return a flat list of all table nodes (title, number, footer, summary)."""
        result: list[dict[str, Any]] = []
        for node in self.nodes.values():
            if node["type"] != "table":
                continue
            content = node.get("content", {})
            entry: dict[str, Any] = {
                "id": node["id"],
                "type": "table",
                "title": node.get("title", ""),
                "footer_content": content.get("footer_content", ""),
            }
            if content.get("number") is not None:
                entry["number"] = content["number"]
            if content.get("summary"):
                entry["summary"] = content["summary"]
            result.append(entry)
        return result

    # ------------------------------------------------------------------
    # get_figures()
    # ------------------------------------------------------------------

    def get_figures(self) -> list[dict[str, Any]]:
        """Return a flat list of all figure nodes (type, number, title, caption, summary)."""
        result: list[dict[str, Any]] = []
        for node in self.nodes.values():
            if node["type"] != "figure":
                continue
            content = node.get("content", {})
            entry: dict[str, Any] = {
                "id": node["id"],
                "type": "figure",
                "figure_type": content.get("type", "unknown"),
                "title": node.get("title", ""),
                "caption": content.get("caption", ""),
            }
            if content.get("number") is not None:
                entry["number"] = content["number"]
            if content.get("summary"):
                entry["summary"] = content["summary"]
            result.append(entry)
        return result

    # ------------------------------------------------------------------
    # get_subtree(node_id)
    # ------------------------------------------------------------------

    def get_subtree(self, node_id: str) -> dict[str, Any] | None:
        """Return the entire branch rooted at a node."""
        node = self.nodes.get(node_id)
        if not node:
            return None

        children: list[dict[str, Any]] = []
        for cid in node.get("children", []):
            if cid in self.nodes:
                child = self.get_subtree(cid)
                if child:
                    children.append(child)

        return {
            "id": node["id"],
            "type": node["type"],
            "title": node["title"],
            "parent_id": node.get("parent_id"),
            "children": children,
            "content": node.get("content", {}),
        }
