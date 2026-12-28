"""Multi-guideline query module over loaded NodeGraph instances.

Holds all loaded guideline graphs and owns the multi-guideline
semantics: episode scoping, cross-guideline global ranking (one combined
BM25 index + one combined embedding matrix over every node of every
guideline, fused with RRF, with ``episode`` tagging), score
normalization, topic-mode expansion, and the query-embedding /
BM25-only fallback. Callers get plain data; presentation concerns (CSV
rendering, size warnings) stay with the consumer.

The store does not own the embedder's lifecycle — the caller that
creates the embedder (e.g. the MCP lifespan) closes it.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np
from openai import OpenAI

from guideatlas.pipeline.bm25_index import BM25Index
from guideatlas.pipeline.config import config
from guideatlas.pipeline.embedding import embed_text
from guideatlas.pipeline.node_graph import NodeGraph

logger = logging.getLogger(__name__)


class GuidelineStore:
    """Answer queries across one or all loaded guideline graphs.

    Every method accepts an optional *episode*: pass it to scope the
    query to one guideline, omit it to query across all guidelines.
    An unknown *episode* yields an empty result (``[]`` or ``None``).
    """

    def __init__(
        self,
        graphs: dict[str, NodeGraph],
        embedder: OpenAI | None = None,
    ) -> None:
        self._graphs = graphs
        self._embedder = embedder
        # Cross-guideline retrieval structures (built lazily on first
        # global search — see :meth:`_ensure_global`).
        self._global_bm25: BM25Index | None = None
        self._global_nodes: dict[str, tuple[str, dict[str, Any]]] = {}
        self._global_emb_matrix: np.ndarray[Any, Any] | None = None
        self._global_emb_ids: list[tuple[str, str]] = []

    @classmethod
    def from_dir(
        cls,
        graph_dir: Path,
        embedder: OpenAI | None = None,
    ) -> GuidelineStore:
        """Load all ``*_node_graph.json`` files (sorted) from *graph_dir*.

        Unreadable or invalid files are skipped. A missing directory
        yields an empty store.
        """
        graphs: dict[str, NodeGraph] = {}
        if graph_dir.is_dir():
            for json_file in sorted(graph_dir.glob("*_node_graph.json")):
                try:
                    graph = NodeGraph(json_file)
                except (FileNotFoundError, ValueError):
                    continue
                graphs[graph.episode_name] = graph
        return cls(graphs, embedder=embedder)

    # ------------------------------------------------------------------
    # summaries()
    # ------------------------------------------------------------------

    def summaries(self) -> list[dict[str, Any]]:
        """Return one metadata row per loaded guideline."""
        result: list[dict[str, Any]] = []
        for episode, graph in self._graphs.items():
            meta = graph.metadata
            entry: dict[str, Any] = {
                "episode": episode,
                "graph_path": str(graph.path),
            }
            if "title" in meta:
                entry["title"] = meta["title"]
            for key in (
                "total_nodes", "sections", "tables", "figures", "doi", "year"
            ):
                if key in meta:
                    entry[key] = meta[key]
            result.append(entry)
        return result

    # ------------------------------------------------------------------
    # get_toc(episode)
    # ------------------------------------------------------------------

    def get_toc(self, episode: str | None = None) -> list[dict[str, Any]]:
        """Return the TOC for one guideline, or a combined TOC for all.

        In cross-guideline mode each guideline becomes a root entry
        with id ``guideline_<episode>``.
        """
        if episode:
            graph = self._graphs.get(episode)
            if graph is None:
                return []
            return graph.get_toc()

        combined: list[dict[str, Any]] = []
        for ep, graph in self._graphs.items():
            combined.append(
                {
                    "id": f"guideline_{ep}",
                    "type": "guideline",
                    "title": graph.metadata.get("title", ep),
                    "children": graph.get_toc(),
                }
            )
        return combined

    # ------------------------------------------------------------------
    # get_node(node_id, episode)
    # ------------------------------------------------------------------

    def get_node(
        self, node_id: str, episode: str | None = None
    ) -> dict[str, Any] | None:
        """Return the full node by ID.

        Cross-guideline mode: first loaded guideline that has the node wins.
        """
        if episode:
            graph = self._graphs.get(episode)
            if graph is None:
                return None
            return graph.get_node(node_id)

        for graph in self._graphs.values():
            node = graph.get_node(node_id)
            if node:
                return node
        return None

    # ------------------------------------------------------------------
    # get_children(node_id, episode)
    # ------------------------------------------------------------------

    def get_children(
        self, node_id: str, episode: str | None = None
    ) -> list[dict[str, Any]]:
        """Return summary dicts for the direct children of a node.

        Cross-guideline mode: first loaded guideline with children wins.
        """
        if episode:
            graph = self._graphs.get(episode)
            if graph is None:
                return []
            return graph.get_children(node_id)

        for graph in self._graphs.values():
            children = graph.get_children(node_id)
            if children:
                return children
        return []

    # ------------------------------------------------------------------
    # search(query, episode, filters, limit)
    # ------------------------------------------------------------------

    def _embed_query(self, query: str) -> list[float] | None:
        """Embed the query with one retry, or None when it fails."""
        if self._embedder is None:
            return None
        for attempt in (1, 2):
            try:
                return embed_text(self._embedder, query)
            except Exception as exc:
                logger.warning(
                    "Embedding failed for search query (attempt %d): %s",
                    attempt,
                    exc,
                )
        return None

    def search(
        self,
        query: str,
        episode: str | None = None,
        *,
        node_type: str | None = None,
        depth: int | None = None,
        level: int | None = None,
        limit: int | None = None,
    ) -> list[dict[str, Any]]:
        """Search nodes by title and content text.

        Scoped mode (``episode`` given): one guideline is searched with
        its own hybrid BM25 + cosine ranking.

        Cross-guideline mode (no ``episode``): a single global ranking
        over every node of every guideline. One combined BM25 index and
        one combined embedding matrix — both built lazily on first use
        and keyed by ``episode:node_id``, since node IDs collide across
        episodes — produce one ranking per engine; the two are fused
        with Reciprocal Rank Fusion over global ranks. type/depth/level
        filters are applied after retrieval. Without an embedder (or a
        failed query embed), BM25 alone is used — every hit is scored.

        Hits are tagged with their ``episode`` and ranked by fused score
        — ties broken by raw semantic similarity (shared embedding
        scale), then ``(episode, node_id)`` — and truncated to *limit*.

        *score* is min-max normalized to 0..1 within the returned result
        set (top hit = 1.0): a relative confidence, not an absolute
        similarity. Topic-mode expansion is applied to the final list
        (see :meth:`_expand_hits`), sized by ``config.search.expand_top_n``
        and ``config.search.expand_child_cap``.
        """
        query_embedding = self._embed_query(query)

        if episode:
            graph = self._graphs.get(episode)
            if graph is None:
                return []
            scoped = graph.search(
                query,
                node_type=node_type,
                depth=depth,
                level=level,
                limit=limit,
                query_embedding=query_embedding,
            )
            for hit in scoped:
                self._tag_guideline(hit, episode)
            self._normalize_scores(scoped)
            self._expand_hits(scoped, graph)
            return scoped

        self._ensure_global()

        rankings: list[list[str]] = []
        sem_by_gid: dict[str, float] = {}
        if query_embedding:
            semantic_ranked = self._global_semantic_ranking(query_embedding)
            if semantic_ranked:
                rankings.append([gid for gid, _ in semantic_ranked])
                sem_by_gid = dict(semantic_ranked)
        lexical = self._global_lexical_ranking(query)
        if lexical:
            rankings.append(lexical)
        if not rankings:
            return []

        fused = NodeGraph.rrf_fuse(rankings)
        ordered = sorted(
            fused.items(), key=lambda item: self._global_rank_key(item, sem_by_gid)
        )

        results: list[dict[str, Any]] = []
        for gid, score in ordered:
            episode, node = self._global_nodes[gid]
            if node_type is not None and node["type"] != node_type:
                continue
            if depth is not None and node.get("depth") != depth:
                continue
            if level is not None and node.get("level") != level:
                continue
            hit = NodeGraph.search_result(
                node, score=score, semantic_score=sem_by_gid.get(gid)
            )
            hit["episode"] = episode
            self._tag_guideline(hit, episode)
            results.append(hit)
            if limit is not None and len(results) == limit:
                break
        self._normalize_scores(results)
        self._expand_hits(results, None)
        return results

    def _tag_guideline(self, hit: dict[str, Any], episode: str) -> None:
        """Attach the owning guideline's title/year when present in its
        metadata (older graphs may lack either)."""
        meta = self._graphs[episode].metadata
        if "title" in meta:
            hit["episode_title"] = meta["title"]
        if "year" in meta:
            hit["episode_year"] = meta["year"]

    # ------------------------------------------------------------------
    # Cross-guideline (global) retrieval
    # ------------------------------------------------------------------

    @staticmethod
    def _global_id(episode: str, node_id: str) -> str:
        """Composite key — node IDs collide across episodes."""
        return f"{episode}:{node_id}"

    def _ensure_global(self) -> None:
        """Build the combined cross-guideline retrieval structures (once).

        One BM25 index over every node of every graph and one
        unit-normalized embedding matrix over every embedded node, both
        keyed by ``episode:node_id``. Built lazily on the first global
        search so ``from_dir`` stays cheap.
        """
        if self._global_bm25 is not None:
            return
        corpus: list[dict[str, Any]] = []
        nodes: dict[str, tuple[str, dict[str, Any]]] = {}
        vectors: list[list[float]] = []
        emb_ids: list[tuple[str, str]] = []
        for episode, graph in self._graphs.items():
            for node in graph.nodes.values():
                gid = self._global_id(episode, node["id"])
                nodes[gid] = (episode, node)
                corpus.append({**node, "id": gid})
                emb = graph.embeddings.get(node["id"])
                if emb:
                    vectors.append(emb)
                    emb_ids.append((episode, node["id"]))
        self._global_nodes = nodes
        try:
            self._global_bm25 = BM25Index(corpus)
        except Exception as exc:  # a broken index degrades to semantic-only
            logger.warning("Global BM25 index build failed: %s", exc)
            self._global_bm25 = BM25Index([])
        if vectors:
            matrix = np.asarray(vectors, dtype=np.float32)
            norms = np.linalg.norm(matrix, axis=1, keepdims=True)
            norms[norms == 0.0] = 1.0
            self._global_emb_matrix = matrix / norms
            self._global_emb_ids = emb_ids

    def _global_semantic_ranking(
        self, query_embedding: list[float]
    ) -> list[tuple[str, float]]:
        """(global_id, cosine) pairs over every embedded node, best first.

        Ties break deterministically by ``(episode, node_id)`` so the
        ranking is reproducible regardless of float tie order.
        """
        if self._global_emb_matrix is None:
            return []
        sims = self._global_emb_matrix @ np.asarray(
            query_embedding, dtype=np.float32
        )
        order = sorted(
            range(len(sims)),
            key=lambda i: (-float(sims[i]), *self._global_emb_ids[i]),
        )
        return [
            (self._global_id(*self._global_emb_ids[i]), float(sims[i]))
            for i in order
        ]

    def _global_lexical_ranking(self, query: str) -> list[str]:
        """Global IDs ranked by BM25 score, best first (ties by ID)."""
        if self._global_bm25 is None or self._global_bm25.is_empty:
            return []
        scored = self._global_bm25.scores_for(query)
        return [gid for gid, _ in sorted(scored.items(), key=lambda kv: (-kv[1], kv[0]))]

    def _global_rank_key(
        self, item: tuple[str, float], sem_by_gid: dict[str, float]
    ) -> tuple[float, float, str, str]:
        """Global sort key: fused score, then raw semantic similarity
        (comparable across guidelines), then ``(episode, node_id)`` for a
        deterministic order."""
        gid, score = item
        episode, node_id = gid.split(":", 1)
        sem = sem_by_gid.get(gid)
        sem_key = -float(sem) if sem is not None else 1.0
        return (-float(score), sem_key, episode, node_id)

    @staticmethod
    def _normalize_scores(results: list[dict[str, Any]]) -> None:
        """Min-max normalize hit scores into [0, 1] in place (top = 1.0)."""
        if not results:
            return
        raw = [float(r["score"]) for r in results]
        lo, hi = min(raw), max(raw)
        if hi == lo:
            for r in results:
                r["score"] = 1.0
            return
        for r in results:
            r["score"] = round((float(r["score"]) - lo) / (hi - lo), 4)

    # ------------------------------------------------------------------
    # Topic-mode expansion
    # ------------------------------------------------------------------

    def _expand_hits(
        self, results: list[dict[str, Any]], graph: NodeGraph | None
    ) -> None:
        """Attach navigation menus to the final hits, in place.

        - The top ``config.search.expand_top_n`` section hits gain a
          ``children`` menu (id/type/title, capped at
          ``config.search.expand_child_cap``) plus ``total_children``.
        - Every chunk hit gains ``section_id`` / ``section_title`` from
          its parent section.
        - The top ``config.search.expand_top_n`` chunk hits additionally
          gain a ``section`` menu for the parent section.
        """
        top_n = config.search.expand_top_n
        top_sections = [h for h in results if h["type"] == "section"][:top_n]
        top_chunks = [h for h in results if h["type"] == "chunk"][:top_n]
        for hit in results:
            g = self._graph_for(hit, graph)
            if g is None:
                continue
            if hit["type"] == "section":
                if hit in top_sections:
                    self._attach_children_menu(hit, g)
            elif hit["type"] == "chunk":
                parent = self._parent_section(hit, g)
                if parent is None:
                    continue
                hit["section_id"] = parent["id"]
                hit["section_title"] = parent["title"]
                if hit in top_chunks:
                    hit["section"] = self._section_menu(parent["id"], g)

    def _graph_for(
        self, hit: dict[str, Any], default: NodeGraph | None
    ) -> NodeGraph | None:
        """Resolve the graph that owns *hit* (episode tag or single graph)."""
        if "episode" in hit:
            return self._graphs.get(hit["episode"])
        return default

    @staticmethod
    def _attach_children_menu(hit: dict[str, Any], g: NodeGraph) -> None:
        children = g.get_children(hit["id"])
        cap = config.search.expand_child_cap
        hit["children"] = children[:cap]
        hit["total_children"] = len(children)

    def _section_menu(self, section_id: str, g: NodeGraph) -> dict[str, Any]:
        """Lightweight menu for a section: title, capped children, count."""
        children = g.get_children(section_id)
        cap = config.search.expand_child_cap
        return {
            "id": section_id,
            "title": g.nodes[section_id]["title"],
            "children": children[:cap],
            "total_children": len(children),
        }

    @staticmethod
    def _parent_section(hit: dict[str, Any], g: NodeGraph) -> dict[str, Any] | None:
        """The parent section of a chunk hit, if it exists."""
        node = g.nodes.get(hit["id"])
        if node is None:
            return None
        parent_id = node.get("parent_id")
        parent = g.nodes.get(parent_id) if parent_id else None
        if parent is None or parent.get("type") != "section":
            return None
        return parent

    # ------------------------------------------------------------------
    # get_context(node_id, episode, depth)
    # ------------------------------------------------------------------

    def get_context(
        self,
        node_id: str,
        episode: str | None = None,
        depth: int = 1,
    ) -> dict[str, Any] | None:
        """Return a node with its children embedded up to *depth* levels.

        Cross-guideline mode: first loaded guideline that has the node wins.
        """
        if episode:
            graph = self._graphs.get(episode)
            if graph is None:
                return None
            return graph.get_context(node_id, depth=depth)

        for graph in self._graphs.values():
            result = graph.get_context(node_id, depth=depth)
            if result:
                return result
        return None

    # ------------------------------------------------------------------
    # get_subtree(node_id, episode)
    # ------------------------------------------------------------------

    def get_subtree(
        self, node_id: str, episode: str | None = None
    ) -> dict[str, Any] | None:
        """Return the entire branch rooted at a node.

        Cross-guideline mode: first loaded guideline that has the node wins.
        """
        if episode:
            graph = self._graphs.get(episode)
            if graph is None:
                return None
            return graph.get_subtree(node_id)

        for graph in self._graphs.values():
            result = graph.get_subtree(node_id)
            if result:
                return result
        return None

    # ------------------------------------------------------------------
    # get_tables(episode) / get_figures(episode)
    # ------------------------------------------------------------------

    def get_tables(self, episode: str | None = None) -> list[dict[str, Any]]:
        """Return a flat list of all table nodes.

        Cross-guideline mode: rows are tagged with their ``episode``.
        """
        if episode:
            graph = self._graphs.get(episode)
            if graph is None:
                return []
            return graph.get_tables()

        tables: list[dict[str, Any]] = []
        for ep, graph in self._graphs.items():
            for table in graph.get_tables():
                row = dict(table)
                row["episode"] = ep
                tables.append(row)
        return tables

    def get_figures(self, episode: str | None = None) -> list[dict[str, Any]]:
        """Return a flat list of all figure nodes.

        Cross-guideline mode: rows are tagged with their ``episode``.
        """
        if episode:
            graph = self._graphs.get(episode)
            if graph is None:
                return []
            return graph.get_figures()

        figures: list[dict[str, Any]] = []
        for ep, graph in self._graphs.items():
            for figure in graph.get_figures():
                row = dict(figure)
                row["episode"] = ep
                figures.append(row)
        return figures
