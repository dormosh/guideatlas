"""Migrate node graph JSONs from the legacy search_index format to the
current sidecar format.

Legacy files store embeddings in a top-level ``search_index`` array:

    {"metadata": ..., "nodes": {...}, "search_index": [{id, ..., embedding}], "toc": ...}

Current files have no ``search_index`` key and store vectors in a sibling
``<episode>_node_graph_embeddings.json`` sidecar (a flat
``{node_id: vector}`` map); graph files never contain vectors.

Usage:
    python -m guideatlas.tools.migrate_graphs [graph_dir]

Defaults to the repo's ``node_graphs/`` directory. Idempotent — files that
are already migrated are skipped.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

DEFAULT_GRAPH_DIR = Path(__file__).resolve().parents[2] / "node_graphs"


def migrate_file(path: Path) -> str:
    """Migrate a single graph file in place.

    Returns one of: "migrated (N embeddings)", "skipped (already migrated)",
    "error: <msg>".
    """
    data = json.loads(path.read_text(encoding="utf-8"))

    search_index = data.get("search_index")
    if search_index is None:
        return "skipped (already migrated)"

    nodes = data.get("nodes", {})
    before = sum(1 for e in search_index if "embedding" in e)

    moved = 0
    embeddings: dict[str, list[float]] = {}
    for entry in search_index:
        node_id = entry.get("id", "")
        if node_id not in nodes:
            print(f"    WARNING: {path.name}: index entry {node_id!r} "
                  f"has no matching node", file=sys.stderr)
            continue
        if "embedding" in entry:
            embeddings[node_id] = entry["embedding"]
            moved += 1

    if moved != before:
        print(f"    WARNING: {path.name}: moved {moved}/{before} embeddings",
              file=sys.stderr)

    del data["search_index"]
    path.write_text(
        json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    if embeddings:
        sidecar = path.with_name(path.stem + "_embeddings.json")
        sidecar.write_text(
            json.dumps(embeddings, ensure_ascii=False), encoding="utf-8"
        )
    return f"migrated ({moved} embeddings)"


def main() -> int:
    graph_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_GRAPH_DIR
    files = sorted(graph_dir.glob("*_node_graph.json"))
    if not files:
        print(f"No *_node_graph.json files found in {graph_dir}", file=sys.stderr)
        return 1

    migrated = skipped = errors = 0
    for path in files:
        try:
            result = migrate_file(path)
        except (json.JSONDecodeError, OSError) as exc:
            print(f"{path.name}: error: {exc}", file=sys.stderr)
            errors += 1
            continue
        print(f"{path.name}: {result}")
        if result.startswith("migrated"):
            migrated += 1
        elif result.startswith("skipped"):
            skipped += 1

    print(f"\n{migrated} migrated, {skipped} skipped, {errors} errors "
          f"({len(files)} files total)")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
