#!/usr/bin/env python3
"""Import a trusted cell ontology pickle subset using the LightRAG graph API.

Run without --execute to validate the input without contacting the server.
Pickle files can execute arbitrary code; only load files from a trusted source.
An interrupted or failed import may leave a partially populated graph.
"""

from __future__ import annotations

import argparse
import json
import os
import pickle
import sys
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


ONTOLOGY_DIR = Path(__file__).resolve().parent.parent.parent / "cell_ontology"
DEFAULT_URL = "http://10.218.11.141"#
DEFAULT_URL = "http://localhost:9621"

# Load a trusted pickle file and validate that it contains dictionary records.
def load_records(path: Path) -> list[dict]:
    with path.open("rb") as file:
        records = pickle.load(file)
    if isinstance(records, dict):
        records = list(records.values())
    if not isinstance(records, (list, tuple)) or not all(
        isinstance(record, dict) for record in records
    ):
        raise ValueError(f"{path}: expected a dictionary or list of records")
    return list(records)


# Extract a required, non-empty string field or report its record context.
def required_text(record: dict, field: str, context: str) -> str:
    value = record.get(field)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{context}: {field!r} must be a non-empty string")
    return value


# Validate ontology records and build entity and relationship API payloads.
def prepare_import(nodes: list[dict], edges: list[dict]) -> tuple[list[dict], list[dict]]:
    entities = []
    names_by_id = {}
    ids_by_name = {}
    for index, node in enumerate(nodes, start=1):
        context = f"node {index}"
        node_id = required_text(node, "id", context)
        name = required_text(node, "lbl", context)
        description = required_text(node, "description", context)
        if node_id in names_by_id:
            raise ValueError(f"{context}: duplicate node ID {node_id!r}")
        if name in ids_by_name:
            raise ValueError(f"{context}: duplicate entity name {name!r}")
        names_by_id[node_id] = name
        ids_by_name[name] = node_id
        entities.append(
            {
                "entity_name": name,
                "entity_data": {
                    "description": description,
                    "entity_type": "CELL",
                    "source_id": node_id,
                },
            }
        )

    relations = []
    seen_pairs = set()
    for index, edge in enumerate(edges, start=1):
        context = f"edge {index}"
        source_id = required_text(edge, "sub", context)
        target_id = required_text(edge, "obj", context)
        predicate = required_text(edge, "pred", context)
        if source_id not in names_by_id or target_id not in names_by_id:
            raise ValueError(f"{context}: endpoint not found: {source_id!r}, {target_id!r}")
        source_name = names_by_id[source_id]
        target_name = names_by_id[target_id]
        if source_name == target_name:
            raise ValueError(f"{context}: self-relations are not supported")
        pair = tuple(sorted((source_name, target_name)))
        if pair in seen_pairs:
            raise ValueError(f"{context}: duplicate undirected relationship {pair!r}")
        seen_pairs.add(pair)
        relations.append(
            {
                "source_entity": source_name,
                "target_entity": target_name,
                "relation_data": {
                    "description": (
                        f"{source_name} ({source_id}) {predicate} "
                        f"{target_name} ({target_id})"
                    ),
                    "keywords": predicate,
                },
            }
        )
    return entities, relations


# Send a JSON request to the graph API and raise an error if it fails.
def post_json(base_url: str, path: str, payload: dict, headers: dict, timeout: float) -> None:
    request = Request(
        f"{base_url.rstrip('/')}{path}",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", **headers},
        method="POST",
    )
    print(request.full_url)
    print(request.headers)
    print(request.data)
    try:
        with urlopen(request, timeout=timeout) as response:
            result = json.load(response)
    except HTTPError as error:
        detail = error.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"{path}: HTTP {error.code}: {detail}") from error
    except (URLError, TimeoutError, OSError, ValueError) as error:
        raise RuntimeError(f"{path}: {error}") from error
    if not isinstance(result, dict) or result.get("status") != "success":
        raise RuntimeError(f"{path}: unexpected response: {result!r}")


    # Parse options, validate inputs, and optionally import entities before relations.
def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nodes", type=Path, default=ONTOLOGY_DIR / "ConnectedNodes.pkl")
    parser.add_argument("--edges", type=Path, default=ONTOLOGY_DIR / "ConnectedEdges.pkl")
    parser.add_argument("--base-url", default=DEFAULT_URL)
    parser.add_argument("--workspace", help="LightRAG workspace; defaults to server configuration")
    parser.add_argument("--timeout", type=float, default=120.0)
    parser.add_argument("--execute", action="store_true", help="Actually create entities and relations")
    args = parser.parse_args(argv)
    if args.timeout <= 0:
        parser.error("--timeout must be positive")

    try:
        entities, relations = prepare_import(load_records(args.nodes), load_records(args.edges))
    except (OSError, EOFError, pickle.UnpicklingError, ValueError) as error:
        print(f"Input validation failed: {error}", file=sys.stderr)
        return 1

    print(f"Validated {len(entities)} entities and {len(relations)} relations.")
    if not args.execute:
        print("Dry run only; no API requests sent. Use --execute to import.")
        return 0

    headers = {}
    if args.workspace:
        headers["LIGHTRAG-WORKSPACE"] = args.workspace
    if os.environ.get("LIGHTRAG_API_KEY"):
        headers["X-API-Key"] = os.environ["LIGHTRAG_API_KEY"]
    if os.environ.get("LIGHTRAG_API_TOKEN"):
        headers["Authorization"] = f"Bearer {os.environ['LIGHTRAG_API_TOKEN']}"

    entity_count = 0
    relation_count = 0
    try:
        for entity in entities:
            post_json(args.base_url, "/graph/entity/create", entity, headers, args.timeout)
            entity_count += 1
            print(f"Entity {entity_count}/{len(entities)}: {entity['entity_name']}", flush=True)
        for relation in relations:
            post_json(args.base_url, "/graph/relation/create", relation, headers, args.timeout)
            relation_count += 1
            print(
                f"Relation {relation_count}/{len(relations)}: "
                f"{relation['source_entity']} -> {relation['target_entity']}",
                flush=True,
            )
    except (RuntimeError, KeyboardInterrupt) as error:
        print(
            f"Import stopped after {entity_count} entities and {relation_count} relations: {error}. "
            "The graph may be partially updated; inspect it before retrying.",
            file=sys.stderr,
        )
        return 1
    print(f"Imported {entity_count} entities and {relation_count} relations.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())