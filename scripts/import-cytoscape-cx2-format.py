#!/usr/bin/env python3
"""Import nodes and edges from one Cytoscape CX2 JSON file via the LightRAG API.

Run without --execute to validate the input without contacting the server.
Entity names use node.v.label, falling back to node.v.name for blank labels.
MeSH URLs in node.v.id are resolved to NLM scope notes during execution.
GO identifiers in node.v.id are resolved to QuickGO definitions during execution.
ChEBI, EFO and HP identifiers are resolved using the EBI Ontology Lookup Service.
FPLX identifiers use FamPlex's curated descriptions when available.
HGNC identifiers are resolved using MyGene.info gene summaries when available.
Other identifiers.org namespaces are looked up in the EBI Ontology Lookup Service.
Unresolved URLs fall back to node.v.name, or the entity name when absent.
Original description URLs are retained in the description_url entity attribute.
Entity types use node.v.type, or UNKNOWN when absent.
Repeated node labels and undirected edge pairs are combined for LightRAG.
Self-relations are skipped, including those created by merging duplicate nodes.
Failed entities are skipped along with their incident relationships.
Failed relationships are reported and skipped without stopping the import.
An interrupted or failed import may leave a partially populated graph.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import os
import re
import sys
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import parse_qs, quote, unquote, urlencode, urlparse
from urllib.request import Request, urlopen


DEFAULT_INPUT = Path(__file__).resolve().with_name("cytoscape.json")
DEFAULT_URL = "http://localhost:9621"
MESH_SPARQL_URL = "https://id.nlm.nih.gov/mesh/sparql"
QUICKGO_TERMS_URL = "https://www.ebi.ac.uk/QuickGO/services/ontology/go/terms"
OLS_URL = "https://www.ebi.ac.uk/ols4/api/ontologies"
HGNC_URL = "https://rest.genenames.org/fetch/hgnc_id"
MYGENE_URL = "https://mygene.info/v3/gene"
FAMPLEX_DESCRIPTIONS_URL = "https://raw.githubusercontent.com/sorgerlab/famplex/master/descriptions.csv"


def fetch_famplex_descriptions(timeout: float) -> dict[str, str]:
    request = Request(FAMPLEX_DESCRIPTIONS_URL, headers={"Accept": "text/csv"})
    try:
        with urlopen(request, timeout=timeout) as response:
            content = response.read().decode("utf-8-sig")
        rows = csv.reader(io.StringIO(content, newline=""), strict=True)
        descriptions = {}
        for row in rows:
            if len(row) != 3:
                raise ValueError("Invalid FamPlex description record")
            name, references, description = row
            if name.strip() and description.strip():
                descriptions[name.strip()] = description.strip()
        if not descriptions:
            raise ValueError("No FamPlex descriptions returned")
        return descriptions
    except (URLError, TimeoutError, OSError, UnicodeError, ValueError, csv.Error) as error:
        raise RuntimeError(f"FamPlex: description lookup failed: {error}") from error


def ols_term_id(url: str) -> str | None:
    parsed = urlparse(url)
    if parsed.scheme not in ("http", "https") or parsed.hostname not in (
        "identifiers.org", "www.identifiers.org"
    ):
        return None
    term = re.fullmatch(
        r"([a-z][a-z0-9_.-]{0,31})[:/](?:\1:)?([a-z0-9_.-]{1,128})",
        unquote(parsed.path).strip("/"), re.IGNORECASE,
    )
    return f"{term[1].upper()}:{term[2]}" if term else None


def hgnc_term_id(url: str) -> str | None:
    parsed = urlparse(url)
    if parsed.scheme not in ("http", "https") or parsed.hostname not in (
        "identifiers.org", "www.identifiers.org"
    ):
        return None
    term = re.fullmatch(
        r"hgnc[:/](?:hgnc:)?(\d+)", unquote(parsed.path).strip("/"), re.IGNORECASE
    )
    return f"HGNC:{term[1]}" if term else None


def fetch_hgnc_definition(term: str, timeout: float) -> str:
    if not re.fullmatch(r"HGNC:\d+", term):
        raise ValueError("Invalid HGNC identifier")
    request = Request(
        f"{HGNC_URL}/{quote(term, safe='')}",
        headers={"Accept": "application/json"},
    )
    try:
        with urlopen(request, timeout=timeout) as response:
            result = json.load(response)
        matches = [record for record in result["response"]["docs"]
                   if record.get("hgnc_id") == term]
        if len(matches) != 1:
            raise ValueError("No unique matching HGNC gene returned")
        record = matches[0]
        name = record.get("name")
        gene_id = str(record.get("entrez_id", ""))
        if re.fullmatch(r"\d+", gene_id):
            try:
                gene_request = Request(
                    f"{MYGENE_URL}/{gene_id}?fields=summary",
                    headers={"Accept": "application/json"},
                )
                with urlopen(gene_request, timeout=timeout) as response:
                    gene = json.load(response)
                summary = gene.get("summary")
                if str(gene.get("_id")) == gene_id and isinstance(summary, str) and summary.strip():
                    return summary.strip()
            except (URLError, TimeoutError, OSError, ValueError, TypeError, AttributeError):
                pass
        if isinstance(name, str) and name.strip():
            return name.strip()
        raise ValueError("No non-empty gene summary or name returned")
    except (URLError, TimeoutError, OSError, ValueError, KeyError, TypeError, AttributeError) as error:
        raise RuntimeError(f"{term}: definition lookup failed: {error}") from error


def fetch_ols_definition(term: str, timeout: float) -> str:
    match = re.fullmatch(r"([A-Z][A-Z0-9_.-]{0,31}):[A-Za-z0-9_.-]{1,128}", term)
    if not match:
        raise ValueError("Invalid ontology identifier")
    request = Request(
        f"{OLS_URL}/{match[1].lower()}/terms?{urlencode({'obo_id': term})}",
        headers={"Accept": "application/json"},
    )
    try:
        with urlopen(request, timeout=timeout) as response:
            result = json.load(response)
        records = result["_embedded"]["terms"]
        record = next(
            (item for item in records if item.get("obo_id") == term
             and not item.get("is_obsolete", False)), None
        )
        if record is None or not isinstance(record.get("description"), list):
            raise ValueError("No matching active term with a description")
        descriptions = [text.strip() for text in record["description"]
                        if isinstance(text, str) and text.strip()]
        if not descriptions:
            raise ValueError("No non-empty ontology description returned")
        return "\n".join(dict.fromkeys(descriptions))
    except (URLError, TimeoutError, OSError, ValueError, KeyError, TypeError, AttributeError) as error:
        raise RuntimeError(f"{term}: definition lookup failed: {error}") from error


def go_term_id(identifier: str) -> str | None:
    term = re.fullmatch(r"GO:(\d{7})", identifier, re.IGNORECASE)
    if term:
        return f"GO:{term[1]}"
    parsed = urlparse(identifier)
    if parsed.scheme not in ("http", "https"):
        return None
    path = unquote(parsed.path).strip("/")
    if parsed.hostname in ("identifiers.org", "www.identifiers.org"):
        term = re.fullmatch(r"go[:/](?:go:)?(\d{7})", path, re.IGNORECASE)
    elif parsed.hostname == "purl.obolibrary.org":
        term = re.fullmatch(r"obo/GO_(\d{7})", path, re.IGNORECASE)
    else:
        return None
    return f"GO:{term[1]}" if term else None


def fetch_go_definition(term: str, timeout: float) -> str:
    if not re.fullmatch(r"GO:\d{7}", term):
        raise ValueError("Invalid GO identifier")
    request = Request(
        f"{QUICKGO_TERMS_URL}/{quote(term, safe='')}",
        headers={"Accept": "application/json"},
    )
    try:
        with urlopen(request, timeout=timeout) as response:
            result = json.load(response)
        record = result["results"][0]
        if record["id"] != term or record.get("isObsolete", False):
            raise ValueError("No matching active GO term returned")
        definition = record["definition"]["text"]
        if not isinstance(definition, str) or not definition.strip():
            raise ValueError("No non-empty GO definition returned")
    except (URLError, TimeoutError, OSError, ValueError, KeyError, IndexError, TypeError, AttributeError) as error:
        raise RuntimeError(f"{term}: definition lookup failed: {error}") from error
    return definition.strip()


def mesh_descriptor_id(url: str) -> str | None:
    parsed = urlparse(url)
    if parsed.scheme not in ("http", "https"):
        return None
    path = unquote(parsed.path).strip("/")
    if parsed.hostname in ("identifiers.org", "www.identifiers.org"):
        descriptor = re.fullmatch(r"mesh[:/]([DC]\d{6,9})", path, re.IGNORECASE)
    elif parsed.hostname == "id.nlm.nih.gov":
        descriptor = re.fullmatch(r"mesh/([DC]\d{6,9})", path, re.IGNORECASE)
    elif parsed.hostname in ("www.ncbi.nlm.nih.gov", "ncbi.nlm.nih.gov") and path == "mesh":
        term = parse_qs(parsed.query).get("term", [""])[0]
        descriptor = re.fullmatch(r"([DC]\d{6,9})", term, re.IGNORECASE)
    else:
        return None
    return descriptor[1].upper() if descriptor else None


def fetch_mesh_definition(descriptor: str, timeout: float) -> str:
    if not re.fullmatch(r"[DC]\d{6,9}", descriptor):
        raise ValueError("Invalid MeSH descriptor")
    query = f"""
PREFIX mesh: <http://id.nlm.nih.gov/mesh/>
PREFIX meshv: <http://id.nlm.nih.gov/mesh/vocab#>
SELECT ?definition
FROM <http://id.nlm.nih.gov/mesh>
WHERE {{
  mesh:{descriptor} meshv:preferredConcept ?concept .
  ?concept meshv:scopeNote ?definition .
}}
"""
    request = Request(
        f"{MESH_SPARQL_URL}?{urlencode({'format': 'JSON', 'query': query})}",
        headers={"Accept": "application/sparql-results+json"},
    )
    try:
        with urlopen(request, timeout=timeout) as response:
            result = json.load(response)
        definition = result["results"]["bindings"][0]["definition"]["value"]
        if not isinstance(definition, str) or not definition.strip():
            raise ValueError("No non-empty scope note returned")
    except (URLError, TimeoutError, OSError, ValueError, KeyError, IndexError, TypeError) as error:
        raise RuntimeError(f"MeSH {descriptor}: definition lookup failed: {error}") from error
    return definition.strip()


def node_name(values: dict, context: str) -> str:
    label = values.get("label")
    if label is None or (isinstance(label, str) and not label.strip()):
        return required_text(values, "name", context)
    return required_text(values, "label", context)


def enrich_descriptions(entities: list[dict], nodes: list[dict], timeout: float) -> None:
    descriptions_by_name = {}
    definitions = {}
    famplex_descriptions = None
    famplex_loaded = False
    for index, node in enumerate(nodes, start=1):
        values = attributes(node, f"node {index}")
        name = node_name(values, f"node {index}")
        fallback = values.get("name")
        if not isinstance(fallback, str) or not fallback.strip():
            fallback = name
        identifier = values.get("id")
        description = identifier if isinstance(identifier, str) and identifier.strip() else fallback
        go_term = go_term_id(identifier) if isinstance(identifier, str) else None
        ols_term = ols_term_id(identifier) if isinstance(identifier, str) else None
        hgnc_term = hgnc_term_id(identifier) if isinstance(identifier, str) else None
        if isinstance(identifier, str) and (
            go_term or urlparse(identifier).scheme in ("http", "https")
        ):
            mesh_term = mesh_descriptor_id(identifier)
            descriptor = go_term or mesh_term or hgnc_term or ols_term
            description = fallback
            if descriptor:
                if descriptor not in definitions:
                    try:
                        if go_term:
                            definitions[descriptor] = fetch_go_definition(descriptor, timeout)
                        elif mesh_term:
                            definitions[descriptor] = fetch_mesh_definition(descriptor, timeout)
                        elif hgnc_term:
                            definitions[descriptor] = fetch_hgnc_definition(descriptor, timeout)
                        elif descriptor.startswith("FPLX:"):
                            if not famplex_loaded:
                                famplex_loaded = True
                                famplex_descriptions = fetch_famplex_descriptions(timeout)
                            if not famplex_descriptions or descriptor[5:] not in famplex_descriptions:
                                raise RuntimeError(f"{descriptor}: no FamPlex description available")
                            definitions[descriptor] = famplex_descriptions[descriptor[5:]]
                        else:
                            definitions[descriptor] = fetch_ols_definition(descriptor, timeout)
                    except RuntimeError as error:
                        definitions[descriptor] = None
                        print(f"{error}. Using node names instead.", file=sys.stderr, flush=True)
                description = definitions[descriptor] or fallback
        descriptions = descriptions_by_name.setdefault(name, [])
        if description not in descriptions:
            descriptions.append(description)
    for entity in entities:
        entity["entity_data"]["description"] = "\n".join(descriptions_by_name[entity["entity_name"]])


def load_records(path: Path) -> tuple[list[dict], list[dict]]:
    with path.open(encoding="utf-8") as file:
        aspects = json.load(file)
    if not isinstance(aspects, list) or not all(
        isinstance(aspect, dict) for aspect in aspects
    ):
        raise ValueError(f"{path}: expected a list of CX2 objects")
    records = {"nodes": [], "edges": []}
    found = set()
    for aspect in aspects:
        for name in records:
            if name not in aspect:
                continue
            values = aspect[name]
            if not isinstance(values, list) or not all(
                isinstance(value, dict) for value in values
            ):
                raise ValueError(f"{path}: {name!r} must be a list of records")
            records[name].extend(values)
            found.add(name)
    if found != set(records):
        raise ValueError(f"{path}: expected both nodes and edges components")
    return records["nodes"], records["edges"]


def required_text(record: dict, field: str, context: str) -> str:
    value = record.get(field)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{context}: {field!r} must be a non-empty string")
    return value


def required_id(record: dict, field: str, context: str) -> int | str:
    value = record.get(field)
    if isinstance(value, bool) or not isinstance(value, (int, str)):
        raise ValueError(f"{context}: {field!r} must be an integer or non-empty string")
    if isinstance(value, str) and not value.strip():
        raise ValueError(f"{context}: {field!r} must be an integer or non-empty string")
    return value


def attributes(record: dict, context: str) -> dict:
    value = record.get("v")
    if not isinstance(value, dict):
        raise ValueError(f"{context}: 'v' must be an attribute object")
    return value


def prepare_import(nodes: list[dict], edges: list[dict]) -> tuple[list[dict], list[dict]]:
    entities_by_name = {}
    descriptions_by_name = {}
    urls_by_name = {}
    names_by_id = {}
    for index, node in enumerate(nodes, start=1):
        context = f"node {index}"
        node_id = required_id(node, "id", context)
        values = attributes(node, context)
        name = node_name(values, context)
        description = values.get("id")
        if description is None or (isinstance(description, str) and not description.strip()):
            description = required_text(values, "name", context)
        elif not isinstance(description, str):
            raise ValueError(f"{context}: attribute 'id' must be a string")
        if node_id in names_by_id:
            raise ValueError(f"{context}: duplicate node ID {node_id!r}")
        names_by_id[node_id] = name
        identifier = values.get("id")
        if isinstance(identifier, str) and urlparse(identifier).scheme in ("http", "https"):
            urls = urls_by_name.setdefault(name, [])
            if identifier not in urls:
                urls.append(identifier)
        if name in entities_by_name:
            descriptions = descriptions_by_name[name]
            if description not in descriptions:
                descriptions.append(description)
                entities_by_name[name]["entity_data"]["description"] = "\n".join(descriptions)
            continue
        entity_type = values.get("type", "UNKNOWN")
        if not isinstance(entity_type, str) or not entity_type.strip():
            raise ValueError(f"{context}: 'type' must be a non-empty string")
        descriptions_by_name[name] = [description]
        entities_by_name[name] = {
            "entity_name": name,
            "entity_data": {
                "description": description,
                "entity_type": entity_type,
                "source_id": description,
            },
        }

    for name, urls in urls_by_name.items():
        entities_by_name[name]["entity_data"]["description_url"] = "\n".join(urls)

    relations_by_pair = {}
    for index, edge in enumerate(edges, start=1):
        context = f"edge {index}"
        source_id = required_id(edge, "s", context)
        target_id = required_id(edge, "t", context)
        if source_id == target_id:
            print(f"Skipping {context}: identical endpoint ID {source_id!r}.", file=sys.stderr)
            continue
        values = attributes(edge, context)
        predicate = required_text(values, "interaction", context)
        if source_id not in names_by_id or target_id not in names_by_id:
            raise ValueError(f"{context}: endpoint not found: {source_id!r}, {target_id!r}")
        source_name = names_by_id[source_id]
        target_name = names_by_id[target_id]
        if source_name == target_name:
            print(f"Skipping {context}: endpoints merge into {source_name!r}.", file=sys.stderr)
            continue
        descriptions = [f"{source_name} {predicate} {target_name}"]
        for field in ("bel_expression", "evidence", "text"):
            value = values.get(field)
            if value is not None and not isinstance(value, str):
                raise ValueError(f"{context}: {field!r} must be a string")
            if value and value.strip() and field != "text":
                descriptions.append(value)
        if not values.get("evidence") and values.get("text"):
            descriptions.append(values["text"])
        description = "\n".join(dict.fromkeys(descriptions))
        pair = tuple(sorted((source_name, target_name)))
        if pair not in relations_by_pair:
            relations_by_pair[pair] = {
                "source_entity": source_name,
                "target_entity": target_name,
                "descriptions": [],
                "keywords": [],
            }
        relation = relations_by_pair[pair]
        if description not in relation["descriptions"]:
            relation["descriptions"].append(description)
        if predicate not in relation["keywords"]:
            relation["keywords"].append(predicate)

    relations = [
        {
            "source_entity": relation["source_entity"],
            "target_entity": relation["target_entity"],
            "relation_data": {
                "description": "\n\n".join(relation["descriptions"]),
                "keywords": ", ".join(relation["keywords"]),
            },
        }
        for relation in relations_by_pair.values()
    ]
    return list(entities_by_name.values()), relations


def post_json(base_url: str, path: str, payload: dict, headers: dict, timeout: float) -> None:
    request = Request(
        f"{base_url.rstrip('/')}{path}",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", **headers},
        method="POST",
    )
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


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--base-url", default=DEFAULT_URL)
    parser.add_argument("--workspace", help="LightRAG workspace; defaults to server configuration")
    parser.add_argument("--timeout", type=float, default=120.0)
    parser.add_argument("--execute", action="store_true", help="Actually create entities and relations")
    args = parser.parse_args(argv)
    if args.timeout <= 0:
        parser.error("--timeout must be positive")

    try:
        nodes, edges = load_records(args.input)
        entities, relations = prepare_import(nodes, edges)
    except (OSError, ValueError) as error:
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
    failed_relation_count = 0
    added_names = set()
    failed_names = set()
    try:
        enrich_descriptions(entities, nodes, args.timeout)
        for index, entity in enumerate(entities, start=1):
            name = entity["entity_name"]
            try:
                post_json(args.base_url, "/graph/entity/create", entity, headers, args.timeout)
            except RuntimeError as error:
                failed_names.add(name)
                print(
                    f"Entity {index}/{len(entities)} failed: {name!r}: {error}. "
                    "Skipping this entity and its incident relationships.",
                    file=sys.stderr,
                    flush=True,
                )
                continue
            added_names.add(name)
            entity_count += 1
            print(f"Entity {index}/{len(entities)}: {name}", flush=True)
        valid_relations = [
            relation for relation in relations
            if relation["source_entity"] in added_names
            and relation["target_entity"] in added_names
        ]
        skipped_count = len(relations) - len(valid_relations)
        if skipped_count:
            print(
                f"Skipped {skipped_count} relations referencing entities that were not added.",
                flush=True,
            )
        relations = valid_relations
        for index, relation in enumerate(relations, start=1):
            try:
                post_json(args.base_url, "/graph/relation/create", relation, headers, args.timeout)
            except RuntimeError as error:
                failed_relation_count += 1
                print(
                    f"Relation {index}/{len(relations)} failed: "
                    f"{relation['source_entity']!r} -> {relation['target_entity']!r}: "
                    f"{error}. Skipping this relationship.",
                    file=sys.stderr,
                    flush=True,
                )
                continue
            relation_count += 1
            print(
                f"Relation {index}/{len(relations)}: "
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
    if failed_names or failed_relation_count:
        print(
            f"Import completed with {len(failed_names)} failed entities "
            f"and {failed_relation_count} failed relations.",
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())