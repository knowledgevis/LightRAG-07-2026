import importlib.util
import io
import json
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import parse_qs, urlparse

import pytest


SCRIPT = Path(__file__).resolve().parents[2] / "scripts/import-cytoscape-cx2-format.py"
spec = importlib.util.spec_from_file_location("import_cytoscape_cx2_format", SCRIPT)
importer = importlib.util.module_from_spec(spec)
spec.loader.exec_module(importer)


@pytest.mark.parametrize("identifier, expected", [
    ("https://www.identifiers.org/CHEBI:17234", "CHEBI:17234"),
    ("https://identifiers.org/chebi/CHEBI:17234", "CHEBI:17234"),
    ("https://identifiers.org/EFO:0001715", "EFO:0001715"),
    ("https://identifiers.org/HP:0040279", "HP:0040279"),
    ("https://identifiers.org/chebi/HP:123", None),
    ("https://www.identifiers.org.evil.test/CHEBI:17234", None),
    ("https://identifiers.org/FPLX:CALM", "FPLX:CALM"),
])
def test_ols_term_identifier_parsing(identifier, expected):
    assert importer.ols_term_id(identifier) == expected


@pytest.mark.parametrize("term", ["CHEBI:17234", "EFO:0001715", "HP:0040279"])
def test_ols_lookups_use_exact_term_and_cache(monkeypatch, term):
    url = f"https://www.identifiers.org/{term}"
    nodes = [
        {"id": 0, "v": {"label": "first", "name": "first name", "id": url}},
        {"id": 1, "v": {"label": "second", "name": "second name", "id": url}},
    ]
    entities, _ = importer.prepare_import(nodes, [])
    requests = []

    def respond(request, timeout):
        requests.append(request)
        parsed = urlparse(request.full_url)
        assert parsed.path == f"/ols4/api/ontologies/{term.split(':')[0].lower()}/terms"
        assert parse_qs(parsed.query)["obo_id"] == [term]
        return io.BytesIO(json.dumps({"_embedded": {"terms": [
            {"obo_id": "OTHER:1", "description": ["Wrong."]},
            {"obo_id": term, "is_obsolete": False, "description": ["Definition."]},
        ]}}).encode())

    monkeypatch.setattr(importer, "urlopen", respond)
    importer.enrich_descriptions(entities, nodes, 10)
    assert len(requests) == 1
    assert [entity["entity_data"]["description"] for entity in entities] == [
        "Definition.", "Definition."
    ]


@pytest.mark.parametrize("failure", ["empty", "obsolete", "bad_description", "network"])
def test_ols_failure_uses_node_name(monkeypatch, failure):
    nodes = [{"id": 0, "v": {"label": "glucose", "name": "a(glucose)",
                               "id": "https://identifiers.org/CHEBI:17234"}}]
    entities, _ = importer.prepare_import(nodes, [])

    def respond(request, timeout):
        if failure == "network":
            raise URLError("offline")
        record = {"obo_id": "CHEBI:17234", "description": ["Definition."]}
        if failure == "obsolete":
            record["is_obsolete"] = True
        if failure == "bad_description":
            record["description"] = "not a list"
        return io.BytesIO(json.dumps({"_embedded": {"terms": (
            [] if failure == "empty" else [record]
        )}}).encode())

    monkeypatch.setattr(importer, "urlopen", respond)
    importer.enrich_descriptions(entities, nodes, 10)
    assert entities[0]["entity_data"]["description"] == "a(glucose)"


@pytest.mark.parametrize("returned_id, gene_id, summary, expected", [
    ("HGNC:9080", "5350", "Gene summary.", "Gene summary."),
    ("HGNC:9081", "5350", "Wrong gene.", "g(PLN)"),
    ("HGNC:9080", "5350", "", "phospholamban"),
    ("HGNC:9080", None, "", "phospholamban"),
])
def test_hgnc_uses_exact_gene_summary(monkeypatch, returned_id, gene_id, summary, expected):
    nodes = [{"id": 0, "v": {"label": "PLN", "name": "g(PLN)",
                               "id": "https://www.identifiers.org/HGNC:9080"}}]
    entities, _ = importer.prepare_import(nodes, [])

    def respond(request, timeout):
        if request.full_url.startswith(importer.HGNC_URL):
            assert request.full_url.endswith("/HGNC%3A9080")
            return io.BytesIO(json.dumps({"response": {"docs": [{
                "hgnc_id": returned_id, "entrez_id": gene_id, "name": "phospholamban"
            }]}}).encode())
        assert request.full_url == f"{importer.MYGENE_URL}/5350?fields=summary"
        return io.BytesIO(json.dumps({"_id": "5350", "summary": summary}).encode())

    monkeypatch.setattr(importer, "urlopen", respond)
    importer.enrich_descriptions(entities, nodes, 10)
    assert entities[0]["entity_data"]["description"] == expected


def test_unrecognized_identifiers_attempt_lookup_and_use_name(monkeypatch):
    nodes = [{"id": 0, "v": {"label": "CALM", "name": "a(EXAMPLE:CALM)",
                               "id": "https://www.identifiers.org/EXAMPLE:CALM"}}]
    entities, _ = importer.prepare_import(nodes, [])
    def reject_lookup(request, timeout):
        assert urlparse(request.full_url).path == "/ols4/api/ontologies/example/terms"
        raise URLError("ontology not found")

    monkeypatch.setattr(importer, "urlopen", reject_lookup)
    importer.enrich_descriptions(entities, nodes, 10)
    assert entities[0]["entity_data"]["description"] == "a(EXAMPLE:CALM)"


def test_famplex_descriptions_are_loaded_once_and_used_for_exact_terms(monkeypatch):
    nodes = [
        {"id": 0, "v": {"label": "CALM", "name": "a(FPLX:CALM)",
                          "id": "https://identifiers.org/FPLX:CALM"}},
        {"id": 1, "v": {"label": "Troponin T", "name": "a(FPLX:Troponin_T)",
                          "id": "https://www.identifiers.org/FPLX:Troponin_T"}},
        {"id": 2, "v": {"label": "unknown", "name": "a(FPLX:unknown)",
                          "id": "https://identifiers.org/FPLX:unknown"}},
    ]
    entities, _ = importer.prepare_import(nodes, [])
    requests = []

    def respond(request, timeout):
        requests.append(request.full_url)
        assert timeout == 10
        return io.BytesIO(b'CALM,mesh:D002147,"A protein, binds calcium."\r\n'
                          b'Troponin_T,mesh:D020107,"A subunit.\nSecond line."\r\n')

    monkeypatch.setattr(importer, "urlopen", respond)
    importer.enrich_descriptions(entities, nodes, 10)
    assert requests == [importer.FAMPLEX_DESCRIPTIONS_URL]
    assert [entity["entity_data"]["description"] for entity in entities] == [
        "A protein, binds calcium.", "A subunit.\nSecond line.", "a(FPLX:unknown)"
    ]
    assert entities[0]["entity_data"]["description_url"] == nodes[0]["v"]["id"]


@pytest.mark.parametrize("data", [None, b"", b"bad,row\n", b'bad,quote,"unclosed'])
def test_famplex_failure_warns_and_falls_back_without_repeated_downloads(monkeypatch, capsys, data):
    nodes = [
        {"id": 0, "v": {"label": "CALM", "name": "a(CALM)",
                          "id": "https://identifiers.org/FPLX:CALM"}},
        {"id": 1, "v": {"label": "Troponin T", "name": "a(Troponin T)",
                          "id": "https://identifiers.org/FPLX:Troponin_T"}},
    ]
    entities, _ = importer.prepare_import(nodes, [])
    requests = []

    def respond(request, timeout):
        requests.append(request.full_url)
        if data is None:
            raise URLError("offline")
        return io.BytesIO(data)

    monkeypatch.setattr(importer, "urlopen", respond)
    importer.enrich_descriptions(entities, nodes, 10)
    assert requests == [importer.FAMPLEX_DESCRIPTIONS_URL]
    assert [entity["entity_data"]["description"] for entity in entities] == [
        "a(CALM)", "a(Troponin T)"
    ]
    assert "FamPlex: description lookup failed" in capsys.readouterr().err


@pytest.mark.parametrize("url, descriptor", [
    ("https://identifiers.org/MESH:D032383", "D032383"),
    ("https://www.identifiers.org/MESH:D032383", "D032383"),
    ("https://identifiers.org/mesh/D055808", "D055808"),
    ("http://id.nlm.nih.gov/mesh/D016430", "D016430"),
    ("https://www.ncbi.nlm.nih.gov/mesh/?term=D032383", "D032383"),
    ("https://identifiers.org/GO:0031012", None),
    ("https://example.com/MESH:D032383", None),
])
def test_mesh_descriptor_comes_from_current_node_url(url, descriptor):
    assert importer.mesh_descriptor_id(url) == descriptor


def test_current_node_descriptors_are_substituted_into_sparql(monkeypatch):
    nodes = [
        {"id": 0, "v": {"label": "cardiac cells", "id": "https://identifiers.org/MESH:D032383"}},
        {"id": 1, "v": {"label": "drug discovery", "id": "https://identifiers.org/MESH:D055808"}},
        {"id": 2, "v": {"label": "cardiac cells", "id": "https://identifiers.org/MESH:D032383"}},
    ]
    entities, _ = importer.prepare_import(nodes, [])
    queries = []

    def respond(request, timeout):
        parsed = urlparse(request.full_url)
        assert parsed.hostname == "id.nlm.nih.gov"
        assert parsed.path == "/mesh/sparql"
        query = parse_qs(parsed.query)["query"][0]
        queries.append(query)
        assert "mesh:D001145" not in query
        definition = "Cardiac cells definition." if "mesh:D032383" in query else "Drug discovery definition."
        return io.BytesIO(json.dumps({
            "results": {"bindings": [{"definition": {"value": definition}}]}
        }).encode())

    monkeypatch.setattr(importer, "urlopen", respond)
    importer.enrich_descriptions(entities, nodes, 10)
    assert len(queries) == 2
    assert "mesh:D032383 meshv:preferredConcept" in queries[0]
    assert "mesh:D055808 meshv:preferredConcept" in queries[1]
    assert [entity["entity_data"]["description"] for entity in entities] == [
        "Cardiac cells definition.", "Drug discovery definition."
    ]
    assert entities[0]["entity_data"]["source_id"] == nodes[0]["v"]["id"]


@pytest.mark.parametrize("failure", ["connection", "empty", "malformed"])
def test_definition_lookup_failure_uses_current_node_name(monkeypatch, capsys, failure):
    nodes = [{"id": 0, "v": {
        "label": "cardiac cells", "name": "p(MESH:cardiac cells)",
        "id": "https://identifiers.org/MESH:D032383",
    }}]
    entities, _ = importer.prepare_import(nodes, [])

    def respond(request, timeout):
        if failure == "connection":
            raise URLError("offline")
        if failure == "empty":
            return io.BytesIO(b'{"results":{"bindings":[]}}')
        return io.BytesIO(b"not JSON")

    monkeypatch.setattr(importer, "urlopen", respond)
    importer.enrich_descriptions(entities, nodes, 10)
    assert entities[0]["entity_data"]["description"] == "p(MESH:cardiac cells)"
    assert "MeSH D032383: definition lookup failed" in capsys.readouterr().err


@pytest.mark.parametrize("identifier", [
    "https://identifiers.org/MESH:D032383", "https://identifiers.org/GO:0030154",
    "https://www.identifiers.org/CHEBI:17234", "https://www.identifiers.org/HGNC:9080"
])
def test_dry_run_does_not_lookup_definitions(tmp_path, monkeypatch, identifier):
    input_path = tmp_path / "network.json"
    input_path.write_text(json.dumps([{"nodes": [{"id": 0, "v": {
        "label": "cell", "id": identifier,
    }}], "edges": []}]), encoding="utf-8")

    def reject_request(*args, **kwargs):
        pytest.fail("dry run made a network request")

    monkeypatch.setattr(importer, "urlopen", reject_request)
    assert importer.main(["--input", str(input_path)]) == 0


@pytest.mark.parametrize("identifier, expected", [
    ("https://identifiers.org/GO:0030154", "GO:0030154"),
    ("https://www.identifiers.org/GO:0030154", "GO:0030154"),
    ("https://identifiers.org/go/GO:0030154", "GO:0030154"),
    ("https://identifiers.org/go:0030154", "GO:0030154"),
    ("http://purl.obolibrary.org/obo/GO_0030154", "GO:0030154"),
    ("GO:0030154", "GO:0030154"),
    ("https://identifiers.org/GO:123", None),
    ("https://example.com/GO:0030154", None),
    ("https://identifiers.org/MESH:D032383", None),
])
def test_go_term_identifier_parsing(identifier, expected):
    assert importer.go_term_id(identifier) == expected


@pytest.mark.parametrize("failure", [None, "connection", "empty", "missing_definition", "wrong_id", "obsolete"])
def test_go_definition_lookup_is_cached_and_falls_back(monkeypatch, capsys, failure):
    nodes = [
        {"id": 0, "v": {
            "label": "cell differentiation", "name": "bp(cell differentiation)",
            "id": "https://identifiers.org/GO:0030154",
        }},
        {"id": 1, "v": {
            "label": "cell differentiation", "name": "bp(cell differentiation)",
            "id": "http://purl.obolibrary.org/obo/GO_0030154",
        }},
    ]
    entities, _ = importer.prepare_import(nodes, [])
    requests = []

    def respond(request, timeout):
        requests.append(request)
        assert request.full_url == f"{importer.QUICKGO_TERMS_URL}/GO%3A0030154"
        assert timeout == 10
        if failure == "connection":
            raise URLError("offline")
        record = {
            "id": "GO:0030154", "isObsolete": False,
            "definition": {"text": " Cells acquire specialized features. "},
        }
        if failure == "missing_definition":
            del record["definition"]
        elif failure == "wrong_id":
            record["id"] = "GO:0008150"
        elif failure == "obsolete":
            record["isObsolete"] = True
        return io.BytesIO(json.dumps({
            "results": [] if failure == "empty" else [record]
        }).encode())

    monkeypatch.setattr(importer, "urlopen", respond)
    importer.enrich_descriptions(entities, nodes, 10)
    assert len(requests) == 1
    assert len(entities) == 1
    assert entities[0]["entity_data"]["description"] == (
        "bp(cell differentiation)" if failure else "Cells acquire specialized features."
    )
    assert entities[0]["entity_data"]["source_id"] == nodes[0]["v"]["id"]
    if failure:
        assert "GO:0030154: definition lookup failed" in capsys.readouterr().err


def test_label_is_preferred_over_name():
    entities, _ = importer.prepare_import(
        [{"id": 0, "v": {"label": "cell", "name": "p(cell)", "id": "cl:1"}}], []
    )
    assert entities[0]["entity_name"] == "cell"
    assert entities[0]["entity_data"]["description"] == "cl:1"


def test_merged_entities_preserve_description_urls_after_resolution(monkeypatch):
    nodes = [
        {"id": 0, "v": {"label": "cell", "id": "https://identifiers.org/GO:0030154"}},
        {"id": 1, "v": {"label": "cell", "id": "https://identifiers.org/GO:0008150"}},
        {"id": 2, "v": {"label": "cell", "id": "https://identifiers.org/GO:0030154"}},
    ]
    entities, _ = importer.prepare_import(nodes, [])
    monkeypatch.setattr(importer, "fetch_go_definition", lambda term, timeout: f"{term} definition")
    importer.enrich_descriptions(entities, nodes, 10)
    data = entities[0]["entity_data"]
    assert data["description"] == "GO:0030154 definition\nGO:0008150 definition"
    assert data["description_url"] == (
        "https://identifiers.org/GO:0030154\nhttps://identifiers.org/GO:0008150"
    )


@pytest.mark.parametrize("target_id", [0, 1])
def test_self_edges_are_skipped_without_blocking_other_edges(capsys, target_id):
    nodes = [
        {"id": 0, "v": {"label": "cell", "id": "cl:1"}},
        {"id": 1, "v": {"label": "cell", "id": "cl:1"}},
        {"id": 2, "v": {"label": "target", "id": "cl:2"}},
    ]
    edges = [
        {"s": 0, "t": target_id, "v": {"interaction": "increases"}},
        {"s": 0, "t": 2, "v": {"interaction": "increases"}},
    ]
    entities, relations = importer.prepare_import(nodes, edges)
    assert len(entities) == 2
    assert len(relations) == 1
    assert relations[0]["source_entity"] == "cell"
    assert relations[0]["target_entity"] == "target"
    assert "Skipping edge 1" in capsys.readouterr().err


def test_same_id_edge_is_skipped_before_attribute_validation():
    nodes = [{"id": 0, "v": {"label": "cell", "id": "cl:1"}}]
    _, relations = importer.prepare_import(nodes, [{"s": 0, "t": 0}])
    assert relations == []


@pytest.mark.parametrize("label", [None, "", "   ", "\t\n"])
def test_blank_label_falls_back_to_name(label):
    entities, _ = importer.prepare_import(
        [{"id": 0, "v": {"label": label, "name": "p(cell)"}}], []
    )
    assert entities[0]["entity_name"] == "p(cell)"
    assert entities[0]["entity_data"]["description"] == "p(cell)"


def test_missing_label_falls_back_to_name():
    entities, _ = importer.prepare_import([{"id": 0, "v": {"name": "p(cell)"}}], [])
    assert entities[0]["entity_name"] == "p(cell)"


@pytest.mark.parametrize("semantic_id", [None, "", "   ", "cl:1"])
def test_description_fallback_and_node_type(semantic_id):
    values = {"label": "cell", "name": "p(cell)", "type": "p"}
    if semantic_id is not None:
        values["id"] = semantic_id
    entities, _ = importer.prepare_import([{"id": 0, "v": values}], [])
    assert entities[0]["entity_data"]["description"] == (
        "cl:1" if semantic_id == "cl:1" else "p(cell)"
    )
    assert entities[0]["entity_data"]["entity_type"] == "p"


def test_merged_labels_preserve_distinct_fallback_descriptions():
    entities, _ = importer.prepare_import([
        {"id": 0, "v": {"label": "cell", "name": "p(cell)"}},
        {"id": 1, "v": {"label": "cell", "name": "bp(cell)"}},
        {"id": 2, "v": {"label": "cell", "name": "p(cell)"}},
    ], [])
    assert len(entities) == 1
    assert entities[0]["entity_data"]["description"] == "p(cell)\nbp(cell)"


@pytest.mark.parametrize("values", [{}, {"label": "", "name": " "}, {"label": 42}])
def test_invalid_names_are_rejected(values):
    with pytest.raises(ValueError, match="non-empty string"):
        importer.prepare_import([{"id": 0, "v": values}], [])


def test_merged_node_ids_and_fallback_names_resolve_edge_endpoints():
    nodes = [
        {"id": 0, "v": {"label": "cell", "name": "p(cell)", "id": "cl:1"}},
        {"id": 1, "v": {"label": "cell", "name": "another expression", "id": "cl:1"}},
        {"id": 2, "v": {"label": "", "name": "p(target)", "id": "cl:2"}},
    ]
    edges = [
        {"s": 0, "t": 2, "v": {"interaction": "increases", "evidence": "First."}},
        {"s": 1, "t": 2, "v": {"interaction": "decreases", "evidence": "Second."}},
    ]
    entities, relations = importer.prepare_import(nodes, edges)
    assert [entity["entity_name"] for entity in entities] == ["cell", "p(target)"]
    assert len(relations) == 1
    assert relations[0]["source_entity"] == "cell"
    assert relations[0]["target_entity"] == "p(target)"
    assert relations[0]["relation_data"]["keywords"] == "increases, decreases"
    assert "First." in relations[0]["relation_data"]["description"]
    assert "Second." in relations[0]["relation_data"]["description"]


@pytest.mark.parametrize("execute", [False, True])
def test_single_file_import_and_request_order(tmp_path, monkeypatch, execute):
    input_path = tmp_path / "network.json"
    input_path.write_text(
        json.dumps([{
            "nodes": [
                {"id": 0, "v": {"label": "cell", "id": "cl:1", "type": "p"}},
                {"id": 1, "v": {"name": "p(target)", "type": "bp"}},
            ],
            "edges": [{"s": 0, "t": 1, "v": {"interaction": "increases"}}],
        }]),
        encoding="utf-8",
    )
    requests = []

    def respond(request, timeout):
        requests.append(request)
        return io.BytesIO(b'{"status":"success"}')

    monkeypatch.setattr(importer, "urlopen", respond)
    args = ["--input", str(input_path), "--workspace", "test"]
    assert importer.main(args + (["--execute"] if execute else [])) == 0
    assert [request.full_url for request in requests] == (
        [f"{importer.DEFAULT_URL}/graph/entity/create"] * 2
        + [f"{importer.DEFAULT_URL}/graph/relation/create"]
        if execute else []
    )
    if execute:
        assert requests[0].get_header("Lightrag-workspace") == "test"
        assert json.loads(requests[0].data)["entity_data"]["entity_type"] == "p"
        target_data = json.loads(requests[1].data)["entity_data"]
        assert target_data["entity_type"] == "bp"
        assert target_data["description"] == "p(target)"
        assert json.loads(requests[-1].data)["target_entity"] == "p(target)"


@pytest.mark.parametrize("failure", ["http", "connection", "status", "all_nodes"])
def test_failed_nodes_do_not_stop_import_or_send_incident_edges(
    tmp_path, monkeypatch, capsys, failure
):
    input_path = tmp_path / "network.json"
    input_path.write_text(json.dumps([{
        "nodes": [
            {"id": 0, "v": {"label": "failed", "id": "cl:0"}},
            {"id": 1, "v": {"label": "source", "id": "cl:1"}},
            {"id": 2, "v": {"label": "target", "id": "cl:2"}},
        ],
        "edges": [
            {"s": 0, "t": 1, "v": {"interaction": "increases"}},
            {"s": 2, "t": 0, "v": {"interaction": "increases"}},
            {"s": 1, "t": 2, "v": {"interaction": "increases"}},
        ],
    }]), encoding="utf-8")
    requests = []

    def respond(request, timeout):
        payload = json.loads(request.data)
        requests.append(payload)
        if payload.get("entity_name") == "failed" or failure == "all_nodes":
            if failure == "http":
                raise HTTPError(request.full_url, 400, "Bad Request", {}, io.BytesIO(b"rejected"))
            if failure == "connection":
                raise URLError("connection failed")
            return io.BytesIO(b'{"status":"error"}')
        return io.BytesIO(b'{"status":"success"}')

    monkeypatch.setattr(importer, "urlopen", respond)
    assert importer.main(["--input", str(input_path), "--execute"]) == 1
    assert [payload["entity_name"] for payload in requests[:3]] == [
        "failed", "source", "target"
    ]
    if failure == "all_nodes":
        assert len(requests) == 3
    else:
        assert len(requests) == 4
        assert requests[-1]["source_entity"] == "source"
        assert requests[-1]["target_entity"] == "target"
    output = capsys.readouterr()
    assert "failed: 'failed'" in output.err
    assert "Import completed with" in output.err
    skipped_count = 3 if failure == "all_nodes" else 2
    assert f"Skipped {skipped_count} relations" in output.out


@pytest.mark.parametrize("failure", ["http", "connection", "status", "all_edges"])
def test_failed_edges_are_reported_and_later_edges_are_attempted(
    tmp_path, monkeypatch, capsys, failure
):
    input_path = tmp_path / "network.json"
    input_path.write_text(json.dumps([{
        "nodes": [
            {"id": 0, "v": {"label": "source", "id": "cl:0"}},
            {"id": 1, "v": {"label": "first", "id": "cl:1"}},
            {"id": 2, "v": {"label": "second", "id": "cl:2"}},
        ],
        "edges": [
            {"s": 0, "t": 1, "v": {"interaction": "increases"}},
            {"s": 0, "t": 2, "v": {"interaction": "increases"}},
        ],
    }]), encoding="utf-8")
    requests = []

    def respond(request, timeout):
        payload = json.loads(request.data)
        requests.append(payload)
        if "target_entity" in payload and (
            payload["target_entity"] == "first" or failure == "all_edges"
        ):
            if failure == "http":
                raise HTTPError(request.full_url, 400, "Bad Request", {}, io.BytesIO(b"rejected"))
            if failure == "connection":
                raise URLError("connection failed")
            return io.BytesIO(b'{"status":"error"}')
        return io.BytesIO(b'{"status":"success"}')

    monkeypatch.setattr(importer, "urlopen", respond)
    assert importer.main(["--input", str(input_path), "--execute"]) == 1
    assert len(requests) == 5
    assert [payload["target_entity"] for payload in requests[3:]] == ["first", "second"]
    output = capsys.readouterr()
    assert "Relation 1/2 failed: 'source' -> 'first'" in output.err
    failed_count = 2 if failure == "all_edges" else 1
    assert f"and {failed_count} failed relations" in output.err
    assert f"Imported 3 entities and {2 - failed_count} relations" in output.out