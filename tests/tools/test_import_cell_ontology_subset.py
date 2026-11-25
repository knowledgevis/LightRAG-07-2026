import importlib.util
import io
import json
import pickle
from pathlib import Path
from urllib.error import HTTPError

import pytest


SCRIPT = Path(__file__).resolve().parents[2] / "scripts/import-cell-ontology-subset.py"
spec = importlib.util.spec_from_file_location("import_cell_ontology_subset", SCRIPT)
importer = importlib.util.module_from_spec(spec)
spec.loader.exec_module(importer)


@pytest.fixture
def input_files(tmp_path):
    nodes = {
        "cl:1": {"id": "cl:1", "lbl": "child cell", "description": "A child."},
        "cl:2": {"id": "cl:2", "lbl": "parent cell", "description": "A parent."},
    }
    edges = {"cl:1": {"sub": "cl:1", "pred": "is_a", "obj": "cl:2"}}
    node_path = tmp_path / "nodes.pkl"
    edge_path = tmp_path / "edges.pkl"
    for path, data in ((node_path, nodes), (edge_path, edges)):
        with path.open("wb") as file:
            pickle.dump(data, file)
    return ["--nodes", str(node_path), "--edges", str(edge_path)]


def test_dry_run_does_not_contact_api(input_files, monkeypatch, capsys):
    def reject_request(*args, **kwargs):
        pytest.fail("dry run contacted the API")

    monkeypatch.setattr(importer, "urlopen", reject_request)
    assert importer.main(input_files) == 0
    assert "Validated 2 entities and 1 relations" in capsys.readouterr().out


def test_execute_sends_entities_before_relations(input_files, monkeypatch):
    requests = []

    def respond(request, timeout):
        requests.append((request, json.loads(request.data), timeout))
        return io.BytesIO(b'{"status":"success"}')

    monkeypatch.setattr(importer, "urlopen", respond)
    monkeypatch.setenv("LIGHTRAG_API_KEY", "test-key")
    monkeypatch.setenv("LIGHTRAG_API_TOKEN", "test-token")
    assert importer.main(input_files + ["--execute", "--workspace", "cells"]) == 0

    assert [request.full_url for request, _, _ in requests] == [
        "http://10.218.11.141/graph/entity/create",
        "http://10.218.11.141/graph/entity/create",
        "http://10.218.11.141/graph/relation/create",
    ]
    assert requests[0][1] == {
        "entity_name": "child cell",
        "entity_data": {
            "description": "A child.",
            "entity_type": "CELL",
            "source_id": "cl:1",
        },
    }
    relation = requests[2][1]
    assert relation["source_entity"] == "child cell"
    assert relation["target_entity"] == "parent cell"
    assert relation["relation_data"] == {
        "description": "child cell (cl:1) is_a parent cell (cl:2)",
        "keywords": "is_a",
    }
    assert requests[0][0].get_header("Lightrag-workspace") == "cells"
    assert requests[0][0].get_header("X-api-key") == "test-key"
    assert requests[0][0].get_header("Authorization") == "Bearer test-token"


def test_execute_stops_after_api_failure(input_files, monkeypatch, capsys):
    requests = []

    def fail_second(request, timeout):
        requests.append(request)
        if len(requests) == 2:
            raise HTTPError(request.full_url, 400, "Bad Request", {}, io.BytesIO(b"duplicate"))
        return io.BytesIO(b'{"status":"success"}')

    monkeypatch.setattr(importer, "urlopen", fail_second)
    assert importer.main(input_files + ["--execute"]) == 1
    assert len(requests) == 2
    assert "partially updated" in capsys.readouterr().err


@pytest.mark.parametrize("problem", ["duplicate_id", "duplicate_name", "missing_endpoint", "duplicate_pair"])
def test_invalid_input_rejected_before_requests(input_files, monkeypatch, problem):
    node_path, edge_path = map(Path, (input_files[1], input_files[3]))
    with node_path.open("rb") as file:
        nodes = pickle.load(file)
    with edge_path.open("rb") as file:
        edges = pickle.load(file)
    if problem == "duplicate_id":
        nodes["cl:2"]["id"] = "cl:1"
    elif problem == "duplicate_name":
        nodes["cl:2"]["lbl"] = "child cell"
    elif problem == "missing_endpoint":
        edges["cl:1"]["obj"] = "missing"
    else:
        edges["cl:2"] = {"sub": "cl:2", "obj": "cl:1", "pred": "is_a"}
    for path, data in ((node_path, nodes), (edge_path, edges)):
        with path.open("wb") as file:
            pickle.dump(data, file)

    def reject_request(*args, **kwargs):
        pytest.fail("invalid input contacted the API")

    monkeypatch.setattr(importer, "urlopen", reject_request)
    assert importer.main(input_files + ["--execute"]) == 1