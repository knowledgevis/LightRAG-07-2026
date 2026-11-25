import pytest

from lightrag import operate


@pytest.mark.parametrize(
    ("singular", "plural"),
    [("city", "cities"), ("company", "companies"), ("park", "parks")],
)
@pytest.mark.parametrize("plural_first", [False, True])
def test_entity_name_normalization_prefers_singular(
    monkeypatch, singular, plural, plural_first
):
    monkeypatch.setattr(operate, "canonicalNamesDictionary", {})
    monkeypatch.setattr(operate, "canonicalDictionaryLoaded", True)
    names = [plural, singular] if plural_first else [singular, plural]
    chunk_results = [
        (
            {name: [{"entity_name": name}]},
            {(name, "garden"): [{"src_id": name, "tgt_id": "garden"}]},
        )
        for name in names
    ]

    result = operate._normalize_chunk_result_entity_names(chunk_results, {})

    for nodes, edges in result:
        assert list(nodes) == [singular]
        assert nodes[singular][0]["entity_name"] == singular
        edge_key = tuple(sorted(("garden", singular)))
        assert list(edges) == [edge_key]
        edge = edges[edge_key][0]
        assert edge["src_id"] == singular
        assert edge["tgt_id"] == "garden"