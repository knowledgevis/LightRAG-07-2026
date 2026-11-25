import asyncio
from unittest.mock import Mock, patch

import pytest

pytest.importorskip("arango")
pytest.importorskip("sentence_transformers")

from lightrag.kg.arangodb_impl import (
    ArangoDBDocStatusStorage,
    ArangoDBKVStorage,
    ArangoDBStorage,
    ArangoDBVectorStorage,
    ArangoDBWorkspaceManager,
)


STORAGES = [
    (ArangoDBStorage, "_setup_collections"),
    (ArangoDBKVStorage, "_setup_kv_collection"),
    (ArangoDBVectorStorage, "_setup_vector_collection"),
    (ArangoDBDocStatusStorage, "_setup_doc_status_collection"),
]


@pytest.mark.parametrize("storage_class,setup_method", STORAGES)
def test_finalize_closes_storage_client_once(storage_class, setup_method):
    with patch("lightrag.kg.arangodb_impl.ArangoClient") as factory:
        with patch.object(storage_class, setup_method):
            storage = storage_class("test", {}, Mock(), workspace="test")

        asyncio.run(storage.finalize())
        asyncio.run(storage.finalize())

    factory.return_value.close.assert_called_once_with()


def test_graph_close_and_context_exit_use_finalize():
    storage = object.__new__(ArangoDBStorage)
    client = Mock()
    storage.client = client

    asyncio.run(storage.close())
    asyncio.run(storage.__aexit__(None, None, None))

    client.close.assert_called_once_with()


@pytest.mark.parametrize("storage_class,setup_method", STORAGES)
@pytest.mark.parametrize("failure_stage", ["database", "setup"])
def test_storage_initialization_failure_closes_client(
    storage_class, setup_method, failure_stage
):
    with patch("lightrag.kg.arangodb_impl.ArangoClient") as factory:
        with patch.object(storage_class, setup_method) as setup:
            failure = RuntimeError("initialization failed")
            if failure_stage == "database":
                factory.return_value.db.side_effect = failure
            else:
                setup.side_effect = failure

            with pytest.raises(RuntimeError, match="initialization failed"):
                storage_class("test", {}, Mock(), workspace="test")

    factory.return_value.close.assert_called_once_with()


@pytest.mark.parametrize(
    "storage_class,method_name",
    [(storage_class, "list_all_workspaces") for storage_class, _ in STORAGES]
    + [
        (storage_class, "get_workspace_stats")
        for storage_class, _ in STORAGES
        if storage_class is not ArangoDBKVStorage
    ],
)
@pytest.mark.parametrize("operation_fails", [False, True])
def test_workspace_helpers_close_temporary_client(
    storage_class, method_name, operation_fails
):
    storage = object.__new__(storage_class)
    storage.host = "http://localhost:8529"
    storage.username = "user"
    storage.password = "password"
    storage.db_name = "test"
    storage.namespace = "test"

    with patch("lightrag.kg.arangodb_impl.ArangoClient") as factory:
        database = factory.return_value.db.return_value
        if method_name == "list_all_workspaces":
            database.collections.return_value = [{"name": "test_nodes"}]
            if operation_fails:
                database.collections.side_effect = RuntimeError("operation failed")
        else:
            database.has_collection.return_value = False
            if operation_fails:
                database.has_collection.side_effect = RuntimeError("operation failed")

        result = asyncio.run(getattr(storage, method_name)())

    assert result == (
        {"test": ["graph"]}
        if method_name == "list_all_workspaces" and not operation_fails
        else {}
    )
    factory.return_value.close.assert_called_once_with()


def test_workspace_manager_closes_client_when_database_setup_fails():
    with patch("lightrag.kg.arangodb_impl.ArangoClient") as factory:
        factory.return_value.db.side_effect = RuntimeError("database failed")
        with pytest.raises(RuntimeError, match="database failed"):
            ArangoDBWorkspaceManager("host", "user", "password", "db")

    factory.return_value.close.assert_called_once_with()


def test_workspace_manager_context_closes_client_on_exception():
    with patch("lightrag.kg.arangodb_impl.ArangoClient") as factory:
        with pytest.raises(RuntimeError, match="operation failed"):
            with ArangoDBWorkspaceManager("host", "user", "password", "db"):
                raise RuntimeError("operation failed")

    factory.return_value.close.assert_called_once_with()