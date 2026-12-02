"""Unit tests for tdapp.core.recipe_handler.RecipeHandler.

Covers the lazy RAG-handler construction (uncommitted change), retrieval
dispatch, and `get_promo_items` behaviour including the non-list guard.
External boundaries (`PgVectorRAGHandler`, `store_products`) are mocked.
"""

from unittest.mock import MagicMock, patch

from tdapp.core.recipe_handler import RecipeHandler
from tdapp.core.state import UserRecipeIntent

RAG_PATH = "tdapp.core.recipe_handler.PgVectorRAGHandler"
STORE_PATH = "tdapp.core.recipe_handler.store_products"


def make_intent(**overrides) -> UserRecipeIntent:
    base = dict(
        store_id=21,
        cuisine="Mediterranean",
        user_ingredients=["tomatoes", "onions"],
        recipe_name=None,
        meal_types=[],
        allergens=[],
        dietary_preferences=[],
        serving_size=None,
        category=["produce", "meat"],
    )
    base.update(overrides)
    return UserRecipeIntent(**base)


# ── construction ────────────────────────────────────────────────────────────

def test_init_sets_stream_callback_and_model(monkeypatch):
    monkeypatch.setenv("DEPLOYMENT_NAME", "my-model")
    cb = lambda _x: None
    handler = RecipeHandler(stream_callback=cb)
    assert handler.stream_callback is cb
    assert handler.model == "my-model"
    # RAG handler is NOT built eagerly
    assert handler.rag_handler is None


def test_rag_handler_not_constructed_on_init():
    with patch(RAG_PATH) as rag:
        RecipeHandler()
        rag.assert_not_called()


# ── lazy _get_rag_handler ───────────────────────────────────────────────────

def test_get_rag_handler_lazily_constructs_pgvector_once():
    with patch(RAG_PATH) as rag:
        handler = RecipeHandler()
        instance = rag.return_value

        result = handler._get_rag_handler()
        rag.assert_called_once_with()
        assert result is instance
        assert handler.rag_handler is instance

        # subsequent calls reuse the cached instance
        assert handler._get_rag_handler() is instance
        assert rag.call_count == 1


def test_get_rag_handler_uses_existing_instance():
    handler = RecipeHandler()
    prebuilt = MagicMock()
    handler.rag_handler = prebuilt
    with patch(RAG_PATH) as rag:
        assert handler._get_rag_handler() is prebuilt
        rag.assert_not_called()


# ── retrieve_recipe_context ─────────────────────────────────────────────────

def test_retrieve_recipe_context_dispatches_to_rag():
    with patch(RAG_PATH) as rag:
        handler = RecipeHandler()
        rag.return_value.retrieve_context.return_value = {"retrieved_data": "x"}

        intent = make_intent()
        result = handler.retrieve_recipe_context("pasta", intent)

        rag.return_value.retrieve_context.assert_called_once_with("pasta", intent)
        assert result == {"retrieved_data": "x"}
        assert handler.rag_handler is rag.return_value


def test_retrieve_recipe_context_defaults_intent_to_none():
    with patch(RAG_PATH) as rag:
        handler = RecipeHandler()
        handler.retrieve_recipe_context("hello")
        rag.return_value.retrieve_context.assert_called_once_with("hello", None)


def test_retrieve_recipe_context_lazily_builds_rag_handler():
    with patch(RAG_PATH) as rag:
        handler = RecipeHandler()
        rag.assert_not_called()
        handler.retrieve_recipe_context("q")
        rag.assert_called_once_with()


# ── get_promo_items ─────────────────────────────────────────────────────────

def test_get_promo_items_with_none_intent():
    with patch(STORE_PATH) as store:
        store.return_value.get_items_list.return_value = ["apple"]
        handler = RecipeHandler()

        result = handler.get_promo_items(None)

        store.return_value.get_items_list.assert_called_once_with(
            store_id=None, category=None, user_ingredients=None
        )
        assert result == ["apple"]


def test_get_promo_items_maps_intent_fields():
    with patch(STORE_PATH) as store:
        store.return_value.get_items_list.return_value = []
        handler = RecipeHandler()
        intent = make_intent(store_id=7, category=["dairy"], user_ingredients=["milk"])

        handler.get_promo_items(intent)

        store.return_value.get_items_list.assert_called_once_with(
            store_id=7, category=["dairy"], user_ingredients=["milk"]
        )


def test_get_promo_items_returns_list_as_is():
    with patch(STORE_PATH) as store:
        store.return_value.get_items_list.return_value = ["a", "b", "c"]
        assert RecipeHandler().get_promo_items(None) == ["a", "b", "c"]


def test_get_promo_items_non_list_returns_empty_list():
    # "Store-products errors must not be mixed into ingredient lists."
    handler = RecipeHandler()
    for bad in ["An error occurred", None, {"product": "x"}, 123]:
        with patch(STORE_PATH) as store:
            store.return_value.get_items_list.return_value = bad
            assert handler.get_promo_items(None) == []


def test_get_promo_items_empty_list_passthrough():
    with patch(STORE_PATH) as store:
        store.return_value.get_items_list.return_value = []
        assert RecipeHandler().get_promo_items(make_intent()) == []
