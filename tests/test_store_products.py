"""Unit tests for tdapp.functions.store_products.

The MySQL layer (`Utils.get_store_products`) is mocked; we test merging,
deduplication, the 10-item cap, argument forwarding, and the
"exceptions -> empty list" contract from commit f8a8aaa.
"""

from unittest.mock import patch

from tdapp.functions.store_products import store_products

UTILS_PATH = "tdapp.functions.store_products.Utils"


def _pdt(name: str) -> dict:
    return {"product": name}


def test_limit_count_is_ten():
    assert store_products().limit_count == 10


def test_returns_store_product_names():
    with patch(UTILS_PATH) as utils:
        utils.return_value.get_store_products.return_value = [_pdt("apple"), _pdt("bread")]
        assert store_products().get_items_list() == ["apple", "bread"]


def test_empty_store_returns_empty_list():
    with patch(UTILS_PATH) as utils:
        utils.return_value.get_store_products.return_value = []
        assert store_products().get_items_list() == []


def test_store_products_capped_at_ten_without_user_ingredients():
    with patch(UTILS_PATH) as utils:
        utils.return_value.get_store_products.return_value = [_pdt(f"p{i}") for i in range(15)]
        result = store_products().get_items_list()
        assert len(result) == 10
        assert result == [f"p{i}" for i in range(10)]


def test_user_ingredients_come_first_and_store_duplicates_removed():
    with patch(UTILS_PATH) as utils:
        utils.return_value.get_store_products.return_value = [_pdt("apple"), _pdt("bread"), _pdt("milk")]
        result = store_products().get_items_list(user_ingredients=["apple", "onion"])
        # user items first; store items already in user list dropped; rest appended
        assert result == ["apple", "onion", "bread", "milk"]


def test_user_ingredients_plus_store_capped_at_ten():
    with patch(UTILS_PATH) as utils:
        utils.return_value.get_store_products.return_value = [_pdt(f"s{i}") for i in range(15)]
        user = [f"u{i}" for i in range(8)]
        result = store_products().get_items_list(user_ingredients=user)
        assert len(result) == 10
        # user ingredients are prioritized at the front
        assert result[:8] == user
        assert result[8:] == ["s0", "s1"]


def test_store_id_and_category_forwarded_to_utils():
    with patch(UTILS_PATH) as utils:
        utils.return_value.get_store_products.return_value = []
        store_products().get_items_list(store_id=21, user_ingredients=["x"], category=["produce", "meat"])
        utils.return_value.get_store_products.assert_called_once_with(21, ["produce", "meat"])


def test_empty_user_ingredients_treated_as_no_user_items():
    with patch(UTILS_PATH) as utils:
        utils.return_value.get_store_products.return_value = [_pdt("apple")]
        # empty list is falsy -> no-user branch
        assert store_products().get_items_list(user_ingredients=[]) == ["apple"]


def test_exception_returns_empty_list():
    with patch(UTILS_PATH) as utils:
        utils.return_value.get_store_products.side_effect = RuntimeError("db down")
        assert store_products().get_items_list(store_id=21, user_ingredients=["x"], category=["produce"]) == []


def test_exception_logs_and_does_not_raise(caplog):
    with patch(UTILS_PATH) as utils:
        utils.return_value.get_store_products.side_effect = ValueError("boom")
        result = store_products().get_items_list()
    assert result == []
    assert any("get_items_list" in rec.message for rec in caplog.records)


def test_malformed_store_rows_return_empty_list():
    with patch(UTILS_PATH) as utils:
        utils.return_value.get_store_products.return_value = [{"unexpected": "shape"}]
        assert store_products().get_items_list() == []


def test_non_list_store_return_returns_empty_list():
    with patch(UTILS_PATH) as utils:
        utils.return_value.get_store_products.return_value = None
        assert store_products().get_items_list() == []
        # ...and user ingredients are not emitted when the store side fails
        utils.return_value.get_store_products.return_value = None
        assert store_products().get_items_list(user_ingredients=["x"]) == []


def test_error_is_not_mixed_into_ingredient_list():
    # Regression for "Store-products errors must not be mixed into ingredient lists."
    with patch(UTILS_PATH) as utils:
        utils.return_value.get_store_products.return_value = []  # Utils already swallows DB errors
        result = store_products().get_items_list(user_ingredients=["tomatoes"])
    assert result == ["tomatoes"]
