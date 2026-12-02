"""Unit tests for tdapp.core.workflow.Workflow pure routing logic.

The workflow is built with ``Workflow.__new__`` to skip constructing real
PromptHandler/RecipeHandler (LLM clients, pgvector, MySQL); collaborators are
replaced with mocks. Covers changes in commit f8a8aaa.
"""

from unittest.mock import MagicMock

from langchain_core.messages import AIMessage, HumanMessage
from langgraph.graph import END

from tdapp.core.workflow import Workflow


def make_workflow() -> Workflow:
    wf = Workflow.__new__(Workflow)
    wf.stream_callback = None
    wf.checkpointer = None
    wf.prompt_handler = MagicMock()
    wf.recipe_handler = MagicMock()
    return wf


# ── route_user_intent ───────────────────────────────────────────────────────

def test_route_user_intent_human_agent():
    wf = make_workflow()
    assert wf.route_user_intent({"is_human_agent_needed": True}) == "handle_human_agent"


def test_route_user_intent_default_user_message():
    wf = make_workflow()
    assert wf.route_user_intent({"is_human_agent_needed": False}) == "handle_user_message"
    assert wf.route_user_intent({}) == "handle_user_message"


# ── route_recipe_intent ─────────────────────────────────────────────────────

def test_route_recipe_intent_recipe_lookup():
    wf = make_workflow()
    assert wf.route_recipe_intent({"routing_category": "recipe_lookup"}) == "get_promo_items"


def test_route_recipe_intent_other_goes_to_end():
    wf = make_workflow()
    assert wf.route_recipe_intent({"routing_category": "culinary_assistance"}) == END
    assert wf.route_recipe_intent({"routing_category": "out_of_scope"}) == END
    assert wf.route_recipe_intent({}) == END


# ── check_user_intent ───────────────────────────────────────────────────────

def base_state(**overrides):
    st = {
        "messages_state": {"messages": [HumanMessage(content="hi")]},
        "recipe_context": "stale",
        "recipe_items": ["stale"],
    }
    st.update(overrides)
    return st


def test_check_user_intent_sets_routing_and_clears_recipe_state():
    wf = make_workflow()
    wf.prompt_handler.GetUserIntent.return_value = {
        "routing_category": "recipe_lookup",
        "is_human_agent_needed": True,
    }
    st = base_state()

    out = wf.check_user_intent(st)

    wf.prompt_handler.GetUserIntent.assert_called_once_with(st["messages_state"]["messages"])
    assert out["routing_category"] == "recipe_lookup"
    assert out["is_human_agent_needed"] is True
    # per-turn reset of stale checkpointed recipe state
    assert out["recipe_context"] is None
    assert out["recipe_items"] == []


def test_check_user_intent_defaults_routing_to_out_of_scope():
    wf = make_workflow()
    wf.prompt_handler.GetUserIntent.return_value = {}  # no routing key
    out = wf.check_user_intent(base_state())
    assert out["routing_category"] == "out_of_scope"
    assert out["is_human_agent_needed"] is False


def test_check_user_intent_coerces_human_agent_to_bool():
    wf = make_workflow()
    wf.prompt_handler.GetUserIntent.return_value = {"routing_category": "out_of_scope"}
    out = wf.check_user_intent(base_state())
    assert out["is_human_agent_needed"] is False


# ── get_promo_items ─────────────────────────────────────────────────────────

def test_get_promo_items_uses_intent_and_sets_recipe_items():
    wf = make_workflow()
    wf.recipe_handler.get_promo_items.return_value = ["tomato", "onion"]
    intent = {"store_id": 21}
    st = base_state(userRecipeIntent=intent, recipe_items=["stale"])

    out = wf.get_promo_items(st)

    wf.recipe_handler.get_promo_items.assert_called_once_with(intent)
    assert out["recipe_items"] == ["tomato", "onion"]


def test_get_promo_items_without_intent():
    wf = make_workflow()
    wf.recipe_handler.get_promo_items.return_value = []
    out = wf.get_promo_items(base_state())  # no userRecipeIntent key
    wf.recipe_handler.get_promo_items.assert_called_once_with(None)
    assert out["recipe_items"] == []


# ── handle_human_agent ──────────────────────────────────────────────────────

def test_handle_human_agent_resets_state_and_sets_messages():
    wf = make_workflow()
    human_msgs = [HumanMessage(content="hi"), AIMessage(content="agent", response_metadata={"sender": "human_agent"})]
    wf.prompt_handler.handle_human_agent.return_value = {"messages": human_msgs}
    st = base_state(is_human_agent_needed=True, recipe_context="x", recipe_items=["y"])
    original_messages = st["messages_state"]["messages"]

    out = wf.handle_human_agent(st)

    wf.prompt_handler.handle_human_agent.assert_called_once_with(original_messages)
    assert out["messages_state"] == {"messages": human_msgs}
    assert out["is_human_agent_needed"] is False
    assert out["recipe_context"] is None
    assert out["recipe_items"] == []


# ── handle_user_message ─────────────────────────────────────────────────────

def test_handle_user_message_delegates_to_prompt_handler():
    wf = make_workflow()
    st = base_state()
    wf.prompt_handler.handle_message.side_effect = lambda s: {**s, "routing_category": "out_of_scope"}
    out = wf.handle_user_message(st)
    wf.prompt_handler.handle_message.assert_called_once_with(st)
    assert out["routing_category"] == "out_of_scope"
