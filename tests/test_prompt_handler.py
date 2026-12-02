"""Unit tests for tdapp.core.prompt_handler.PromptHandler.

The LLM/Decisions boundary (`decisionClient.decisions.create`,
`generateSimpleChatResponse`, `extractUserRecipeIntentFromMessages`) is mocked.
Focus: intent parsing robustness (commit f8a8aaa) and `handle_message` routing,
including the new `case _` fallback and `state.get('routing_category')`.
"""

from types import SimpleNamespace
from unittest.mock import MagicMock

from langchain_core.messages import AIMessage, HumanMessage

from tdapp.core.prompt_handler import CONFIDENCE_THRESHOLD, PromptHandler


def make_handler() -> PromptHandler:
    """Build a PromptHandler without constructing real LLM clients."""
    ph = PromptHandler.__new__(PromptHandler)
    ph.stream_callback = None
    ph.deployed_model = "test-model"
    ph.decisionClient = MagicMock()
    ph.langfuse = MagicMock()
    ph.chatClient = MagicMock()
    ph.structuredClient = MagicMock()
    return ph


def answer(name, **kw):
    return SimpleNamespace(name=name, **kw)


def set_decision(ph, answers):
    ph.decisionClient.decisions.create.return_value = SimpleNamespace(answers=answers)


# ── CONFIDENCE_THRESHOLD ────────────────────────────────────────────────────

def test_confidence_threshold_is_0_6():
    assert CONFIDENCE_THRESHOLD == 0.6


# ── GetUserIntent: routing category ─────────────────────────────────────────

def test_routing_category_recipe_lookup():
    ph = make_handler()
    set_decision(ph, [answer("routing_category", choice="recipe_lookup", type="choice")])
    assert ph.GetUserIntent([HumanMessage(content="find a recipe")])["routing_category"] == "recipe_lookup"


def test_routing_category_culinary_assistance():
    ph = make_handler()
    set_decision(ph, [answer("routing_category", choice="culinary_assistance", type="choice")])
    assert ph.GetUserIntent([HumanMessage(content="how hot?")])["routing_category"] == "culinary_assistance"


def test_routing_category_out_of_scope():
    ph = make_handler()
    set_decision(ph, [answer("routing_category", choice="out_of_scope", type="choice")])
    assert ph.GetUserIntent([HumanMessage(content="store hours?")])["routing_category"] == "out_of_scope"


def test_unknown_routing_choice_falls_back_to_out_of_scope():
    ph = make_handler()
    set_decision(ph, [answer("routing_category", choice="banana", type="choice")])
    assert ph.GetUserIntent([HumanMessage(content="?")])["routing_category"] == "out_of_scope"


def test_missing_routing_answer_falls_back_to_out_of_scope():
    ph = make_handler()
    set_decision(ph, [answer("is_human_agent_needed", probability=0.0, type="predicate")])
    assert ph.GetUserIntent([HumanMessage(content="?")])["routing_category"] == "out_of_scope"


def test_refusal_type_routing_falls_back_to_out_of_scope():
    ph = make_handler()
    set_decision(ph, [answer("routing_category", type="refusal", choice=None)])
    assert ph.GetUserIntent([HumanMessage(content="?")])["routing_category"] == "out_of_scope"


def test_no_routing_choice_falls_back_to_out_of_scope():
    ph = make_handler()
    set_decision(ph, [answer("routing_category", choice=None, type="choice")])
    assert ph.GetUserIntent([HumanMessage(content="?")])["routing_category"] == "out_of_scope"


# ── GetUserIntent: is_human_agent_needed threshold ──────────────────────────

def test_human_agent_above_threshold():
    ph = make_handler()
    set_decision(ph, [answer("is_human_agent_needed", probability=0.61, type="predicate")])
    assert ph.GetUserIntent([HumanMessage(content="talk to a human")])["is_human_agent_needed"] is True


def test_human_agent_at_threshold_is_false():
    ph = make_handler()
    set_decision(ph, [answer("is_human_agent_needed", probability=0.6, type="predicate")])
    assert ph.GetUserIntent([HumanMessage(content="?")])["is_human_agent_needed"] is False


def test_human_agent_below_threshold_is_false():
    ph = make_handler()
    set_decision(ph, [answer("is_human_agent_needed", probability=0.59, type="predicate")])
    assert ph.GetUserIntent([HumanMessage(content="?")])["is_human_agent_needed"] is False


def test_human_agent_missing_answer_is_false():
    ph = make_handler()
    set_decision(ph, [answer("routing_category", choice="out_of_scope", type="choice")])
    assert ph.GetUserIntent([HumanMessage(content="?")])["is_human_agent_needed"] is False


def test_human_agent_none_probability_is_false():
    ph = make_handler()
    set_decision(ph, [answer("is_human_agent_needed", probability=None, type="predicate")])
    assert ph.GetUserIntent([HumanMessage(content="?")])["is_human_agent_needed"] is False


def test_human_agent_zero_probability_is_false():
    ph = make_handler()
    set_decision(ph, [answer("is_human_agent_needed", probability=0.0, type="predicate")])
    assert ph.GetUserIntent([HumanMessage(content="?")])["is_human_agent_needed"] is False


# ── GetUserIntent: emotional level ──────────────────────────────────────────

def test_emotional_level_passthrough():
    ph = make_handler()
    set_decision(ph, [answer("emotional_level", choice="Angry", type="choice")])
    assert ph.GetUserIntent([HumanMessage(content="I'm mad")])["emotional_level"] == "Angry"


def test_emotional_level_missing_defaults_neutral():
    ph = make_handler()
    set_decision(ph, [answer("routing_category", choice="out_of_scope", type="choice")])
    assert ph.GetUserIntent([HumanMessage(content="?")])["emotional_level"] == "Neutral"


def test_emotional_level_none_defaults_neutral():
    ph = make_handler()
    set_decision(ph, [answer("emotional_level", choice=None, type="choice")])
    assert ph.GetUserIntent([HumanMessage(content="?")])["emotional_level"] == "Neutral"


def test_emotional_level_empty_string_defaults_neutral():
    ph = make_handler()
    set_decision(ph, [answer("emotional_level", choice="", type="choice")])
    assert ph.GetUserIntent([HumanMessage(content="?")])["emotional_level"] == "Neutral"


# ── GetUserIntent: latest user message selection ────────────────────────────

def test_uses_latest_human_message_ignoring_ai():
    ph = make_handler()
    set_decision(ph, [answer("routing_category", choice="out_of_scope", type="choice")])
    messages = [
        HumanMessage(content="first"),
        AIMessage(content="assistant reply"),
        HumanMessage(content="latest request"),
    ]
    ph.GetUserIntent(messages)
    _, kwargs = ph.decisionClient.decisions.create.call_args
    assert kwargs["input"] == "latest request"


# ── handle_message routing ──────────────────────────────────────────────────

def state(routing=None, messages=None, include_routing=True):
    s = {"messages_state": {"messages": messages or []}}
    if include_routing:
        s["routing_category"] = routing
    return s


def test_handle_message_recipe_lookup_extracts_intent():
    ph = make_handler()
    ph.extractUserRecipeIntentFromMessages = MagicMock(return_value=make_intent())
    ph.generateSimpleChatResponse = MagicMock()
    msgs = [HumanMessage(content="recipe please")]
    st = state("recipe_lookup", msgs)

    out = ph.handle_message(st)

    ph.extractUserRecipeIntentFromMessages.assert_called_once_with(msgs)
    assert out["userRecipeIntent"] == make_intent()
    ph.generateSimpleChatResponse.assert_not_called()


def test_handle_message_culinary_assistance_appends_ai():
    ph = make_handler()
    ph.generateSimpleChatResponse = MagicMock(return_value=AIMessage(content="try searing"))
    msgs = [HumanMessage(content="how to cook steak?")]
    st = state("culinary_assistance", list(msgs))

    out = ph.handle_message(st)

    ph.generateSimpleChatResponse.assert_called_once()
    # called with the full conversation
    assert ph.generateSimpleChatResponse.call_args.args[1] == msgs
    appended = out["messages_state"]["messages"][-1]
    assert isinstance(appended, AIMessage)
    assert appended.content == "try searing"
    assert len(out["messages_state"]["messages"]) == 2


def test_handle_message_out_of_scope_uses_latest_user_message():
    ph = make_handler()
    ph.generateSimpleChatResponse = MagicMock(return_value=AIMessage(content="can't help"))
    msgs = [HumanMessage(content="old"), AIMessage(content="reply"), HumanMessage(content="store hours?")]
    st = state("out_of_scope", list(msgs))

    out = ph.handle_message(st)

    called_messages = ph.generateSimpleChatResponse.call_args.args[1]
    assert called_messages == [HumanMessage(content="store hours?")]
    assert isinstance(out["messages_state"]["messages"][-1], AIMessage)


def test_handle_message_unknown_routing_falls_back_to_out_of_scope():
    ph = make_handler()
    ph.generateSimpleChatResponse = MagicMock(return_value=AIMessage(content="declined"))
    st = state("something_new", [HumanMessage(content="weird request")])

    out = ph.handle_message(st)

    assert out["routing_category"] == "out_of_scope"
    assert isinstance(out["messages_state"]["messages"][-1], AIMessage)
    assert out["messages_state"]["messages"][-1].content == "declined"


def test_handle_message_missing_routing_key_falls_back():
    # `match state.get('routing_category')` -> `case _`
    ph = make_handler()
    ph.generateSimpleChatResponse = MagicMock(return_value=AIMessage(content="declined"))
    st = state(include_routing=False, messages=[HumanMessage(content="hi")])

    out = ph.handle_message(st)

    assert out["routing_category"] == "out_of_scope"


def test_handle_message_unknown_routing_with_no_user_messages():
    ph = make_handler()
    ph.generateSimpleChatResponse = MagicMock(return_value=AIMessage(content="declined"))
    st = state("weird", messages=[])  # only non-HumanMessage would also hit this

    out = ph.handle_message(st)

    called_messages = ph.generateSimpleChatResponse.call_args.args[1]
    assert called_messages == [HumanMessage(content="")]
    assert out["routing_category"] == "out_of_scope"


def make_intent(**overrides):
    from tdapp.core.state import UserRecipeIntent

    base = dict(
        store_id=None,
        cuisine=None,
        user_ingredients=None,
        recipe_name=None,
        meal_types=[],
        allergens=[],
        dietary_preferences=[],
        serving_size=None,
        category=[],
    )
    base.update(overrides)
    return UserRecipeIntent(**base)
