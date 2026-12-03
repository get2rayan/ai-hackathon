"""Unit tests for tdapp.core.workflow_service pure formatting helpers."""

from langchain_core.messages import AIMessage, HumanMessage

from tdapp.core.state import Recipe, RecipeContext
from tdapp.core.workflow_service import _format_recipe, format_workflow_reply

FALLBACK = "I couldn't find a response for that message. Please try again."


def make_recipe(**overrides) -> Recipe:
    base = dict(
        name="Tomato Pasta",
        cuisine="Italian",
        ingredients=["pasta", "tomato", "garlic"],
        instructions="Boil pasta; simmer sauce; combine.",
        nutrition=None,
        prep_time=25,
        channel="rag",
        citation="https://example.com/recipe",
    )
    base.update(overrides)
    return Recipe(**base)


# ── _format_recipe ──────────────────────────────────────────────────────────

def test_format_recipe_full():
    text = _format_recipe(make_recipe())
    lines = text.split("\n")
    assert lines[0] == "Tomato Pasta"
    assert "Cuisine: Italian" in lines
    assert "Prep time: 25 minutes" in lines
    assert "Ingredients:" in lines
    assert "- pasta" in lines
    assert "- tomato" in lines
    assert "- garlic" in lines
    assert "Instructions:" in lines
    assert "Boil pasta; simmer sauce; combine." in lines
    assert "Source: https://example.com/recipe" in lines


def test_format_recipe_minimal_skips_empty_sections():
    text = _format_recipe(
        make_recipe(cuisine="", prep_time=0, ingredients=[], instructions="", citation=None)
    )
    assert text == "Tomato Pasta"
    assert "Cuisine" not in text
    assert "Prep time" not in text
    assert "Ingredients" not in text
    assert "Instructions" not in text
    assert "Source" not in text


def test_format_recipe_optional_citation_and_cuisine():
    text = _format_recipe(make_recipe(cuisine="", citation=None))
    assert text.startswith("Tomato Pasta")
    assert "Cuisine" not in text
    assert "Source" not in text


# ── format_workflow_reply ───────────────────────────────────────────────────

def test_empty_result_returns_fallback():
    assert format_workflow_reply({}) == FALLBACK
    assert format_workflow_reply({"messages_state": {"messages": []}}) == FALLBACK


def test_no_ai_message_returns_fallback():
    result = {"messages_state": {"messages": [HumanMessage(content="hi")]}}
    assert format_workflow_reply(result) == FALLBACK


def test_last_ai_message_returned():
    result = {
        "messages_state": {
            "messages": [
                HumanMessage(content="hi"),
                AIMessage(content="first"),
                HumanMessage(content="more"),
                AIMessage(content="second"),
            ]
        }
    }
    assert format_workflow_reply(result) == "second"


def test_ai_message_content_stringified():
    result = {"messages_state": {"messages": [AIMessage(content="hello")]}}
    assert format_workflow_reply(result) == "hello"


def test_human_agent_message_takes_priority_over_recipe():
    human = AIMessage(content="A human agent will follow up.", response_metadata={"sender": "human_agent"})
    result = {
        "routing_category": "recipe_lookup",
        "is_human_agent_needed": True,
        "recipe_context": RecipeContext(recipes=[make_recipe()]),
        "messages_state": {"messages": [AIMessage(content="recipe!"), human]},
    }
    assert format_workflow_reply(result) == "A human agent will follow up."


def test_human_agent_message_found_scanning_reversed():
    human = AIMessage(content="agent reply", response_metadata={"sender": "human_agent"})
    result = {
        "messages_state": {"messages": [human, AIMessage(content="later ai without sender")]}
    }
    assert format_workflow_reply(result) == "agent reply"


def test_stale_human_agent_message_does_not_override_later_recipe_turn():
    human = AIMessage(content="A human agent will follow up.", response_metadata={"sender": "human_agent"})
    result = {
        "routing_category": "recipe_lookup",
        "is_human_agent_needed": False,
        "recipe_context": RecipeContext(recipes=[make_recipe()]),
        "messages_state": {
            "messages": [
                HumanMessage(content="talk to a human"),
                human,
                HumanMessage(content="I want tomato pasta"),
            ]
        },
    }
    text = format_workflow_reply(result)
    assert text.startswith("Tomato Pasta")
    assert "A human agent will follow up." not in text


def test_recipe_lookup_with_string_context():
    result = {
        "routing_category": "recipe_lookup",
        "is_human_agent_needed": False,
        "recipe_context": "raw recipe text",
        "messages_state": {"messages": [AIMessage(content="chat reply")]},
    }
    assert format_workflow_reply(result) == "raw recipe text"


def test_recipe_lookup_with_recipe_context_formats_recipes():
    result = {
        "routing_category": "recipe_lookup",
        "is_human_agent_needed": False,
        "recipe_context": RecipeContext(recipes=[make_recipe(), make_recipe(name="Soup", cuisine="French")]),
        "messages_state": {"messages": []},
    }
    text = format_workflow_reply(result)
    assert "Tomato Pasta" in text
    assert "Soup" in text
    assert "Cuisine: French" in text
    # recipes separated by a blank line
    assert "\n\n" in text


def test_recipe_lookup_with_empty_recipes_falls_back_to_ai():
    result = {
        "routing_category": "recipe_lookup",
        "is_human_agent_needed": False,
        "recipe_context": RecipeContext(recipes=[]),
        "messages_state": {"messages": [AIMessage(content="chat reply")]},
    }
    assert format_workflow_reply(result) == "chat reply"


def test_recipe_lookup_with_none_context_falls_back_to_ai():
    result = {
        "routing_category": "recipe_lookup",
        "is_human_agent_needed": False,
        "recipe_context": None,
        "messages_state": {"messages": [AIMessage(content="chat reply")]},
    }
    assert format_workflow_reply(result) == "chat reply"


def test_recipe_branch_skipped_when_human_agent_needed():
    result = {
        "routing_category": "recipe_lookup",
        "is_human_agent_needed": True,
        "recipe_context": RecipeContext(recipes=[make_recipe()]),
        "messages_state": {"messages": [AIMessage(content="chat reply")]},
    }
    assert format_workflow_reply(result) == "chat reply"


def test_recipe_branch_skipped_when_not_recipe_lookup():
    result = {
        "routing_category": "culinary_assistance",
        "is_human_agent_needed": False,
        "recipe_context": RecipeContext(recipes=[make_recipe()]),
        "messages_state": {"messages": [AIMessage(content="chat reply")]},
    }
    assert format_workflow_reply(result) == "chat reply"


def test_string_recipe_context_ignored_when_not_recipe_lookup():
    result = {
        "routing_category": "out_of_scope",
        "recipe_context": "raw recipe text",
        "messages_state": {"messages": [AIMessage(content="chat reply")]},
    }
    assert format_workflow_reply(result) == "chat reply"
