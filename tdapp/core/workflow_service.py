from collections.abc import Callable
from typing import Any

from langchain_core.messages import AIMessage, HumanMessage
from langgraph.graph import MessagesState
from langgraph.types import Command

from tdapp.core.state import WorkflowState
from tdapp.core.workflow import Workflow, get_postgres_checkpointer


async def invoke_workflow_turn(
    workflow_state: WorkflowState,
    config: dict,
    stream_callback,
    human_agent_response: str | Callable[[Any], str] = "A human agent will follow up with you shortly.",
) -> dict:
    """Invoke one workflow turn, resuming human-agent interrupts as before."""
    try:
        checkpointer = await get_postgres_checkpointer()
        workflow = Workflow(
            stream_callback=stream_callback,
            checkpointer=checkpointer,
        ).create_workflow_graph()

        # Restore the saved thread and append only this turn's user message.
        incoming_messages = workflow_state["messages_state"]["messages"]
        latest_user_message = incoming_messages[-1]
        snapshot = await workflow.aget_state(config)
        saved_messages = snapshot.values.get("messages_state", {}).get("messages", [])
        messages = [*saved_messages, latest_user_message] if saved_messages else incoming_messages
        workflow_state["messages_state"] = MessagesState(messages=messages)

        result = await workflow.ainvoke(workflow_state, config=config)

        # Resume graph interrupts with a human-agent response, or the existing placeholder.
        while True:
            snapshot = await workflow.aget_state(config)
            if not snapshot.next:
                break
            resume_value = human_agent_response
            if callable(resume_value):
                resume_value = resume_value(snapshot)
            result = await workflow.ainvoke(
                Command(resume=resume_value),
                config=config,
            )

        # Store the user-facing reply so the next checkpointed turn sees the same history.
        reply = format_workflow_reply(result)
        messages = result.get("messages_state", {}).get("messages", [])
        if not messages or not isinstance(messages[-1], AIMessage) or messages[-1].content != reply:
            messages = [*messages, AIMessage(content=reply)]
            result["messages_state"] = MessagesState(messages=messages)
            await workflow.aupdate_state(config, {"messages_state": MessagesState(messages=messages)})
        return result
    finally:
        if stream_callback is not None:
            stream_callback(None)


def format_workflow_reply(result: dict) -> str:
    """Convert workflow output into readable assistant reply text."""
    messages = result.get("messages_state", {}).get("messages", [])
    current_turn_messages = _messages_after_latest_user(messages)

    # Human-agent output must not be hidden by stale recipe state, but a human-agent
    # message saved from an earlier turn must not override this turn's reply.
    for message in reversed(current_turn_messages):
        if (
            isinstance(message, AIMessage)
            and isinstance(message.response_metadata, dict)
            and message.response_metadata.get("sender") == "human_agent"
        ):
            return str(message.content)

    recipe_context = result.get("recipe_context")
    if result.get("routing_category") == "recipe_lookup" and not result.get("is_human_agent_needed"):
        if isinstance(recipe_context, str):
            return recipe_context
        recipes = getattr(recipe_context, "recipes", []) if recipe_context else []
        if recipes:
            return "\n\n".join(_format_recipe(recipe) for recipe in recipes)

    for message in reversed(current_turn_messages):
        if isinstance(message, AIMessage):
            return str(message.content)

    return "I couldn't find a response for that message. Please try again."


def _messages_after_latest_user(messages: list) -> list:
    """Return messages generated after the latest user message, or all messages if there is no user message."""
    for index in range(len(messages) - 1, -1, -1):
        if isinstance(messages[index], HumanMessage):
            return messages[index + 1:]
    return messages


def _format_recipe(recipe) -> str:
    lines = [recipe.name]
    if recipe.cuisine:
        lines.append(f"Cuisine: {recipe.cuisine}")
    if recipe.prep_time:
        lines.append(f"Prep time: {recipe.prep_time} minutes")
    if recipe.ingredients:
        lines.extend(["", "Ingredients:", *(f"- {item}" for item in recipe.ingredients)])
    if recipe.instructions:
        lines.extend(["", "Instructions:", recipe.instructions])
    if recipe.citation:
        lines.extend(["", f"Source: {recipe.citation}"])
    return "\n".join(lines)
