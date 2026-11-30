import asyncio
import os
from uuid import uuid4

from langchain_core.messages import HumanMessage
from langchain_openai import OpenAIEmbeddings
from langgraph.graph import START, MessagesState, StateGraph, END
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from psycopg_pool import AsyncConnectionPool
from tdapp.core.recipe_handler import RecipeHandler
from tdapp.core.state import UserRecipeIntent

try:
    from .prompt_handler import PromptHandler
except ImportError:
    from prompt_handler import PromptHandler
from tdapp.core.state import WorkflowState

from langchain_core.globals import set_llm_cache
from langchain_redis import RedisSemanticCache

REDIS_URL = "redis://localhost:6379"
embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
_postgres_pool = None
_postgres_checkpointer = None
_checkpointer_init_lock = None


async def get_postgres_checkpointer() -> AsyncPostgresSaver:
    """Return the initialized PostgreSQL checkpointer shared by workflows."""
    global _postgres_pool, _postgres_checkpointer, _checkpointer_init_lock
    if _postgres_checkpointer is not None:
        return _postgres_checkpointer

    if _checkpointer_init_lock is None:
        _checkpointer_init_lock = asyncio.Lock()
    async with _checkpointer_init_lock:
        if _postgres_checkpointer is not None:
            return _postgres_checkpointer

        postgres_uri = os.environ.get("LANGGRAPH_POSTGRES_URI")
        if not postgres_uri:
            raise RuntimeError("LANGGRAPH_POSTGRES_URI must be set to enable persistent chat memory.")

        pool = AsyncConnectionPool(
            conninfo=postgres_uri,
            min_size=1,
            max_size=10,
            kwargs={"autocommit": True, "prepare_threshold": 0, "options": "-c search_path=recipe"},
            open=False,
        )
        await pool.open(wait=True)
        checkpointer = AsyncPostgresSaver(pool)
        await checkpointer.setup()

        _postgres_pool = pool
        _postgres_checkpointer = checkpointer
        return _postgres_checkpointer


# # Initialize the Redis semantic cache
# set_llm_cache(
#     RedisSemanticCache(
#         redis_url=REDIS_URL,
#         embeddings = embeddings,
#         distance_threshold = 0.2,
#         ttl=3600
#     )
# )


class Workflow():

    def __init__(self, stream_callback=None, checkpointer=None):
        self.prompt_handler = PromptHandler(stream_callback=stream_callback)
        self.recipe_handler = RecipeHandler(stream_callback=stream_callback)
        self.checkpointer = checkpointer


    def check_user_intent(self, state: WorkflowState) -> dict:
        # Placeholder for checking user intent in the state
        user_intent = self.prompt_handler.GetUserIntent(state['messages_state']['messages'])
        state['routing_category'] = user_intent.get('routing_category', 'out_of_scope')
        # state['emotional_level'] = user_intent['emotional_level']
        state['is_human_agent_needed'] = bool(user_intent.get('is_human_agent_needed', False))
        # Recipe output is per-turn; do not let stale checkpointed recipe state leak.
        state['recipe_context'] = None
        state['recipe_items'] = []
        return state


    def route_user_intent(self, state: WorkflowState) -> str:
        if state.get('is_human_agent_needed'):
            return "handle_human_agent"
        else:
            return "handle_user_message"
    

    def handle_human_agent(self, state: WorkflowState) -> dict:
        # Placeholder for handling human agent requests
        human_agent_state = self.prompt_handler.handle_human_agent(state['messages_state']['messages'])
        # handle_human_agent returns {"messages": [...]} after the interrupt resumes
        state['messages_state'] = human_agent_state
        # unset flag for human agent
        state["is_human_agent_needed"] = False
        state["recipe_context"] = None
        state["recipe_items"] = []
        print(f"\nMessage State after handling human agent request: {state['messages_state']['messages']}")
        return state


    def handle_user_message(self, state: WorkflowState) -> dict:
        # Placeholder for handling user messages
        state = self.prompt_handler.handle_message(state)
        return state

    
    def route_recipe_intent(self, state: WorkflowState) -> str:
        return "get_promo_items" if state.get('routing_category') == "recipe_lookup" else END

    
    def get_promo_items(self, state: WorkflowState) -> dict:
        # Placeholder for generating recipe items based on user intent
        recipe_items = self.recipe_handler.get_promo_items(state.get('userRecipeIntent'))
        state['recipe_items'] = recipe_items
        # print(f"\nState after generating recipe items: {state}")
        return state


    async def get_recipes(self, state: WorkflowState) -> dict:
        # Placeholder for generating recipes based on recipe items
        recipes = await self.recipe_handler.get_custom_recipes(state)
        state['recipe_context'] = recipes
        print(f"\nState after generating recipes: {state}")
        return state


    def create_workflow_graph(self):
        graph_builder = StateGraph(WorkflowState)

        graph_builder.add_node("check_user_intent", self.check_user_intent)
        graph_builder.add_node("handle_human_agent", self.handle_human_agent)
        graph_builder.add_node("handle_user_message", self.handle_user_message)
        graph_builder.add_node("get_promo_items", self.get_promo_items)
        graph_builder.add_node("get_recipes", self.get_recipes)

        graph_builder.add_edge(START, "check_user_intent")
        graph_builder.add_conditional_edges(
            "check_user_intent",
            self.route_user_intent,
            {
                "handle_human_agent": "handle_human_agent",
                "handle_user_message": "handle_user_message"
            }
        )
        graph_builder.add_edge("handle_human_agent", END)
        graph_builder.add_conditional_edges(
            "handle_user_message", 
            self.route_recipe_intent            
        )
        graph_builder.add_edge("get_promo_items", "get_recipes")
        graph_builder.add_edge("get_recipes", END)
        
        graph = graph_builder.compile(checkpointer=self.checkpointer)

        #display the graph in mermaid format
        # print(graph.get_graph().draw_mermaid())

        return graph



async def _run_chat_workflow():
    # from IPython import display, Image
    # default_user_prompt:str = "I am at Store 21 and I want to make biryani. I have chicken and rice."
    # default_user_prompt:str = "I want to make biryani. I have chicken and rice."
    default_user_prompt:str = "I want to get to a representative. I am not happy."

    # Use the same turn-execution path as LangServe.
    from tdapp.core.workflow_service import format_workflow_reply, invoke_workflow_turn

    print("\nRunning chat workflow...\n")
    config = {"configurable": {"thread_id": str(uuid4())}}

    while True:
        try:
            user_input = input("\nYou: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nExiting chat workflow.")
            break

        if not user_input:
            user_input = default_user_prompt

        workflow_state = WorkflowState()
        workflow_state["messages_state"] = MessagesState(
            messages=[HumanMessage(content=user_input)]
        )

        def ask_human_agent(_snapshot):
            agent_response = input("\nHuman agent: ").strip()
            return agent_response or "A human agent will follow up with you shortly."

        result = await invoke_workflow_turn(
            workflow_state,
            config=config,
            stream_callback=lambda _event: None,
            human_agent_response=ask_human_agent,
        )
        print(f"\nAssistant: {format_workflow_reply(result)}")




if __name__ == "__main__":
    import asyncio

    asyncio.run(_run_chat_workflow())