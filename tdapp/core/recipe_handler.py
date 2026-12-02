from agents import Agent, AgentOutputSchema, ModelSettings, Runner, function_tool, trace
from langchain_core.messages import HumanMessage
import sys, os, dotenv
import mlflow
dotenv.load_dotenv(override=True)
from pathlib import Path
from tavily import TavilyClient

from tdapp.core.state import RecipeContext, UserRecipeIntent
# Keep the workflow on FAISS; the pgvector retriever remains an optional alternative.
from tdapp.core.rag_handler_faiss import FaissRAGHandler
from tdapp.core.rag_handler_pgvector import PgVectorRAGHandler
def _only_best_recipe(result):
    """Enforce single-recipe output: keep at most the first (agent-ordered best) recipe."""
    if isinstance(result, RecipeContext) and len(result.recipes) > 1:
        return result.model_copy(update={"recipes": result.recipes[:1]})
    return result


try:
    from .state import WorkflowState
except ImportError:
    from state import WorkflowState
try:
    from ..functions.store_products import store_products
except ImportError:
    repo_root = Path(__file__).resolve().parents[2]
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))
    from tdapp.functions.store_products import store_products


# # ── 1. MLflow setup ───────────────────────────────────────────
# mlflow.set_tracking_uri("http://localhost:5000")
# mlflow.set_experiment("ai-hackathon")
# mlflow.langchain.autolog()
# mlflow.openai.autolog()

class RecipeHandler:
    def __init__(self, stream_callback=None) -> None:
        self.stream_callback = stream_callback
        self.model = os.getenv("DEPLOYMENT_NAME")
        # RAG handler is created lazily on first retrieval so the recipe dataset is
        # only loaded for `recipe_lookup` turns, not for every user prompt.
        # Switch between FAISS and pgvector in `_get_rag_handler`.
        self.rag_handler = None


    def _get_rag_handler(self):
        if self.rag_handler is None:
            # self.rag_handler = FaissRAGHandler()
            self.rag_handler = PgVectorRAGHandler()
        return self.rag_handler


    def retrieve_recipe_context(
        self,
        query: str,
        user_recipe_intent: UserRecipeIntent | None = None,
    ) -> dict:
        """Retrieve relevant recipe context based on the user's query.

        Args:
            query (str): The user's query for recipe context.
            user_recipe_intent (UserRecipeIntent | None): Structured filters for recipe retrieval.

        Returns:
            dict: Retrieved context from the RAG handler.
        """
        print(f"\nTOOL CALL: Retrieving recipe context for query: {query}")
        return self._get_rag_handler().retrieve_context(query, user_recipe_intent)
    

    def get_promo_items(self, userRecipeIntent: UserRecipeIntent | None)->list:
            """
            Retrieve recipe items based on the user's intent.

            Args:
                userRecipeIntent (UserRecipeIntent | None): The user's recipe intent.

            Returns:
                list: A list of recipe items.
            """
            print(f"\nTOOL CALL: Retrieving recipe items for user intent: {userRecipeIntent}")
            # get user input from the workflow state
            if userRecipeIntent:
                store_id = userRecipeIntent.store_id
                category = userRecipeIntent.category
                user_ingredients = userRecipeIntent.user_ingredients
            else:
                store_id = None
                category = None
                user_ingredients = None

            items_list = store_products().get_items_list(
                store_id=store_id,
                category=category,
                user_ingredients=user_ingredients
            )

            # Store-products errors must not be mixed into ingredient lists.
            if not isinstance(items_list, list):
                return []

            return items_list


    async def get_custom_recipes(self, state: WorkflowState ) -> RecipeContext :
        """Generate custom recipes based on the current workflow state.

        Args:
            state (WorkflowState): The current state of the workflow containing user intent and recipe items.

        Returns:
            RecipeContext: Generated to be added to the workflow state.
        """
        system_instruction = "You are a helpful recipe assistant. You have two tools: \
            retrieve_recipe_context_tool (semantic search over a curated recipe database) and \
            web_search_recipe_tool (search the public web for recipes). \
            Call BOTH tools, in parallel, before answering. Base your recipe generation only on retrieved context and web results. \
            After both tool results arrive, you have at most two candidate recipes: one from retrieve_recipe_context_tool \
            (channel='rag') and one best match built from web_search_recipe_tool (channel='web'). \
            Compare the two candidates and SELECT THE SINGLE BEST recipe to return. A candidate is better if it: \
            fully satisfies the user's requirements (recipe name, cuisine, meal type, serving size, uses available ingredients, \
            excludes allergens, meets dietary preferences); has complete, coherent ingredients and instructions; \
            has reasonable prep time; has sensible nutrition info when available; has a strong source match \
            (for 'rag', a smaller `distance` is a closer semantic match; for 'web', a reputable recipe source); \
            and has no missing required fields. Return the chosen candidate as-is; do NOT blend or merge fields from both sources. \
            Prefer retrieve_recipe_context_tool when both candidates are equally good; use web_search_recipe_tool \
            when the semantic match is weak or missing. \
            Return EXACTLY ONE recipe in `recipes`, tagged channel='rag' or channel='web' accordingly. \
            Tag recipes sourced from retrieve_recipe_context_tool with channel='rag'; \
            tag recipes sourced from web_search_recipe_tool with channel='web' and set citation to the source URL. \
            If no relevant recipe is available, return recipes=[]. If metadata is provided, use the `id` property \
            as a bracket tag for citation. (e.g. [1] or [2])."

        userRecipeIntent: UserRecipeIntent | None = state.get('userRecipeIntent')

        def retrieve_recipe_context_tool(query: str) -> dict:
            """Retrieve recipes using the current user's metadata preferences."""
            return self.retrieve_recipe_context(query, userRecipeIntent)

        def web_search_recipe_tool(query: str) -> list[dict]:
            """Search the public web for recipes matching the query. Returns title, url, and snippet for each result."""
            print(f"\nTOOL CALL: Searching the web for recipes matching: {query}")
            api_key = os.getenv("TAVILY_API_KEY")
            if not api_key:
                print("TAVILY_API_KEY not set; skipping web search.")
                return []
            try:
                client = TavilyClient(api_key=api_key)
                response = client.search(
                    query=query,
                    search_depth="basic",
                    max_results=5,
                    include_answer=False,
                    include_raw_content=False,
                    timeout=15,
                )
                return [
                    {
                        "title": result.get("title"),
                        "url": result.get("url"),
                        "snippet": result.get("content"),
                    }
                    for result in response.get("results", [])
                ]
            except Exception as exc:
                # Web search is additive; never let it break semantic-only retrieval.
                print(f"Web search failed; continuing without web results: {exc}")
                return []

        recipe_name = userRecipeIntent.recipe_name if userRecipeIntent else None
        cuisine = userRecipeIntent.cuisine if userRecipeIntent else None
        serving_size = userRecipeIntent.serving_size if userRecipeIntent else None
        meal_types = userRecipeIntent.meal_types if userRecipeIntent else []
        allergens = (userRecipeIntent.allergens or []) if userRecipeIntent else []
        dietary_preferences = userRecipeIntent.dietary_preferences if userRecipeIntent else []
        available_ingredients = list(
            (userRecipeIntent.user_ingredients or []) if userRecipeIntent else []
        )
        recipe_items = state.get('recipe_items') or []
        if isinstance(recipe_items, list):
            available_ingredients.extend(recipe_items)
        available_ingredients = list(dict.fromkeys(available_ingredients))
        recipe_ingredients = ', '.join(available_ingredients)
        latest_user_request = next(
            (
                message.content
                for message in reversed(state.get('messages_state', {}).get('messages', []))
                if isinstance(message, HumanMessage)
            ),
            "",
        )

        prompt_constraints = []
        if recipe_name:
            prompt_constraints.append(f"the recipe is {recipe_name}")
        if cuisine:
            prompt_constraints.append(f"the cuisine is {cuisine}")
        if meal_types:
            prompt_constraints.append(f"the meal type is {', '.join(meal_types)}")
        if serving_size:
            prompt_constraints.append(f"it serves {serving_size} people")
        if recipe_ingredients:
            prompt_constraints.append(
                f"it uses available ingredients where suitable: {recipe_ingredients}"
            )
        if allergens:
            prompt_constraints.append(f"it excludes these allergens: {', '.join(allergens)}")
        if dietary_preferences:
            prompt_constraints.append(
                f"it meets these dietary preferences: {', '.join(dietary_preferences)}"
            )

        if prompt_constraints:
            user_prompt_message = (
                "Find a recipe satisfying the following requirements: "
                + "; ".join(prompt_constraints)
                + "."
            )
            if latest_user_request:
                user_prompt_message += f" Original request: {latest_user_request}"
        else:
            user_prompt_message = f"Suggest a recipe based on this request: {latest_user_request}"

        print (f"\nUser prompt message : {user_prompt_message}")
        
        # with mlflow.start_run(run_name="recipe_agent_execution"):
        #     mlflow.set_tags({
        #         "agent_type": "recipe_agent",
        #         "llm_model": self.model,
        #         "framework": "openai"
        #     })
        # with trace('recipe_agent_execution'):
        recipe_agent = Agent(
            name="recipe_agent",
            instructions=system_instruction,
            model=self.model,
            tools=[function_tool(retrieve_recipe_context_tool), function_tool(web_search_recipe_tool)],
            model_settings=ModelSettings(parallel_tool_calls=True),
            output_type=AgentOutputSchema(
                RecipeContext,
                strict_json_schema=True,
            ),
        )

        if self.stream_callback:
            recipe_response = Runner.run_streamed(
                starting_agent=recipe_agent,
                input=user_prompt_message,
            )
            async for event in recipe_response.stream_events():
                if event.type != "raw_response_event":
                    continue
                data = event.data
                if getattr(data, "type", None) == "response.output_text.delta":
                    self.stream_callback(data.delta)
            return _only_best_recipe(recipe_response.final_output)

        recipe_response = await Runner.run(
            starting_agent=recipe_agent,
            input=user_prompt_message,
        )

        return _only_best_recipe(recipe_response.final_output)
    




if __name__ == "__main__":
    recipe_handler = RecipeHandler()
    user_intent: UserRecipeIntent = {
        "store_id":21,
        "cuisine":"Mediterranean",
        "user_ingredients":["tomatoes","ground beef","onions"],
        "recipe_name":None,
        "serving_size":None,
        "category":["produce","meat"]
    }
    state: WorkflowState = {
        "user_intent": user_intent,
        "recipe_items": recipe_handler.get_recipe_items(user_intent),
    }
    # recipe_items = recipe_handler.get_recipe_items(user_intent)
    print(f"recipe_items: {state.get('recipe_items')}")

    import asyncio
    print(f"\nrecipe result: \n{asyncio.run(recipe_handler.get_custom_recipes(state))}")



    # state: WorkflowState = {'user_intent': {'store_id': 21, 'cuisine': 'Mediterranean', 'user_ingredients': ['tomatoes', 'ground beef', 'onions'], 'recipe_name': None, 'serving_size': None, 'category': ['produce', 'meat']}, 'recipe_items':['tomatoes', 'ground beef', 'onions', 'mango', 'apple', 'chicken', 'shrimp', 'avocado', 'fish', 'beef']}
