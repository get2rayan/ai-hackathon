import argparse
import importlib.util
import json
import os
import sys
import types
from pathlib import Path

from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATASET_PATH = PROJECT_ROOT / "data" / "recipes_dataset.json"
DEFAULT_OUTPUT_PATH = PROJECT_ROOT / "evaluation" / "results" / "recipes_ragas.csv"

load_dotenv(PROJECT_ROOT / ".env")
# use either FAISS or pgvector for RAG; comment/uncomment the relevant lines below.
# from tdapp.core.rag_handler_faiss import FaissRAGHandler as RAGHandler
from tdapp.core.rag_handler_pgvector import PgVectorRAGHandler as RAGHandler

from tdapp.core.state import UserRecipeIntent
from tdapp.core.state import UserRecipeIntent


DIETARY_PREFERENCES = {
    "vegetarian",
    "vegan",
    "gluten_free",
    "dairy_free",
    "nut_free",
    "paleo",
    "keto",
    "halal",
    "kosher",
}


def build_reference(recipe: dict) -> str:
    ingredients = "\n".join(f"- {item}" for item in recipe["ingredients"])
    nutrition = ", ".join(
        f"{name}: {value}" for name, value in recipe.get("nutrition", {}).items()
    )
    return (
        f"Recipe: {recipe['name']}\n"
        f"Cuisine: {recipe['cuisine']}\n"
        f"Cook time: {recipe['cooktime_minutes']} minutes\n"
        f"Servings: {recipe['serving_size']}\n"
        f"Ingredients:\n{ingredients}\n"
        f"Instructions: {recipe['instructions']}\n"
        f"Nutrition: {nutrition}"
    )


def build_recipe_intent(recipe: dict) -> UserRecipeIntent:
    preferences = [
        tag
        for tag in recipe.get("dietary_tags", [])
        if tag in DIETARY_PREFERENCES
    ]
    return UserRecipeIntent(
        store_id=None,
        cuisine=recipe["cuisine"],
        user_ingredients=None,
        recipe_name=recipe["name"],
        meal_types=recipe.get("meal_types", []),
        allergens=[],
        dietary_preferences=preferences,
        serving_size=None,
        category=[],
    )


def make_evaluation_record(recipe: dict, rag_handler: RAGHandler, llm) -> dict:
    query = (
        f"What ingredients and preparation steps are used for "
        f"{recipe['name']}?"
    )
    retrieval = rag_handler.retrieve_context(query, build_recipe_intent(recipe))
    retrieved_data = retrieval.get("retrieved_data")
    contexts = [retrieved_data["text"]] if retrieved_data else []

    answer = llm.invoke(
        [
            SystemMessage(
                content=(
                    "Answer the user's recipe question using only the retrieved "
                    "context. If the context does not contain the recipe, say "
                    "that you could not find it. Do not invent ingredients, "
                    "instructions, or nutrition details."
                )
            ),
            HumanMessage(
                content=(
                    f"Question: {query}\n\n"
                    f"Retrieved context:\n{contexts[0] if contexts else 'None'}"
                )
            ),
        ]
    )
    response = answer.content
    if not isinstance(response, str):
        response = "".join(
            block.get("text", "")
            for block in response
            if isinstance(block, dict) and isinstance(block.get("text"), str)
        )

    return {
        "user_input": query,
        "response": response,
        "reference": build_reference(recipe),
        "retrieved_contexts": contexts,
    }


def load_ragas():
    # Ragas 0.3 imports this optional provider from an old LangChain path.
    module_name = "langchain_community.chat_models.vertexai"
    try:
        module_spec = importlib.util.find_spec(module_name)
    except ModuleNotFoundError:
        module_spec = None
    if module_spec is None:
        vertex_compat = types.ModuleType(module_name)
        vertex_compat.ChatVertexAI = type("ChatVertexAI", (), {})
        sys.modules[module_name] = vertex_compat

    from ragas import EvaluationDataset, evaluate
    from ragas.llms import LangchainLLMWrapper
    from ragas.metrics import ContextPrecision, ContextRecall, FactualCorrectness, Faithfulness

    return (
        EvaluationDataset,
        evaluate,
        LangchainLLMWrapper,
        [ContextPrecision(), ContextRecall(), Faithfulness(), FactualCorrectness()],
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate recipe retrieval and grounded answers with RAGAS."
    )
    parser.add_argument(
        "--limit",
        type=int,
        help="Evaluate only the first N recipes (useful for a quick smoke test).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT_PATH,
        help=f"CSV output path (default: {DEFAULT_OUTPUT_PATH}).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.limit is not None and args.limit < 1:
        raise ValueError("--limit must be greater than zero.")

    with DATASET_PATH.open(encoding="utf-8") as dataset_file:
        recipes = json.load(dataset_file)
    if args.limit is not None:
        recipes = recipes[:args.limit]
    if not recipes:
        raise ValueError(f"No recipes found in {DATASET_PATH}.")

    if not os.getenv("OPENAI_API_KEY"):
        raise RuntimeError("OPENAI_API_KEY is required for recipe embeddings.")
    if not os.getenv("OPENROUTER_API_KEY"):
        raise RuntimeError("OPENROUTER_API_KEY is required for answer generation and evaluation.")
    model_name = os.getenv("RAGAS_MODEL") or os.getenv("DEPLOYMENT_NAME")
    if not model_name:
        raise RuntimeError("Set RAGAS_MODEL or DEPLOYMENT_NAME to the evaluator model name.")

    rag_handler = RAGHandler()
    llm = ChatOpenAI(
        base_url=os.getenv("OPENROUTER_BASE_URL"),
        api_key=os.environ["OPENROUTER_API_KEY"],
        model=model_name,
        temperature=0,
    )
    records = [
        make_evaluation_record(recipe, rag_handler, llm)
        for recipe in recipes
    ]

    EvaluationDataset, evaluate, LangchainLLMWrapper, metrics = load_ragas()
    result = evaluate(
        dataset=EvaluationDataset.from_list(records),
        metrics=metrics,
        llm=LangchainLLMWrapper(llm),
        raise_exceptions=True,
        batch_size=8,
    )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    scores = result.to_pandas()
    scores.to_csv(args.output, index=False)
    print(f"Evaluated {len(records)} recipes. Per-record scores saved to {args.output}")
    print(scores.select_dtypes(include="number").mean().to_string())


if __name__ == "__main__":
    main()
