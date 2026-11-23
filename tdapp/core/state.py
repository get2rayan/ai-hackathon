from typing import List, Dict, TypedDict
from pydantic import Field
from typing import List, Literal, Optional
from pydantic import BaseModel, ConfigDict, Field
from langgraph.graph import MessagesState

# Define a reusable Literal type for clean code
StoreCategory = Literal["produce", "dairy", "bakery", "meat", "pantry", "frozen", "seafood"]
MealType = Literal[
    "main_course",
    "appetizer",
    "side_dish",
    "soup_stew",
    "salad",
    "dessert",
    "snack",
    "beverage",
    "sauce_condiment",
    "breakfast",
    "brunch",
    "lunch",
    "dinner",
    # "finger_food",
    # "street_food",
    # "holiday",
    # "fusion",
    "other"
]
DietaryPreference = Literal["vegetarian", "vegan", "gluten_free", "dairy_free", "nut_free", "paleo", "keto", "halal", "kosher"]
RecipeChannel = Literal['rag', 'web']
RoutingCategory = Literal["recipe_lookup", "culinary_assistance", "out_of_scope"]

class UserRecipeIntent(BaseModel):
    model_config = ConfigDict(extra='forbid')

    store_id: Optional[int] = Field(..., description="Id of the grocery store or supermarket.")
    cuisine: Optional[str] = Field(..., description="The regional or cultural style of the cooking (e.g., Italian, Mexican).")
    user_ingredients: Optional[List[str]] = Field(..., description="List of ingredients explicitly mentioned as available.")
    recipe_name: Optional[str] = Field(..., description="The specific name of the dish or recipe.")
    meal_types: List[MealType] = Field(..., description="The type of the meal or recipe.")
    allergens: Optional[List[str]] = Field(..., description="List of allergens to avoid in the recipe.")
    dietary_preferences: List[DietaryPreference] = Field(..., description="List of dietary preferences to consider in the recipe.")
    serving_size: Optional[int] = Field(..., description="The number of people the recipe serves or portion size.")
    category: List[StoreCategory] = Field(
        ..., 
        description=(
            "A list of all store departments or categories relevant to the items needed to recommend a recipe based on user's requirement. "
            "For example, banana bread would return ['produce', 'bakery', 'dairy']. "
            "Return an empty list [] if no categories can be determined from the prompt."
        )
    )


class EvaluatorOutput(TypedDict):
    feedback: str=Field(description="Feedback from the evaluator on the generated recipe content")
    evaluation_scores: Dict[str, float]
    success_criteria_met: bool=Field(description="Indicates whether the generated recipe content meets the success criteria")
    overall_score: float=Field(description="Overall score for the generated recipe content based on evaluation metrics")


class NutritionInfo(BaseModel):
    calories: Optional[float] = Field(..., description="Calories in the recipe")
    protein: Optional[float] = Field(..., description="Protein content in the recipe")
    fat: Optional[float] = Field(..., description="Fat content in the recipe")
    fiber: Optional[float] = Field(..., description="Fiber content in the recipe")
    carbohydrates: Optional[float] = Field(..., description="Carbohydrate content in the recipe")


class Recipe(BaseModel):
    name: str=Field(..., description="Name of the recipe")
    cuisine: str=Field(..., description="Cuisine type of the recipe")
    ingredients: List[str]=Field(..., description="List of ingredients required for the recipe")
    instructions: str=Field(..., description="Instructions to prepare the recipe")
    nutrition: Optional[NutritionInfo]=Field(..., description="Nutritional information for the recipe, e.g., calories, protein, fat")
    prep_time: int=Field(..., description="Preparation time for the recipe in minutes")
    channel: RecipeChannel=Field(..., description="channel source for the recipe, if a tool is used, it would be 'rag', otherwise 'web'")
    citation: Optional[str]=Field(..., description="Citation for the recipe")


class Context(TypedDict):
    retrieved_data: Dict[str, str]=Field(description="Data retrieved from the RAG handler based on the user query")


class RecipeContext(BaseModel):
    # context: Context=Field(description="Contextual information retrieved from the RAG handler")
    recipes: List[Recipe]=Field(description="List of recipes generated based on the context")


class WorkflowState(TypedDict):
    messages_state: MessagesState=Field(description="List of chat messages exchanged in the workflow")
    routing_category: RoutingCategory=Field(description="Category of the last user request")
    is_human_agent_needed: bool=Field(description="Indicates whether the last message from user is related to a human agent")
    userRecipeIntent: UserRecipeIntent=Field(description="The intent of the user based on their input")
    recipe_items: List[str]=Field(description="List of recipe items generated based on user intent and shrinkage adjustments")
    recipe_context: RecipeContext=Field(description="Contextual information and store recipes related to the current workflow")
    evaluator_output: EvaluatorOutput=Field(description="Output from the evaluator including feedback and scores")
