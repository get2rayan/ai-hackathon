import json
from pathlib import Path

from langchain_core.documents import Document

data_dir = Path(__file__).parent
print(f"Data directory: {data_dir}")
json_data=[]


class JSONLoader:
    def __init__(self):
        self.json_data = []

    def load_json_docs(self) -> list:
        """Loads json objects from json files and returns them as a list"""
        for file_path in data_dir.glob("*.json"):
            try:
                with open(file_path, "r", encoding='utf-8') as f:
                    data = json.loads(f.read().lower())
                    self.json_data.extend(data)

                    print(f"Loaded {len(self.json_data)} records from {file_path.name}")
                    print(self.json_data[0])
                
            except json.JSONDecodeError:
                print(f"Error : {file_path.name} contains invalid json")

        return self.json_data
    

    def get_semantic_text(self, recipe):
        """Converts json data into semantic text in natural language"""
        name = recipe['name']

        formatted_ingredients = f"{name} is made of the following ingredients: " + ", ".join(recipe['ingredients'])
        preparation = f"Preparation instructions: {recipe['instructions']}"
        formatted_nutrition = f"{name} has the following nutrition : " + ", ".join(f"{k} is {v}" for k, v in recipe['nutrition'].items())
        meal_types = ", ".join(recipe.get('meal_types', []))
        dietary_preferences = ", ".join(
            recipe.get('dietary_tags', recipe.get('dietary_preferences', []))
        )
        allergens = ", ".join(recipe.get('allergens', []))

        semantic_text = (
            f"{name} is a {recipe['cuisine']} dish with a cooktime of "
            f"{recipe['cooktime_minutes']} minutes and yields "
            f"{recipe['serving_size']} servings. Meal types: {meal_types}. "
            f"Dietary tags: {dietary_preferences}. Allergens: {allergens}. "
            f"{formatted_ingredients}. {preparation}. {formatted_nutrition}."
        )
        
        return semantic_text


    def get_metadata(self, recipe):
        return {
            "id": recipe['id'],
            "name": recipe['name'],
            "prep_time": recipe['cooktime_minutes'],
            "cuisine": recipe['cuisine'],
            "meal_types": recipe.get('meal_types', []),
            "allergens": recipe.get('allergens', []),
            "dietary_preferences": recipe.get('dietary_tags', recipe.get('dietary_preferences', [])),
            "occasion_tags": recipe.get('occasion_tags', []),
            "corpus_schema_version": 2,
            # "instructions": recipe['instructions']
        }


    def get_json_data_as_semantic_text_document(self)->list[Document]:
        """Converts all loaded json data into semantic text documents and returns them as a list of Document objects."""
        
        json_data = self.load_json_docs()
        semantic_data = []

        for recipe in json_data:
            semantic_text = self.get_semantic_text(recipe)
            metadata = self.get_metadata(recipe)
            semantic_data.append(Document(page_content=semantic_text, metadata=metadata))

        return semantic_data


if __name__ == "__main__":
    loader = JSONLoader()
    loader.get_json_data_as_semantic_text_document()