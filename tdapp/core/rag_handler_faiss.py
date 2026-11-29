from langchain_community.vectorstores import FAISS
"""FAISS-backed recipe retrieval used by the default recipe workflow."""

import os
from langchain_openai import OpenAIEmbeddings
from tdapp.data.document_loader import JSONLoader
from langchain_core.documents import Document
from tdapp.core.state import UserRecipeIntent

index_path = "faiss_index"
db: FAISS = None
embeddings: OpenAIEmbeddings = OpenAIEmbeddings(model="text-embedding-3-small")


class FaissRAGHandler:
    def __init__(self):
        self.index_path = index_path
        self.db = db
        self.embeddings = embeddings
        self.JsonLoader = JSONLoader()
        # Load the FAISS vector index upon initialization
        self.load_vector_index()

    
    def get_json_data_chunks(self)->list[Document]:
        docs:list[Document] = self.JsonLoader.get_json_data_as_semantic_text_document()
        return docs
    
    def retrieve_context(
        self, query: str, user_recipe_intent: UserRecipeIntent | None = None
    ) -> dict:
        if self.db is None:
            print("FAISS index is not loaded.")
            return {"retrieved_data": None}

        has_filters = user_recipe_intent is not None and any(
            (
                user_recipe_intent.recipe_name,
                user_recipe_intent.cuisine,
                user_recipe_intent.meal_types,
                user_recipe_intent.allergens,
                user_recipe_intent.dietary_preferences,
            )
        )
        search_limit = int(self.db.index.ntotal) if has_filters else 1
        docs = self.db.similarity_search(query, k=search_limit)
        if has_filters:
            supported_meal_types = {
                meal_type
                for doc in docs
                for meal_type in self._normalized_values(doc.metadata.get("meal_types"))
            }
            docs = [
                doc for doc in docs
                if self._matches_recipe_intent(
                    doc.metadata, user_recipe_intent, supported_meal_types
                )
            ]

        retrieved_doc = [
            {"text": doc.page_content, "metadata": doc.metadata}
            for doc in docs[:1]
        ]
        print(f"\nRAG retrieved_data: \n{retrieved_doc}")

        return {"retrieved_data": retrieved_doc[0] if retrieved_doc else None}

    @staticmethod
    def _matches_recipe_intent(
        metadata: dict,
        intent: UserRecipeIntent,
        supported_meal_types: set[str],
    ) -> bool:
        recipe_name = intent.recipe_name
        if recipe_name and (
            str(metadata.get("name", "")).strip().casefold()
            != recipe_name.strip().casefold()
        ):
            return False

        cuisine = intent.cuisine
        if cuisine and (
            str(metadata.get("cuisine", "")).strip().casefold()
            != cuisine.strip().casefold()
        ):
            return False

        meal_types = FaissRAGHandler._normalized_values(intent.meal_types)
        meal_types.intersection_update(supported_meal_types)
        if meal_types and not meal_types.intersection(
            FaissRAGHandler._normalized_values(metadata.get("meal_types"))
        ):
            return False

        avoided_allergens = FaissRAGHandler._normalized_values(intent.allergens)
        if avoided_allergens.intersection(
            FaissRAGHandler._normalized_values(metadata.get("allergens"))
        ):
            return False

        dietary_preferences = FaissRAGHandler._normalized_values(intent.dietary_preferences)
        if not dietary_preferences.issubset(
            FaissRAGHandler._normalized_values(metadata.get("dietary_preferences"))
        ):
            return False

        return True

    @staticmethod
    def _normalized_values(value) -> set[str]:
        if value is None:
            return set()
        values = value if isinstance(value, (list, tuple, set)) else [value]
        return {str(item).strip().casefold() for item in values if item is not None}
            

    def save_vector_index(self):
        json_chunks = self.get_json_data_chunks()
        self.db = FAISS.from_documents(json_chunks, self.embeddings)
        self.db.save_local(self.index_path)
        print(f"FAISS index saved at {self.index_path}")

    def load_vector_index(self):
        if os.path.isdir(self.index_path) and os.path.exists(os.path.join(self.index_path, "index.faiss")):
            try:
                print("\nLoading existing FAISS index...")
                self.db =  FAISS.load_local(self.index_path, self.embeddings, allow_dangerous_deserialization=True)
            except Exception as e:
                print(f"Error loading FAISS index: {e}. Recreating the index...")
                self.save_vector_index()
            else:
                if not self._index_has_recipe_metadata():
                    print("FAISS index is missing recipe filter metadata. Rebuilding the index...")
                    self.save_vector_index()
        else:
            print("\nFAISS index not found. Creating a new index...")
            self.save_vector_index()
        
        if self.db is None:
            print("\nLoading FAISS from newly created index...")
            self.db =  FAISS.load_local(self.index_path, self.embeddings, allow_dangerous_deserialization=True)

    def _index_has_recipe_metadata(self) -> bool:
        required_fields = {
            "name",
            "cuisine",
            "meal_types",
            "allergens",
            "dietary_preferences",
            "occasion_tags",
            "corpus_schema_version",
        }
        docstore = getattr(self.db, "docstore", None)
        stored_documents = getattr(docstore, "_dict", {})
        return bool(stored_documents) and all(
            isinstance(document, Document)
            and required_fields.issubset(document.metadata)
            and document.metadata["corpus_schema_version"] == 2
            for document in stored_documents.values()
        )


if __name__ == "__main__":
    rag_handler = FaissRAGHandler()
    # Example usage of the retrieve method
    # query = "I want to prepare an indian dish made of rice and chicken"
    query = "I want to make biryani and I have 'chicken', 'rice', 'mango', 'apple', 'shrimp', 'avocado'"
    result = rag_handler.retrieve_context(query)
    print(result)

    # # similarity search with score
    # docs_with_score = rag_handler.db.similarity_search_with_score(
    #     query,
    #     k=3,
    #     score_threshold=1.0
    # )
    # print(f"\nTop {len(docs_with_score)} relevant documents for query '{query}':")
    # for i,(doc, score) in enumerate(docs_with_score, start=1):
    #     print(f"\nDocument {i} - Score: {score:.4f} \nContent preview: {doc.page_content[:200]}")