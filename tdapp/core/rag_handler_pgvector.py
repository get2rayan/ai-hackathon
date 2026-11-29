import os

import psycopg
from pgvector import Vector
from langchain_openai import OpenAIEmbeddings
from pgvector.psycopg import register_vector

from tdapp.core.state import UserRecipeIntent
from tdapp.data.document_loader import JSONLoader

TABLE_SCHEMA = "recipe"
TABLE_NAME = "recipe_embeddings"
CORPUS_SCHEMA_VERSION = 2
VECTOR_DIMENSIONS = 1536

import dotenv
dotenv.load_dotenv(override=True)  # Load environment variables from .env file

class PgVectorRAGHandler:
    """Recipe retriever using PostgreSQL metadata filters and pgvector ranking.

    The small recipe corpus is ranked exactly after metadata filtering. This avoids
    approximate-index filtering behavior and does not require an ANN index.
    """

    def __init__(
        self,
        connection_string: str | None = None,
        embeddings: OpenAIEmbeddings | None = None,
    ) -> None:
        # Reuse the app's PostgreSQL setting so this optional retriever shares its
        # database configuration with checkpoint storage.
        self.connection_string = connection_string or  os.environ.get("LANGGRAPH_POSTGRES_URI")
        if not self.connection_string:
            raise RuntimeError(
                "LANGGRAPH_POSTGRES_URI must be set to use the pgvector recipe retriever."
            )

        self.embeddings = embeddings or OpenAIEmbeddings(model="text-embedding-3-small")
        self.supported_meal_types: set[str] = set()
        self.initialize()

    def _connect(self):
        connection = psycopg.connect(
            self.connection_string,
            options=f"-c search_path={TABLE_SCHEMA},public",
        )
        # Register vector adaptation before sending or receiving embeddings.
        register_vector(connection)
        return connection

    def initialize(self) -> None:
        """Create the recipe table and synchronize it with the JSON corpus."""
        with psycopg.connect(
            self.connection_string,
            options=f"-c search_path={TABLE_SCHEMA},public",
            autocommit=True,
        ) as connection:
            connection.execute(f"CREATE SCHEMA IF NOT EXISTS {TABLE_SCHEMA}")
            connection.execute("CREATE EXTENSION IF NOT EXISTS vector WITH SCHEMA public")
            connection.execute(
                f"""
                CREATE TABLE IF NOT EXISTS {TABLE_SCHEMA}.{TABLE_NAME} (
                    id BIGINT PRIMARY KEY,
                    name TEXT NOT NULL,
                    cuisine TEXT NOT NULL,
                    meal_types TEXT[] NOT NULL DEFAULT '{{}}',
                    allergens TEXT[] NOT NULL DEFAULT '{{}}',
                    dietary_preferences TEXT[] NOT NULL DEFAULT '{{}}',
                    occasion_tags TEXT[] NOT NULL DEFAULT '{{}}',
                    content TEXT NOT NULL,
                    embedding public.vector({VECTOR_DIMENSIONS}) NOT NULL,
                    corpus_schema_version INTEGER NOT NULL
                )
                """
            )
            # GIN indexes accelerate the array-overlap/containment metadata filters.
            connection.execute(
                f"CREATE INDEX IF NOT EXISTS {TABLE_NAME}_meal_types_idx "
                f"ON {TABLE_SCHEMA}.{TABLE_NAME} USING GIN (meal_types)"
            )
            connection.execute(
                f"CREATE INDEX IF NOT EXISTS {TABLE_NAME}_allergens_idx "
                f"ON {TABLE_SCHEMA}.{TABLE_NAME} USING GIN (allergens)"
            )
            connection.execute(
                f"CREATE INDEX IF NOT EXISTS {TABLE_NAME}_dietary_preferences_idx "
                f"ON {TABLE_SCHEMA}.{TABLE_NAME} USING GIN (dietary_preferences)"
            )

        self.synchronize_corpus()

    def get_json_data_chunks(self) -> list[dict]:
        json_loader = JSONLoader()
        recipes = json_loader.load_json_docs()
        return [
            {
                "id": recipe["id"],
                "content": json_loader.get_semantic_text(recipe),
                "metadata": json_loader.get_metadata(recipe),
            }
            for recipe in recipes
        ]

    def synchronize_corpus(self) -> None:
        """Upsert current recipes and remove IDs no longer present in the JSON corpus."""
        recipes = self.get_json_data_chunks()
        if not recipes:
            raise ValueError("Recipe dataset is empty; refusing to clear the pgvector corpus.")

        self.supported_meal_types = {
            value.casefold()
            for recipe in recipes
            for value in recipe["metadata"].get("meal_types", [])
        }
        # Keep existing rows available for comparison so unchanged recipes need no
        # embedding call; a corpus schema version change deliberately refreshes them.
        upsert_sql = f"""
            INSERT INTO {TABLE_SCHEMA}.{TABLE_NAME} (
                id, name, cuisine, meal_types, allergens, dietary_preferences,
                occasion_tags, content, embedding, corpus_schema_version
            )
            VALUES (
                %s, %s, %s, %s, %s, %s, %s, %s, %s, %s
            )
            ON CONFLICT (id) DO UPDATE SET
                name = EXCLUDED.name,
                cuisine = EXCLUDED.cuisine,
                meal_types = EXCLUDED.meal_types,
                allergens = EXCLUDED.allergens,
                dietary_preferences = EXCLUDED.dietary_preferences,
                occasion_tags = EXCLUDED.occasion_tags,
                content = EXCLUDED.content,
                embedding = EXCLUDED.embedding,
                corpus_schema_version = EXCLUDED.corpus_schema_version
        """

        with self._connect() as connection:
            rows = connection.execute(
                f"""
                SELECT id, name, cuisine, meal_types, allergens,
                       dietary_preferences, occasion_tags, content,
                       corpus_schema_version
                FROM {TABLE_SCHEMA}.{TABLE_NAME}
                """
            ).fetchall()

        existing = {row[0]: row[1:] for row in rows}

        print(f"\n existing in pgVector is : {len(existing)}")

        changed = [
            recipe for recipe in recipes
            if not self._matches_stored_recipe(
                recipe, existing.get(recipe["id"])
            )
        ]
        # Embedding calls are the costly sync step, so only changed/new recipes go
        # through the model; unchanged rows keep their stored vectors.
        vectors = (
            self.embeddings.embed_documents(
                [recipe["content"] for recipe in changed]
            )
            if changed
            else []
        )
        if any(len(vector) != VECTOR_DIMENSIONS for vector in vectors):
            raise ValueError(
                f"Expected {VECTOR_DIMENSIONS}-dimension embeddings from "
                "text-embedding-3-small."
            )

        with self._connect() as connection:
            with connection.cursor() as cursor:
                if changed:
                    cursor.executemany(
                        upsert_sql,
                        [
                            (
                                recipe["id"],
                                recipe["metadata"]["name"],
                                recipe["metadata"]["cuisine"],
                                recipe["metadata"].get("meal_types", []),
                                recipe["metadata"].get("allergens", []),
                                recipe["metadata"].get("dietary_preferences", []),
                                recipe["metadata"].get("occasion_tags", []),
                                recipe["content"],
                                Vector(vector),
                                CORPUS_SCHEMA_VERSION,
                            )
                            for recipe, vector in zip(changed, vectors, strict=True)
                        ],
                    )
                # Remove stale rows so deleted recipes cannot remain retrievable.
                cursor.execute(
                    f"DELETE FROM {TABLE_SCHEMA}.{TABLE_NAME} "
                    "WHERE NOT (id = ANY(%s))",
                    ([recipe["id"] for recipe in recipes],),
                )

    @staticmethod
    def _matches_stored_recipe(recipe: dict, existing: tuple | None) -> bool:
        if existing is None:
            return False
        (
            name,
            cuisine,
            meal_types,
            allergens,
            dietary_preferences,
            occasion_tags,
            content,
            version,
        ) = existing
        metadata = recipe["metadata"]
        # Check metadata as well as text so metadata-only edits are synchronized.
        return (
            version == CORPUS_SCHEMA_VERSION
            and name == metadata["name"]
            and cuisine == metadata["cuisine"]
            and meal_types == metadata.get("meal_types", [])
            and allergens == metadata.get("allergens", [])
            and dietary_preferences == metadata.get("dietary_preferences", [])
            and occasion_tags == metadata.get("occasion_tags", [])
            and content == recipe["content"]
        )

    def retrieve_context(
        self,
        query: str,
        user_recipe_intent: UserRecipeIntent | None = None,
    ) -> dict:
        """Return the closest recipe satisfying all supplied metadata constraints."""
        query_embedding = self.embeddings.embed_query(query)
        if len(query_embedding) != VECTOR_DIMENSIONS:
            raise ValueError(
                f"Expected {VECTOR_DIMENSIONS}-dimension query embedding from "
                "text-embedding-3-small."
            )

        filters, filter_parameters = self._build_filters(
            user_recipe_intent, self.supported_meal_types
        )
        where_clause = f" WHERE {' AND '.join(filters)}" if filters else ""
        sql = f"""
            SELECT id, name, cuisine, meal_types, allergens, dietary_preferences,
                   occasion_tags, content,
                   embedding OPERATOR(public.<=>) %s AS distance
            FROM {TABLE_SCHEMA}.{TABLE_NAME}
            {where_clause}
            ORDER BY distance
            LIMIT 1
        """

        print(f"\nPgvector query: {query}")
        print(f"\nPgvector sql : {sql}")
        # print(f"\nPgvector query_embedding vector : {Vector(query_embedding)}")
        print(f"\nPgvector filter_parameters : {filter_parameters}")

        with self._connect() as connection:
            row = connection.execute(
                sql,
                [Vector(query_embedding), *filter_parameters],
            ).fetchone()

        if row is None:
            return {"retrieved_data": None}

        (
            recipe_id,
            name,
            cuisine,
            meal_types,
            allergens,
            dietary,
            occasions,
            content,
            distance,
        ) = row
        metadata = {
            "id": recipe_id,
            "name": name,
            "cuisine": cuisine,
            "meal_types": meal_types,
            "allergens": allergens,
            "dietary_preferences": dietary,
            "occasion_tags": occasions,
            "corpus_schema_version": CORPUS_SCHEMA_VERSION,
            "distance": float(distance),
        }
        retrieved = {"text": content, "metadata": metadata}
        return {"retrieved_data": retrieved}

    @staticmethod
    def _build_filters(
        intent: UserRecipeIntent | None,
        supported_meal_types: set[str],
    ) -> tuple[list[str], list]:
        if intent is None:
            return [], []

        filters = ["corpus_schema_version = %s"]
        parameters = [CORPUS_SCHEMA_VERSION]
        if intent.recipe_name:
            filters.append("lower(btrim(name)) = lower(btrim(%s))")
            parameters.append(intent.recipe_name)
        if intent.cuisine:
            filters.append("lower(btrim(cuisine)) = lower(btrim(%s))")
            parameters.append(intent.cuisine)
        meal_types = [
            meal_type.strip().casefold()
            for meal_type in intent.meal_types
            if meal_type.strip().casefold() in supported_meal_types
        ]
        # Ignore unsupported requested meal types; filtering on them would
        # incorrectly eliminate every recipe when the corpus has no such value.
        if meal_types:
            filters.append("meal_types && %s::text[]")
            parameters.append(meal_types)
        if intent.allergens:
            # Exclude recipes that contain any allergen specified by the user.
            filters.append("NOT (allergens && %s::text[])")
            parameters.append([value.strip().casefold() for value in intent.allergens])
        if intent.dietary_preferences:
            # Require all requested dietary tags to be present on the recipe.
            filters.append("dietary_preferences @> %s::text[]")
            parameters.append(
                [value.strip().casefold() for value in intent.dietary_preferences]
            )
        return filters, parameters


if __name__ == "__main__":
    handler = PgVectorRAGHandler()
    print(handler.retrieve_context("I want an Indian chicken and rice dinner",
                                   UserRecipeIntent(
                                       store_id=None,
                                       recipe_name=None,
                                       serving_size=None,
                                       category=["produce", "pantry", "meat"],
                                       cuisine="Indian",
                                       user_ingredients=["chicken", "rice"],
                                       meal_types=["dinner"],
                                       allergens=[],
                                       dietary_preferences=[],
                                   )))
