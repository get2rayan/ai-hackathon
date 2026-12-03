# AI Store Recipe Assistant

A Flask chat UI plus a separate LangServe/LangGraph workflow API for store-grounded recipe suggestions. The browser sends chat turns directly to the workflow API. Recipes combine structured intent extraction, MySQL store products, pgvector semantic retrieval from `tdapp/data/recipes_dataset.json`, optional Tavily web search, and one best-recipe response. Conversation state is checkpointed in PostgreSQL.

## Application flow

1. `PromptHandler` classifies intent (`recipe_lookup`, `culinary_assistance`, `out_of_scope`, plus human-agent routing) and extracts `UserRecipeIntent`.
2. For recipe requests, MySQL `store_items` provides promoted products for the optional store/category filters; user-ingredient lists are combined with store products and capped at 10.
3. `RecipeHandler` retrieves semantic context with `PgVectorRAGHandler`, optionally searches Tavily in parallel, and returns at most one recipe (`channel='rag'` or `channel='web'`).
4. `workflow_service.format_workflow_reply` returns the current turn's assistant/recipe reply. Human-agent `interrupt`s are resumed in `invoke_workflow_turn`; the web flow currently uses `A human agent will follow up with you shortly.` and has no live human-agent service.
5. The UI keeps up to 50 messages in `localStorage`, reuses a conversation UUID as `thread_id`, and **Clear chat** starts a new conversation. PostgreSQL restores workflow state across requests and restarts.

Chat model: `PromptHandler` uses `openai/gpt-6-luna` through OpenRouter. `DEPLOYMENT_NAME` selects the recipe-agent and intent-decision model. Embeddings use OpenAI `text-embedding-3-small`. Langfuse tracing is optional; missing Langfuse keys disable it rather than crash the app.

## Requirements

- Python **3.13** and [`uv`](https://docs.astral.sh/uv/)
- **PostgreSQL** with `pgvector`; pre-create the database and `recipe` schema. Checkpoint tables and `recipe.recipe_embeddings` are created automatically. `CREATE EXTENSION vector` requires pre-creating pgvector or granting permission to create it (extension schema `public`)
- **MySQL** with a populated `store_items` table for product lookups
- `OPENAI_API_KEY`
- `OPENROUTER_API_KEY` and `OPENROUTER_BASE_URL`
- `DEPLOYMENT_NAME` accepted by the configured provider
- optional `TAVILY_API_KEY` for parallel web recipe search; omit it for pgvector-only retrieval
- optional Langfuse `LANGFUSE_PUBLIC_KEY`, `LANGFUSE_SECRET_KEY`, `LANGFUSE_BASE_URL`

## Setup

From the repository root:

```bash
uv sync
cp .env.template .env
```

Create `.env` at the **repository root**, keep it out of version control, and set at least:

```dotenv
OPENAI_API_KEY=your-openai-api-key
OPENROUTER_API_KEY=your-openrouter-api-key
OPENROUTER_BASE_URL=https://openrouter.ai/api/v1
DEPLOYMENT_NAME=your-model-name

MYSQL_HOST=localhost
MYSQL_PORT=3306
MYSQL_USER=your-mysql-user
MYSQL_PASSWORD=your-mysql-password
MYSQL_DB=your-database-name

LANGGRAPH_POSTGRES_URI=postgresql://postgres:your-password@localhost:5432/ai_hackathon
```

URL-encode special characters in the PostgreSQL password. Run `CREATE SCHEMA recipe;` in the database before startup. The PostgreSQL connection user needs permission to create checkpoint tables in `recipe`, create `recipe.recipe_embeddings`, and create pgvector; pre-create those objects if running with restricted privileges. See `.env.template` for optional settings.

Product table `store_items` needs `store`, `product`, `department`, `inventory`, `price`, and `isinpromotion`. The optional loader **replaces** `store_items`:

```bash
uv run python -m tdapp.data.sql_loader
```

Current loader caveat: `tdapp/data/sql_loader.py` sets `CSV_FILE` to `tdapp/data/meijer_products.csv`, which is not bundled; the bundled sample is `tdapp/data/store_products.csv`. Point `CSV_FILE` at a valid CSV first. Load errors are printed, not re-raised. `uv sync` also installs the loader's development dependencies (`pymysql`, `sqlalchemy`).

## Run locally

Run two services from the repository root:

```bash
# Terminal 1: workflow API, http://127.0.0.1:8000
uv run uvicorn tdapp.langserve_app:app --reload --host 127.0.0.1 --port 8000

# Terminal 2: Flask UI, http://127.0.0.1:5000
uv run flask --app tdapp run --debug --host 127.0.0.1 --port 5000
```

Open <http://127.0.0.1:5000/>. Defaults are `LANGSERVE_URL=http://127.0.0.1:8000`, `FRONTEND_ORIGINS=http://127.0.0.1:5000,http://localhost:5000`, and `FLASK_APP=tdapp`. `LANGSERVE_URL` points the UI at the API; `FRONTEND_ORIGINS` is the API's comma-separated browser-origin allowlist.

Workflow API base: `http://127.0.0.1:8000/api/workflow`. Use `POST /api/workflow/stream` for SSE `delta`/`done`/`error`, or `POST /api/workflow/invoke` for a single JSON response. Input is `{"input":{"prompt":"...","thread_id":"..."}}`; `prompt` is 1–2000 characters after trimming, `thread_id` must be a UUID or a new one is generated, and responses include `reply` plus `thread_id`. Only `POST` CORS is enabled.

Standalone terminal workflow, using the same databases/models:

```bash
uv run python -m tdapp.core.workflow
```

## Speech to text

The home-page **Speak** button uses browser Web Speech API (`SpeechRecognition` / `webkitSpeechRecognition`) for real-time transcription when available. Otherwise `MediaRecorder` uploads audio to Flask `POST /api/transcribe`, which calls OpenAI transcription. Spoken text is appended for review and never auto-sent. `SPEECH_TO_TEXT_MODEL` defaults to `whisper-1`. Clips are capped at 25 MB. HTTPS/localhost and a compatible browser are required; the button hides itself otherwise. `OPENAI_API_KEY` is needed for fallback transcription.

## Deployment

No Dockerfile, process manager, container manifest, or CI deployment workflow is included. Deploy two services separately:

- Workflow API: install with `uv sync --frozen`, then run `uv run uvicorn tdapp.langserve_app:app --host 0.0.0.0 --port 8000`.
- Flask UI: `tdapp.create_app()` can be served by a WSGI server; `flask run` is for local development. Set `FLASK_APP=tdapp`.
- Provide persistent PostgreSQL/MySQL and all model secrets through deployment environment variables; do not commit `.env`.
- Set `LANGSERVE_URL` to the API origin reachable by the Flask service, `FRONTEND_ORIGINS` to exact browser-facing UI origins, and `FLASK_RUN_PORT`/ports/proxy settings to match your platform.
- Preserve recipe data `tdapp/data/recipes_dataset.json`; allow initial pgvector table/schema creation and recipe synchronization, and ensure embedding access on first startup/changed corpus.
- The current app hardcodes Flask `SECRET_KEY` in `tdapp/__init__.py`; production hardening is not built in.

## Testing

```bash
uv run pytest
uv run python -m compileall tdapp
```

`uv run pytest` runs the `tests/` suite. There is no separate lint/typecheck task. Tests requiring external services should use mocks; the standalone app checks require configured PostgreSQL/MySQL/model access.

### Recipe RAG evaluation

```bash
uv run python -m tdapp.evaluation.evaluate_recipes --limit 5
```

RAGAS evaluation uses pgvector retrieval, requires `OPENAI_API_KEY`, `OPENROUTER_API_KEY`, `OPENROUTER_BASE_URL`, and `DEPLOYMENT_NAME` (or `RAGAS_MODEL`), and working PostgreSQL. Output is `tdapp/evaluation/results/recipes_ragas.csv`; use `--limit N` for a sample. It does not require MySQL. The active retriever is pgvector; `FaissRAGHandler` remains an optional alternative in code, not the evaluation default.
