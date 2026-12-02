"""Shared pytest setup.

Unit tests never touch a live database, LLM, or network. These env vars just
satisfy import-time client construction (e.g. ``OpenAIEmbeddings``) and silence
third-party logging; every external boundary is mocked in the tests themselves.
"""

import os

os.environ.setdefault("OPENAI_API_KEY", os.environ.get("OPENAI_API_KEY") or "test-key")
os.environ.setdefault("OPENROUTER_API_KEY", os.environ.get("OPENROUTER_API_KEY") or "test-key")
os.environ.setdefault("OPENROUTER_BASE_URL", os.environ.get("OPENROUTER_BASE_URL") or "http://localhost")
os.environ.setdefault("DEPLOYMENT_NAME", os.environ.get("DEPLOYMENT_NAME") or "test-model")
os.environ.setdefault("LANGGRAPH_POSTGRES_URI", os.environ.get("LANGGRAPH_POSTGRES_URI") or "postgresql://localhost/test")
os.environ["MLFLOW_DISABLE_AGENT_HINT"] = "1"
