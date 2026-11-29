"""GitPilot-AI: a local-first GitHub operations agent.

The package is split into small layers:

``config``      environment-backed settings and filesystem locations
``db``          SQLite engine and session management
``models``      SQLAlchemy ORM tables
``schemas``     Pydantic request/response contracts
``llm``         Groq (primary) and Gemini (fallback) chat completion router
``github_api``  typed async wrappers around the GitHub REST API
``pipeline``    source ingestion, scanning and safe git publishing
``agent``       bounded tool-calling loop with confirmation gates
``memory``      action log, summaries, recall, repo index and profile cache
``routes``      FastAPI HTTP surface consumed by ``static/``
"""

__version__ = "0.1.0"
