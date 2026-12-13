"""Development server launcher, exposed as ``uv run dev``."""

import uvicorn

from app.config import get_settings


def main() -> None:
    """Serve the MCP server over streamable HTTP with uvicorn, configured from the environment.

    Uvicorn calls the ``create_app`` factory, so importing ``app.main`` has no side effects
    (no settings read at import time) and reload rebuilds a fresh app.
    """
    settings = get_settings()
    uvicorn.run(
        "app.main:create_app",
        factory=True,
        host=settings.host,
        port=settings.port,
        reload=settings.reload,
    )
