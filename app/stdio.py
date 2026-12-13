"""Stdio launcher for desktop MCP clients (Claude Desktop, VS Code): ``uv run job-radar-mcp``."""

import anyio

from app.config import get_settings
from app.main import create_server


def main() -> None:
    """Serve the MCP server over stdin/stdout until the client closes the pipe.

    Nothing may be printed to stdout here: it carries the protocol. Logs go to stderr.
    """
    server = create_server(get_settings())
    anyio.run(server.run_stdio_async)
