"""The agent's tool access: job-radar's own MCP server through an in-memory MCP client."""

from typing import Any

from mcp.client import Client

from app.domain.ports import ToolCallError


class McpToolCaller:
    """``ToolCaller`` port on an open ``mcp.client.Client``."""

    def __init__(self, client: Client) -> None:
        """Wrap a connected client.

        Args:
            client: An entered ``Client`` (in-memory on the server object, or remote).
        """
        self._client = client

    async def call(self, name: str, args: dict[str, Any]) -> dict[str, Any]:
        """Call one tool and return its structured result.

        Args:
            name: Tool name.
            args: Arguments.

        Returns:
            Structured content.

        Raises:
            ToolCallError: If the tool reports an error.
        """
        result = await self._client.call_tool(name, args)
        if result.is_error:
            text = " ".join(getattr(block, "text", "") for block in result.content)
            raise ToolCallError(f"{name}: {text}")
        return dict(result.structured_content or {})
