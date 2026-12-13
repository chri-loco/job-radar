"""MCP tool adapters: translate tool calls into service calls and results into tool output."""

from mcp.server.mcpserver import MCPServer
from mcp.types import ToolAnnotations
from pydantic import BaseModel

READ_ONLY = ToolAnnotations(readOnlyHint=True, destructiveHint=False, idempotentHint=True)


class ServerInfo(BaseModel):
    """Identity of the running server, returned by the ``server_info`` tool.

    Attributes:
        name: Server name.
        version: Package version.
    """

    name: str
    version: str


def register_tools(server: MCPServer, name: str, version: str) -> None:
    """Register every job-radar tool on ``server``.

    Args:
        server: The MCP server to extend.
        name: Server name reported by ``server_info``.
        version: Package version reported by ``server_info``.
    """

    @server.tool(annotations=READ_ONLY)
    def server_info() -> ServerInfo:
        """Return the name and version of the job-radar server.

        Returns:
            The server identity.
        """
        return ServerInfo(name=name, version=version)
