import pytest
from mcp.client import Client
from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from pydantic import BaseModel

from app.domain.ports import ToolCallError
from app.infra.mcp_tools import McpToolCaller


class Echo(BaseModel):
    value: str


def _server():
    server = MCPServer(name="t")

    @server.tool()
    def echo(value: str) -> Echo:
        """Echo."""
        return Echo(value=value)

    @server.tool()
    def broken() -> Echo:
        """Fail."""
        raise ToolError("nope")

    return server


async def test_structured_result_is_returned():
    async with Client(_server()) as client:
        assert await McpToolCaller(client).call("echo", {"value": "hi"}) == {"value": "hi"}


async def test_tool_error_becomes_tool_call_error():
    async with Client(_server()) as client:
        with pytest.raises(ToolCallError, match="broken: nope"):
            await McpToolCaller(client).call("broken", {})
