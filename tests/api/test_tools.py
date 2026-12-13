from mcp.client import Client
from mcp.server.mcpserver import MCPServer

from app.api.tools import register_tools


def _server():
    server = MCPServer(name="t")
    register_tools(server, "job-radar", "9.9.9")
    return server


async def test_server_info_is_listed_as_read_only():
    async with Client(_server()) as client:
        tools = {tool.name: tool for tool in (await client.list_tools()).tools}

    assert tools["server_info"].annotations.read_only_hint is True


async def test_server_info_returns_name_and_version_as_structured_content():
    async with Client(_server()) as client:
        result = await client.call_tool("server_info", {})

    assert result.is_error is False
    assert result.structured_content == {"name": "job-radar", "version": "9.9.9"}
