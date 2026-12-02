"""Shared settings for the EVA robot MCP endpoint."""

DEFAULT_MCP_PORT = 8765


def mcp_port(value: object) -> int:
    if type(value) is not int or not 1 <= value <= 65535:
        raise ValueError("agent_mcp.port must be an integer in 1..65535")
    return value
