import os
import sys

from app.code_agent.utils.mcp import create_mcp_stdio_client


async def get_stdio_terminal_tools():
    project_root = "/Users/chengze/PycharmProjects/ai-agent-test"

    params = {
        "command": sys.executable,
        "args": [
            "-m",
            "app.code_agent.tools.shell_tools",
        ],
        "env": {
            **os.environ,
            "PYTHONPATH": project_root,
        }
    }

    client, tools = await create_mcp_stdio_client("shell_tools", params)
    return tools