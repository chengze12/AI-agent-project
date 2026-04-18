import subprocess
import shlex
from typing import Annotated
from mcp.server import FastMCP
from pydantic.fields import Field


mcp = FastMCP()

@mcp.tool(name="run_shell", description="Run shell command")
def run_shell_command(command:
    Annotated[str, Field(description="shell command will be executed", examples = "ls")]) -> str:
    try:
        shell_command = shlex.split(command)
        if "rm" in shell_command :
            raise Exception("不许使用 rm")

        res = subprocess.run(command, shell=True, capture_output=True, text=True)

        if res.returncode != 0:
            return res.stderr
        return res.stdout
    except Exception as e:
        return str(e)

def run_shell_command_by_popen(commands):
    p = subprocess.Popen(commands,stdout=subprocess.PIPE,stderr=subprocess.PIPE, text=True, shell=True)
    stdout, stderr = p.communicate()
    if stdout:
        return stdout
    if stderr:
        return stderr


if __name__ == '__main__':
    # ret = run_shell_command_by_popen('l')
    # print(ret)
    mcp.run(transport="stdio")