from langchain_core.prompts import ChatPromptTemplate

from openAI.common import chat_prompt_template, llm
from langchain_core.tools import Tool
from langchain_core.tools import StructuredTool
from langchain_core.tools import tool
from pydantic import BaseModel, Field

class AddInputArgs(BaseModel):
    a: int = Field(description = "First number")
    b: int = Field(description = "Second number")
@tool(
    description = "add two numbers, input should be a and b",
    args_schema = AddInputArgs,
)

def add(a:int, b:int):
    return a + b

# add_tools = StructuredTool.from_function(
#     func = add,
#     name = "add",
#     description="add two numbers, input should be a and b",
# )

tool_dict = {
    "add" : add
}

llm_with_tools = llm.bind_tools([add])

chain = chat_prompt_template | llm_with_tools

response = chain.invoke(input = {"role" : "计算" , "domain" :"数学计算" , "question": "100 + 500 = ?"})

print(response)

for tool_calls in response.tool_calls:
    print(tool_calls)

    args = tool_calls["args"]
    print(args)

    func_name = tool_calls["name"]
    print(func_name)

    tool_func = tool_dict[func_name]

    # tool_content = tool_func(args["a"] , args["b"])
    # print(tool_content)

    tool_content = tool_func.invoke(input = args)
    print(tool_content)