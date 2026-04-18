import json

from langchain.agents import initialize_agent,AgentType
from pydantic import BaseModel, Field

from openAI.common import create_calc_tools, llm, chat_prompt_template
from langchain_core.output_parsers import JsonOutputParser


class Output(BaseModel):
    args: str = Field("工具的入参")
    result: str = Field("计算的结果")
    think: str = Field("思考过程")

parser = JsonOutputParser(pydantic_object= Output)
format_instructions = parser.get_format_instructions()
print(format_instructions)

calc_tools = create_calc_tools()
llm_with_tools = llm.bind_tools(calc_tools)

#初始化智能体
agent = initialize_agent(
    tools= calc_tools,
    llm = llm,
    agent = AgentType.STRUCTURED_CHAT_ZERO_SHOT_REACT_DESCRIPTION, #根据上下文自动执行
    verbose = True,
)

prompt = chat_prompt_template.format_messages(
    role= "计算",
    domain = "使用工具进行数学计算",
    question =f"""
请阅读下面的问题，并返回一个严格的JSON 对象，不要使用Markdown代码包裹！
格式要求：
{format_instructions}
    
问题：
100 + 500 =？
"""
)

response = agent.invoke(prompt)

print(response)
print(response["output"])
print(type(response["output"]))
# print(json.loads(response["output"]))
# print(type(json.loads(response["output"])))