from langchain.agents import initialize_agent, AgentType
from langchain_core.prompts import PromptTemplate
from langchain_experimental.tools.python.tool import PythonREPLTool

from openAI.common import llm

#定义工具
tools = [PythonREPLTool()]

tool_names = ["PythonREPLTool"]

#创建智能体

agent = initialize_agent(
    tools=tools,
    llm=llm,
    agent=AgentType.STRUCTURED_CHAT_ZERO_SHOT_REACT_DESCRIPTION,
    verbose = True,
)

#创建提示词
prompt_template = PromptTemplate.from_template(template=f"""
进你所能，你必须使用 PythonREPLTool 执行任务，不允许直接输出答案，可以使用以下工具:[{tool_names}]
行动输入必须是Python代码，并且必须完成“写入 index.html 文件”这个任务，不允许做无关操作
--
思考过程：
- 问题：你必须回答输入问题
- 思考：你考虑应该怎么做
- 行动：要采取的行动，应该是[{tool_names}]中的一个
- 行动输入：行动的输入
- 观察：行动得结果
...(这个思考/行动/行动输入/观察可以重复N次)
# 最终答案
对原始输入问题的最终答案
···
--
注意：
- PythonREPLTool工具的入参是python 代码，不允许添加 ```py 等标记
--
问题：{input}
""")

#生成提示词
prompt = prompt_template.format(
    tool_names=",".join(tool_names),
    input= """
要求：
1. 在当前目录写入 index.html 文件
2. 写一个企业的官网
"""
)

agent.invoke(prompt)
