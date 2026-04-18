from os import system
from random import shuffle
# from tkinter.scrolledtext import example

from langchain_core.prompts import ChatPromptTemplate, PromptTemplate, ChatMessagePromptTemplate, FewShotPromptTemplate
from langchain_openai import ChatOpenAI
from pydantic import SecretStr


llm = ChatOpenAI(
    model="gpt-4o-mini",
    api_key=SecretStr("*"),
    streaming=True,
)

# print(llm)

# prompt_template = PromptTemplate.from_template("今天的{something}真不错")
# prompt = prompt_template.format(something = "天气")
# print(prompt)

system_message_template = ChatMessagePromptTemplate.from_template(
    template= "你是一位{role}专家，擅长回答{domain}领域的问题",
    role = "system",
)

human_message_template = ChatMessagePromptTemplate.from_template(
    template = "用户问题 ：{question}",
    role = "user"
)
#创建提示词模版
chat_prompt_template = ChatPromptTemplate.from_messages([
    system_message_template,
    human_message_template,
    # ("system", "你是一位{role}专家，擅长回答{domain}领域的问题"),
    # ("user", "用户问题:{question}"),
])

# prompt = chat_prompt_template.format_messages(
#     role = "编程",
#     domain = "web开发",
#     question = "你擅长什么？"
# )

# respond= llm.stream(prompt)
#
# for chunk in respond:
#     print(chunk.content, end="")

example_template = "输入 ：{input}\n 输出 ：{output}"
examples = [
    {"input" : "将 'hello' 翻译成中文","output" : "你好"},
    {"input" : "将 'goodbye' 翻译成中文","output" : "再见"},
]
few_shot_prompt_template = FewShotPromptTemplate(
    examples = examples,
    example_prompt= PromptTemplate.from_template(example_template),
    prefix = "请将以下英文翻译成中文",
    suffix = "输入 ： {text}\n 输出 ：",
    input_variables= ["text"],
)
print(few_shot_prompt_template)

prompt = few_shot_prompt_template.format(text = "Thank you!")

chain = few_shot_prompt_template | llm

respond = chain.stream( input = {"text" : "Thank you!"})

# respond= llm.stream(prompt)

for chunk in respond:
    print(chunk.content, end="")
# generator（流） ❗
# 不是最终结果对象
# print(respond.content)