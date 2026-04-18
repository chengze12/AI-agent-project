from langchain_core.prompts import ChatMessagePromptTemplate, ChatPromptTemplate
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI
from pydantic import SecretStr, BaseModel,Field

llm = ChatOpenAI(
    model="gpt-4o-mini",
    api_key=SecretStr("*"),
    streaming=True,
)

# 提示词模版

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

class AddInputArgs(BaseModel):
    a: int = Field(description="first number")
    b: int = Field(description="second number")

@tool(
    description = "add two numbers",
    args_schema= AddInputArgs,
    return_direct=False,
)

def add(a: int, b: int):
    """add two numbers"""
    return a + b

def create_calc_tools():
    return [add]

calc_tools = create_calc_tools()