from langchain_openai import ChatOpenAI
from pydantic import SecretStr

llm_openAI = ChatOpenAI(
    model="gpt-4o-mini",
    api_key=SecretStr("*"),
    streaming=True,
)