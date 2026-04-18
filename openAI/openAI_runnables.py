from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableParallel

from openAI.common import llm

joke_chain = ChatPromptTemplate.from_template("tell me a joke about {topic}") | llm
poem_chain = ChatPromptTemplate.from_template("write a 2-line poem about {topic}") | llm

parallel_chain = RunnableParallel(joke=joke_chain, poem=poem_chain)

result = parallel_chain.invoke({"topic": "AI"})
print(result)