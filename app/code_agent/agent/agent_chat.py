from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.memory import MemorySaver
from langgraph.prebuilt import create_react_agent
from langgraph.checkpoint.redis import RedisSaver
from app.code_agent.tools.file_tools import file_tools
from app.code_agent.model.model import llm_openAI
from langchain.agents import create_agent


def create_agent():
    # memory = MemorySaver()

    with RedisSaver.from_conn_string("redis://localhost:6379") as memory:
        memory.setup()

        agent = create_react_agent(
            model= llm_openAI,
            tools = file_tools,
            checkpointer = memory,
            debug = True,
        )

        return agent

def run_agent():
    config = RunnableConfig(configurable={"thread_id" :1})
    agent = create_agent()

    res = agent.invoke(input={"messages": [("user", "我们刚刚聊了什么")]}, config = config)
    print("=" * 20)
    print(res)
    print("=" * 20)

    # res = agent.invoke(input={"messages": [("user", "我是谁")]}, config = config)
    # print("=" * 20)
    # print(res)
    # print("=" * 20)

if __name__ == "__main__":
    run_agent()