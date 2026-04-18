import uuid

from langchain_core.messages import HumanMessage, AIMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_community.chat_message_histories import ChatMessageHistory, FileChatMessageHistory
from langchain_community.agent_toolkits import FileManagementToolkit
from app.code_agent.model.model import llm_openAI
from app.code_agent.prompts.multi_chat_prompt import multi_chat_prompt
from langchain_core.runnables import RunnableWithMessageHistory, RunnableSequence, RunnableParallel
from langchain.agents import create_agent


def get_session_history(session_id: str):
    # if session_id not in store:
    #     store[session_id] = ChatMessageHistory()
    # print(store)
    return FileChatMessageHistory(f"{session_id}.json")

file_toolkit = FileManagementToolkit(root_dir="/app/.temp")
file_tools = file_toolkit.get_tools()

llm_with_tools = llm_openAI.bind_tools(file_tools)

#串行写法1
# chain = multi_chat_prompt.pipe(llm_with_tools)

# 串行写法2
# chain = multi_chat_prompt | llm_with_tools

# 串行写法3
chain = RunnableSequence(
     multi_chat_prompt,
           llm_with_tools
)
# code_agent = create_agent(
#     model=llm_openAI,
#     tools=file_tools,
# )

# chain = multi_chat_prompt | code_agent | (
#     lambda x: (
#         x["messages"][-1]
#         if isinstance(x, dict) and "messages" in x
#         else x
#     )
# )

chain_with_history = RunnableWithMessageHistory(
    runnable = chain,
    get_session_history = get_session_history,
    input_messages_key= "question",
    history_messages_key= "chat_history",
)

# chat_session_id = uuid.uuid4()
# print(chat_session_id)
chat_session_id = "1"
while True:
    user_input = input("用户：")
    if user_input.lower() in ["exit", "quit"]:
        break

    # response = chain_with_history.invoke(
    #     {"question": user_input},
    #     config={"configurable": {"session_id": chat_session_id}},
    # )

    print("助理：", end = "")
    # for chunk in chain_with_history.stream(
    #         {"question": user_input},
    #         config={"configurable": {"session_id": chat_session_id}},
    # ):
    #     print(chunk, end = "")

    for chunk in chain_with_history.stream(
            {"question": user_input},
            config={"configurable": {"session_id": chat_session_id}},
    ):
        if isinstance(chunk, AIMessage):
            print(chunk.content, end="")

    print("\n")

# chat_history = ChatMessageHistory()
# chat_history.add_user_message(HumanMessage(content = "我们要做变成智能体项目"))
# chat_history.add_ai_message(AIMessage(content = "好的，你想从哪部分开始呢？"))

# for chunk in chain.stream({
#     "question": "我们要做什么项目？",
#     "char_history": chat_history.messages
# }):
#     print(chunk, end= "")