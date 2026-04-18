import asyncio
import json
import os
from typing import TypedDict

from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langgraph.graph import StateGraph, END
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

load_dotenv()

class AgentState(TypedDict):
    user_request: str
    plan: str
    tools: list
    tool_result: str
    final_answer: str

# ===== Planner =====
async def planner_node(state: AgentState):
    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
    prompt = f"""
你是浏览器自动化助手。

用户请求：{state['user_request']}

给出简短步骤（分步骤）。
"""
    resp = await llm.ainvoke(prompt)
    return {"plan": resp.content}

# ===== Tool Node（关键：用外部 session）=====
def build_tool_node(session):

    async def tool_node(state: AgentState):
        tools_resp = await session.list_tools()
        tool_names = [tool.name for tool in tools_resp.tools]

        llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)

        prompt = f"""
你是 MCP 浏览器助手。

用户请求：{state['user_request']}
执行计划：{state.get('plan','')}
历史结果：{state.get('tool_result','')}

浏览器已经打开，不要重复打开。

你需要一步一步执行：
- 打开 → 输入 → 点击

当前下一步应该做什么？

工具：{tool_names}

输出 JSON：
{{
  "tool_name": "",
  "arguments": {{}}
}}
"""

        decision = await llm.ainvoke(prompt)
        content = decision.content.strip()

        try:
            data = json.loads(content)
        except:
            return {
                "tool_result": state.get("tool_result", "") + "\nJSON解析失败：" + content
            }

        result = await session.call_tool(
            data["tool_name"],
            data.get("arguments", {})
        )

        texts = []
        for item in result.content:
            if hasattr(item, "text"):
                texts.append(item.text)
            else:
                texts.append(str(item))

        return {
            "tool_result": state.get("tool_result", "") + "\n" + "\n".join(texts)
        }

    return tool_node

# ===== 是否继续 =====
async def should_continue(state: AgentState):
    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)

    prompt = f"""
用户请求：{state['user_request']}
当前结果：{state.get('tool_result','')}

是否完成？

完成：END
未完成：CONTINUE

只输出一个词。
"""

    resp = await llm.ainvoke(prompt)
    decision = resp.content.strip()

    if "END" in decision:
        return "end"
    return "continue"

# ===== 最终总结 =====
async def answer_node(state: AgentState):
    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)

    prompt = f"""
用户请求：{state['user_request']}
执行过程：{state.get('tool_result','')}

总结结果。
"""

    resp = await llm.ainvoke(prompt)
    return {"final_answer": resp.content}

# ===== Graph =====
def build_graph(session):
    graph = StateGraph(AgentState)

    graph.add_node("planner", planner_node)
    graph.add_node("tool_executor", build_tool_node(session))
    graph.add_node("answer", answer_node)

    graph.set_entry_point("planner")

    graph.add_edge("planner", "tool_executor")

    # ✅ 多步循环执行
    graph.add_conditional_edges(
        "tool_executor",
        should_continue,
        {
            "continue": "tool_executor",
            "end": "answer"
        }
    )

    graph.add_edge("answer", END)

    return graph.compile()

# ===== 主函数（关键：生命周期绑定）=====
async def main():
    if not os.getenv("OPENAI_API_KEY"):
        raise ValueError("缺少 OPENAI_API_KEY，请先配置 .env")

    print("DEBUG KEY:", os.getenv("OPENAI_API_KEY"))

    server_params = StdioServerParameters(
        command="npx",
        args=["-y", "@executeautomation/playwright-mcp-server"]
    )

    # ✅ 正确生命周期管理（关键修复）
    async with stdio_client(server_params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()

            app = build_graph(session)

            user_request = input("请输入你的浏览器任务：")

            result = await app.ainvoke({
                "user_request": user_request,
                "plan": "",
                "tools": [],
                "tool_result": "",
                "final_answer": ""
            })

            print("\n===== 执行计划 =====")
            print(result.get("plan", ""))

            print("\n===== 工具结果 =====")
            print(result.get("tool_result", ""))

            print("\n===== 最终答案 =====")
            print(result.get("final_answer", ""))

if __name__ == "__main__":
    asyncio.run(main())