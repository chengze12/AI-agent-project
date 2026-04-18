import asyncio
import base64
import json
import os
import pickle
from pathlib import Path
from typing import Optional, Sequence, Any

from langgraph.prebuilt import create_react_agent
from langchain_core.messages import HumanMessage
from langgraph.checkpoint.base import (
    BaseCheckpointSaver,
    CheckpointTuple,
    Checkpoint,
    CheckpointMetadata,
    ChannelVersions,
)

from app.code_agent.model.model import llm_openAI
from app.code_agent.tools.file_tools import file_tools
from app.code_agent.tools.shell_tools import get_stdio_terminal_tools


class FileSaver(BaseCheckpointSaver[str]):

    def __init__(self, base_path: str = "/Users/chengze/PycharmProjects/ai-agent-test/app/.temp/checkpoint"):
        super().__init__()
        self.base_path = base_path
        os.makedirs(base_path, exist_ok=True)

    def _get_checkpoint_path(self, thread_id: str, checkpoint_id: str) -> str:
        dir_path = os.path.join(self.base_path, thread_id)
        os.makedirs(dir_path, exist_ok=True)
        return os.path.join(dir_path, f"{checkpoint_id}.json")

    def _serialize_data(self, data) -> str:
        pickled = pickle.dumps(data)
        return base64.b64encode(pickled).decode("utf-8")

    def _deserialize_data(self, data: str):
        decoded = base64.b64decode(data)
        return pickle.loads(decoded)

    def get_tuple(self, config) -> Optional[CheckpointTuple]:
        thread_id = config["configurable"]["thread_id"]
        dir_path = os.path.join(self.base_path, thread_id)

        if not os.path.exists(dir_path):
            return None

        checkpoint_files = list(Path(dir_path).glob("*.json"))
        if not checkpoint_files:
            return None

        checkpoint_files.sort(key=lambda x: x.stat().st_mtime, reverse=True)
        latest_checkpoint = checkpoint_files[0]
        checkpoint_id = latest_checkpoint.stem

        with open(latest_checkpoint, "r", encoding="utf-8") as f:
            data = json.load(f)

        checkpoint = self._deserialize_data(data["checkpoint"])
        metadata = self._deserialize_data(data["metadata"])

        return CheckpointTuple(
            config={
                "configurable": {
                    "thread_id": thread_id,
                    "checkpoint_id": checkpoint_id,
                }
            },
            checkpoint=checkpoint,
            metadata=metadata,
        )

    def put(
        self,
        config,
        checkpoint: Checkpoint,
        metadata: CheckpointMetadata,
        new_versions: ChannelVersions,
    ):
        thread_id = config["configurable"]["thread_id"]
        checkpoint_id = checkpoint["id"]
        checkpoint_path = self._get_checkpoint_path(thread_id, checkpoint_id)

        checkpoint_data = {
            "checkpoint": self._serialize_data(checkpoint),
            "metadata": self._serialize_data(metadata),
            "versions": self._serialize_data(new_versions),
        }

        with open(checkpoint_path, "w", encoding="utf-8") as f:
            json.dump(checkpoint_data, f, indent=2, ensure_ascii=False)

        return {
            "configurable": {
                "thread_id": thread_id,
                "checkpoint_id": checkpoint_id,
            }
        }

    def put_writes(
        self,
        config,
        writes: Sequence[tuple[str, Any]],
        task_id: str,
        task_path: str = "",
    ) -> None:
        print("put writes")


async def run_agent():
    memory = FileSaver()
    shell_tools = await get_stdio_terminal_tools()
    tools = file_tools() + shell_tools

    agent = create_react_agent(
        model=llm_openAI,
        tools=tools,
        checkpointer=memory,
        debug=False,
    )

    config = {"configurable": {"thread_id": "9"}}

    while True:
        user_text = input("用户： ")
        if user_text.lower() == "exit":
            break

        resp = await agent.ainvoke(
            {"messages": [HumanMessage(content=user_text)]},
            config=config,
        )

        print("助理:", resp["messages"][-1].content)


if __name__ == "__main__":
    asyncio.run(run_agent())