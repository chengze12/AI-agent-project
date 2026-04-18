# import base64, json, pickle, os
# from pathlib import Path
# from typing import Optional, Sequence, Any
#
# from anyio.lowlevel import checkpoint
# from langgraph.prebuilt import create_react_agent
# from langchain_core.runnables import RunnableConfig
# from langgraph.checkpoint.base import BaseCheckpointSaver, CheckpointTuple, Checkpoint, CheckpointMetadata, \
#     ChannelVersions
#
# from app.code_agent.agent.model_chat import user_input
# from app.code_agent.model.model import llm_openAI
# from app.code_agent.tools.file_tools import file_tools
#
#
# class FileSaver(BaseCheckpointSaver[str]):
#
#     def __init__(self, base_path: str = "/Users/chengze/PycharmProjects/ai-agent-test/app/.temp/checkpoint"):
#         super().__init__()
#         self.base_path = base_path
#
#         os.makedirs(base_path, exist_ok=True)
#
#     def _get_checkpoint_path(self,thread_id, checkpoint_id):
#         dir_path = os.path.join(self.base_path, thread_id)
#         os.makedirs(dir_path, exist_ok=True)
#
#         file_path = os.path.join(dir_path, checkpoint_id)
#         return file_path
#
#     def _serialize_checkpoint(self, data) -> str:
#         import pickle
#         pickled = pickle.dumps(data)
#         return base64.b64encode(pickled).decode()
#
#     def _deserialize_data(self, data) :
#         decoded = base64.b64decode(data)
#         return pickle.loads(decoded)
#
#     def get_tuple(self, config: RunnableConfig) -> Optional[CheckpointTuple]:
#         # 1.找到正确的checkpoint文件路径
#         thread_id = config["configurable"]["thread_id"]
#         # checkpoint_id = config["configurable"].get("checkpoint_id")
#
#         # 2.读取checkpoint文件内容
#         dir_path = os.path.join(self.base_path, thread_id)
#         checkpoint_files = list(Path(dir_path).glob("*"))
#         checkpoint_files.sort(key=lambda x: x.stem, reverse=True)
#         if len(checkpoint_files) > 0:
#             latest_checkpoint = checkpoint_files[0]
#             checkpoint_id = latest_checkpoint.stem
#             checkpoint_file_path = self._get_checkpoint_path(thread_id, checkpoint_id)
#
#             # for checkpoint_file in checkpoint_files:
#             #     print(checkpoint_file)
#
#             # 3.对文件内容进行反序列化
#             with open(checkpoint_file_path, "r", encoding="utf-8") as checkpoint_files:
#                 data = json.load(checkpoint_files)
#             checkpoint = self._deserialize_data(data["checkpoint"])
#             metadata = self._deserialize_data(data["metadata"])
#
#             # 4.返回checkpoint对象
#             return CheckpointTuple(
#                 config={
#                     "configurable": {
#                         "thread_id": thread_id,
#                         "checkpoint_id": checkpoint_id,
#                     }
#                 },
#                 checkpoint=checkpoint,
#                 metadata=metadata,
#             )
#
#         else :
#             return None
#
#     def put(
#         self,
#         config: RunnableConfig,
#         checkpoint: Checkpoint,
#         metadata: CheckpointMetadata,
#         new_versions: ChannelVersions,
#     ) -> RunnableConfig:
#         pass
#     # 生成存储的文件路径
#         thread_id = config["configurable"]["thread_id"]
#         checkpoint_id = checkpoint["id"]
#
#         checkpoint_path = self._get_checkpoint_path(thread_id, checkpoint_id)
#
#     # 将checkpoint 序列化
#         checkpoint_data = {
#             "checkpoint": self._serialize_checkpoint(checkpoint),
#             "metadata": self._serialize_checkpoint(metadata),
#             "versions": self._serialize_checkpoint(new_versions),
#         }
#
#     # 将checkpoint 存储到文件系统
#         with open(checkpoint_path, "w", encoding="utf-8") as f:
#             json.dump(checkpoint_data, f, indent=2, ensure_ascii=False)
#
#     # 生成返回值
#         return {
#             "configurable":{
#                 "thread_id":thread_id,
#                 "checkpoint_id":checkpoint_id,
#             }
#         }
#
#     def put_writes(
#         self,
#         config: RunnableConfig,
#         writes: Sequence[tuple[str, Any]],
#         task_id: str,
#         task_path: str = "",
#     ) -> None:
#         print("put writes")
#
# if __name__ == "__main__":
#     memory = FileSaver()
#     agent = create_react_agent(
#         model=llm_openAI,
#         tools=file_tools,
#         checkpointer=memory,
#         debug=True,
#     )
#
#     config = RunnableConfig(configurable={"thread_id" : "1"})
#
#     while True:
#         user_input = input("用户： ")
#         if user_input.lower() == "exit":
#             break
#
#         resp = agent.invoke(input={"message": user_input}, config=config)
#         print("助理: ", resp['message'][-1].content)


import base64
import json
import os
from pathlib import Path
from typing import Optional, Sequence, Any

from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.base import (
    BaseCheckpointSaver,
    CheckpointTuple,
    Checkpoint,
    CheckpointMetadata,
    ChannelVersions,
)
from langgraph.prebuilt import create_react_agent

from app.code_agent.model.model import llm_openAI
from app.code_agent.tools.file_tools import file_tools


class FileSaver(BaseCheckpointSaver[str]):

    def __init__(self, base_path: str = "./checkpoint"):
        super().__init__()
        self.base_path = base_path
        os.makedirs(base_path, exist_ok=True)

    # 构造 checkpoint 文件路径
    def _get_checkpoint_path(self, thread_id, checkpoint_id):
        dir_path = os.path.join(self.base_path, thread_id)
        os.makedirs(dir_path, exist_ok=True)
        return os.path.join(dir_path, f"{checkpoint_id}.ckpt")

    # 序列化
    def _serialize(self, data) -> str:
        import pickle
        return base64.b64encode(pickle.dumps(data)).decode()

    # 反序列化
    def _deserialize(self, data):
        import pickle
        return pickle.loads(base64.b64decode(data))

    # 读取 checkpoint
    def get_tuple(self, config: RunnableConfig) -> Optional[CheckpointTuple]:
        thread_id = config["configurable"]["thread_id"]
        dir_path = os.path.join(self.base_path, thread_id)

        # 没有目录，说明没有历史 checkpoint
        if not os.path.exists(dir_path):
            return None

        # 只读取 .ckpt 文件
        checkpoint_files = list(Path(dir_path).glob("*.ckpt"))
        if not checkpoint_files:
            return None

        # 取最新的 checkpoint
        checkpoint_files.sort(key=lambda x: x.stat().st_mtime, reverse=True)
        latest = checkpoint_files[0]
        checkpoint_id = latest.stem

        with open(latest, "r", encoding="utf-8") as f:
            data = json.load(f)

        checkpoint = self._deserialize(data["checkpoint"])
        metadata = self._deserialize(data["metadata"])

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

    # 保存 checkpoint
    def put(
        self,
        config: RunnableConfig,
        checkpoint: Checkpoint,
        metadata: CheckpointMetadata,
        new_versions: ChannelVersions,
    ) -> RunnableConfig:
        thread_id = config["configurable"]["thread_id"]
        checkpoint_id = checkpoint["id"]

        path = self._get_checkpoint_path(thread_id, checkpoint_id)

        data = {
            "checkpoint": self._serialize(checkpoint),
            "metadata": self._serialize(metadata),
        }

        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f)

        return {
            "configurable": {
                "thread_id": thread_id,
                "checkpoint_id": checkpoint_id,
            }
        }

    # 旧版这里先留空
    def put_writes(
        self,
        config: RunnableConfig,
        writes: Sequence[tuple[str, Any]],
        task_id: str,
        task_path: str = "",
    ) -> None:
        pass


if __name__ == "__main__":
    memory = FileSaver()

    agent = create_react_agent(
        model=llm_openAI,
        tools=file_tools,
        checkpointer=memory,
        debug=True,
    )

    config = RunnableConfig(configurable={"thread_id": "1"})

    while True:
        user_input = input("用户: ")
        if user_input.lower() == "exit":
            break

        resp = agent.invoke(
            input={"messages": [("user", user_input)]},
            config=config
        )

        print("助理:", resp["messages"][-1].content)