from collections.abc import Callable
from dataclasses import dataclass

from openai import pydantic_function_tool
from pydantic import BaseModel

from agent_learn.tools.tool_use_context import ToolUseContext


@dataclass(frozen=True)
class Tool:
    name: str
    description: str
    # 同一个类既生成发给模型的 schema，也在 run_tool_call 里解析模型传回的参数
    input_schema: type[BaseModel]
    fn: Callable[[BaseModel, ToolUseContext], str]

    @property
    def schema(self) -> dict:
        return pydantic_function_tool(
            self.input_schema, name=self.name, description=self.description
        )
