from collections.abc import Callable
from dataclasses import dataclass

from openai import pydantic_function_tool
from pydantic import BaseModel

from infergate_doctor.tools.tool_use_context import ToolUseContext


@dataclass(frozen=True)
class Tool:
    name: str
    description: str
    # 同一个类既生成发给模型的 schema，也在 run_tool_call 里解析模型传回的参数
    input_schema: type[BaseModel]
    fn: Callable[[BaseModel, ToolUseContext], str]
    # 终止工具：调用成功（参数校验通过、执行没出错）后 Agent 循环立即结束，
    # 参数作为最终结果交给调用方。用于 submit_verdict 这类"交卷"工具
    terminal: bool = False

    @property
    def schema(self) -> dict:
        return pydantic_function_tool(
            self.input_schema, name=self.name, description=self.description
        )
