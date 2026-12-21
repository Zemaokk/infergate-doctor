import ast
import operator

from pydantic import BaseModel, ConfigDict, Field
from simpleeval import SimpleEval

from infergate_doctor.tools.base import Tool
from infergate_doctor.tools.tool_use_context import ToolUseContext


class CalculatorInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    expression: str = Field(
        description="数学运算表达式，可以使用 + - * /、括号、整数、小数、负号",
        examples=["(24 - 19) * 60"],
    )


def calculator(params: CalculatorInput, context: ToolUseContext) -> str:
    s = SimpleEval()
    s.operators = {
        ast.UAdd: operator.pos,
        ast.USub: operator.neg,
        ast.Add: operator.add,
        ast.Sub: operator.sub,
        ast.Mult: operator.mul,
        ast.Div: operator.truediv,
    }
    res = s.eval(expr=params.expression)
    return f"result is {res}"


CALCULATOR = Tool(
    name="calculator",
    description="精确计算四则运算表达式，凡涉及数值计算都应调用，不要心算。支持加法、减法、乘法、除法，除此之外的所有运算均不支持，支持括号、小数、负数",
    input_schema=CalculatorInput,
    fn=calculator,
)
